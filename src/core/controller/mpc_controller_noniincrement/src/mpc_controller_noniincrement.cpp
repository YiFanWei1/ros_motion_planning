/**
 * *********************************************************
 *
 * @file: mpc_controller_noniincrement.cpp
 * @brief: 非增量式模型预测控制（MPC）局部路径规划器
 * @author: 基于 Yang Haodong 的增量式 MPC 修改
 * @date: 2024
 * @version: 1.0
 *
 * 非增量式 MPC vs 增量式 MPC 的区别：
 * - 非增量式：直接优化控制量 u
 * - 增量式：增广状态包含控制增量 Δu，优化 Δu
 *
 * ********************************************************
 */

#include <osqp/osqp.h>
#include <unsupported/Eigen/KroneckerProduct>
#include <unsupported/Eigen/MatrixFunctions>
#include <pluginlib/class_list_macros.h>

#include "common/util/log.h"
#include "common/util/visualizer.h"
#include "common/math/math_helper.h"
#include "common/geometry/angles.h"
#include "controller/mpc_controller_noniincrement.h"

// 将此类注册为 ROS 插件，使其可以被 nav_core 动态加载
PLUGINLIB_EXPORT_CLASS(rmp::controller::MPCControllerNonIncrement, nav_core::BaseLocalPlanner)

using namespace rmp::common::math;
using namespace rmp::common::geometry;

namespace rmp::controller {

// 状态向量的维度：机器人状态 [x位置, y位置, 航向角theta]，共3维
static constexpr int X_DIM = 3;
// 控制输入的维度：控制量 [线速度v, 角速度w]，共2维
static constexpr int U_DIM = 2;

/**
 * @brief 默认构造函数，初始化成员变量
 */
MPCControllerNonIncrement::MPCControllerNonIncrement()
  : initialized_(false)    // 标记控制器是否已初始化
  , goal_reached_(false)   // 标记目标点是否已到达
  , tf_(nullptr)           // 坐标变换缓冲区指针（暂未使用）
{
}

/**
 * @brief 析构函数，释放资源
 */
MPCControllerNonIncrement::~MPCControllerNonIncrement() {
}

/**
 * @brief 初始化本地路径规划器
 * @param name          给定此实例的名称
 * @param tf            指向坐标变换监听器的指针
 * @param costmap_ros   用于为轨迹分配代价的代价地图
 */
void MPCControllerNonIncrement::initialize(
    std::string name, tf2_ros::Buffer* tf,
    costmap_2d::Costmap2DROS* costmap_ros) {
  // 如果已经初始化过，则不再重复初始化
  if (!initialized_) {
    initialized_ = true;
    tf_ = tf;
    costmap_ros_ = costmap_ros;

    // 创建以控制器命名空间为根的私有节点句柄，用于读取配置参数
    ros::NodeHandle nh = ros::NodeHandle("~/" + name);

    // 从配置中加载 MPC 控制器参数
    mpc_config_ = config_.mpc_controller();

    // 状态误差权重矩阵 Q，用于惩罚跟踪过程中 [x, y, theta] 三个状态的误差
    // 对角线元素分别对应各状态分量的重要性，值越大表示越不希望出现该方向的误差
    Q_ = Eigen::Matrix3d::Zero();
    Q_(0, 0) = mpc_config_.q_matrix_x();       // x方向位置误差权重
    Q_(1, 1) = mpc_config_.q_matrix_y();       // y方向位置误差权重
    Q_(2, 2) = mpc_config_.q_matrix_theta();   // 角度误差权重

    // 控制输入权重矩阵 R，用于惩罚控制量 [v, w] 的大小
    // 较大的值会使控制器倾向于使用更小的控制量
    R_ = Eigen::Matrix2d::Zero();
    R_(0, 0) = mpc_config_.r_matrix_v();        // 线速度的惩罚权重
    R_(1, 1) = mpc_config_.r_matrix_w();       // 角速度的惩罚权重

    // 创建 ROS 话题发布者，用于可视化前瞻点和机器人位姿
    target_pt_pub_ = nh.advertise<visualization_msgs::Marker>("/target_point", 10);   // 前瞻点发布
    current_pose_pub_ = nh.advertise<geometry_msgs::PoseStamped>("/current_pose", 10); // 当前位姿发布

    R_INFO << "非增量式 MPC 控制器初始化完成!";
  } else {
    R_WARN << "MPC 控制器已经初始化过了.";
  }
}

/**
 * @brief 设置控制器要跟踪的路径
 * @param orig_global_plan 要传递给控制器的全局路径
 * @return true 如果路径更新成功，否则返回 false
 */
bool MPCControllerNonIncrement::setPlan(
    const std::vector<geometry_msgs::PoseStamped>& orig_global_plan) {
  if (!initialized_) {
    R_ERROR << "规划器未初始化，请先调用 initialize() 函数";
    return false;
  }

  R_INFO << "接收到新路径";

  // 清空旧路径，保存新路径
  global_plan_.clear();
  global_plan_ = orig_global_plan;

  // 检查目标点位置是否发生变化，如果是则更新目标状态
  if (goal_x_ != global_plan_.back().pose.position.x ||
      goal_y_ != global_plan_.back().pose.position.y) {
    goal_x_ = global_plan_.back().pose.position.x;      // 更新目标x坐标
    goal_y_ = global_plan_.back().pose.position.y;      // 更新目标y坐标
    goal_theta_ = getYawAngle(global_plan_.back());      // 从目标姿态中提取偏航角
    goal_reached_ = false;                              // 重置目标到达标志
  }

  return true;
}

/**
 * @brief 检查目标姿态是否已达到
 * @return true 如果已达到，false 否则
 */
bool MPCControllerNonIncrement::isGoalReached() {
  if (!initialized_) {
    R_ERROR << "MPC 控制器未初始化";
    return false;
  }

  if (goal_reached_) {
    R_INFO << "目标已到达!";
    return true;
  }
  return false;
}

/**
 * @brief 根据机器人当前位置、朝向和速度，计算速度指令
 * @param cmd_vel 速度指令，将填充后传递给机器人底盘
 * @return true 如果找到有效轨迹，否则返回 false
 */
bool MPCControllerNonIncrement::computeVelocityCommands(geometry_msgs::Twist& cmd_vel) {
  if (!initialized_) {
    R_ERROR << "MPC 控制器未初始化";
    return false;
  }

  // =====================================================
  // 第1步：获取里程计数据——获取机器人在机器人坐标系下的速度
  // =====================================================
  nav_msgs::Odometry base_odom;
  odom_helper_->getOdom(base_odom);

  // =====================================================
  // 第2步：获取机器人在全局坐标系（地图坐标系）下的位置
  // =====================================================
  geometry_msgs::PoseStamped robot_pose_odom, robot_pose_map;
  costmap_ros_->getRobotPose(robot_pose_odom);  // 先获取相对于里程计坐标系的位姿
  // 将位姿从里程计坐标系变换到地图坐标系
  transformPose(tf_, config_.map_frame(), robot_pose_odom, robot_pose_map);

  // =====================================================
  // 第3步：将全局路径变换到机器人坐标系下，并进行裁剪（去除已走过的部分）
  // =====================================================
  std::vector<geometry_msgs::PoseStamped> prune_plan = prune(robot_pose_map);

  // =====================================================
  // 第4步：计算前瞻距离 L
  // 根据当前线速度动态调整前瞻距离，前瞻距离 = 速度 × 前瞻时间
  // =====================================================
  double vt = std::hypot(base_odom.twist.twist.linear.x, base_odom.twist.twist.linear.y);  // 当前线速度大小
  double wt = base_odom.twist.twist.angular.z;  // 当前角速度
  // 前瞻距离在最小和最大前瞻距离之间限幅
  double L = clamp(std::fabs(vt) * mpc_config_.lookahead_time(),
                   mpc_config_.min_lookahead_dist(), mpc_config_.max_lookahead_dist());

  // =====================================================
  // 第5步：在路径上找到距离机器人恰好为前瞻距离的那个点（前瞻点）
  // =====================================================
  double kappa;  // 前瞻点处的曲率
  Point3d lookahead_pt;  // 前瞻点（包含x, y, theta）
  getLookAheadPoint(L, robot_pose_map, prune_plan, &lookahead_pt, &kappa);

  // =====================================================
  // 第6步：提取机器人当前航向角（绕Z轴旋转的角度），范围 [-pi, pi]
  // =====================================================
  double theta = tf2::getYaw(robot_pose_map.pose.orientation);

  // =====================================================
  // 第7步：判断是否需要旋转到目标点
  // =====================================================
  if (shouldRotateToGoal(robot_pose_map, global_plan_.back())) {
    // 需要旋转到最终目标朝向

    // 计算朝向误差：期望朝向 - 当前朝向
    double e_theta = normalizeAngle(goal_theta_ - theta);

    // 朝向已对齐到目标，无需旋转，直接停止
    if (!shouldRotateToPath(std::fabs(e_theta))) {
      cmd_vel.linear.x = 0.0;     // 线速度置零
      cmd_vel.angular.z = 0.0;    // 角速度置零
      goal_reached_ = true;       // 标记目标已到达
    }
    // 朝向未对齐，需要旋转
    else {
      cmd_vel.linear.x = 0.0;     // 原地旋转，不前进
      // 角速度限幅，防止旋转过快
      cmd_vel.angular.z = angularRegularization(wt, e_theta / control_dt_);
    }
  }
  else {
    // =====================================================
    // 第8步：正常跟踪模式——使用非增量式 MPC 计算控制指令
    // =====================================================

    // 当前机器人状态 s = [x, y, theta]
    Eigen::Vector3d s(robot_pose_map.pose.position.x,
                      robot_pose_map.pose.position.y,
                      theta);

    // 期望状态 s_d = 前瞻点的位置和朝向
    Eigen::Vector3d s_d(lookahead_pt.x(), lookahead_pt.y(), lookahead_pt.theta());

    // 参考控制量 u_r = 基于当前速度和前瞻曲率计算的参考输入
    // v_r = vt（当前线速度），w_r = vt * kappa（曲率与速度乘积 = 期望角速度）
    Eigen::Vector2d u_r(vt, normalizeAngle(vt * kappa));

    // 调用非增量式 MPC 控制算法求解最优控制量
    Eigen::Vector2d u = mpcControl(s, s_d, u_r);

    // =====================================================
    // 第9步：对求解出的控制量进行限幅和平滑处理
    // =====================================================
    double u_v = linearRegularization(vt, u[0]);    // 线速度限幅
    double u_w = angularRegularization(wt, u[1]);    // 角速度限幅

    // 填充速度指令
    cmd_vel.linear.x = u_v;
    cmd_vel.angular.z = u_w;
  }

  // =====================================================
  // 第10步：发布可视化数据
  // =====================================================
  // 发布前瞻点用于 RViz 可视化（红色点云，半径0.3）
  const auto& visualizer = rmp::common::util::VisualizerPtr::Instance();
  Points3d points;
  points.emplace_back(std::move(lookahead_pt));
  visualizer->publishPoints(points, target_pt_pub_, "map", "lookahead",
                            rmp::common::util::Visualizer::RED, 0.3);

  // 发布机器人当前位姿
  current_pose_pub_.publish(robot_pose_map);

  return true;
}

/**
 * @brief 非增量式 MPC 控制算法（核心算法）
 *
 * 与增量式 MPC 的区别：
 * 1. 状态直接是误差 [e_x, e_y, e_theta]（3维），无需状态增广
 * 2. 直接优化控制量 u，而非控制增量 Δu
 * 3. 公式更简单，计算量更小
 *
 * 目标函数：
 *   min Σ ||x(k) - x_d(k)||²_Q + Σ ||u(k)||²_R
 *   k=1..Np                 k=0..Nc-1
 *
 * 约束条件：
 *   u_min ≤ u(k) ≤ u_max
 *
 * @param s     当前状态 [x, y, theta]
 * @param s_d   期望状态 [x_d, y_d, theta_d]
 * @param u_r   参考控制量 [v_r, w_r]
 * @return u    优化后的控制量 [v, omega]
 */
Eigen::Vector2d MPCControllerNonIncrement::mpcControl(Eigen::Vector3d s,
                                                       Eigen::Vector3d s_d,
                                                       Eigen::Vector2d u_r) {
  // =====================================================
  // 第1步：计算状态误差
  // 误差 = 当前状态 - 期望状态
  // =====================================================
  Eigen::Vector3d e = s - s_d;
  e(2) = normalizeAngle(e(2));  // 角度误差归一化到 [-pi, pi]

  // =====================================================
  // 第2步：构建离散状态矩阵 A（3x3）
  //
  // 基于自行车运动学模型：
  //   x_dot = v * cos(theta)
  //   y_dot = v * sin(theta)
  //   theta_dot = omega
  //
  // 离散化后（欧拉法）：x(k+1) = A * x(k) + B * u(k)
  //
  // A 矩阵的非线性项在期望点 theta_d 处线性化：
  //   -v*sin(theta_d)*dt 和 v*cos(theta_d)*dt
  // =====================================================
  Eigen::Matrix3d A = Eigen::Matrix3d::Identity();  // 基础为单位矩阵
  // A(0,2) = -v*sin(theta_d)*dt：对 x 关于 theta 求偏导
  A(0, 2) = -u_r[0] * sin(s_d[2]) * control_dt_;
  // A(1,2) = v*cos(theta_d)*dt：对 y 关于 theta 求偏导
  A(1, 2) = u_r[0] * cos(s_d[2]) * control_dt_;
  // A(2,2) = 1：theta 直接传递

  // =====================================================
  // 第3步：构建离散控制矩阵 B（3x2）
  //
  // B 描述控制量 [v, omega] 对状态 [x, y, theta] 的影响
  // =====================================================
  Eigen::Matrix<double, 3, 2> B = Eigen::Matrix<double, 3, 2>::Zero();  // 初始化为3x2零矩阵
  // B(0,0) = cos(theta_d)*dt：线速度 v 对 x 的影响
  B(0, 0) = cos(s_d[2]) * control_dt_;
  // B(1,0) = sin(theta_d)*dt：线速度 v 对 y 的影响
  B(1, 0) = sin(s_d[2]) * control_dt_;
  // B(2,1) = dt：角速度 omega 对 theta 的影响
  B(2, 1) = control_dt_;
  // 注意：B(0,1) 和 B(1,1) 为0，表示 omega 不直接影响 x 和 y

  // =====================================================
  // 第4步：构建预测矩阵
  //
  // 预测方程（从 k=0 开始）：
  //   x(1) = A * x(0) + B * u(0)
  //   x(2) = A² * x(0) + A * B * u(0) + B * u(1)
  //   x(3) = A³ * x(0) + A² * B * u(0) + A * B * u(1) + B * u(2)
  //   ...
  //
  // 堆叠形式：
  //   X = S_x * x(0) + S_u * U
  //
  // 其中：
  //   X = [x(1); x(2); ...; x(Np)]           (Np × n 维)
  //   U = [u(0); u(1); ...; u(Nc-1)]        (Nc × m 维)
  // =====================================================
  int Np = mpc_config_.predict_time_domain();   // 预测时域长度
  int Nc = mpc_config_.control_time_domain();   // 控制时域长度

  // 使用 Eigen 的矩阵幂运算工具，可以方便地计算 A^k
  Eigen::MatrixPower<Eigen::Matrix3d> A_pow(A);

  // =====================================================
  // S_x 矩阵：初始状态误差对预测的影响（Np×3 行，3 列）
  //
  // x(1) 包含 A¹*x(0)
  // x(2) 包含 A²*x(0)
  // x(3) 包含 A³*x(0)
  // ...
  // x(Np) 包含 A^Np*x(0)
  // =====================================================
  //S_x 矩阵：初始状态误差对预测的影响
  Eigen::MatrixXd S_x = Eigen::MatrixXd::Zero(X_DIM * Np, X_DIM);
  for (int i = 0; i < Np; i++) {
    // 第 i 个预测步（从0开始）的矩阵 = A^(i+1)
    // 因为 x(1) = A*x(0)，所以第0行是 A^1，第1行是 A^2，...
    S_x.middleRows(X_DIM * i, X_DIM) = A_pow(i + 1);
  }

  // =====================================================
  // S_u 矩阵：控制序列对预测的影响（Np×3 行，Nc×2 列）
  //
  // 控制序列 U = [u(0), u(1), ..., u(Nc-1)]
  //
  // 预测 x(i) 受到的控制影响（满足因果性：只能用之前的控制量）：
  //   x(1) 包含 B * u(0)
  //   x(2) 包含 A*B*u(0) + B*u(1)
  //   x(3) 包含 A²*B*u(0) + A*B*u(1) + B*u(2)
  //   ...
  // =====================================================

  // S_u 矩阵：控制序列对预测的影响
  Eigen::MatrixXd S_u = Eigen::MatrixXd::Zero(X_DIM * Np, U_DIM * Nc);
  for (int i = 0; i < Np; i++) {           // 遍历每个预测步
    for (int j = 0; j < Nc; j++) {         // 遍历每个控制步
      if (j <= i) {
        // 只有当 j <= i 时，u(j) 才影响 x(i)（因果性约束）
        // x(i) 包含 A^(i-j) * B * u(j)
        S_u.block(X_DIM * i, U_DIM * j, X_DIM, U_DIM) = A_pow(i - j) * B;
      } else {
        // j > i 时，u(j) 尚未作用于系统，贡献为零（保持零矩阵）
        S_u.block(X_DIM * i, U_DIM * j, X_DIM, U_DIM) =
            Eigen::Matrix<double, 3, 2>::Zero();
      }
    }
  }

  // =====================================================
  // 第5步：构建 QP 优化问题
  //
  // 目标函数：
  //   min Σ ||x(k) - x_d(k)||²_Q + Σ ||u(k)||²_R
  //
  // 展开后得到标准 QP 形式：
  //   min 1/2 * U' * H * U + U' * f
  //
  // 其中：
  //   H = S_u' * Q_tilde * S_u + R_tilde
  //   f = S_u' * Q_tilde * (S_x * e - Yr)
  // =====================================================

  // 参考轨迹（设为零，因为我们已经用误差 e = s - s_d）
  // 如果需要跟踪变化的轨迹，可以在这里设置 Yr
  Eigen::VectorXd Yr = Eigen::VectorXd::Zero(X_DIM * Np);

  // =====================================================
  // 将权重矩阵 Q 和 R 扩展为块对角矩阵
  //
  // Q_tilde = kron(I_Np, Q)  →  (Np×3) × (Np×3) 维
  //   将 Q 沿着预测时域复制 Np 次
  //   对角线上有 Np 个 Q 矩阵块
  //
  // R_tilde = kron(I_Nc, R)  →  (Nc×2) × (Nc×2) 维
  //   将 R 沿着控制时域复制 Nc 次
  //   对角线上有 Nc 个 R 矩阵块
  // =====================================================
  Eigen::MatrixXd Q_tilde = Eigen::kroneckerProduct(
      Eigen::MatrixXd::Identity(Np, Np), Q_);  // Np×Np 单位阵与 Q 的 Kronecker 积

  Eigen::MatrixXd R_tilde = Eigen::kroneckerProduct(
      Eigen::MatrixXd::Identity(Nc, Nc), R_);  // Nc×Nc 单位阵与 R 的 Kronecker 积

  // =====================================================
  // Hessian 矩阵（目标函数的二阶项系数）
  // H 必须是对称正定的，以保证 QP 问题有唯一解
  // =====================================================
  Eigen::MatrixXd H = S_u.transpose() * Q_tilde * S_u + R_tilde;

  // =====================================================
  // 线性项（目标函数的一阶项系数）
  // f = S_u' * Q_tilde * (S_x * e - Yr)
  // 由于 Yr = 0，所以 f = S_u' * Q_tilde * S_x * e
  // =====================================================
  Eigen::VectorXd f = S_u.transpose() * Q_tilde * (S_x * e - Yr);

  // =====================================================
  // 第6步：构建约束条件
  //
  // 控制量约束：u_min ≤ u(k) ≤ u_max
  //
  // 扩展到整个控制时域：
  //   U_min = [u_min; u_min; ...; u_min]  (Nc个)
  //   U_max = [u_max; u_max; ...; u_max]  (Nc个)
  // =====================================================

  // 速度和角速度的上下限
  Eigen::Vector2d u_min(config_.min_linear_velocity(), -config_.max_angular_velocity());
  Eigen::Vector2d u_max(config_.max_linear_velocity(), config_.max_angular_velocity());

  // 使用 Kronecker 积将约束扩展到整个控制时域
  // U_min = kron(ones(Nc, 1), u_min)
  Eigen::VectorXd U_min = Eigen::kroneckerProduct(
      Eigen::VectorXd::Ones(Nc), u_min);
  Eigen::VectorXd U_max = Eigen::kroneckerProduct(
      Eigen::VectorXd::Ones(Nc), u_max);

  // （在非增量式 MPC 中，U_r 不需要传递给约束，
  //   因为我们直接优化 u，而非 Δu）

  // =====================================================
  // 第7步：使用 OSQP 求解 QP 问题
  //
  // OSQP 是高效的稀疏 QP 求解器
  // 标准形式：min 1/2 * x' * P * x + q' * x
  //           s.t. l ≤ A * x ≤ u
  // =====================================================
  OSQPWorkspace* work = nullptr;  // OSQP 工作空间
  OSQPData* data = reinterpret_cast<OSQPData*>(c_malloc(sizeof(OSQPData)));  // 问题数据
  OSQPSettings* settings = reinterpret_cast<OSQPSettings*>(c_malloc(sizeof(OSQPSettings)));  // 求解器设置

  // 设置 OSQP 默认参数
  osqp_set_default_settings(settings);
  settings->verbose = false;    // 关闭详细输出（可改为 true 查看迭代信息）
  settings->warm_start = true; // 启用热启动，加速迭代求解

  // =====================================================
  // 填充 OSQP 数据结构
  // =====================================================
  data->n = U_DIM * Nc;              // 优化变量个数：2 × Nc
  data->m = 2 * U_DIM * Nc;         // 约束个数：2 × 2 × Nc（每个变量有上下界）

  // =====================================================
  // Hessian 矩阵 P（稀疏 CSC 格式，只存储上三角部分）
  // =====================================================
  std::vector<c_float> P_data;    // 非零元素的值
  std::vector<c_int> P_indices;  // 非零元素的行索引
  std::vector<c_int> P_indptr;   // 每列非零元素在 data 中的起始索引
  int P_idx = 0;

  for (int col = 0; col < U_DIM * Nc; ++col) {
    P_indptr.push_back(P_idx);  // 记录第 col 列的起始位置
    for (int row = 0; row <= col; ++row) {  // 上三角（含对角）
      P_data.push_back(H(row, col));   // 存储矩阵值
      P_indices.push_back(row);        // 存储行索引
      ++P_idx;
    }
  }
  P_indptr.push_back(P_idx);  // 最后一列的结束标记

  // 创建 CSC 格式的稀疏矩阵
  data->P = csc_matrix(data->n, data->n, P_data.size(), P_data.data(),
                       P_indices.data(), P_indptr.data());
  data->q = f.data();  // 线性项

  // =====================================================
  // 约束矩阵 A（稀疏 CSC 格式）
  // 对于变量上下界约束，使用单位阵
  // =====================================================
  std::vector<c_float> A_data;
  std::vector<c_int> A_indices;
  std::vector<c_int> A_indptr;
  int A_idx = 0;

  for (int i = 0; i < U_DIM * Nc; ++i) {
    // 下界约束：x_i >= lower_i
    A_data.push_back(1.0);
    A_indices.push_back(i);
    ++A_idx;
    A_indptr.push_back(A_idx);

    // 上界约束：x_i <= upper_i
    A_data.push_back(1.0);
    A_indices.push_back(i);
    ++A_idx;
    A_indptr.push_back(A_idx);
  }

  // 创建 CSC 格式的稀疏矩阵
  data->A = csc_matrix(data->m, data->n, A_data.size(), A_data.data(),
                       A_indices.data(), A_indptr.data());

  // =====================================================
  // 约束上下界
  // =====================================================
  std::vector<c_float> lower_bounds, upper_bounds;
  for (int i = 0; i < U_DIM * Nc; i++) {
    lower_bounds.push_back(U_min[i]);  // 下界
    upper_bounds.push_back(U_max[i]);  // 上界
  }

  data->l = lower_bounds.data();
  data->u = upper_bounds.data();

  // =====================================================
  // 求解 QP 问题
  // =====================================================
  osqp_setup(&work, data, settings);  // 初始化求解器
  osqp_solve(work);                   // 执行求解
  auto status = work->info->status_val;  // 获取求解状态码

  Eigen::Vector2d u;  // 最终输出的控制量

  // 检查求解是否成功：状态码 1 (OPTIMAL) 或 2 (SUBOPTIMAL) 表示成功
  if ((status < 0) || (status != 1 && status != 2)) {
    R_WARN << "MPC 优化失败: " << work->info->status;
    u = u_r;  // 求解失败时，返回参考控制量作为保底
  } else {
    // 提取第一个控制量（只执行第一个，其余预测的控制量被舍弃）
    u[0] = work->solution->x[0];
    u[1] = normalizeAngle(work->solution->x[1]);  // 角度归一化
  }

  // =====================================================
  // 释放 OSQP 分配的内存
  // =====================================================
  osqp_cleanup(work);
  c_free(data->A);
  c_free(data->P);
  c_free(data);
  c_free(settings);

  return u;  // 返回最优控制量
}

}  // namespace rmp
