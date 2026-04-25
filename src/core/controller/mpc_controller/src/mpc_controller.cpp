/**
 * *********************************************************
 *
 * @file: mpc_planner.cpp
 * @brief: Contains the model predicted control (MPC) local planner class
 * @author: Yang Haodong
 * @date: 2024-01-31
 * @version: 1.0
 *
 * Copyright (c) 2024, Yang Haodong.
 * All rights reserved.
 *
 * --------------------------------------------------------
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
#include "controller/mpc_controller.h"

// 将 MPCController 类注册为 ROS 插件，使其可以被 nav_core 动态加载
PLUGINLIB_EXPORT_CLASS(rmp::controller::MPCController, nav_core::BaseLocalPlanner)

using namespace rmp::common::math;
using namespace rmp::common::geometry;

namespace rmp::controller {

// 状态向量的维度：机器人状态 [x位置, y位置, 航向角theta]，共3维
static constexpr int X_DIM = 3;
// 控制输入的维度：控制量 [线速度v, 角速度w]，共2维
static constexpr int U_DIM = 2;

/**
 * @brief 构造函数，初始化成员变量
 */
MPCController::MPCController()
  : initialized_(false)    // 标记控制器是否已初始化
  , goal_reached_(false)   // 标记目标点是否已到达
  , tf_(nullptr)           // 坐标变换缓冲区的指针（暂未使用）
{
}

/**
 * @brief 带参数构造函数，同时完成初始化
 * @param name          控制器名称
 * @param tf            坐标变换缓冲区的指针
 * @param costmap_ros   代价地图的 ROS 接口指针
 */
MPCController::MPCController(std::string name, tf2_ros::Buffer* tf,
                             costmap_2d::Costmap2DROS* costmap_ros)
  : MPCController() {  // 委托给默认构造函数
  initialize(name, tf, costmap_ros);
}

/**
 * @brief 析构函数，释放资源
 */
MPCController::~MPCController() {
}

/**
 * @brief 初始化本地路径规划器
 * @param name          给定此实例的名称
 * @param tf            指向坐标变换监听器的指针
 * @param costmap_ros   用于为轨迹分配代价的代价地图
 */
void MPCController::initialize(std::string name, tf2_ros::Buffer* tf,
                               costmap_2d::Costmap2DROS* costmap_ros) {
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
    Q_(0, 0) = mpc_config_.q_matrix_x();   // x方向位置误差权重 6
    Q_(1, 1) = mpc_config_.q_matrix_y();   // y方向位置误差权重 7 
    Q_(2, 2) = mpc_config_.q_matrix_theta(); // 角度误差权重 8

    // 控制输入权重矩阵 R，用于惩罚控制量 [v, w] 的变化
    // 较大的值会使控制器倾向于保持当前控制量，减少剧烈变化
    R_ = Eigen::Matrix2d::Zero();
    R_(0, 0) = mpc_config_.r_matrix_v();   // 线速度变化的惩罚权重 9 
    R_(1, 1) = mpc_config_.r_matrix_w();   // 角速度变化的惩罚权重 10

    // 创建 ROS 话题发布者，用于可视化目标点和机器人位姿
    target_pt_pub_ = nh.advertise<visualization_msgs::Marker>("/target_point", 10);   // 前瞻点发布
    current_pose_pub_ = nh.advertise<geometry_msgs::PoseStamped>("/current_pose", 10); // 当前位姿发布

    R_INFO << "MPC Controller initialized!";
  } else {
    R_WARN << "MPC Controller has already been initialized.";
  }
}

/**
 * @brief 设置控制器要跟踪的路径
 * @param orig_global_plan 要传递给控制器的全局路径
 * @return true 如果路径更新成功，否则返回 false
 */
bool MPCController::setPlan(
    const std::vector<geometry_msgs::PoseStamped>& orig_global_plan) {
  if (!initialized_) {
    R_ERROR << "This planner has not been initialized, please call initialize() before "
              "using this planner";
    return false;
  }

  R_INFO << "Got new plan";

  // 清空旧路径，保存新路径
  global_plan_.clear();
  global_plan_ = orig_global_plan;

  // 重置路径相关参数：如果目标点位置发生变化，更新目标状态并重置到达标志
  if (goal_x_ != global_plan_.back().pose.position.x ||
      goal_y_ != global_plan_.back().pose.position.y) {
    goal_x_ = global_plan_.back().pose.position.x;    // 更新目标x坐标
    goal_y_ = global_plan_.back().pose.position.y;    // 更新目标y坐标
    goal_theta_ = getYawAngle(global_plan_.back());     // 从目标姿态中提取偏航角
    goal_reached_ = false;                            // 重置目标到达标志
  }

  return true;
}

/**
 * @brief 检查目标姿态是否已达到
 * @return true 如果已达到，false 否则
 */
bool MPCController::isGoalReached() {
  if (!initialized_) {
    R_ERROR << "MPC Controller has not been initialized";
    return false;
  }

  if (goal_reached_) {
    R_INFO << "GOAL Reached!";
    return true;
  }
  return false;
}

/**
 * @brief 根据机器人当前位置、朝向和速度，计算速度指令
 * @param cmd_vel 速度指令，将填充后传递给机器人底盘
 * @return true 如果找到有效轨迹，否则返回 false
 */
bool MPCController::computeVelocityCommands(geometry_msgs::Twist& cmd_vel) {
  if (!initialized_) {
    R_ERROR << "MPC Controller has not been initialized";
    return false;
  }

  // 获取里程计数据——获取机器人在机器人坐标系下的速度
  nav_msgs::Odometry base_odom;
  odom_helper_->getOdom(base_odom);

  // 获取机器人在全局坐标系（地图坐标系）下的位置
  geometry_msgs::PoseStamped robot_pose_odom, robot_pose_map;
  costmap_ros_->getRobotPose(robot_pose_odom);  // 先获取相对于里程计坐标系的位姿
  // 将位姿从里程计坐标系变换到地图坐标系
  transformPose(tf_, config_.map_frame(), robot_pose_odom, robot_pose_map);

  // 将全局路径变换到机器人坐标系下，并进行裁剪（去除已走过的部分）
  std::vector<geometry_msgs::PoseStamped> prune_plan = prune(robot_pose_map);

  // 计算前瞻距离 L：根据当前线速度动态调整前瞻距离
  // vt 为当前线速度大小，wt 为当前角速度
  double vt = std::hypot(base_odom.twist.twist.linear.x, base_odom.twist.twist.linear.y);
  double wt = base_odom.twist.twist.angular.z;
  // 前瞻距离 = 速度 × 前瞻时间，并在最小和最大前瞻距离之间限幅
  double L = clamp(std::fabs(vt) * mpc_config_.lookahead_time(),
                   mpc_config_.min_lookahead_dist(), mpc_config_.max_lookahead_dist());

  // 在路径上找到距离机器人恰好为前瞻距离的那个点（前瞻点），并计算该点的曲率
  double kappa;
  Point3d lookahead_pt;
  getLookAheadPoint(L, robot_pose_map, prune_plan, &lookahead_pt, &kappa);

  // 提取机器人当前航向角（绕Z轴旋转的角度），范围 [-pi, pi]
  double theta = tf2::getYaw(robot_pose_map.pose.orientation);

  // 根据是否需要旋转到目标点或路径来计算控制指令
  if (shouldRotateToGoal(robot_pose_map, global_plan_.back())) {
    // 需要旋转到最终目标朝向
    du_p_ = Eigen::Vector2d(0, 0);  // 上一时刻控制误差清零
    double e_theta = normalizeAngle(goal_theta_ - theta);  // 计算朝向误差

    // 朝向已对齐到目标，无需旋转，直接停止
    if (!shouldRotateToPath(std::fabs(e_theta))) {
      cmd_vel.linear.x = 0.0;     // 线速度置零
      cmd_vel.angular.z = 0.0;    // 角速度置零
      goal_reached_ = true;       // 标记目标已到达
    }
    // 朝向未对齐，需要旋转
    else {
      cmd_vel.linear.x = 0.0;  // 原地旋转，不前进
      // 角速度限幅，防止旋转过快
      cmd_vel.angular.z = angularRegularization(wt, e_theta / control_dt_);
    }
  } 
  else {
    //这个mpc以位置和角度误差作为驱动，然后用当前速度作为参考，最终优化出控制的v！！！
    // 正常跟踪模式：使用 MPC 计算控制指令

    // 当前机器人状态 s = [x, y, theta]
    Eigen::Vector3d s(robot_pose_map.pose.position.x, robot_pose_map.pose.position.y,
                      theta);
    // 期望状态 s_d = 前瞻点的位置和朝向
    Eigen::Vector3d s_d(lookahead_pt.x(), lookahead_pt.y(),
                        lookahead_pt.theta());
    // 参考控制量 u_r = 基于当前速度和前瞻曲率计算的参考输入
    // v_r = vt，w_r = vt * kappa（曲率与速度乘积）
    Eigen::Vector2d u_r(vt, normalizeAngle(vt * kappa));

    // 调用 MPC 控制算法求解最优控制量
    Eigen::Vector2d u = _mpcControl(s, s_d, u_r, du_p_);// du_p_ 是上一时刻的控制增量，MPC 把控制增量也当作状态来处理，这样预测方程自然地约束了控制量的变化。
    /*
    du_p_  = u_{k-1} - u_r_{k-1}   ← 上一时刻实际速度与参考速度的偏差
    du*    = MPC 求解的控制增量     ← 本次优化要追加的变化量
    u_r    = 当前参考速度
    u_k    = u_r + du_p_ + du*     ← 最终发送给机器人的速度
    */
    // 对求解出的控制量进行限幅和平滑处理
    double u_v = linearRegularization(vt, u[0]);    // 线速度限幅
    double u_w = angularRegularization(wt, u[1]);  // 角速度限幅

    // 计算当前时刻的控制误差 du_p，作为下一时刻的输入（增量式 MPC）
    du_p_ = Eigen::Vector2d(u_v - u_r[0], normalizeAngle(u_w - u_r[1]));

    // 填充速度指令
    cmd_vel.linear.x = u_v;
    cmd_vel.angular.z = u_w;
  }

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
 * @brief 执行 MPC 控制过程（核心算法）
 *        采用增广状态 MPC，将控制增量作为额外状态变量
 * @param s     当前状态 [x, y, theta]
 * @param s_d   期望状态 [x_d, y_d, theta_d]
 * @param u_r   参考控制量 [v_r, w_r]
 * @param du_p  上一时刻的控制增量（用于增广状态）
 * @return u    求解出的最优控制向量 [v, w]
 */
Eigen::Vector2d MPCController::_mpcControl(Eigen::Vector3d s, Eigen::Vector3d s_d,
                                           Eigen::Vector2d u_r, Eigen::Vector2d du_p) {
  // =====================================================
  // 第1步：构建增广状态向量 x（5维）
  //        x = [状态误差; 控制增量] = [e_x, e_y, e_theta, du_v, du_w]
  // =====================================================
  Eigen::VectorXd x = Eigen::VectorXd(X_DIM + U_DIM);  // 5维向量
  x.topLeftCorner(X_DIM, 1) = s - s_d;                // 前3维：状态误差
  x[2] = normalizeAngle(x[2]);                         // 角度误差归一化到 [-pi, pi]
  x.bottomLeftCorner(U_DIM, 1) = du_p;                 // 后2维：上一时刻控制增量

  // =====================================================
  // 第2步：构建连续时间系统状态矩阵 A_o（3x3）
  //        基于自行车模型：x_dot = v*cos(theta), y_dot = v*sin(theta), theta_dot = w
  //        在期望点处线性化：A_o = I + A_cont * dt
  // =====================================================
  Eigen::Matrix3d A_o = Eigen::Matrix3d::Identity();   // 单位矩阵作为基础
  // A_o 的 (0,2) 和 (1,2) 分量由三角函数偏导数产生
  A_o(0, 2) = -u_r[0] * sin(s_d[2]) * control_dt_;    // -v*sin(theta_d)*dt
  A_o(1, 2) = u_r[0] * cos(s_d[2]) * control_dt_;     //  v*cos(theta_d)*dt

  // =====================================================
  // 第3步：构建连续时间系统控制矩阵 B_o（3x2）
  //        B_o 描述控制量 [v, w] 对状态 [x, y, theta] 的影响
  // =====================================================
  Eigen::MatrixXd B_o = Eigen::MatrixXd::Zero(X_DIM, U_DIM);  // 3x2 零矩阵
  B_o(0, 0) = cos(s_d[2]) * control_dt_;  // v 对 x 的影响：cos(theta_d)*dt
  B_o(1, 0) = sin(s_d[2]) * control_dt_;  // v 对 y 的影响：sin(theta_d)*dt
  B_o(2, 1) = control_dt_;                // w 对 theta 的影响：dt

  // =====================================================
  // 第4步：构建增广状态矩阵 A（5x5）
  //        增广状态 = [原状态误差; 控制增量]
  //        A = | A_o   B_o  |
  //            | 0     I    |
  // =====================================================
  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(X_DIM + U_DIM, X_DIM + U_DIM);  // 5x5
  A.topLeftCorner(X_DIM, X_DIM) = A_o;                                      // 左上角：A_o
  A.topRightCorner(X_DIM, U_DIM) = B_o;                                     // 右上角：B_o
  A.bottomLeftCorner(U_DIM, X_DIM) = Eigen::MatrixXd::Zero(U_DIM, X_DIM);  // 左下角：零
  A.bottomRightCorner(U_DIM, U_DIM) = Eigen::Matrix2d::Identity();          // 右下角：单位阵

  // =====================================================
  // 第5步：构建增广控制矩阵 B（5x2）
  //        B = | B_o |
  //            |  I  |
  // =====================================================
  Eigen::MatrixXd B = Eigen::MatrixXd::Zero(X_DIM + U_DIM, U_DIM);  // 5x2
  B.topLeftCorner(X_DIM, U_DIM) = B_o;                             // 上半部分：B_o
  B.bottomLeftCorner(U_DIM, U_DIM) = Eigen::Matrix2d::Identity();  // 下半部分：I（增量直接传递）

  // =====================================================
  // 第6步：构建输出矩阵 C（3x5）
  //        C 用于从增广状态中提取原始状态误差 [e_x, e_y, e_theta]
  //        C = [I_3x3 | 0_3x2]
  // =====================================================
  Eigen::MatrixXd C = Eigen::MatrixXd::Zero(X_DIM, X_DIM + U_DIM);  // 3x5
  C.topLeftCorner(X_DIM, X_DIM) = Eigen::Matrix3d::Identity();    // 左半：单位阵
  C.topRightCorner(X_DIM, U_DIM) = Eigen::MatrixXd::Zero(X_DIM, U_DIM); // 右半：零

  // =====================================================
  // 第7步：构建 MPC 状态预测矩阵 S_x（3p x 5）
  //        S_x 描述从当前增广状态 x(0) 预测未来 p 个时刻的原始状态误差
  //        Y = S_x * x(0)，其中 Y 为堆叠的预测状态误差序列
  // =====================================================
  Eigen::MatrixPower<Eigen::MatrixXd> A_pow(A);  // A 的幂运算辅助对象
  Eigen::MatrixXd S_x =
      Eigen::MatrixXd::Zero(X_DIM * mpc_config_.predict_time_domain(), X_DIM + U_DIM);  // 3p x 5
  for (int i = 0; i < mpc_config_.predict_time_domain(); i++) {
    // 第 i 个预测步的预测矩阵 = C * A^(i+1)
    // 因为 x(1) = A*x(0) + B*du(0)，y(0) = C*x(0)，所以 y(1) = C*A*x(0)
    S_x.middleRows(X_DIM * i, X_DIM) = C * A_pow(i + 1);
  }

  // =====================================================
  // 第8步：构建 MPC 控制预测矩阵 S_u（3p x 2m）
  //        S_u 描述控制增量序列 du 对预测状态的影响
  //        Y = S_u * du，其中 du 为堆叠的控制增量序列
  // =====================================================
  Eigen::MatrixXd S_u = Eigen::MatrixXd::Zero(X_DIM * mpc_config_.predict_time_domain(),
                                              U_DIM * mpc_config_.control_time_domain());  // 3p x 2m
  for (int i = 0; i < mpc_config_.predict_time_domain(); i++) {       // 遍历每个预测步
    for (int j = 0; j < mpc_config_.control_time_domain(); j++) {       // 遍历每个控制步
      if (j <= i) {
        // 只有在 j <= i 时，控制增量 du(j) 才影响预测步 i
        // y(i) = C * A^(i-j) * B * du(j)，满足因果性
        S_u.block(X_DIM * i, U_DIM * j, X_DIM, U_DIM) = C * A_pow(i - j) * B;
      } else {
        // j > i 时，du(j) 尚未作用于系统，贡献为零
        S_u.block(X_DIM * i, U_DIM * j, X_DIM, U_DIM) =
            Eigen::MatrixXd::Zero(X_DIM, U_DIM);
      }
    }
  }

  // =====================================================
  // 第9步：构建 QP 优化问题
  //        min: 1/2 * du^T * P * du + q^T * du
  //        s.t. l <= A_con * du <= u
  // =====================================================

  // 参考轨迹（此处设为零，因为状态误差已包含在 x 中）
  Eigen::VectorXd Yr =
      Eigen::VectorXd::Zero(X_DIM * mpc_config_.predict_time_domain());  // (3p x 1)

  // 构建块对角权重矩阵 Q（3p x 3p）和 R（2m x 2m）
  // kron(I_p, Q) 将 Q 沿着预测时域复制 p 次
  Eigen::MatrixXd Q = Eigen::kroneckerProduct(
      Eigen::MatrixXd::Identity(mpc_config_.predict_time_domain(),
                                mpc_config_.predict_time_domain()),
      Q_);  // (3p x 3p)
  Eigen::MatrixXd R = Eigen::kroneckerProduct(
      Eigen::MatrixXd::Identity(mpc_config_.control_time_domain(),
                                mpc_config_.control_time_domain()),
      R_);  // (2m x 2m)

  // 目标函数 Hessian 矩阵：P = S_u^T * Q * S_u + R（保证凸性）
  Eigen::MatrixXd P = S_u.transpose() * Q * S_u + R;  // (2m x 2m)
  // 目标函数线性项：q = S_u^T * Q * (S_x*x - Yr) = S_u^T * Q * S_x * x
  Eigen::VectorXd q = S_u.transpose() * Q * (S_x * x - Yr);  // (2m x 1)

  // =====================================================
  // 第10步：构建约束条件
  //         控制量约束：u_min <= u <= u_max
  //         控制增量约束：du_min <= du <= du_max
  // =====================================================

  // 线速度和角速度的上下限
  Eigen::Vector2d u_min(config_.min_linear_velocity(), -config_.max_angular_velocity());
  Eigen::Vector2d u_max(config_.max_linear_velocity(), config_.max_angular_velocity());
  // 上一时刻实际控制量（用于计算增量约束）
  Eigen::Vector2d u_k_1(du_p[0], du_p[1]);
  // 控制增量的上下限
  Eigen::Vector2d du_min(mpc_config_.delta_linear_velocity_min(),
                         mpc_config_.delta_angular_velocity_min());
  Eigen::Vector2d du_max(mpc_config_.delta_linear_velocity_max(),
                         mpc_config_.delta_angular_velocity_max());

  // 扩展为整个控制时域的约束向量（块对角复制）
  Eigen::VectorXd U_min = Eigen::kroneckerProduct(
      Eigen::VectorXd::Ones(mpc_config_.control_time_domain()), u_min);  // (2m x 1)
  Eigen::VectorXd U_max = Eigen::kroneckerProduct(
      Eigen::VectorXd::Ones(mpc_config_.control_time_domain()), u_max);  // (2m x 1)
  Eigen::VectorXd U_r = Eigen::kroneckerProduct(
      Eigen::VectorXd::Ones(mpc_config_.control_time_domain()), u_r);  // (2m x 1)
  Eigen::VectorXd U_k_1 = Eigen::kroneckerProduct(
      Eigen::VectorXd::Ones(mpc_config_.control_time_domain()), u_k_1);  // (2m x 1)
  Eigen::VectorXd dU_min = Eigen::kroneckerProduct(
      Eigen::VectorXd::Ones(mpc_config_.control_time_domain()), du_min);  // (2m x 1)
  Eigen::VectorXd dU_max = Eigen::kroneckerProduct(
      Eigen::VectorXd::Ones(mpc_config_.control_time_domain()), du_max);  // (2m x 1)

  // 完整约束向量（4m x 1）：前半部分为控制量约束，后半部分为控制增量约束
  Eigen::VectorXd lower =
      Eigen::VectorXd::Zero(2 * U_DIM * mpc_config_.control_time_domain());  // (4m x 1)
  Eigen::VectorXd upper =
      Eigen::VectorXd::Zero(2 * U_DIM * mpc_config_.control_time_domain());  // (4m x 1)
  // 控制量约束：U_min - U_k_1 - U_r <= du <= U_max - U_k_1 - U_r
  // 即：du + u_r + u_{k-1} 需在 [u_min, u_max] 范围内
  lower.topRows(U_DIM * mpc_config_.control_time_domain()) = U_min - U_k_1 - U_r;
  lower.bottomRows(U_DIM * mpc_config_.control_time_domain()) = dU_min;
  upper.topRows(U_DIM * mpc_config_.control_time_domain()) = U_max - U_k_1 - U_r;
  upper.bottomRows(U_DIM * mpc_config_.control_time_domain()) = dU_max;

  // =====================================================
  // 第11步：将 QP 问题转换为 OSQP 所需格式（稀疏矩阵 CSC 格式）
  // =====================================================

  // 计算 Hessian 矩阵 P 的稀疏表示（上三角部分，按列优先存储）
  std::vector<c_float> P_data;
  std::vector<c_int> P_indices;
  std::vector<c_int> P_indptr;
  int ind_P = 0;
  for (int col = 0; col < U_DIM * mpc_config_.control_time_domain(); ++col) {
    P_indptr.push_back(ind_P);  // 第 col 列非零元素在 data 数组中的起始索引
    for (int row = 0; row <= col; ++row) {  // 上三角（含对角）
      P_data.push_back(P(row, col));        // 存储矩阵值
      P_indices.push_back(row);             // 存储行索引
      ind_P++;
    }
  }
  P_indptr.push_back(ind_P);  // 最后一列的结束标记

  // 计算等式约束矩阵 A_con（4m x 2m）的稀疏表示
  // A_con 将控制量约束和增量约束整合为统一的下界和上界向量
  std::vector<c_float> A_data;
  std::vector<c_int> A_indices;
  std::vector<c_int> A_indptr;
  int ind_A = 0;
  A_indptr.push_back(ind_A);
  for (int j = 0; j < mpc_config_.control_time_domain(); ++j) {          // 遍历控制时域
    for (int n = 0; n < U_DIM; ++n) {                                     // 遍历两个控制维度
      // 为每个控制时刻添加约束：控制量约束部分的行选择
      for (int row = U_DIM * j + n; row < U_DIM * mpc_config_.control_time_domain();
           row += U_DIM) {
        A_data.push_back(1.0);    // 矩阵值为1，表示选中该行
        A_indices.push_back(row);
        ++ind_A;
      }
      // 控制增量约束部分
      A_data.push_back(1.0);
      A_indices.push_back(U_DIM * mpc_config_.control_time_domain() + U_DIM * j + n);
      ++ind_A;
      A_indptr.push_back(ind_A);
    }
  }

  // 将线性项 q 转换为 OSQP 所需的数据格式
  std::vector<c_float> q_data;
  for (int row = 0; row < U_DIM * mpc_config_.control_time_domain(); ++row) {
    q_data.push_back(q(row, 0));
  }

  // 将约束上下界转换为 OSQP 所需的数据格式
  std::vector<c_float> lower_bounds;
  std::vector<c_float> upper_bounds;
  for (int row = 0; row < 2 * U_DIM * mpc_config_.control_time_domain(); row++) {
    lower_bounds.push_back(lower(row, 0));
    upper_bounds.push_back(upper(row, 0));
  }

  // =====================================================
  // 第12步：使用 OSQP 求解 QP 问题
  // =====================================================
  OSQPWorkspace* work = nullptr;
  OSQPData* data = reinterpret_cast<OSQPData*>(c_malloc(sizeof(OSQPData)));
  OSQPSettings* settings =
      reinterpret_cast<OSQPSettings*>(c_malloc(sizeof(OSQPSettings)));

  // 设置 OSQP 默认参数
  osqp_set_default_settings(settings);
  settings->verbose = false;   // 关闭详细输出
  settings->warm_start = true; // 启用热启动，加速迭代求解

  // 填充 OSQP 数据结构
  data->n = U_DIM * mpc_config_.control_time_domain();             // 优化变量维度（2m）
  data->m = 2 * U_DIM * mpc_config_.control_time_domain();         // 约束维度（4m）
  // Hessian 矩阵 P（CSC 稀疏格式）
  data->P = csc_matrix(data->n, data->n, P_data.size(), P_data.data(), P_indices.data(),
                       P_indptr.data());
  data->q = q.data();              // 线性目标函数项
  // 约束矩阵 A（CSC 稀疏格式）
  data->A = csc_matrix(data->m, data->n, A_data.size(), A_data.data(), A_indices.data(),
                       A_indptr.data());
  data->l = lower_bounds.data();  // 约束下界
  data->u = upper_bounds.data();  // 约束上界

  // 初始化并求解 QP 问题
  osqp_setup(&work, data, settings);
  osqp_solve(work);
  auto status = work->info->status_val;  // 获取求解状态码

  // 检查求解是否成功：状态码 1 (OPTIMAL) 或 2 (SUBOPTIMAL) 表示成功
  if ((status < 0) || (status != 1 && status != 2)) {
    R_WARN << "failed optimization status: " << work->info->status;
    return Eigen::Vector2d::Zero();  // 求解失败返回零向量
  }

  // 从求解结果中提取第一个控制增量，加上参考控制量和上一时刻控制量，得到实际控制指令
  Eigen::Vector2d u(work->solution->x[0] + du_p[0] + u_r[0],
                    normalizeAngle(work->solution->x[1] + du_p[1] + u_r[1]));

  // =====================================================
  // 第13步：释放 OSQP 分配的内存
  // =====================================================
  osqp_cleanup(work);
  c_free(data->A);
  c_free(data->P);
  c_free(data);
  c_free(settings);

  return u;  // 返回最优控制量
}

}  // namespace rmp
