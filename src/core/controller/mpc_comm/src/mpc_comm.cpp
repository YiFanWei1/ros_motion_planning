/**
 * *********************************************************
 *
 * @file: mpc_comm.cpp
 * @brief: 普通（非增量式）MPC 本地路径规划器实现
 *
 * 本文件实现了基于模型预测控制（MPC）的局部路径规划算法。
 * 与增量式 MPC（mpc_controller.cpp）的核心区别在于：
 *   - 状态向量：普通 MPC 仅使用 [x, y, theta]（3维）
 *   - 优化变量：直接优化控制量 [v, w]（2维）
 *   - 无增广状态：无控制增量 du 作为额外状态
 *
 * 算法流程：
 *   1. 线性化：在前瞻点处对自行车模型做一阶泰勒展开
 *   2. 离散化：欧拉法将连续模型转为离散差分方程
 *   3. 预测：沿预测时域展开状态方程，得到 Y = S_x·x(0) + S_u·U
 *   4. QP 构造：构建 min 1/2·U^T·P·U + q^T·U
 *   5. 约束：添加控制量限幅和增量限幅
 *   6. 求解：OSQP 求解器求解 QP 问题
 *   7. 输出：取最优控制序列的第一个元素
 *
 * @author: winter
 * @date: 2026-04-24
 * @version: 1.0
 *
 * Copyright (c) 2026, winter.
 * All rights reserved.
 *
 * ********************************************************
 */

#include <osqp/osqp.h>
#include <pluginlib/class_list_macros.h>
#include <unsupported/Eigen/KroneckerProduct>
#include <unsupported/Eigen/MatrixFunctions>

#include "common/util/log.h"
#include "common/util/visualizer.h"
#include "common/math/math_helper.h"
#include "common/geometry/angles.h"
#include "controller/mpc_comm.h"

// 将 MPCComm 类注册为 ROS 插件，使 nav_core 可以动态加载本控制器
// 格式：PLUGINLIB_EXPORT_CLASS(命名空间::类名, 基类名)
PLUGINLIB_EXPORT_CLASS(rmp::controller::MPCComm, nav_core::BaseLocalPlanner)

using namespace rmp::common::math;
using namespace rmp::common::geometry;

namespace rmp::controller {

// ============================================================================
// 常量定义：状态维度和控制维度
// ============================================================================

/**
 * X_DIM = 3：机器人状态向量的维度
 *   x[0] = x      机器人全局 x 坐标（米）
 *   x[1] = y      机器人全局 y 坐标（米）
 *   x[2] = theta  机器人朝向角（弧度，绕 Z 轴）
 *
 * 这三个自由度完整描述了移动机器人在平面上的刚体运动状态。
 */
static constexpr int X_DIM = 3;

/**
 * U_DIM = 2：控制输入向量的维度
 *   u[0] = v  线速度（米/秒），沿机器人朝向方向的前进/后退速度
 *   u[1] = w  角速度（弧度/秒），绕 Z 轴的旋转角速度
 *
 * 注意：这是自行车/差速驱动机器人的标准控制空间。
 * 对于全向移动机器人，控制维度可能是 3（增加 v_y 侧向速度）。
 */
static constexpr int U_DIM = 2;

// ============================================================================
// 构造函数与析构函数
// ============================================================================

/**
 * @brief 默认构造函数
 *
 * 将所有成员变量初始化为安全默认值：
 *   - initialized_ = false：确保在调用 initialize() 之前不能使用控制器
 *   - goal_reached_ = false：初始时假设尚未到达目标
 *   - tf_ = nullptr：变换缓冲区暂不设置（在 initialize 中设置）
 */
MPCComm::MPCComm()
  : initialized_(false)
  , goal_reached_(false)
  , tf_(nullptr)
{
}

/**
 * @brief 带参数构造函数
 *
 * 同时完成构造和初始化两步操作，这是 C++ 的委托构造（delegating constructor）模式。
 * 等价于：
 *   MPCComm obj;
 *   obj.initialize(name, tf, costmap_ros);
 *
 * @param name          控制器名称（用于参数命名空间，如 /move_base/mpc_comm/）
 * @param tf            tf2 坐标变换缓冲区指针（用于坐标系转换）
 * @param costmap_ros  代价地图的 ROS 包装器（提供障碍物和定位信息）
 */
MPCComm::MPCComm(std::string name, tf2_ros::Buffer* tf,
                 costmap_2d::Costmap2DROS* costmap_ros)
  : MPCComm() {  // 先调用默认构造函数，初始化所有成员变量
  initialize(name, tf, costmap_ros);  // 再调用 initialize 完成完整初始化
}

/**
 * @brief 析构函数
 *
 * 本类中所有动态资源（OSQP 内存由求解器内部管理，
 * ROS 发布者通过 shared_ptr 自动管理），
 * 因此析构函数无需特殊处理。
 */
MPCComm::~MPCComm() {
}

// ============================================================================
// 初始化函数
// ============================================================================

/**
 * @brief 初始化本地路径规划器
 *
 * 这是控制器的"启动函数"，在插件加载后由 Nav2 框架调用一次。
 * 主要完成以下工作：
 *   ① 保存 tf 和 costmap 指针
 *   ② 从 protobuf 配置中读取 MPC 参数
 *   ③ 初始化权重矩阵 Q_ 和 R_
 *   ④ 创建 ROS 可视化发布者
 *
 * @param name          控制器名称（框架传入，用于组织参数命名空间）
 * @param tf            tf2 变换缓冲区指针（用于坐标系转换）
 * @param costmap_ros   代价地图 ROS 包装器指针
 */
void MPCComm::initialize(std::string name, tf2_ros::Buffer* tf,
                         costmap_2d::Costmap2DROS* costmap_ros) {
  // 防止重复初始化：检查 initialized_ 标志
  // 如果已经初始化过，直接返回（不重复申请资源）
  if (!initialized_) {
    initialized_ = true;  // 标记为已初始化
    tf_ = tf;             // 保存 tf 指针
    costmap_ros_ = costmap_ros;  // 保存代价地图指针

    // =========================================================================
    // 第①步：创建私有节点句柄，加载控制器参数
    // =========================================================================
    // ros::NodeHandle("~/" + name) 创建私有命名空间：
    //   如果控制器名称是 "mpc_comm"，则参数路径为 /move_base/mpc_comm/*
    //   这样可以从 ROS 参数服务器读取用户配置的参数值
    ros::NodeHandle nh = ros::NodeHandle("~/" + name);

    // =========================================================================
    // 第②步：从 protobuf 配置中读取 MPC 控制器专属参数
    // =========================================================================
    // config_ 是基类 Controller 中的 protected 成员（类型为 pb::controller::Controller）
    // mpc_config_ 是本类的 private 成员（类型为 pb::controller::MPCComm）
    // protobuf 配置在系统启动时从 yaml/proto 文件加载
    mpc_config_ = config_.mpc_comm();

    // =========================================================================
    // 第③步：初始化状态误差权重矩阵 Q_（3×3 对角矩阵）
    // =========================================================================
    //
    // Q 矩阵定义了目标函数中各状态误差的相对重要性：
    //   J_state = e^T · Q · e = q_x·e_x² + q_y·e_y² + q_theta·e_theta²
    //
    // 对角矩阵的优势：e^T·Q·e 简化为加权平方和，便于理解和调参
    //
    Q_ = Eigen::Matrix3d::Zero();  // 先全部清零（避免随机值）
    Q_(0, 0) = mpc_config_.q_matrix_x();       // x 方向位置误差权重
    Q_(1, 1) = mpc_config_.q_matrix_y();       // y 方向位置误差权重
    Q_(2, 2) = mpc_config_.q_matrix_theta();  // 角度误差权重

    // =========================================================================
    // 第④步：初始化控制量权重矩阵 R_（2×2 对角矩阵）
    // =========================================================================
    //
    // R 矩阵定义了目标函数中控制量大小的惩罚：
    //   J_control = u^T · R · u = r_v·v² + r_w·w²
    //
    // R 值越大，控制器越倾向于让机器人在低速度下运行，
    // 代价是跟踪精度下降（速度小则机动性差）。
    //
    // 与增量式 MPC 的区别：增量式 MPC 用 R 惩罚控制增量 Δu，
    // 这里用 R 惩罚控制量 u 本身。
    //
    R_ = Eigen::Matrix2d::Zero();
    R_(0, 0) = mpc_config_.r_matrix_v();  // 线速度惩罚权重
    R_(1, 1) = mpc_config_.r_matrix_w();  // 角速度惩罚权重

    // =========================================================================
    // 第⑤步：创建 ROS 可视化发布者
    // =========================================================================
    // 这些发布者用于在 RViz 中可视化关键信息，帮助调试：
    //   - /target_point：前瞻点的位置（红色点云）
    //   - /current_pose：机器人当前位姿
    //
    //advertise<消息类型>(话题名, 队列长度)
    target_pt_pub_ = nh.advertise<visualization_msgs::Marker>("/target_point", 10);
    current_pose_pub_ = nh.advertise<geometry_msgs::PoseStamped>("/current_pose", 10);

    // 打印初始化成功日志（使用 R_INFO 宏，输出带时间戳的日志）
    R_INFO << "MPCComm (Basic MPC) Controller initialized!";
  } else {
    // 重复初始化是一个非致命错误，仅打印警告
    R_WARN << "MPCComm Controller has already been initialized.";
  }
}

// ============================================================================
// 路径设置与目标检测
// ============================================================================

/**
 * @brief 设置要跟踪的全局路径
 *
 * 当上层规划器生成新路径时，Nav2 框架会调用此方法。
 * 本方法接收路径并更新内部状态：
 *   - 保存全局路径到 global_plan_
 *   - 检测目标点是否变化，如果是则重置目标状态
 *
 * @param orig_global_plan  全局路径（从起点到终点的 PoseStamped 数组）
 * @return true 路径设置成功
 * @return false 控制器未初始化
 */
bool MPCComm::setPlan(
    const std::vector<geometry_msgs::PoseStamped>& orig_global_plan) {
  // 检查是否已初始化（安全检查）
  if (!initialized_) {
    R_ERROR << "This planner has not been initialized, please call initialize() before "
               "using this planner";
    return false;
  }

  R_INFO << "Got new plan";

  // =========================================================================
  // 保存路径
  // =========================================================================
  // 方案①：先清空再赋值（创建独立副本，确保线程安全）
  // 方案②：直接赋值（可能与主循环的读取产生竞争，但本实现中只有主循环读取）
  global_plan_.clear();
  global_plan_ = orig_global_plan;  // 深拷贝整个路径

  // =========================================================================
  // 检测目标点变化，更新目标状态
  // =========================================================================
  // global_plan_.back() 是路径的最后一个路点，即目标点
  // 检查当前目标坐标是否与上次不同（新的目标请求）
  if (goal_x_ != global_plan_.back().pose.position.x ||
      goal_y_ != global_plan_.back().pose.position.y) {
    // 更新目标 x 坐标（地图坐标系）
    goal_x_ = global_plan_.back().pose.position.x;
    // 更新目标 y 坐标（地图坐标系）
    goal_y_ = global_plan_.back().pose.position.y;
    // 从目标姿态中提取偏航角（朝向角，范围 [-π, π]）
    goal_theta_ = getYawAngle(global_plan_.back());
    // 重置目标到达标志（目标变了需要重新检测到达）
    goal_reached_ = false;
  }

  return true;
}

/**
 * @brief 检查目标姿态是否已到达
 *
 * 本方法由 Nav2 框架定期调用（在 computeVelocityCommands 之间）。
 * 如果 goal_reached_ 标志已被置为 true，表示机器人已完成路径跟踪。
 *
 * @return true  目标已到达
 * @return false 目标尚未到达，或控制器未初始化
 */
bool MPCComm::isGoalReached() {
  if (!initialized_) {
    R_ERROR << "MPCComm Controller has not been initialized";
    return false;
  }

  if (goal_reached_) {
    R_INFO << "GOAL Reached!";
    return true;
  }
  return false;
}

// ============================================================================
// 主控制循环：computeVelocityCommands
// ============================================================================

/**
 * @brief 计算速度指令（Nav2 框架主入口）
 *
 * 这是控制器的核心方法，每隔 control_dt_ 秒被 Nav2 框架调用一次。
 * 本方法协调整个控制流程：感知 → 决策 → 控制。
 *
 * 执行流程（共 8 个步骤）：
 *   1. 获取里程计数据（当前速度）
 *   2. 获取机器人全局位姿
 *   3. 裁剪全局路径
 *   4. 计算前瞻距离和前瞻点
 *   5. 处理目标旋转对齐（特殊模式）
 *   6. 调用 MPC 求解最优速度
 *   7. 限幅和平滑处理
 *   8. 发布可视化数据
 *
 * @param cmd_vel  输出参数，填充速度指令
 *                 - cmd_vel.linear.x  → 线速度 v（米/秒）
 *                 - cmd_vel.angular.z → 角速度 w（弧度/秒）
 * @return true    成功生成有效控制指令
 */
bool MPCComm::computeVelocityCommands(geometry_msgs::Twist& cmd_vel) {
  // =========================================================================
  // 安全检查：确保控制器已初始化
  // =========================================================================
  if (!initialized_) {
    R_ERROR << "MPCComm Controller has not been initialized";
    return false;
  }

  // =========================================================================
  // 步骤1：获取里程计数据
  //
  // 里程计提供了机器人相对于起始位置的相对位移和速度。
  // 这里主要使用速度信息（vt 和 wt）来：
  //   - 计算前瞻距离 L = |v| * lookahead_time
  //   - 作为 MPC 的参考控制量 u_r 的初始值
  // =========================================================================
  nav_msgs::Odometry base_odom;
  odom_helper_->getOdom(base_odom);  // 从 odom_helper_ 读取里程计数据

  // 从里程计速度字段计算当前线速度大小（避免正负号混淆速度大小）
  // 使用 hypot(a, b) = sqrt(a² + b²) 计算合速度
  // base_odom.twist.twist.linear.x 是机器人朝向方向的速度
  // base_odom.twist.twist.linear.y 是机器人侧向速度（对差速驱动通常为0）
  double vt = std::hypot(base_odom.twist.twist.linear.x,
                         base_odom.twist.twist.linear.y);

  // 从里程计读取当前角速度
  double wt = base_odom.twist.twist.angular.z;

  // =========================================================================
  // 步骤2：获取机器人在全局坐标系（地图坐标系）下的位姿
  //
  // costmap_ros_->getRobotPose() 返回的是相对于里程计坐标系的位姿。
  // 由于全局路径是在地图坐标系中定义的，需要将机器人位姿也变换到地图坐标系。
  // =========================================================================
  geometry_msgs::PoseStamped robot_pose_odom, robot_pose_map;

  // 获取相对于里程计坐标系的机器人位姿（输入）
  costmap_ros_->getRobotPose(robot_pose_odom);

  // 将位姿从里程计坐标系变换到地图坐标系（输出）
  // transformPose 是基类 Controller 中定义的方法，内部调用 tf2 库完成变换
  // config_.map_frame() 通常为 "map"（全局地图坐标系）
  transformPose(tf_, config_.map_frame(), robot_pose_odom, robot_pose_map);

  // =========================================================================
  // 步骤3：裁剪全局路径（去除已走过的部分）
  //
  // prune() 方法遍历全局路径，找出距离机器人最近的路径点 P，
  // 然后返回从 P 之后的所有路径点。
  // 这样做的目的：
  //   - 减少后续计算量（路径点更少）
  //   - 避免控制器跟踪"身后的路"
  //   - 确保 getLookAheadPoint 找到的是"前方的点"
  // =========================================================================
  std::vector<geometry_msgs::PoseStamped> prune_plan = prune(robot_pose_map);

  // 安全检查：裁剪后路径为空则直接返回零速度
  if (prune_plan.empty()) {
    R_ERROR << "MPCComm: pruned plan is empty. Returning zero velocity.";
    cmd_vel.linear.x = 0.0;
    cmd_vel.angular.z = 0.0;
    return true;
  }

  // =========================================================================
  // 步骤4：计算前瞻距离 L
  //
  // 前瞻（Lookahead）是 MPC 局部规划器中的核心概念：
  //   - L = |v_t| × lookahead_time
  //   - 前瞻时间越大，控制器越"有远见"（跟踪越平滑）
  //   - 前瞻时间越小，控制器越"短视"（响应越快但可能震荡）
  //
  // 限幅处理：前瞻距离不能太小（速度为零时 L=0 导致无参考点）
  //          也不能太大（太大则只看远处，忽略近处障碍）
  // =========================================================================
  // 计算基准前瞻距离（线速度 × 前瞻时间）
  double L = std::fabs(vt) * mpc_config_.lookahead_time();
  // clamp(value, min, max)：将 value 限制在 [min, max] 范围内
  //   - 速度为0时，L = min_lookahead_dist（保证至少有一个前瞻点）
  //   - 高速时，L = max_lookahead_dist（防止前瞻过远）
  L = clamp(L, mpc_config_.min_lookahead_dist(),
            mpc_config_.max_lookahead_dist());

  // =========================================================================
  // 步骤4续：获取前瞻点和路径曲率
  //
  // getLookAheadPoint 在裁剪后的路径上找到距离机器人恰好为 L 的点。
  // 该方法还计算路径在该点的曲率 kappa：
  //   kappa = dθ/ds ≈ (θ_{i+1} - θ_i) / distance
  //
  // 曲率 kappa 的物理含义：
  //   - kappa = 0：直线
  //   - kappa > 0：左转曲线
  //   - kappa < 0：右转曲线
  //   |kappa| 越大，弯曲越剧烈
  //
  // 在自行车模型中，曲率与控制量的关系：w_r = v_r × kappa
  // =========================================================================
  double kappa;  // 路径曲率（输出参数）
  Point3d lookahead_pt;  // 前瞻点（输出参数，x, y, theta）
  getLookAheadPoint(L, robot_pose_map, prune_plan, &lookahead_pt, &kappa);

  // =========================================================================
  // 步骤5：提取当前航向角
  //
  // tf2::getYaw 从四元数中提取绕 Z 轴的旋转角（偏航角 yaw）
  // 范围：[-π, π]
  // 这是机器人当前朝向，用于计算与目标朝向的误差
  // =========================================================================
  double theta = tf2::getYaw(robot_pose_map.pose.orientation);

  // =========================================================================
  // 步骤6：判断并处理目标旋转对齐
  //
  // 当机器人接近目标点时，需要分两阶段到达：
  //   阶段①：移动到目标点附近（普通 MPC 跟踪）
  //   阶段②：原地旋转到目标朝向（特殊旋转模式）
  //
  // shouldRotateToGoal() 判断机器人是否已足够接近目标点
  // 如果是，进入旋转对齐模式
  // =========================================================================
  if (shouldRotateToGoal(robot_pose_map, global_plan_.back())) {
    // 机器人已到达位置，现在需要旋转到目标朝向

    // 计算当前朝向与目标朝向之间的角度误差
    // normalizeAngle 确保误差在 [-π, π] 范围内（避免 6.28 rad 的错误大误差）
    double e_theta = normalizeAngle(goal_theta_ - theta);

    // shouldRotateToPath() 判断角度误差是否足够小
    // 如果小到可以忽略，则认为目标完全到达，停止机器人
    if (!shouldRotateToPath(std::fabs(e_theta))) {
      cmd_vel.linear.x = 0.0;   // 线速度置零（停止移动）
      cmd_vel.angular.z = 0.0;   // 角速度置零（停止旋转）
      goal_reached_ = true;     // 标记目标已到达
    } else {
      // 角度误差仍较大，需要继续旋转
      cmd_vel.linear.x = 0.0;   // 原地旋转，不前进

      // angularRegularization 对角速度进行限幅和符号规范化
      // e_theta / control_dt_ 是将角度差转换为期望角速度
      //   - 例如：e_theta = 0.5 rad, control_dt_ = 0.1 s
      //           → 期望角速度 = 0.5 / 0.1 = 5 rad/s
      cmd_vel.angular.z = angularRegularization(wt, e_theta / control_dt_);
    }
  }
  // =========================================================================
  // 步骤7：正常跟踪模式（调用 MPC 求解器）
  //
  // 当机器人尚未到达目标点时，使用 MPC 计算最优速度指令。
  // 这是本控制器的核心功能。
  // =========================================================================
  else {
    // -------------------------------------------------------------------
    // 7.1 准备 MPC 的输入量
    // -------------------------------------------------------------------

    // 当前状态 s = [x, y, theta]（3维向量）
    // 从机器人位姿消息中提取（地图坐标系）
    Eigen::Vector3d s(robot_pose_map.pose.position.x,
                      robot_pose_map.pose.position.y,
                      theta);

    // 期望状态 s_d = [x_d, y_d, theta_d]（3维向量）
    // 从前瞻点中提取（前瞻点本身带有朝向信息）
    Eigen::Vector3d s_d(lookahead_pt.x(), lookahead_pt.y(),
                        lookahead_pt.theta());

    // 参考控制量 u_r = [v_r, w_r]（2维向量）
    // v_r = 当前线速度（作为优化起点，让 MPC 从现状出发微调）
    // w_r = v_r × kappa（基于路径曲率计算的参考角速度）
    //   - 直线段：kappa ≈ 0 → w_r ≈ 0
    //   - 弯道：kappa 大 → w_r 大（需要转向）
    // normalizeAngle 确保 w_r 在 [-π, π] 范围内
    Eigen::Vector2d u_r(vt, normalizeAngle(vt * kappa));

    // -------------------------------------------------------------------
    // 7.2 调用 MPC 求解器
    // -------------------------------------------------------------------
    // _mpcControl 是普通 MPC 的核心实现，详见该函数的注释
    // 输入：当前状态、期望状态、参考控制量
    // 输出：最优控制量 [v, w]
    Eigen::Vector2d u = _mpcControl(s, s_d, u_r);

    // -------------------------------------------------------------------
    // 7.3 对控制量进行限幅处理
    // -------------------------------------------------------------------
    // MPC 求解器可能输出超出物理限制的速度，必须限幅。
    //
    // linearRegularization：
    //   - 将线速度限制在 [min_linear_velocity, max_linear_velocity]
    //   - 如果当前速度与期望速度方向相反，还会反转符号
    //
    // angularRegularization：
    //   - 将角速度限制在 [-max_angular_velocity, max_angular_velocity]
    //   - 同样处理方向不一致的情况
    //
    double u_v = linearRegularization(vt, u[0]);    // 处理后的线速度
    double u_w = angularRegularization(wt, u[1]);   // 处理后的角速度

    // -------------------------------------------------------------------
    // 7.4 填充速度指令消息
    // -------------------------------------------------------------------
    cmd_vel.linear.x = u_v;   // 填充线速度（米/秒）
    cmd_vel.angular.z = u_w;  // 填充角速度（弧度/秒）
  }

  // =========================================================================
  // 步骤8：发布可视化数据（RViz 调试）
  // =========================================================================
  // Visualizer 单例：用于在 RViz 中绘制调试信息
  // publishPoints：在指定话题上发布一组 3D 点（红色点云，半径0.3米）
  const auto& visualizer = rmp::common::util::VisualizerPtr::Instance();
  Points3d points;
  points.emplace_back(std::move(lookahead_pt));  // 移动语义，避免拷贝
  visualizer->publishPoints(points, target_pt_pub_, "map", "lookahead",
                            rmp::common::util::Visualizer::RED, 0.3);

  // 发布机器人当前位姿（用于确认定位正常）
  current_pose_pub_.publish(robot_pose_map);

  return true;  // 返回 true 表示成功生成控制指令
}

// ============================================================================
// 普通 MPC 核心算法：_mpcControl
// ============================================================================

/**
 * @brief 普通（非增量式）MPC 控制算法实现
 *
 * ========================================================================
 * 一、算法概述
 * ========================================================================
 *
 * 普通 MPC 的核心思想：在每个控制周期，用当前状态 s(k) 作为起点，
 * 在未来 N 个时间步（预测时域 p）的范围内，优化一段控制序列 U，
 * 使得沿这段控制序列执行后的状态轨迹 Y，与参考轨迹 Yr 的偏差最小。
 *
 * ========================================================================
 * 二、与增量式 MPC 的对比
 * ========================================================================
 *
 *                          增量式 MPC（mpc_controller）    普通 MPC（本文档）
 * ----------------------------------------------------------------------
 * 状态向量维度              5（[e_x,e_y,e_θ,du_v,du_w]）   3（[x,y,θ]）
 * 优化变量                  控制增量 Δu（2维）               控制量 u（2维）
 * 状态方程维度              5×5                            3×3
 * 控制方程维度              5×2                            3×2
 * QP 变量维度               2m                             2m
 * 控制平滑性               好（自然嵌入 Δu 约束）           一般（需额外约束 Δu）
 * 实现复杂度                较复杂                          简单
 *
 * ========================================================================
 * 三、数学推导
 * ========================================================================
 *
 * 1. 非线性系统（自行车模型）：
 *      ẋ = v·cos(θ)
 *      ẏ = v·sin(θ)
 *      θ̇ = w
 *
 * 2. 线性化（在期望点 s_d 处做一阶泰勒展开）：
 *      ẋ ≈ ẋ_d + A_cont·(s - s_d)
 *      其中 A_cont = ∂f/∂s |_{s=s_d}
 *
 * 3. 欧拉离散化（dt = control_dt_）：
 *      s(k+1) = A_o · s(k) + B_o · u(k)
 *      其中 A_o = I + A_cont·dt, B_o = B_cont·dt
 *
 * 4. 预测方程（沿预测时域 p 展开）：
 *      Y = S_x · s(0) + S_u · U
 *      其中 Y = [s(1); s(2); ...; s(p)] 是堆叠的预测状态
 *            S_x 是状态转移矩阵
 *            S_u 是控制作用矩阵
 *            U  = [u(0); u(1); ...; u(m-1)] 是堆叠的控制序列
 *
 * 5. QP 问题（最小化跟踪误差 + 控制能量）：
 *      min  1/2 · U^T · (S_u^T·Q·S_u + R) · U + (S_u^T·Q·S_x·s(0))^T · U
 *      s.t. u_min ≤ u ≤ u_max
 *           Δu_min ≤ Δu ≤ Δu_max
 *
 * ========================================================================
 * 四、代码实现流程
 * ========================================================================
 *
 *   第1步  |  构建状态向量 x = s（当前状态，3维）
 *   第2步  |  构建状态矩阵 A_o（3×3，线性化）
 *   第3步  |  构建控制矩阵 B_o（3×2，线性化）
 *   第4步  |  构建增广预测矩阵 S_x（3p×3）
 *   第5步  |  构建增广控制矩阵 S_u（3p×2m）
 *   第6步  |  构建 QP 目标函数 Hessian P 和线性项 q
 *   第7步  |  构建约束条件（控制量 + 增量）
 *   第8步  |  转换为 OSQP 稀疏矩阵格式
 *   第9步  |  OSQP 求解
 *   第10步 |  提取结果，还原控制量
 *   第11步 |  释放内存
 *
 * @param s     当前状态 [x, y, theta]
 * @param s_d   期望状态 [x_d, y_d, theta_d]
 * @param u_r   参考控制量 [v_r, w_r]
 * @return u    最优控制向量 [v, w]
 */
Eigen::Vector2d MPCComm::_mpcControl(Eigen::Vector3d s, Eigen::Vector3d s_d,
                                      Eigen::Vector2d u_r) {
  // ========================================================================
  // 第0步：输入安全检查
  // ========================================================================
  // 检查状态和参考控制量是否包含无效值（NaN/Inf）
  // 如果 odom 尚未就绪或路径为空，调用方应确保 prune_plan 非空，
  // 但这里做额外保险，防止任何 NaN/Inf 进入矩阵运算导致崩溃
  auto is_valid = [](double v) { return std::isfinite(v); };
  if (!is_valid(s.x()) || !is_valid(s.y()) || !is_valid(s.z()) ||
      !is_valid(s_d.x()) || !is_valid(s_d.y()) || !is_valid(s_d.z()) ||
      !is_valid(u_r[0]) || !is_valid(u_r[1])) {
    R_ERROR << "MPCComm: invalid input state or control (NaN/Inf detected). "
               "Returning zero velocity.";
    return Eigen::Vector2d::Zero();
  }

  // ========================================================================
  // 第1步：构建状态向量
  //
  // 状态向量 x 包含机器人当前状态 s（3维向量）
  // 注意：这里直接使用 s，而不是像增量式 MPC 那样用状态误差 e = s - s_d
  // 在 QP 目标函数中，参考轨迹 Yr 会隐式地表示期望状态
  // ========================================================================
  Eigen::VectorXd x = Eigen::VectorXd(X_DIM);  // 3维向量

  // 存储当前状态（机器人当前位置和朝向）
  x = s;

  // ========================================================================
  // 第2步：构建连续时间系统状态矩阵 A_o（3×3）
  //
  // 目的：对自行车模型 ẋ = f(x, u) 在期望点 s_d 处线性化
  //
  // 自行车模型的非线性方程：
  //   ẋ = v·cos(θ)
  //   ẏ = v·sin(θ)
  //   θ̇ = w
  //
  // 对状态 x = [x, y, θ] 求偏导数（雅可比矩阵）：
  //   ∂ẋ/∂x = 0,    ∂ẋ/∂y = 0,    ∂ẋ/∂θ = -v·sin(θ)
  //   ∂ẏ/∂x = 0,    ∂ẏ/∂y = 0,    ∂ẏ/∂θ =  v·cos(θ)
  //   ∂θ̇/∂x = 0,    ∂θ̇/∂y = 0,    ∂θ̇/∂θ = 0
  //
  // 连续时间状态矩阵 A_cont：
  //        [  0        0      -v·sin(θ_d) ]
  // A_cont = [  0        0       v·cos(θ_d) ]
  //          [  0        0            0      ]
  //
  // 欧拉法离散化：A_o = I + A_cont · dt
  //        [  1        0      -v·sin(θ_d)·dt ]
  // A_o   = [  0        1       v·cos(θ_d)·dt ]
  //          [  0        0             1       ]
  //
  // 物理含义：
  //   - A_o(0,2) 项：θ 的变化会影响 x 的变化率
  //     当机器人朝向偏离期望 θ_d 时，x 方向的速度分量会变化
  //   - A_o(1,2) 项：θ 的变化会影响 y 的变化率
  //     这是因为 ẏ = v·sin(θ)，sin(θ) 对 θ 求导为 cos(θ)
  //   - 对角线为1：状态在自己方向上保持（没有自身衰减） 
  // ========================================================================
  Eigen::Matrix3d A_o = Eigen::Matrix3d::Identity();  // 以单位矩阵为基础
  // A_o(0,2) = -v_r · sin(θ_d) · dt
  //   推导：∂(v·cos(θ))/∂θ · dt = -v·sin(θ)·dt
  A_o(0, 2) = -u_r[0] * sin(s_d[2]) * control_dt_;
  // A_o(1,2) = v_r · cos(θ_d) · dt
  //   推导：∂(v·sin(θ))/∂θ · dt = v·cos(θ)·dt
  A_o(1, 2) = u_r[0] * cos(s_d[2]) * control_dt_;
  // A_o(2,2) = 1（已在 Identity 中设置）

  // ========================================================================
  // 第3步：构建连续时间系统控制矩阵 B_o（3×2）
  //
  // 目的：描述控制量 u = [v, w] 如何影响状态变化
  //
  // 对控制量 u = [v, w] 求偏导数（雅可比矩阵）：
  //   ∂ẋ/∂v = cos(θ),  ∂ẋ/∂w = 0
  //   ∂ẏ/∂v = sin(θ),  ∂ẏ/∂w = 0
  //   ∂θ̇/∂v = 0,       ∂θ̇/∂w = 1
  //
  // 欧拉法离散化：B_o = B_cont · dt
  //        [ cos(θ_d)·dt      0       ]
  // B_o   = [ sin(θ_d)·dt      0       ]
  //          [      0          dt       ]
  //
  // 物理含义：
  //   - B_o(0,0)：线速度 v 贡献 cos(θ_d) 到 x 方向
  //     即：机器人朝 θ_d 方向前进时，x 方向的速度分量为 v·cos(θ_d)
  //   - B_o(1,0)：线速度 v 贡献 sin(θ_d) 到 y 方向
  //   - B_o(2,1)：角速度 w 直接决定 θ 的变化率
  //     即：θ 的增量 = w · dt
  //   - B_o(0,1) = B_o(1,1) = 0：角速度 w 不直接影响 x 和 y（没有横滑）
  // ========================================================================
  Eigen::MatrixXd B_o = Eigen::MatrixXd::Zero(X_DIM, U_DIM);  // 3×2 零矩阵
  // 线速度 v 对 x 的影响（第一列，第一行）
  B_o(0, 0) = cos(s_d[2]) * control_dt_;
  // 线速度 v 对 y 的影响（第二列，第一行）
  B_o(1, 0) = sin(s_d[2]) * control_dt_;
  // 角速度 w 对 θ 的影响（第二列，第三行）
  B_o(2, 1) = control_dt_;

  // ========================================================================
  // 第4步：构建 MPC 状态预测矩阵 S_x
  //
  // 目的：描述从当前状态 s(0) 出发，在无控制输入情况下（U=0），
  //       预测未来 p 个时刻的状态。
  //
  // S_x 是一个 (3p × 3) 的矩阵，满足：
  //   S_state = S_x · s(0)
  //
  // 其中 S_state = [s(1); s(2); ...; s(p)] 是 p 个时刻状态的堆叠
  //
  // 推导过程：
  //   s(1) = A_o · s(0) + B_o · u(0) = A_o · s(0)          （U=0 时）
  //   s(2) = A_o · s(1) + B_o · u(1) = A_o² · s(0)         （U=0 时）
  //   s(3) = A_o · s(2) + B_o · u(2) = A_o³ · s(0)         （U=0 时）
  //   ...
  //   s(i) = A_o^i · s(0)
  //
  // 由于我们关心的是 s(1) 到 s(p)（不包括 s(0)），
  // 所以 S_x 的第 i 行块 = A_o^(i+1)（从 i=0 开始计数）
  //
  // 注意：这里不需要像增量式 MPC 那样考虑增广状态，
  // 直接使用原状态方程即可。
  // ========================================================================
  // Eigen::MatrixPower 允许对矩阵进行幂运算：A_pow(i) = A_o^i
  // 注意：Eigen::MatrixPower 是实验性功能，需要 #include <unsupported/Eigen/MatrixFunctions>
  Eigen::MatrixPower<Eigen::MatrixXd> A_pow(A_o);

  // S_x 矩阵维度：(3 × 预测时域) × 3
  //   行数 = 3p（p 个时刻，每个时刻 3 个状态）
  //   列数 = 3（当前状态的 3 个分量）
  Eigen::MatrixXd S_x = Eigen::MatrixXd::Zero(
      X_DIM * mpc_config_.predict_time_domain(), X_DIM);  // 3p × 3

  for (int i = 0; i < mpc_config_.predict_time_domain(); i++) {
    // 第 i 个预测步（对应时刻 k = i+1）
    // s(i+1) = A_o^(i+1) · s(0)
    // 所以第 i 行块 = A_o^(i+1)
    // middleRows(start_row, num_rows)：提取从 start_row 开始的 num_rows 行
    S_x.middleRows(X_DIM * i, X_DIM) = A_pow(i + 1);
  }

  // ========================================================================
  // 第5步：构建 MPC 控制预测矩阵 S_u
  //
  // 目的：描述控制序列 U 对预测状态的影响
  //
  // S_u 是一个 (3p × 2m) 的矩阵，满足：
  //   C_state = S_u · U
  //
  // 其中 U = [u(0); u(1); ...; u(m-1)] 是 m 个控制时刻的堆叠
  //       C_state 是受控制影响的预测状态部分
  //
  // 推导过程：
  //   时刻 0：s(1) = A_o·s(0) + B_o·u(0)
  //           → s(1) 中受 u(0) 影响的分量 = B_o·u(0)
  //   时刻 1：s(2) = A_o·s(1) + B_o·u(1)
  //           = A_o·(A_o·s(0) + B_o·u(0)) + B_o·u(1)
  //           = A_o²·s(0) + A_o·B_o·u(0) + B_o·u(1)
  //           → s(2) 中受 u(0) 影响的分量 = A_o·B_o·u(0)
  //           → s(2) 中受 u(1) 影响的分量 = B_o·u(1)
  //   ...
  //   时刻 i：s(i+1) = A_o^(i+1)·s(0) + Σ(A_o^(i-j)·B_o·u(j), j=0..i)
  //           → s(i+1) 中受 u(j) 影响的分量 = A_o^(i-j)·B_o·u(j)  （当 j ≤ i）
  //           → s(i+1) 中受 u(j) 影响的分量 = 0                   （当 j > i）
  //
  // 因果性约束：只有过去的控制量能影响当前状态
  //   u(j) 只对 s(i+1) 有影响，如果 j ≤ i
  //   如果 j > i，控制量 u(j) 尚未作用于系统，对 s(i+1) 无影响
  //
  // 矩阵结构（S_u 的块结构）：
  //   S_u = | B_o         0         0    ... |   ← s(1) 只受 u(0) 影响
  //         | A_o·B_o    B_o         0    ... |   ← s(2) 受 u(0), u(1) 影响
  //         | A_o²·B_o  A_o·B_o    B_o   ... |   ← s(3) 受 u(0,1,2) 影响
  //         |   ...        ...       ...   ... |   ← ...
  // ========================================================================
  // S_u 矩阵维度：(3 × 预测时域) × (2 × 控制时域)
  //   行数 = 3p（预测状态）
  //   列数 = 2m（控制序列）
  Eigen::MatrixXd S_u = Eigen::MatrixXd::Zero(
      X_DIM * mpc_config_.predict_time_domain(),
      U_DIM * mpc_config_.control_time_domain());  // 3p × 2m

  for (int i = 0; i < mpc_config_.predict_time_domain(); i++) {
    // 外层循环：遍历预测时域中的每个预测步 i
    for (int j = 0; j < mpc_config_.control_time_domain(); j++) {
      // 内层循环：遍历控制时域中的每个控制步 j
      if (j <= i) {
        // 满足因果性：u(j) 已经作用于系统（j ≤ i）
        // s(i+1) 中受 u(j) 影响的分量 = A_o^(i-j) · B_o
        // block(row, col, rows, cols)：提取子矩阵
        S_u.block(X_DIM * i, U_DIM * j, X_DIM, U_DIM) = A_pow(i - j) * B_o;
      } else {
        // 不满足因果性：u(j) 尚未作用于系统（j > i）
        // 贡献为零（零矩阵）
        S_u.block(X_DIM * i, U_DIM * j, X_DIM, U_DIM) =
            Eigen::MatrixXd::Zero(X_DIM, U_DIM);
      }
    }
  }

  // ========================================================================
  // 第6步：构建 QP 目标函数
  //
  // QP 标准形式：min  1/2 · U^T · P · U + q^T · U
  //
  // 目标函数设计：
  //   J = ||Y - Yr||²_Q + ||U||²_R
  //     = (S_x·s(0) + S_u·U - Yr)^T · Q · (S_x·s(0) + S_u·U - Yr)
  //       + U^T · R · U
  //
  // 展开后：
  //   J = U^T · (S_u^T·Q·S_u + R) · U + 2·(S_x·s(0) - Yr)^T·Q·S_u · U + const
  //     = 1/2·U^T·P·U + q^T·U + const
  //
  // 其中：
  //   P = 2·(S_u^T·Q·S_u + R)  （QP 惯例中使用 1/2 系数）
  //   q = 2·S_u^T·Q·(S_x·s(0) - Yr)
  //
  // 注意：由于 Q 和 R 是对角矩阵，1/2 系数不影响最优解，
  // 代码中使用 S_u^T·Q·S_u + R 和 S_u^T·Q·(S_x·s(0) - Yr)，
  // 等价于标准的 QP 形式。
  // ========================================================================

  // ------------------------------------------------------------------------
  // 构建参考轨迹 Yr（3p × 1 向量）
  //
  // Yr 是预测时域内每个时刻的期望状态堆叠：
  //   Yr = [s_d; s_d; ...; s_d]  （重复 p 次）
  //
  // 物理含义：我们在整个预测时域内都期望跟踪同一个目标状态 s_d
  // （s_d 是前瞻点的状态）
  //
  // 注意：在普通 MPC 中，Yr 直接包含期望状态；
  // 在增量式 MPC 中，状态向量是误差，Yr = 0。
  // ------------------------------------------------------------------------
  Eigen::VectorXd Yr = Eigen::VectorXd::Zero(
      X_DIM * mpc_config_.predict_time_domain());  // 3p × 1

  // 将期望状态 s_d 填入 Yr（每个预测时刻都是同一个期望）
  for (int i = 0; i < mpc_config_.predict_time_domain(); i++) {
    Yr.segment(X_DIM * i, X_DIM) = s_d;  // segment(pos, len)：从 pos 开始的 len 个元素
  }

  // ------------------------------------------------------------------------
  // 构建块对角权重矩阵 Q（3p × 3p）
  //
  // kron(I_p, Q) = Q ⊗ I_p 是 Kronecker 积（克罗内克积）
  // 结果是一个块对角矩阵：
  //   Q_diag = | Q   0   0 |
  //            | 0   Q   0 |
  //            | 0   0   Q |
  //
  // 这样目标函数中的 ||Y - Yr||²_Q 变为：
  //   Σ ||s(i) - s_d||²_Q （对每个预测时刻 i）
  //   = q_x·Σe_x² + q_y·Σe_y² + q_theta·Σe_theta²
  // ------------------------------------------------------------------------
  Eigen::MatrixXd Q_weight = Eigen::kroneckerProduct(
      Eigen::MatrixXd::Identity(mpc_config_.predict_time_domain(),
                                mpc_config_.predict_time_domain()),
      Q_);  // 3p × 3p

  // ------------------------------------------------------------------------
  // 构建块对角权重矩阵 R（2m × 2m）
  //
  // 类似地，R_weight = R ⊗ I_m：
  //   R_diag = | R   0 |
  //            | 0   R |
  //
  // 目标函数中的 ||U||²_R 变为：
  //   Σ ||u(i)||²_R （对每个控制时刻 i）
  //   = r_v·Σv² + r_w·Σw²
  //
  // 注意：这里 R 惩罚的是控制量 u 本身的大小。
  // 如果要惩罚控制增量 Δu，需要构造差分约束。
  // ------------------------------------------------------------------------
  Eigen::MatrixXd R_weight = Eigen::kroneckerProduct(
      Eigen::MatrixXd::Identity(mpc_config_.control_time_domain(),
                                mpc_config_.control_time_domain()),
      R_);  // 2m × 2m

  // ------------------------------------------------------------------------
  // 计算 Hessian 矩阵 P = S_u^T · Q · S_u + R
  //
  // P 是 QP 目标函数中 U 的二次项系数矩阵。
  // 性质：
  //   - 对称正定（P = P^T）
  //   - 由于 S_u^T·Q·S_u 半正定 + R 正定 → P 正定
  //   - 正定性保证了 QP 问题有唯一全局最优解
  // ------------------------------------------------------------------------
  Eigen::MatrixXd P = S_u.transpose() * Q_weight * S_u + R_weight;  // 2m × 2m

  // ------------------------------------------------------------------------
  // 计算线性项向量 q = S_u^T · Q · (S_x · x - Yr + S_x · x_r)
  //
  // 由于期望状态 s_d 被嵌入在 Yr 中，
  // x - Yr 实际上包含了状态与期望的偏差。
  // 但更标准的写法是保留 x，然后让 Yr 独立。
  //
  // 推导：min ||S_x·s(0) + S_u·U - Yr||²_Q + ||U||²_R
  //   展开后对 U 求导并令导数为零：
  //   2·S_u^T·Q·(S_x·s(0) - Yr) + 2·S_u^T·Q·S_u·U + 2·R·U = 0
  //   → (S_u^T·Q·S_u + R)·U = S_u^T·Q·(Yr - S_x·s(0))
  //   → q = S_u^T·Q·(Yr - S_x·s(0)) = S_u^T·Q·Yr - S_u^T·Q·S_x·s(0)
  //
  // 注意：期望状态 s_d 被嵌入在 Yr 中，而 s(0) 是当前状态。
  // S_x·s(0) 是从当前状态出发的无控制预测。
  // Yr - S_x·s(0) 是"需要通过控制来消除的偏差"。
  // ------------------------------------------------------------------------
  Eigen::VectorXd q = S_u.transpose() * Q_weight * (Yr - S_x * x);  // 2m × 1

  // ========================================================================
  // 第7步：构建 QP 约束条件
  //
  // 本实现包含两类约束：
  //   ① 控制量约束：u_min ≤ u ≤ u_max
  //   ② 控制增量约束：Δu_min ≤ Δu ≤ Δu_max
  //
  // 注意：普通 MPC 没有增量状态（du），所以 Δu 约束需要额外构造。
  // 方法：将 Δu 约束转化为对 U 的线性约束。
  // ========================================================================

  // ------------------------------------------------------------------------
  // 定义物理约束：线速度和角速度的上下限
  //
  // 这些约束保证机器人速度不会超出物理极限：
  //   - 线速度通常为正（差速驱动不能后退），但允许微调
  //   - 角速度可正（逆时针）可负（顺时针）
  // ------------------------------------------------------------------------
  Eigen::Vector2d u_min(mpc_config_.min_linear_velocity(),
                        -mpc_config_.max_angular_velocity());
  Eigen::Vector2d u_max(mpc_config_.max_linear_velocity(),
                        mpc_config_.max_angular_velocity());

  // ------------------------------------------------------------------------
  // 定义控制增量约束：线速度和角速度增量的上下限
  //
  // 增量约束用于平滑控制量变化：
  //   Δu_min < u(k) - u(k-1) < Δu_max
  //
  // 例如：如果 delta_linear_velocity_max = 0.1 m/s²，
  //       则每一步的线速度变化不能超过 0.1 m/s。
  // ------------------------------------------------------------------------
  Eigen::Vector2d du_min(mpc_config_.delta_linear_velocity_min(),
                          mpc_config_.delta_angular_velocity_min());
  Eigen::Vector2d du_max(mpc_config_.delta_linear_velocity_max(),
                          mpc_config_.delta_angular_velocity_max());

  // ------------------------------------------------------------------------
  // 扩展约束向量（块对角复制）：将单步约束扩展为整个控制时域
  //
  // 对于 m 个控制时刻，每个时刻都需要满足约束。
  // 使用 Kronecker 积将约束向量复制 m 次：
  //   U_min = kron(I_m, u_min)  → 维度 2m
  //   U_max = kron(I_m, u_max)  → 维度 2m
  //   dU_min = kron(I_m, du_min) → 维度 2m
  //   dU_max = kron(I_m, du_max) → 维度 2m
  // ------------------------------------------------------------------------
  Eigen::VectorXd U_min = Eigen::kroneckerProduct(
      Eigen::VectorXd::Ones(mpc_config_.control_time_domain()), u_min);
  Eigen::VectorXd U_max = Eigen::kroneckerProduct(
      Eigen::VectorXd::Ones(mpc_config_.control_time_domain()), u_max);
  Eigen::VectorXd dU_min = Eigen::kroneckerProduct(
      Eigen::VectorXd::Ones(mpc_config_.control_time_domain()), du_min);
  Eigen::VectorXd dU_max = Eigen::kroneckerProduct(
      Eigen::VectorXd::Ones(mpc_config_.control_time_domain()), du_max);

  // ------------------------------------------------------------------------
  // 构建完整的约束向量
  //
  // 总约束数 = 4m（m 个控制时刻 × 每时刻 2 个约束 × 2 类约束）
  //   lower[0..2m-1]   = u_min 约束的下界
  //   lower[2m..4m-1]   = Δu_min 约束的下界
  //   upper[0..2m-1]   = u_max 约束的上界
  //   upper[2m..4m-1]  = Δu_max 约束的上界
  // ------------------------------------------------------------------------
  Eigen::VectorXd lower = Eigen::VectorXd::Zero(
      2 * U_DIM * mpc_config_.control_time_domain());  // 4m × 1
  Eigen::VectorXd upper = Eigen::VectorXd::Zero(
      2 * U_DIM * mpc_config_.control_time_domain());  // 4m × 1

  // 控制量约束（上下界）
  // 约束形式：U_min ≤ U ≤ U_max
  lower.topRows(U_DIM * mpc_config_.control_time_domain()) = U_min;
  upper.topRows(U_DIM * mpc_config_.control_time_domain()) = U_max;

  // 控制增量约束（上下界）
  // 约束形式：dU_min ≤ ΔU ≤ dU_max
  // 注意：D·U 的第 (U_DIM·j+n) 个元素 = u_j - u_{j-1}
  //       所以 lower 设为 dU_min，upper 设为 dU_max
  lower.bottomRows(U_DIM * mpc_config_.control_time_domain()) = dU_min;
  upper.bottomRows(U_DIM * mpc_config_.control_time_domain()) = dU_max;

  // ------------------------------------------------------------------------
  // 第8步：转换为 OSQP 稀疏矩阵格式（CSC 格式）
  //
  // OSQP 是一个高效的 QP 求解器，要求输入矩阵为稀疏格式。
  // CSC（Compressed Sparse Column）格式只存储非零元素：
  //   - data[]：非零元素的值
  //   - indices[]：每个非零元素的行索引
  //   - indptr[]：每列的起始索引
  // ------------------------------------------------------------------------
  int c_domain = mpc_config_.control_time_domain();

  // ------------------------------------------------------------------------
  // 将 Hessian 矩阵 P 转换为稀疏 CSC 格式（上三角部分）
  //
  // OSQP 默认只需要上三角部分（因为 P 是对称的）
  // ------------------------------------------------------------------------
  std::vector<c_float> P_data;
  std::vector<c_int> P_indices;
  std::vector<c_int> P_indptr(2 * U_DIM * c_domain + 1, 0);

  // 先统计每列非零个数
  for (int col = 0; col < U_DIM * c_domain; ++col) {
    for (int row = 0; row <= col; ++row) {
      if (std::abs(P(row, col)) > 1e-12) {
        P_indptr[col + 1]++;
      }
    }
  }
  // 转换为偏移
  for (int col = 1; col <= 2 * U_DIM * c_domain; ++col) {
    P_indptr[col] += P_indptr[col - 1];
  }

  P_data.resize(P_indptr.back());
  P_indices.resize(P_indptr.back());
  std::vector<c_int> P_write = P_indptr;
  P_write.resize(2 * U_DIM * c_domain);

  for (int col = 0; col < U_DIM * c_domain; ++col) {
    for (int row = 0; row <= col; ++row) {
      if (std::abs(P(row, col)) > 1e-12) {
        int pos = P_write[col]++;
        P_data[pos] = static_cast<c_float>(P(row, col));
        P_indices[pos] = row;
      }
    }
  }

  // ------------------------------------------------------------------------
  // 构建增量约束矩阵 A_con（稀疏 CSC 格式）
  //
  // A_con 是一个 (4m × 2m) 的矩阵，分为上下两部分：
  //
  // 上半部分（行 0 ~ 2m-1）：控制量约束
  //   A_con[row, col] = 1  当 col == row（单位阵结构）
  //
  // 下半部分（行 2m ~ 4m-1）：增量约束
  //   D = |  1   0   0  ...  0 |
  //       | -1   1   0  ...  0 |
  //       |  0  -1   1  ...  0 |
  //       |  ... ... ... ... ... |
  //       |  0  ... -1   1   0 |
  //       |  0  ...  0  -1   1 |
  //
  // CSC 格式按列存储（非零元素按列追加）：
  //   indptr[col] 标记第 col 列在 data 中的起始偏移
  // ------------------------------------------------------------------------
  std::vector<c_float> A_data;
  std::vector<c_int> A_indices;
  std::vector<c_int> A_indptr(2 * U_DIM * c_domain + 1, 0);

  // 先统计每列的非零元素个数（存入 indptr 临时作为计数）
  for (int j = 0; j < c_domain; ++j) {
    for (int n = 0; n < U_DIM; ++n) {
      // 上半部分（行 = col）：每个变量对应一行，非零数 +1
      A_indptr[U_DIM * j + n] += 1;
    }
  }
  for (int j = 0; j < c_domain; ++j) {
    for (int n = 0; n < U_DIM; ++n) {
      // 下半部分（差分矩阵 D）：每个变量对应两行（-1 + 1），非零数 +2
      A_indptr[U_DIM * j + n] += 2;
    }
  }

  // 将计数转换为偏移量（indptr[i+1] = 前 i 列非零总数）
  for (int col = 1; col <= 2 * U_DIM * c_domain; ++col) {
    A_indptr[col] += A_indptr[col - 1];
  }

  // 重置计数指针（复用 indptr 前半部分作为写指针）
  std::vector<c_int> write_ptr = A_indptr;
  write_ptr.resize(2 * U_DIM * c_domain);

  // 填充非零元素
  // 上半部分：单位阵 A_con[row=row, col=col] = 1
  for (int j = 0; j < c_domain; ++j) {
    for (int n = 0; n < U_DIM; ++n) {
      int col = U_DIM * j + n;
      int row = col;  // 单位阵：行 = 列
      int pos = write_ptr[col]++;  // 获取写位置并递增
      A_data.push_back(1.0);
      A_indices.push_back(row);
    }
  }
  // 下半部分：差分矩阵 D（行 2m + U_DIM*j + n）
  for (int j = 0; j < c_domain; ++j) {
    for (int n = 0; n < U_DIM; ++n) {
      int col = U_DIM * j + n;
      int row_pos = 2 * U_DIM * c_domain + U_DIM * j + n;  // +u(j)_n 的行
      int row_neg = row_pos - U_DIM;                        // -u(j-1)_n 的行（j>0 时）
      int pos;
      // +1 项：第 col 列的第 1 个非零
      pos = write_ptr[col]++;
      A_data.push_back(1.0);
      A_indices.push_back(row_pos);
      // -1 项（j > 0 时才有前一个变量）
      if (j > 0) {
        pos = write_ptr[col]++;
        A_data.push_back(-1.0);
        A_indices.push_back(row_neg);
      }
    }
  }

  // ------------------------------------------------------------------------
  // 转换线性项 q 为 OSQP 格式
  // q 是一个密集向量，直接存储所有元素
  // ------------------------------------------------------------------------
  std::vector<c_float> q_data;
  for (int row = 0; row < U_DIM * c_domain; ++row) {
    q_data.push_back(q(row, 0));
  }

  // ------------------------------------------------------------------------
  // 转换约束上下界
  // ------------------------------------------------------------------------
  std::vector<c_float> lower_bounds;
  std::vector<c_float> upper_bounds;
  for (int row = 0; row < 2 * U_DIM * c_domain; row++) {
    lower_bounds.push_back(lower(row, 0));
    upper_bounds.push_back(upper(row, 0));
  }

  // ========================================================================
  // 第9步：OSQP 求解器初始化与求解
  //
  // OSQP（Operator Splitting Quadratic Program）是一个高效的 QP 求解器，
  // 特别适合稀疏凸 QP 问题。
  //
  // 求解流程：
  //   ① 创建数据结构和设置
  //   ② 初始化求解器
  //   ③ 求解
  //   ④ 检查状态
  //   ⑤ 提取结果
  // ========================================================================

  // 声明工作区和数据结构指针
  OSQPWorkspace* work = nullptr;
  OSQPData* data = reinterpret_cast<OSQPData*>(c_malloc(sizeof(OSQPData)));
  OSQPSettings* settings =
      reinterpret_cast<OSQPSettings*>(c_malloc(sizeof(OSQPSettings)));

  // 设置 OSQP 默认参数
  osqp_set_default_settings(settings);
  settings->verbose = false;   // 关闭详细输出（避免刷屏）
  settings->warm_start = true; // 启用热启动（利用上次结果加速）

  // ------------------------------------------------------------------------
  // 填充 OSQP 数据结构
  //
  // data->n：优化变量维度（2m）
  // data->m：约束维度（4m）
  // data->P：Hessian 矩阵（稀疏 CSC 格式）
  // data->q：线性项向量
  // data->A：约束矩阵（稀疏 CSC 格式）
  // data->l：约束下界
  // data->u：约束上界
  // ------------------------------------------------------------------------
  data->n = U_DIM * c_domain;              // 优化变量维度 = 2m
  data->m = 2 * U_DIM * c_domain;          // 约束维度 = 4m

  // 创建 Hessian 矩阵的稀疏表示
  // csc_matrix(n_rows, n_cols, nnz, data, row_indices, col_ptr)
  data->P = csc_matrix(data->n, data->n, P_data.size(),
                       P_data.data(), P_indices.data(),
                       P_indptr.data());

  // 线性项（使用持久化的 q_data 数组指针）
  data->q = q_data.data();

  // 创建约束矩阵的稀疏表示
  data->A = csc_matrix(data->m, data->n, A_data.size(),
                       A_data.data(), A_indices.data(),
                       A_indptr.data());

  // 约束上下界
  data->l = lower_bounds.data();
  data->u = upper_bounds.data();

  // ------------------------------------------------------------------------
  // 初始化并求解
  //
  // osqp_setup 会验证问题数据并准备求解器
  // osqp_solve 执行实际求解
  // ------------------------------------------------------------------------
  c_int setup_code = osqp_setup(&work, data, settings);
  if (setup_code != 0) {
    R_ERROR << "MPCComm: osqp_setup failed with code " << setup_code
            << ". P_nnz=" << P_data.size()
            << ", A_nnz=" << A_data.size()
            << ", q_size=" << q_data.size()
            << ", lower_size=" << lower_bounds.size()
            << ", upper_size=" << upper_bounds.size();
    // 释放内存后返回安全默认值
    osqp_cleanup(work);
    c_free(data->A);
    c_free(data->P);
    c_free(data);
    c_free(settings);
    return Eigen::Vector2d::Zero();
  }
  osqp_solve(work);

  // 获取求解状态
  // OSQP 状态码：
  //   1 = OSQP_OPTIMAL      （找到最优解）
  //   2 = OSQP_SOLVED_INACCURATE（精度不足但收敛）
  //   3 = OSQP_MAX_ITER      （达到最大迭代次数）
  // 负值 = 错误
  auto status = work->info->status_val;

  // ------------------------------------------------------------------------
  // 检查求解结果
  //
  // 如果状态码 < 0 或不是 OPTIMAL(1)/SUBOPTIMAL(2)，说明求解失败
  // 失败原因可能：
  //   - QP 问题无解（约束冲突）
  //   - 数值不稳定（P 矩阵不正定）
  //   - 求解器配置不当
  // ------------------------------------------------------------------------
  if ((status < 0) || (status != 1 && status != 2)) {
    R_WARN << "MPC optimization failed with status: " << work->info->status;
    // 返回零向量作为安全默认值（机器人停止）
    return Eigen::Vector2d::Zero();
  }

  // ------------------------------------------------------------------------
  // 提取最优控制量
  //
  // OSQP 返回的 solution->x 就是最优控制序列 U* = [u(0); u(1); ...]
  // 取第一个元素 u(0) 作为当前时刻的控制量
  //
  // 注意：在普通 MPC 中，U* 直接就是控制量，不需要还原
  // （与增量式 MPC 不同，增量式需要 u = u_r + du_p + du*）
  // ------------------------------------------------------------------------
  Eigen::Vector2d u;
  u[0] = work->solution->x[0];  // 线速度 v
  u[1] = work->solution->x[1];  // 角速度 w

  // 对角速度应用归一化（确保在 [-π, π] 范围内）
  u[1] = normalizeAngle(u[1]);

  // ========================================================================
  // 第10步：释放 OSQP 分配的内存
  //
  // OSQP 内部通过 c_malloc 分配内存，
  // 必须显式释放以避免内存泄漏。
  //
  // 释放顺序：
  //   ① osqp_cleanup(work)       释放求解器工作区
  //   ② c_free(data->A)         释放约束矩阵 A
  //   ③ c_free(data->P)         释放 Hessian 矩阵 P
  //   ④ c_free(data)            释放数据结构本身
  //   ⑤ c_free(settings)        释放设置结构
  //
  // 注意：data->q 使用的是 Eigen 向量的内部指针，
  //       随 Eigen 向量析构自动释放，无需手动处理。
  // ========================================================================
  osqp_cleanup(work);
  c_free(data->A);
  c_free(data->P);
  c_free(data);
  c_free(settings);

  // ========================================================================
  // 返回最优控制量
  //
  // 返回值 u = [v, w] 将被 computeVelocityCommands 接收，
  // 经过限幅处理后填充到 cmd_vel 消息中，
  // 最终发送给机器人底盘驱动。
  // ========================================================================
  return u;
}

}  // namespace rmp::controller
