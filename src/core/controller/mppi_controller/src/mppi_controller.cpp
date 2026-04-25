/**
 * *********************************************************
 *
 * @file: mppi_controller.cpp
 * @brief: Contains the Model Predictive Path Integral control (MPPI) local controller class
 * @author: Yang Haodong, inspired by nav2_mppi_controller
 * @date: 2024-01-31
 * @version: 2.0
 *
 * Copyright (c) 2024, Yang Haodong.
 * All rights reserved.
 *
 * --------------------------------------------------------
 *
 * ********************************************************
 */
#include <pluginlib/class_list_macros.h>

#include <random>
#include <cmath>
#include <iomanip>

#include "common/util/log.h"
#include "common/util/visualizer.h"
#include "common/math/math_helper.h"
#include "common/geometry/angles.h"
#include "controller/mppi_controller.h"
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

// ============================================================================
// pluginlib 插件注册宏：将 MPPIController 类导出为 nav_core::BaseLocalPlanner 接口
// 这样 move_base 可以在运行时通过插件名动态加载本控制器，而无需链接时依赖
// ============================================================================
PLUGINLIB_EXPORT_CLASS(rmp::controller::MPPIController, nav_core::BaseLocalPlanner)

using namespace rmp::common::math;
using namespace rmp::common::geometry;

namespace rmp::controller {

// ============================================================================
//  DiffDriveMotionModel: 差速驱动机器人运动模型
// ============================================================================
// 状态向量 x = [px, py, theta]^T，控制输入 u = [v, w]^T
//   px, py  : 机器人在地图中的 x, y 位置（单位：m）
//   theta   : 机器人航向角（单位：rad）
//   v       : 线速度（单位：m/s）
//   w       : 角速度（单位：rad/s）
// ============================================================================

// ---------------------------------------------------------------------------
// initialize: 初始化运动模型的物理约束参数
// ---------------------------------------------------------------------------
// 参数:
//   vx_max / vx_min : 最大/最小线速度（单位：m/s），约束 v 的上下界
//   wz_max          : 最大角速度绝对值（单位：rad/s），约束 |w| 的上界
//   ax_max / ax_min : 最大/最小线加速度（单位：m/s²），约束每步 v 的变化量
//   az_max          : 最大角加速度绝对值（单位：rad/s²），约束每步 w 的变化量
//   model_dt        : 运动模型积分时间步长（单位：s），通常取 0.05s (20Hz)
// ---------------------------------------------------------------------------
void DiffDriveMotionModel::initialize(
    float vx_max, float vx_min, float wz_max,
    float ax_max, float ax_min, float az_max,
    float model_dt) {
  vx_max_ = vx_max;
  vx_min_ = vx_min;
  wz_max_ = wz_max;
  ax_max_ = ax_max;
  ax_min_ = ax_min;
  az_max_ = az_max;
  model_dt_ = model_dt;
}

// ---------------------------------------------------------------------------
// simulate: 给定当前状态和控制序列，前向仿真得到未来轨迹
// ---------------------------------------------------------------------------
// 参数:
//   state      : 当前机器人状态向量 [px, py, theta]^T（列向量，3×1）
//   controls  : 控制序列矩阵（2 × time_steps），每列对应一个时刻的控制 [v; w]
//   t         : 从 controls 的第 t 列开始执行仿真（支持子序列偏移）
//   trajectories : 输出参数，预分配的轨迹矩阵（3 × n_steps），存放仿真结果
//                trajectories(0, h) = px_h, trajectories(1, h) = py_h, trajectories(2, h) = theta_h
//   last_vx   : 上一步实际执行的线速度（用于兼容性，此处未使用）
//
// 数学模型（欧拉积分）:
//   w ≠ 0 时（圆弧运动）:
//     r = v / w（转弯半径）
//     px += r * (sin(theta + w*dt) - sin(theta))
//     py += -r * (cos(theta + w*dt) - cos(theta))
//   w = 0 时（直线运动）:
//     px += v * cos(theta) * dt
//     py += v * sin(theta) * dt
//   theta += w * dt（航向角更新）
// ---------------------------------------------------------------------------
void DiffDriveMotionModel::simulate(
    const Eigen::Ref<const Eigen::Vector3f>& state,
    const Eigen::Ref<const Eigen::Matrix2Xf>& controls,
    int t,
    Eigen::Ref<Eigen::Matrix3Xf> trajectories,
    float /*last_vx*/) const {
  Eigen::Vector3f cur = state;          // 当前状态（积分过程中逐步更新）
  const float dt = model_dt_;            // 积分时间步长

  // 遍历仿真窗口内的每个时间步
  for (int h = 0; h < static_cast<int>(trajectories.cols()); ++h) {
    // 计算当前时间步对应 controls 矩阵的列索引
    // 若超出 controls 列数（horizon 边界），使用末尾列的数值填充
    int idx = t + h;
    if (idx >= static_cast<int>(controls.cols())) idx = controls.cols() - 1;

    // 取出当前时刻的控制量
    float v = controls(0, idx);   // 线速度（m/s）
    float w = controls(1, idx);   // 角速度（rad/s）

    // 根据角速度是否接近零选择不同的运动学公式
    if (std::fabs(w) < 1e-6f) {
      // w ≈ 0：近似直线运动（转弯半径趋于无穷大）
      // 泰勒展开 sin(x+dt) ≈ sin(x) + cos(x)*dt，cos(x+dt) ≈ cos(x) - sin(x)*dt
      cur[0] += v * std::cos(cur[2]) * dt;   // px += v * cos(theta) * dt
      cur[1] += v * std::sin(cur[2]) * dt;   // py += v * sin(theta) * dt
    } else {
      // w ≠ 0：圆弧运动，精确积分
      // 转弯半径 r = v / w，当 v 和 w 同号时左转，异号时右转
      float r = v / w;
      cur[0] += r * (std::sin(cur[2] + w * dt) - std::sin(cur[2]));
      cur[1] += -r * (std::cos(cur[2] + w * dt) - std::cos(cur[2]));
    }
    // 更新航向角，并用 normalizeAngle 将角度归一化到 [-π, π]
    cur[2] = DiffDriveMotionModel::normalizeAngle(cur[2] + w * dt);

    // 将当前积分结果写入输出轨迹矩阵
    trajectories(0, h) = cur[0];   // 第 h 步的 px
    trajectories(1, h) = cur[1];   // 第 h 步的 py
    trajectories(2, h) = cur[2];   // 第 h 步的 theta
  }
}

// ============================================================================
//  MPPIController: MPPI 局部路径规划器主类
// ============================================================================
// MPPI（Model Predictive Path Integral control）核心思想：
//   1. 在当前状态附近采样 K 条候选控制序列（nominal + 高斯噪声）
//   2. 对每条候选序列做前向仿真，得到对应轨迹
//   3. 用代价函数评价每条轨迹的好坏
//   4. 用 softmax 权重加权平均所有候选控制序列，得到新的 nominal 控制序列
//   5. 仅将控制序列的第一个控制量发给机器人执行（滚动时域控制）
// ============================================================================

// ---------------------------------------------------------------------------
// 构造函数（委托形式）：默认构造 + 参数构造均先调用 initialize()
// ---------------------------------------------------------------------------
MPPIController::MPPIController()
  : initialized_(false)
  , goal_reached_(false)
  , tf_(nullptr)
  , batch_size_(0)          // 采样数量 K（默认由配置参数决定）
  , time_steps_(0)          // 预测时域 T（控制序列长度，单位：步）
  , model_dt_(0.05f)        // 控制周期 50ms（20Hz，与 ROS 控制频率对齐）
  , last_v_(0.0f)           // 上一步执行的线速度（用于加速度约束）
  , last_w_(0.0f)           // 上一步执行的角速度（用于角加速度约束）
  , command_v_(0.0f)        // 本周期发出的线速度命令
  , command_w_(0.0f)        // 本周期发出的角速度命令
  , optimal_traj_marker_id_(0)
  , nearest_waypoint_idx_(0) // 上一轮最近路径点索引（用于增量搜索）
  , gen_(std::random_device{}())   // 随机数生成器（高质量熵源）
  , dist_(0.0f, 1.0f)       // 标准正态分布 N(0, 1)，用于生成高斯噪声
{
}

// ---------------------------------------------------------------------------
// 参数构造：直接初始化并配置控制器
// ---------------------------------------------------------------------------
MPPIController::MPPIController(std::string name, tf2_ros::Buffer* tf,
                               costmap_2d::Costmap2DROS* costmap_ros)
  : MPPIController() {
  initialize(name, tf, costmap_ros);
}

MPPIController::~MPPIController() {}

// ---------------------------------------------------------------------------
// initialize: 控制器初始化（在 nav2 框架中由 pluginlib 调用一次）
// ---------------------------------------------------------------------------
// 参数:
//   name        : 控制器实例名称（用于参数命名空间 "~/" + name）
//   tf          : TF2 缓存引用（用于坐标系变换，如 odom → map）
//   costmap_ros : 代价地图指针（用于障碍物检测）
// ---------------------------------------------------------------------------
void MPPIController::initialize(std::string name, tf2_ros::Buffer* tf,
                                costmap_2d::Costmap2DROS* costmap_ros) {
  if (!initialized_) {
    initialized_ = true;
    tf_ = tf;
    costmap_ros_ = costmap_ros;

    // 创建节点句柄，参数位于 "~/<name>" 命名空间下（如 ~/mppi_controller/...）
    ros::NodeHandle nh = ros::NodeHandle("~/" + name);

    // 从配置管理器读取 MPPI 专用参数（batch_size, horizon, lambda, gamma 等）
    mppi_config_ = config_.mppi_controller();

    // 将配置参数转换为 C++ 原生类型
    batch_size_ = static_cast<int>(mppi_config_.num_samples());    // K，采样数量（通常 50~200）
    time_steps_ = static_cast<int>(mppi_config_.horizon());        // T，预测步数（通常 20~50）
    model_dt_ = static_cast<float>(control_dt_);                   // dt，控制周期（从父类继承）

    // 初始化控制序列矩阵（2 行 × T 列）：
    //   第 0 行：线速度 v 序列
    //   第 1 行：角速度 w 序列
    // 初始值为零向量（零初始化的开环控制序列）
    control_sequence_ = Eigen::Matrix2Xf(2, time_steps_);
    control_sequence_.setZero();

    // 初始化运动模型，传入物理约束参数
    motion_model_.initialize(
        static_cast<float>(config_.max_linear_velocity()),    // v_max
        static_cast<float>(config_.min_linear_velocity()),    // v_min
        static_cast<float>(config_.max_angular_velocity()),   // w_max
        static_cast<float>(mppi_config_.max_linear_acceleration()),   // ax_max
        static_cast<float>(mppi_config_.min_linear_acceleration()),   // ax_min
        static_cast<float>(mppi_config_.max_angular_acceleration()),  // az_max
        model_dt_);

    // 预分配批量数据结构（K 条轨迹，每条 T 步，形状：3×T × K）
    batch_.reset(batch_size_, time_steps_);

    // 创建 ROS 可视化发布者（用于 rviz 显示）
    // /target_point      : 前视目标点（红色圆点）
    // /current_pose      : 机器人当前位置（绿色箭头）
    // /mppi_trajectory   : 规划出的控制序列对应的仿真轨迹
    target_pt_pub_ = nh.advertise<visualization_msgs::Marker>("/target_point", 10);
    current_pose_pub_ = nh.advertise<geometry_msgs::PoseStamped>("/current_pose", 10);
    trajectory_pub_ = nh.advertise<nav_msgs::Path>("/mppi_trajectory", 10);
    // /optimal_trajectory : MPPI 每帧最终采用的最优轨迹（用于调试可视化）
    optimal_traj_pub_ = nh.advertise<nav_msgs::Path>("/optimal_trajectory", 10);
    // /optimal_trajectory_marker : 最优轨迹 LineStrip marker（线段形式显示）
    optimal_traj_marker_pub_ = nh.advertise<visualization_msgs::Marker>("/optimal_trajectory_marker", 10);

    // 打印初始化信息（包含关键超参数，方便调试时核对配置是否正确加载）
    R_INFO << "MPPI Controller initialized (batch=" << batch_size_
           << ", horizon=" << time_steps_ << ", dt=" << model_dt_ << ")";
  } else {
    R_WARN << "MPPI Controller has already been initialized.";
  }
}

// ---------------------------------------------------------------------------
// reset: 重置控制器内部状态（在收到新目标点时调用）
// ---------------------------------------------------------------------------
// 将控制序列、加权代价、上一步速度全部清零
// 防止上一段轨迹的控制量"污染"下一段轨迹的规划
// ---------------------------------------------------------------------------
void MPPIController::reset() {
  control_sequence_.setZero();   // 控制序列清零（nominal 退回零）
  batch_.costs.setZero();         // 候选轨迹代价清零
  last_v_ = 0.0f;                 // 上一步速度清零
  last_w_ = 0.0f;
  command_v_ = 0.0f;
  command_w_ = 0.0f;
  nearest_waypoint_idx_ = 0;
}

// ---------------------------------------------------------------------------
// setPlan: 接收全局路径 planner 传来的参考路径
// ---------------------------------------------------------------------------
// orig_global_plan : 全局规划器输出的路径点序列（map 坐标系）
// 功能：
//   1. 判断是否为新的目标点（与上一次目标坐标比较）
//   2. 若目标变化，保存新目标坐标、目标朝向角，并重置控制器
//   3. 若目标不变（同一任务中途），保留已有的控制序列（warm start）
// ---------------------------------------------------------------------------
bool MPPIController::setPlan(
    const std::vector<geometry_msgs::PoseStamped>& orig_global_plan) {
  if (!initialized_) {
    R_ERROR << "This planner has not been initialized, please call initialize() before "
              "using this planner";
    return false;
  }

  R_INFO << "Got new plan (size=" << orig_global_plan.size() << ")";

  // 深拷贝全局路径（防止外部 vector 被修改）
  global_plan_.clear();
  global_plan_ = orig_global_plan;

  // 提取终点坐标和朝向，与已记录的终点比较
  if (goal_x_ != global_plan_.back().pose.position.x ||
      goal_y_ != global_plan_.back().pose.position.y) {
    // 目标点发生变化（新任务），保存新目标并重置
    goal_x_ = global_plan_.back().pose.position.x;
    goal_y_ = global_plan_.back().pose.position.y;
    goal_theta_ = getYawAngle(global_plan_.back());  // 从四元数提取 yaw 角
    goal_reached_ = false;
    reset();
  }
  // 若目标点未变，不重置，保留 control_sequence_ 的历史值（warm start）

  return true;
}

// ---------------------------------------------------------------------------
// isGoalReached: 判断是否已到达目标
// ---------------------------------------------------------------------------
bool MPPIController::isGoalReached() {
  if (!initialized_) {
    R_ERROR << "MPPI Controller has not been initialized";
    return false;
  }
  if (goal_reached_) {
    R_INFO << "GOAL Reached!";
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// computeVelocityCommands: nav_core::BaseLocalPlanner 接口主函数
// 每一控制周期（20Hz）被 move_base 调用一次，返回机器人的速度命令
// ---------------------------------------------------------------------------
// 参数:
//   cmd_vel : 输出参数，填充线速度 (cmd_vel.linear.x) 和角速度 (cmd_vel.angular.z)
// 执行流程:
//   1. 获取里程计速度（当前实际速度 vt, wt）
//   2. 获取机器人当前位姿（map 坐标系）
//   3. 对全局路径做剪枝（去掉已走过的部分）
//   4. 计算前视点（lookahead）和曲率 kappa
//   5. 特殊处理：旋转到目标朝向时，只输出角速度命令
//   6. 正常情况：调用 runMppi 生成控制序列，取第一个控制量输出
//   7. 发送可视化话题（rviz 显示用，不影响控制逻辑）
// ---------------------------------------------------------------------------
bool MPPIController::computeVelocityCommands(geometry_msgs::Twist& cmd_vel) {
  if (!initialized_) {
    R_ERROR << "MPPI Controller has not been initialized";
    return false;
  }

  // ----- 第 1 步：获取里程计数据（机器人实际速度） -----
  nav_msgs::Odometry base_odom;
  odom_helper_->getOdom(base_odom);

  // ----- 第 2 步：获取机器人当前位姿（map 坐标系） -----
  // getRobotPose 返回 odom 坐标系下的位姿，需要转换到 map 坐标系
  geometry_msgs::PoseStamped robot_pose_odom, robot_pose_map;
  costmap_ros_->getRobotPose(robot_pose_odom);
  transformPose(tf_, config_.map_frame(), robot_pose_odom, robot_pose_map);

  // ----- 第 3 步：剪枝全局路径（去掉机器人已走过的路径点） -----
  // prune 函数找到全局路径上距离机器人最近的点，保留其后所有点
  // 作用：减少搜索空间，避免轨迹评价时反复计算已过路径点的代价
  std::vector<geometry_msgs::PoseStamped> prune_plan = prune(robot_pose_map);

  // ----- 第 4 步：提取当前速度（来自里程计） -----
  float vt = static_cast<float>(std::hypot(base_odom.twist.twist.linear.x,
                                           base_odom.twist.twist.linear.y));
  float wt = static_cast<float>(base_odom.twist.twist.angular.z);

  // open_loop 模式：忽略里程计速度，使用上一步输出的速度
  // 适用于里程计噪声大或打滑场景（如足式机器人）
  if (mppi_config_.open_loop()) {
    vt = last_v_;
    wt = last_w_;
  }

  // ----- 第 5 步：计算前视距离 L -----
  // L = |v| * lookahead_time，受 min_lookahead_dist 和 max_lookahead_dist 限制
  // 前视距离越大，控制器越"激进"（关注远处目标）；越小则越"保守"（关注近处）
  double L = clamp(std::fabs(vt) * mppi_config_.lookahead_time(),
                   mppi_config_.min_lookahead_dist(), mppi_config_.max_lookahead_dist());

  // ----- 第 6 步：在剪枝后的路径上找前视点 -----
  // 前视点定义：沿路径前进方向，距离机器人 L 米处的那个路径点
  // 该点作为 MPPI 的局部目标（替代全局终点，减少大范围路径的累积误差）
  // lookahead_pt 包含 (x, y, theta)，kappa 是该点的路径曲率（用于纯追踪系数调整）
  double kappa;
  Point3d lookahead_pt;
  getLookAheadPoint(L, robot_pose_map, prune_plan, &lookahead_pt, &kappa);

  // ----- 第 7 步：提取当前航向角 -----
  float theta = static_cast<float>(tf2::getYaw(robot_pose_map.pose.orientation));

  // ----- 第 8 步：特殊状态处理 -----
  // shouldRotateToGoal : 判断机器人朝向与目标朝向的偏差是否过大（> 90°）
  // 如果是，需要先原地旋转对齐目标朝向，再前进（防止倒车等危险动作）
  if (shouldRotateToGoal(robot_pose_map, global_plan_.back())) {
    float e_theta = normalizeAngle(static_cast<float>(goal_theta_) - theta);  // 角度误差

    // shouldRotateToPath : 判断角度误差是否已收敛到可接受范围（如 < 15°）
    if (!shouldRotateToPath(std::fabs(e_theta))) {
      // 误差已很小，认为到达目标，停车
      cmd_vel.linear.x = 0.0;
      cmd_vel.angular.z = 0.0;
      goal_reached_ = true;
      last_v_ = 0.0f;
      last_w_ = 0.0f;
    } else {
      // 误差仍大，原地旋转
      // angularRegularization 将期望角速度限幅到物理可达范围
      cmd_vel.linear.x = 0.0;
      cmd_vel.angular.z = angularRegularization(wt, e_theta / control_dt_);
      last_w_ = static_cast<float>(cmd_vel.angular.z);
    }
  } else {
    // ----- 第 9 步：正常跟踪模式，调用 MPPI 生成控制量 -----

    // 构建当前状态向量（MPPI 输入）
    Eigen::Vector3f state(
        static_cast<float>(robot_pose_map.pose.position.x),
        static_cast<float>(robot_pose_map.pose.position.y),
        theta);

    // 构建前视目标点向量（MPPI 输入，替代全局目标）
    // goal_pt = [lookahead_x, lookahead_y, lookahead_theta]^T
    Eigen::Vector3f goal_pt(
        static_cast<float>(lookahead_pt.x()),
        static_cast<float>(lookahead_pt.y()),
        static_cast<float>(lookahead_pt.theta()));

    // runMppi 是 MPPI 核心算法，返回最优控制序列的第一个控制量
    Eigen::Vector2f u = runMppi(state, goal_pt, prune_plan);

    // ----- 第 10 步：直接使用 MPPI 优化后的第一个控制量 -----
    // 这里不再做第二次 regularization。约束已经在 runMppi() 中通过
    // applySpeedConstraints() 落到整条控制序列上，再额外正则化会像之前一样
    // 把转弯和加速意图继续压平，偏离 Nav2 的 optimizer 输出模式。
    float u_v = u[0];
    float u_w = u[1];

    // 填充输出速度命令
    cmd_vel.linear.x = u_v;
    cmd_vel.angular.z = u_w;

    // 保存本周期输出，供下一周期作为 last_v_ / last_w_ 使用
    // 注意：dv/dw 的计算需要用更新前的旧值，所以先保存
    float prev_v = last_v_;
    float prev_w = last_w_;
    last_v_ = u_v;
    last_w_ = u_w;

    // ----- 可视化：发布 MPPI 每帧最终采用的最优轨迹 -----
    {
      Eigen::Matrix3Xf optimal_traj(3, time_steps_);
      motion_model_.simulate(state, control_sequence_, 0, optimal_traj, last_v_);

      // nav_msgs::Path 形式（rviz Path display）
      nav_msgs::Path path_msg;
      path_msg.header.frame_id = config_.map_frame();
      path_msg.header.stamp = ros::Time::now();
      path_msg.poses.reserve(time_steps_);
      for (int h = 0; h < time_steps_; ++h) {
        geometry_msgs::PoseStamped ps;
        ps.header = path_msg.header;
        ps.pose.position.x = optimal_traj(0, h);
        ps.pose.position.y = optimal_traj(1, h);
        ps.pose.position.z = 0.0;
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, optimal_traj(2, h));
        ps.pose.orientation.x = q.x();
        ps.pose.orientation.y = q.y();
        ps.pose.orientation.z = q.z();
        ps.pose.orientation.w = q.w();
        path_msg.poses.push_back(ps);
      }
      optimal_traj_pub_.publish(path_msg);

      // LineStrip Marker 形式（rviz Marker display，线段连接各点）
      visualization_msgs::Marker line_marker;
      line_marker.header.frame_id = config_.map_frame();
      line_marker.header.stamp = ros::Time::now();
      line_marker.ns = "optimal_trajectory";
      line_marker.id = optimal_traj_marker_id_++;
      line_marker.type = visualization_msgs::Marker::LINE_STRIP;
      line_marker.action = visualization_msgs::Marker::ADD;
      line_marker.pose.orientation.w = 1.0;
      line_marker.scale.x = 0.05;
      line_marker.color.r = 0.0;
      line_marker.color.g = 1.0;
      line_marker.color.b = 0.0;
      line_marker.color.a = 1.0;
      for (int h = 0; h < time_steps_; ++h) {
        geometry_msgs::Point p;
        p.x = optimal_traj(0, h);
        p.y = optimal_traj(1, h);
        p.z = 0.0;
        line_marker.points.push_back(p);
      }
      optimal_traj_marker_pub_.publish(line_marker);
    }

    // ----- 输出控制量和控制增量 -----
    float dv = u_v - prev_v;
    float dw = u_w - prev_w;
    R_INFO << "[MPPI] v=" << std::fixed << std::setprecision(4) << u_v
           << " w=" << u_w
           << " | dv=" << dv << " dw=" << dw;
  }

  // ----- 第 11 步：发布可视化消息（不影响控制，仅用于 rviz 调试显示） -----
  const auto& visualizer = rmp::common::util::VisualizerPtr::Instance();

  // 显示前视目标点（红色圆点，半径 0.3m）
  Points3d points;
  points.emplace_back(std::move(lookahead_pt));
  visualizer->publishPoints(points, target_pt_pub_, "map", "lookahead",
                            rmp::common::util::Visualizer::RED, 0.3);

  // 显示机器人当前位置（geometry_msgs::PoseStamped 格式，rviz 自动渲染为箭头）
  current_pose_pub_.publish(robot_pose_map);

  return true;
}

// ---------------------------------------------------------------------------
// generateShiftedControls: 时域滚动——将上一帧控制序列左移一列
// ---------------------------------------------------------------------------
// 这是 MPC/MPPI 滚动时域的核心操作：
//   上一帧控制序列: [u_0,   u_1,   u_2,  ..., u_{T-1}]
//   左移后:           [u_1,   u_2,   u_3,  ..., u_{T-1}]
//   最后一列填充:     u_{T-1}（重复最后一步，保持 horizon 不变）
//
// 效果：上一帧 t=1,...,T-1 的控制量在本帧 t=0,...,T-2 继续有效
//       仅第 T-1 步的控制量是新预测的（warm start 策略，减少冷启动震荡）
//
// 参数:
//   nominal : 上一帧保存的控制序列（2 × T 矩阵）
//   last_v, last_w : 当前实际速度（未使用，保留接口兼容性）
// ---------------------------------------------------------------------------
Eigen::Matrix2Xf MPPIController::generateShiftedControls(
    const Eigen::Ref<const Eigen::Matrix2Xf>& nominal,
    float /*last_v*/, float /*last_w*/) {
  Eigen::Matrix2Xf shifted = nominal;
  if (time_steps_ > 1) {
    // shifted.leftCols(T-1)  = nominal.rightCols(T-1)
    // 即：将第 1,...,T-1 列复制到第 0,...,T-2 列（整体左移）
    shifted.leftCols(time_steps_ - 1) = nominal.rightCols(time_steps_ - 1);
    // 最后第 T-1 列重复自身（保持 horizon 不变）
    shifted.col(time_steps_ - 1) = nominal.col(time_steps_ - 1);
  }
  return shifted;
}

void MPPIController::applyInputSaturation(float& v, float& w) const {
  v = rmp::common::math::clamp(
      v,
      static_cast<float>(config_.min_linear_velocity()),
      static_cast<float>(config_.max_linear_velocity()));
  w = rmp::common::math::clamp(
      w,
      -static_cast<float>(config_.max_angular_velocity()),
      static_cast<float>(config_.max_angular_velocity()));
}

Eigen::Matrix2Xf MPPIController::movingAverageFilter(
    const Eigen::Ref<const Eigen::Matrix2Xf>& controls,
    int window_size) const {
  Eigen::Matrix2Xf filtered = Eigen::Matrix2Xf::Zero(controls.rows(), controls.cols());
  if (controls.cols() == 0 || window_size <= 1) {
    filtered = controls;
    return filtered;
  }

  const int n_conv = (window_size + 1) / 2;
  for (int row = 0; row < controls.rows(); ++row) {
    for (int col = 0; col < controls.cols(); ++col) {
      const int begin = std::max(0, col - window_size / 2);
      const int end = std::min(col + window_size / 2 + 1, static_cast<int>(controls.cols()));

      float sum = 0.0f;
      for (int idx = begin; idx < end; ++idx) {
        sum += controls(row, idx);
      }

      float value = sum / static_cast<float>(end - begin);
      if (col == 0) {
        value *= static_cast<float>(window_size) / static_cast<float>(n_conv);
      } else if (col < n_conv) {
        value *= static_cast<float>(window_size) / static_cast<float>(col + n_conv);
      } else if (col >= controls.cols() - n_conv) {
        const int rev_i = static_cast<int>(controls.cols()) - 1 - col;
        value *= static_cast<float>(window_size) /
                 static_cast<float>(rev_i + n_conv - (window_size % 2));
      }
      filtered(row, col) = value;
    }
  }
  return filtered;
}

double MPPIController::computePathLength(
    const std::vector<geometry_msgs::PoseStamped>& path) const {
  if (path.size() < 2) {
    return 0.0;
  }

  double length = 0.0;
  for (size_t i = 1; i < path.size(); ++i) {
    length += std::hypot(
        path[i].pose.position.x - path[i - 1].pose.position.x,
        path[i].pose.position.y - path[i - 1].pose.position.y);
  }
  return length;
}

// ---------------------------------------------------------------------------
// runMppi: MPPI 算法核心实现（与 Python 版 mppi_pathtracking.py 逻辑对齐）
// ---------------------------------------------------------------------------
// 参数:
//   state     : 当前机器人状态 [px, py, theta]^T
//   goal_pt   : 前视目标点（保留接口兼容）
//   prune_plan: 剪枝后的全局路径
// 返回值: 最优控制序列的第一个控制量 [v; w]
//
// MPPI 算法流程（与 Python 完全一致）:
//   1. 时域滚动（左移上一帧控制序列作为 warm start）
//   2. 采样高斯噪声
//   3. 每条轨迹逐步仿真 + 累加代价
//   4. Softmax 权重
//   5. 加权累积噪声
//   6. 滑动平均滤波
//   7. u_new = u_old + w_epsilon
// ---------------------------------------------------------------------------
Eigen::Vector2f MPPIController::runMppi(
    const Eigen::Vector3f& state,
    const Eigen::Vector3f& goal_pt,
    const std::vector<geometry_msgs::PoseStamped>& prune_plan) {
  constexpr int SEARCH_IDX_LEN = 200;
  constexpr int FILTER_WINDOW = 10;

  // ============================= Stage 1: 时域滚动 =============================
  Eigen::Matrix2Xf shifted_controls = generateShiftedControls(control_sequence_, last_v_, last_w_);
  applySpeedConstraints(shifted_controls, last_v_, last_w_);

  // ============================= Stage 2: 采样高斯噪声 =============================
  if (static_cast<int>(noise_buffer_.size()) != batch_size_) {
    noise_buffer_.resize(batch_size_);
  }
  float v_std = static_cast<float>(mppi_config_.velocity_std());
  float w_std = static_cast<float>(mppi_config_.angular_std());
  for (int s = 0; s < batch_size_; ++s) {
    noise_buffer_[s].resize(2, time_steps_);
    for (int h = 0; h < time_steps_; ++h) {
      noise_buffer_[s](0, h) = v_std * dist_(gen_);
      noise_buffer_[s](1, h) = w_std * dist_(gen_);
    }
  }

  // ============================= Stage 3: 前向仿真 + 代价评估（每步逐步进行） =============================
  batch_.costs.setZero();

  // 噪声协方差矩阵求逆（对角矩阵）
  const float kVarEps = 1e-6f;
  float v_var_inv = 1.0f / std::max(v_std * v_std, kVarEps);
  float w_var_inv = 1.0f / std::max(w_std * w_std, kVarEps);
  float lambda = static_cast<float>(mppi_config_.lambda());
  if (lambda <= 1e-6f) {
    lambda = 1e-6f;
  }
  float param_alpha = static_cast<float>(mppi_config_.alpha());
  float gamma = lambda * (1.0f - param_alpha);

  int path_count = static_cast<int>(prune_plan.size());
  const double local_path_length = computePathLength(prune_plan);
  const double w_tracking = mppi_config_.weight_tracking();
  const double w_heading = mppi_config_.weight_heading();
  const double w_velocity = mppi_config_.weight_velocity();
  const double w_goal = mppi_config_.weight_goal();
  const double w_obstacle = mppi_config_.weight_obstacle();
  const double w_curvature = mppi_config_.weight_curvature();
  const double w_tpos = mppi_config_.terminal_position_cost();
  const double w_tang = mppi_config_.terminal_angle_cost();
  const bool near_goal = local_path_length < 0.5;

  for (int k = 0; k < batch_size_; ++k) {
    // 重置状态为当前机器人实际状态
    Eigen::Vector3f cur_state = state;
    float cur_v = last_v_;
    auto sampled = batch_.control(k);
    sampled = shifted_controls;

    // 叠加噪声后，对整条控制序列施加和 Nav2 一样的约束传播。
    sampled += noise_buffer_[k];
    applySpeedConstraints(sampled, last_v_, last_w_);

    int cur_path_idx = 0;
    float prev_yaw = cur_state(2);
    auto traj = batch_.pose(k);

    for (int t = 0; t < time_steps_; ++t) {
      const float vk = sampled(0, t);
      const float wk = sampled(1, t);

      // ----- 前向仿真（差速模型，保留工程控制接口） -----
      const float dt = motion_model_.model_dt_;
      if (std::fabs(wk) < 1e-6f) {
        cur_state(0) += vk * std::cos(cur_state(2)) * dt;
        cur_state(1) += vk * std::sin(cur_state(2)) * dt;
      } else {
        const float r = vk / wk;
        cur_state(0) += r * (std::sin(cur_state(2) + wk * dt) - std::sin(cur_state(2)));
        cur_state(1) += -r * (std::cos(cur_state(2) + wk * dt) - std::cos(cur_state(2)));
      }
      cur_state(2) = DiffDriveMotionModel::normalizeAngle(cur_state(2) + wk * dt);
      cur_v = vk;
      traj(0, t) = cur_state(0);
      traj(1, t) = cur_state(1);
      traj(2, t) = cur_state(2);

      // ----- Critic-style 代价累计（对齐 Nav2 path_follow/path_align/goal_angle 思路） -----
      if (path_count > 0) {
        PathPoint ref = getNearestWaypointOnPath(
            cur_state(0), cur_state(1), prune_plan, cur_path_idx, SEARCH_IDX_LEN, false);
        cur_path_idx = ref.idx;

        double norm_yaw = std::fmod(cur_state(2) + 2.0 * M_PI, 2.0 * M_PI);
        if (norm_yaw < 0.0) {
          norm_yaw += 2.0 * M_PI;
        }
        double yaw_diff = std::atan2(std::sin(norm_yaw - ref.theta),
                                     std::cos(norm_yaw - ref.theta));

        const double path_dx = static_cast<double>(cur_state(0) - ref.x);
        const double path_dy = static_cast<double>(cur_state(1) - ref.y);
        const double goal_dx = static_cast<double>(cur_state(0) - goal_pt[0]);
        const double goal_dy = static_cast<double>(cur_state(1) - goal_pt[1]);
        const double goal_heading_error = normalizeAngle(cur_state(2) - goal_pt[2]);

        double step_cost = 0.0;

        // PathFollowCritic: 终点/后续点要逼近前方路径
        step_cost += w_tracking * std::sqrt(path_dx * path_dx + path_dy * path_dy);

        // PathAlign / GoalAngleCritic: 远离目标时对齐路径，接近目标时对齐目标朝向
        if (near_goal) {
          step_cost += w_heading * std::fabs(goal_heading_error);
        } else {
          step_cost += w_heading * std::fabs(yaw_diff);
        }

        // Velocity preference: 维持前进速度，避免零速/倒退成为低代价解
        step_cost += w_velocity * (ref.v - cur_v > 0.0f ? (ref.v - cur_v) * (ref.v - cur_v) : 0.0);

        // Goal / PathFollow mix: 显式拉向前视点，而不是只盯最近点
        step_cost += w_goal * std::sqrt(goal_dx * goal_dx + goal_dy * goal_dy);

        // ----- 障碍物代价 -----
        double obs_cost = getObstacleCost(cur_state(0), cur_state(1));
        if (obs_cost > 0.0) {
          step_cost += w_obstacle * obs_cost;
        }

        // PreferForwardCritic: 对倒退加惩罚
        if (vk < 0.0f) {
          step_cost += w_velocity * 5.0 * (-vk) * model_dt_;
        }

        if (w_curvature > 0.0) {
          const float dtheta = normalizeAngle(cur_state(2) - prev_yaw);
          step_cost += w_curvature * static_cast<double>(dtheta * dtheta / (model_dt_ * model_dt_));
        }

        batch_.costs(k) += step_cost;
      }

      prev_yaw = cur_state(2);
    }

    // ----- 终端代价 -----
    if (path_count > 0) {
      PathPoint term_ref = getNearestWaypointOnPath(
          cur_state(0), cur_state(1), prune_plan, cur_path_idx, SEARCH_IDX_LEN, false);

      double norm_yaw = std::fmod(cur_state(2) + 2.0 * M_PI, 2.0 * M_PI);
      if (norm_yaw < 0.0) {
        norm_yaw += 2.0 * M_PI;
      }
      double yaw_diff = std::atan2(std::sin(norm_yaw - term_ref.theta),
                                   std::cos(norm_yaw - term_ref.theta));

      const double term_path_dx = static_cast<double>(cur_state(0) - term_ref.x);
      const double term_path_dy = static_cast<double>(cur_state(1) - term_ref.y);
      batch_.costs(k) += w_tpos * std::sqrt(term_path_dx * term_path_dx + term_path_dy * term_path_dy);
      batch_.costs(k) += w_tang * std::fabs(near_goal ? normalizeAngle(cur_state(2) - goal_pt[2]) : yaw_diff);

      const double terminal_goal_dx = static_cast<double>(cur_state(0) - goal_pt[0]);
      const double terminal_goal_dy = static_cast<double>(cur_state(1) - goal_pt[1]);
      const double terminal_goal_heading_error = normalizeAngle(cur_state(2) - goal_pt[2]);
      batch_.costs(k) += 2.0 * w_goal *
          std::sqrt(terminal_goal_dx * terminal_goal_dx + terminal_goal_dy * terminal_goal_dy);
      if (near_goal) {
        batch_.costs(k) += 1.5 * w_tang * std::fabs(terminal_goal_heading_error);
      }
    }

    // 控制平滑正则项：对齐 Nav2 updateControlSequence() 里的 gamma 项
    batch_.costs(k) += gamma * (
        static_cast<double>(((sampled.row(0) - shifted_controls.row(0)).array() *
                             shifted_controls.row(0).array()).sum()) * v_var_inv +
        static_cast<double>(((sampled.row(1) - shifted_controls.row(1)).array() *
                             shifted_controls.row(1).array()).sum()) * w_var_inv);
  }

  // ============================= Stage 4: Softmax 权重计算 =============================
  float rho = batch_.costs.minCoeff();
  float eta = 0.0f;
  for (int k = 0; k < batch_size_; ++k) {
    eta += std::exp(-(batch_.costs(k) - rho) / lambda);
  }
  Eigen::VectorXf weights(batch_size_);
  if (eta <= 1e-6f) {
    weights.setZero();
    if (batch_size_ > 0) {
      weights(0) = 1.0f;
    }
  } else {
    for (int k = 0; k < batch_size_; ++k) {
      weights(k) = std::exp(-(batch_.costs(k) - rho) / lambda) / eta;
    }
  }

  // ============================= Stage 5: 直接对 noised controls 做 softmax 加权 =============================
  Eigen::Matrix2Xf new_controls = Eigen::Matrix2Xf::Zero(2, time_steps_);
  for (int k = 0; k < batch_size_; ++k) {
    new_controls.noalias() += weights(k) * batch_.control(k);
  }

  // ============================= Stage 6: 滤波 + 约束 =============================
  new_controls = movingAverageFilter(new_controls, FILTER_WINDOW);
  applySpeedConstraints(new_controls, last_v_, last_w_);

  control_sequence_ = new_controls;
  return Eigen::Vector2f(control_sequence_(0, 0), control_sequence_(1, 0));
}

// ---------------------------------------------------------------------------
// applySpeedConstraints: 施加速度物理约束
// ---------------------------------------------------------------------------
// 约束分两层：
//   第 1 层（加速度约束）：限制每步控制量的变化量，防止电机响应不及
//     v[h] ∈ [v[h-1] + ax_min, v[h-1] + ax_max]
//     w[h] ∈ [w[h-1] - az_max,  w[h-1] + az_max]
//     其中 h=0 时用 last_v_ / last_w_ 作为上一时刻速度
//   第 2 层（绝对值约束）：限制控制量在物理可行范围内
//     v[h] ∈ [v_min, v_max]
//     w[h] ∈ [-w_max, w_max]
//
// 参数:
//   controls : 控制序列矩阵（2 × T，in-place 修改）
//   last_v   : 上一步实际执行的线速度（作为加速度约束的起点）
//   last_w   : 上一步实际执行的角速度
// ---------------------------------------------------------------------------
void MPPIController::applySpeedConstraints(
    Eigen::Ref<Eigen::Matrix2Xf> controls,
    float last_v, float last_w) {

  // 从配置读取约束参数
  float v_max = static_cast<float>(config_.max_linear_velocity());
  float v_min = static_cast<float>(config_.min_linear_velocity());
  float w_max = static_cast<float>(config_.max_angular_velocity());
  // 加速度约束乘以 dt 得到每步允许的速度变化量（Δv = a * dt）
  float ax_max = static_cast<float>(mppi_config_.max_linear_acceleration()) * model_dt_;
  float ax_min = static_cast<float>(mppi_config_.min_linear_acceleration()) * model_dt_;
  float az_max = static_cast<float>(mppi_config_.max_angular_acceleration()) * model_dt_;

  for (int h = 0; h < time_steps_; ++h) {
    // 确定当前步的"上一时刻"速度（h=0 用 last_v/last_w，h>0 用同一条轨迹的前一步）
    float v_prev = (h == 0) ? last_v : controls(0, h - 1);
    float w_prev = (h == 0) ? last_w : controls(1, h - 1);

    // 第 1 层：加速度约束（基于相对变化）
    // 注意 ax_min 通常为负值（允许减速），ax_max 通常为正值（允许加速）
    // clamp(value, min, max) 将 value 限制在 [min, max] 区间内
    controls(0, h) = rmp::common::math::clamp(controls(0, h), v_prev + ax_min, v_prev + ax_max);
    controls(1, h) = rmp::common::math::clamp(controls(1, h), w_prev - az_max, w_prev + az_max);

    // 第 2 层：绝对值约束（基于物理极限）
    controls(0, h) = rmp::common::math::clamp(controls(0, h), v_min, v_max);
    controls(1, h) = rmp::common::math::clamp(controls(1, h), -w_max, w_max);
  }
}

// ---------------------------------------------------------------------------
// getNearestWaypointOnPath: 增量搜索参考路径上距离指定点最近的路径点
// ---------------------------------------------------------------------------
// 采用"只进不退"的贪心搜索策略：
//   以 start_idx 为起点，仅在 [start_idx, start_idx + search_len) 范围内搜索
//   保证索引单调递增（不会绕回已走过的路径点），适合路径跟踪场景
//
// 参数:
//   x, y       : 待查询的世界坐标位置
//   path       : 参考路径（PoseStamped 数组）
//   start_idx  : 搜索起点索引（传入上一轮的最近点索引）
//   search_len : 搜索范围（点数）
//   update_idx : 是否更新内部缓存的最近点索引
// 返回值: PathPoint 结构体，包含该最近路径点的 x, y, theta, v
// ---------------------------------------------------------------------------
MPPIController::PathPoint MPPIController::getNearestWaypointOnPath(
    float x, float y,
    const std::vector<geometry_msgs::PoseStamped>& path,
    int start_idx, int search_len, bool update_idx) {

  PathPoint result;
  result.idx = 0;
  result.x = 0.0f;
  result.y = 0.0f;
  result.theta = 0.0f;
  result.v = 0.0f;

  int path_count = static_cast<int>(path.size());
  if (path_count == 0) return result;

  int clamped_start_idx = std::max(0, std::min(start_idx, path_count - 1));
  double min_dist = std::numeric_limits<double>::max();
  int nearest_idx = clamped_start_idx;

  int search_end = (search_len < 0) ? path_count : std::min(clamped_start_idx + search_len, path_count);
  for (int i = clamped_start_idx; i < search_end; ++i) {
    double dd = std::hypot(x - path[i].pose.position.x,
                           y - path[i].pose.position.y);
    if (dd < min_dist) {
      min_dist = dd;
      nearest_idx = i;
    }
  }

  result.idx = nearest_idx;
  result.x = static_cast<float>(path[nearest_idx].pose.position.x);
  result.y = static_cast<float>(path[nearest_idx].pose.position.y);
  result.theta = static_cast<float>(tf2::getYaw(path[nearest_idx].pose.orientation));
  result.v = (nearest_idx >= path_count - 1)
      ? 0.0f
      : static_cast<float>(config_.max_linear_velocity());

  if (update_idx) {
    nearest_waypoint_idx_ = nearest_idx;
  }

  return result;
}

// ---------------------------------------------------------------------------
// getObstacleCost: 查询代价地图，返回单个点的障碍物代价
// ---------------------------------------------------------------------------
// 参数:
//   x, y : 世界坐标系下的位置（单位：m）
// 返回值: 标量代价（0=自由，>0=有障碍）
//
// 代价地图栅格类型与返回值对应关系：
//   cost = 0   (FREE)       → return 0.0        （完全自由，无惩罚）
//   cost ∈ [128, 252]       → 未知区域，返回 50  （保守估计，适度惩罚）
//   cost ∈ [253, 252]       → 膨胀障碍，
//                              返回 100 * factor²（距离膨胀边界越近惩罚越大）
//   cost = 254 (LETHAL)     → return 1e4         （致命障碍，极大惩罚）
//   地图范围外               → return 1000.0     （超出地图边界，次高惩罚）
// ---------------------------------------------------------------------------
double MPPIController::getObstacleCost(float x, float y) {
  unsigned int mx, my;
  // 世界坐标 → 栅格坐标转换（若点在地图外，worldToMap 返回 false）
  if (!costmap_ros_->getCostmap()->worldToMap(x, y, mx, my)) {
    return 1000.0;  // 地图外 = 高代价（防止机器人走出地图）
  }

  // 查询该栅格的代价值（0~255，含义见上）
  unsigned char cost = costmap_ros_->getCostmap()->getCost(mx, my);

  // 致命障碍（障碍物中心或非常靠近）
  if (cost >= costmap_2d::LETHAL_OBSTACLE) {
    return 1e4;
  }
  // 膨胀层障碍（机器人中心安全，膨胀边缘有风险）
  if (cost >= costmap_2d::INSCRIBED_INFLATED_OBSTACLE) {
    // factor 表示在膨胀障碍区域内的严重程度（0~1）
    // factor = 0: 刚好在膨胀边界附近，factor = 1: 接近实际障碍
    double factor = static_cast<double>(cost - costmap_2d::INSCRIBED_INFLATED_OBSTACLE) /
                    static_cast<double>(costmap_2d::LETHAL_OBSTACLE -
                                        costmap_2d::INSCRIBED_INFLATED_OBSTACLE);
    return 100.0 * factor * factor;   // 二次惩罚：越靠近实际障碍，代价增长越快
  }
  // 未知区域（代价地图无数据，可能有障碍）
  if (cost >= costmap_2d::NO_INFORMATION) {
    return 50.0;
  }
  // 自由空间
  return 0.0;
}

}  // namespace rmp::controller
