/**
 * *********************************************************
 *
 * @file: pid_controller.cpp
 * @brief: Contains the Proportional-Integral-Derivative (PID) controller local controller
 * class
 * @author: Yang Haodong, Guo Zhanyu
 * @date: 2024-01-20
 * @version: 1.2
 *
 * Copyright (c) 2024, Yang Haodong, Guo Zhanyu.
 * All rights reserved.
 *
 * --------------------------------------------------------
 *
 * ********************************************************
 */
#include <pluginlib/class_list_macros.h>

#include "common/util/log.h"
#include "common/util/visualizer.h"
#include "common/math/math_helper.h"
#include "common/geometry/angles.h"
#include "common/geometry/point.h"
#include "controller/pid_controller.h"

// 插件库宏：将 PIDController 类注册为 nav_core::BaseLocalPlanner 插件，
// 使其可通过 pluginlib 在 ROS 中动态加载
PLUGINLIB_EXPORT_CLASS(rmp::controller::PIDController, nav_core::BaseLocalPlanner)

using namespace rmp::common::math;
using namespace rmp::common::geometry;

namespace rmp::controller {
/**
 * @brief Construct a new PIDController object
 *        无参构造函数，使用初始化列表将各成员变量初始化为安全默认值
 */
PIDController::PIDController() : initialized_(false), goal_reached_(false), tf_(nullptr) {
}

/**
 * @brief Construct a new PIDController object
 *        带参构造函数，直接调用 initialize 完成初始化
 * @param name          实例名称，用于 ROS 参数服务器命名空间
 * @param tf            指向 tf2 缓冲区的指针，用于坐标系变换
 * @param costmap_ros   指向代价地图的指针，用于获取障碍物信息
 */
PIDController::PIDController(std::string name, tf2_ros::Buffer* tf,
                             costmap_2d::Costmap2DROS* costmap_ros)
  : PIDController() {
  initialize(name, tf, costmap_ros);
}

/**
 * @brief Destroy the PIDController object
 *        析构函数，此处无需显式释放资源（使用智能指针和 ROS 自动管理）
 */
PIDController::~PIDController() {
}

/**
 * @brief Initialization of the local planner
 *        局部规划器的初始化函数，仅在首次调用时执行实际初始化逻辑
 * @param name          实例名称，用于构建私有节点句柄的命名空间
 * @param tf            指向 tf2 缓冲区的指针，存储坐标系变换关系
 * @param costmap_ros   指向代价地图的指针，提供障碍物和可通行区域信息
 */
void PIDController::initialize(std::string name, tf2_ros::Buffer* tf,
                               costmap_2d::Costmap2DROS* costmap_ros) {
  if (!initialized_) {
    // 标记为已初始化，防止重复初始化
    initialized_ = true;
    tf_ = tf;
    costmap_ros_ = costmap_ros;

    // 创建私有节点句柄，参数将以 ~/<name>/<param_name> 的形式从参数服务器读取
    ros::NodeHandle nh = ros::NodeHandle("~/" + name);
    // 从全局配置中加载 PID 控制器的参数（PID 增益、前向模式等）
    pid_config_ = config_.pid_controller();

    // 初始化 PID 控制中的积分项和上一次误差为零，
    // 避免在新规划开始时使用旧值导致控制震荡
    e_v_ = i_v_ = 0.0;
    e_w_ = i_w_ = 0.0;

    // 创建 ROS 发布者，用于可视化调试：
    // 发布前瞻点标记（红色小球），便于 rviz 中观察控制器追踪目标
    target_pt_pub_ = nh.advertise<visualization_msgs::Marker>("/target_point", 1);
    // 发布机器人当前位姿，用于可视化追踪
    current_pose_pub_ = nh.advertise<geometry_msgs::PoseStamped>("/current_pose", 10);

    // 根据配置决定运行模式并打印初始化信息
    std::string model_type =
        pid_config_.model_based_mode() ? "Model-based" : "Model-free";
    R_INFO << model_type + " PID Controller initialized!";
  } else {
    R_WARN << "PID Controller has already been initialized.";
  }
}

/**
 * @brief Set the plan that the controller is following
 *        设置全局路径规划器给出的路径，当接收到新目标时重置积分项
 * @param orig_global_plan 全局规划器生成的路径（由 PoseStamped 序列组成）
 * @return true 如果路径设置成功，false 如果未初始化
 */
bool PIDController::setPlan(
    const std::vector<geometry_msgs::PoseStamped>& orig_global_plan) {
  if (!initialized_) {
    R_ERROR << "This planner has not been initialized, please call initialize() before "
              "using this planner";
    return false;
  }

  R_INFO << "Got new plan";

  // 用新路径完全替换旧路径
  global_plan_.clear();
  global_plan_ = orig_global_plan;

  // 检测是否为新目标点（与当前目标位置不同），若是则重置状态
  if (goal_x_ != global_plan_.back().pose.position.x ||
      goal_y_ != global_plan_.back().pose.position.y) {
    // 更新目标位置的 (x, y) 和朝向角
    goal_x_ = global_plan_.back().pose.position.x;
    goal_y_ = global_plan_.back().pose.position.y;
    goal_theta_ = getYawAngle(global_plan_.back());
    goal_reached_ = false;

    // 关键：切换目标时清除 PID 积分累积，避免旧目标产生的积分余项干扰新目标的控制
    e_v_ = i_v_ = 0.0;
    e_w_ = i_w_ = 0.0;
  }

  return true;
}

/**
 * @brief Check if the goal pose has been achieved
 *        判断机器人是否已到达目标，通过 goal_reached_ 标志确定
 * @return true 如果目标已到达，false 否则
 */
bool PIDController::isGoalReached() {
  if (!initialized_) {
    R_ERROR << "PID Controller has not been initialized";
    return false;
  }

  if (goal_reached_) {
    R_INFO << "GOAL Reached!";
    return true;
  }
  return false;
}

/**
 * @brief Given the current position, orientation, and velocity of the robot, compute the
 * velocity commands
 *        核心函数！每周期被调用，根据当前状态计算下一时刻的速度命令 (v, w)
 * @param cmd_vel 输出参数，填充线速度 (linear.x) 和角速度 (angular.z)
 * @return true 始终返回 true（本实现不主动报告失败）
 */
bool PIDController::computeVelocityCommands(geometry_msgs::Twist& cmd_vel) {
  if (!initialized_) {
    R_ERROR << "PID Controller has not been initialized";
    return false;
  }

  // ===== 第1步：获取机器人当前运动状态 =====
  // 从 odometry helper 获取机器人当前的线速度和角速度（相对于 odom 坐标系）
  nav_msgs::Odometry base_odom;
  odom_helper_->getOdom(base_odom);

  // ===== 第2步：获取机器人在地图坐标系中的位姿 =====
  // costmap_ros_->getRobotPose 返回的位姿是在 odom 坐标系下的，
  // 需要通过 tf 变换到全局地图坐标系（通常是 map 或 odom）
  geometry_msgs::PoseStamped robot_pose_odom, robot_pose_map;
  costmap_ros_->getRobotPose(robot_pose_odom);
  transformPose(tf_, config_.map_frame(), robot_pose_odom, robot_pose_map);

  // ===== 第3步：裁剪全局路径 =====
  // 将已经过机器人位置之前的路径点移除，减少后续计算量
  std::vector<geometry_msgs::PoseStamped> prune_plan = prune(robot_pose_odom);

  // ===== 第4步：计算前瞻距离 (lookahead distance) =====
  // 前瞻距离与当前速度成正比，速度越快则前瞻越远，以增强高速时的稳定性
  // L 被限制在 [min_lookahead_dist, max_lookahead_dist] 范围内
  double vt = std::hypot(base_odom.twist.twist.linear.x, base_odom.twist.twist.linear.y);
  double wt = base_odom.twist.twist.angular.z;
  double L = clamp(std::fabs(vt) * pid_config_.lookahead_time(),
                   pid_config_.min_lookahead_dist(), pid_config_.max_lookahead_dist());

  // ===== 第5步：在路径上找到前瞻点 =====
  // 前瞻点是路径上距离机器人恰好为 L 的那个点，控制器将追踪此点而非终点
  // 这样可以在高速时产生平滑的曲线路径，而非急转弯
  double kappa;
  Point3d lookahead_pt;
  getLookAheadPoint(L, robot_pose_map, prune_plan, &lookahead_pt, &kappa);

  // ===== 第6步：获取机器人当前朝向角 [-pi, pi] =====
  double theta = tf2::getYaw(robot_pose_map.pose.orientation);

  // ===== 第7步：判断是否已进入目标点邻域 =====
  // 若位置已达到目标点邻域，则进入朝向调整阶段，不再使用 PID 主控制
  if (shouldRotateToGoal(robot_pose_map, global_plan_.back())) {
    // 计算当前朝向与目标朝向之间的角度差，并归一化到 [-pi, pi]
    double e_theta = normalizeAngle(goal_theta_ - theta);

    // 若角度差也足够小，则认为完全到达，停止所有运动
    if (!shouldRotateToPath(std::fabs(e_theta))) {
      cmd_vel.linear.x = 0.0;
      cmd_vel.angular.z = 0.0;
      goal_reached_ = true;  // 标记目标已到达
    }
    // 角度差仍较大，仅做原地旋转修正朝向
    else {
      cmd_vel.linear.x = 0.0;
      // angularRegularization 确保角速度不超限且平滑
      cmd_vel.angular.z = angularRegularization(wt, e_theta / control_dt_);
    }
  }
  // ===== 第8步：位置尚未到达，执行 PID 控制 =====
  else {
    // 构建当前状态向量 s = [x, y, theta]
    Eigen::Vector3d s(robot_pose_map.pose.position.x, robot_pose_map.pose.position.y,
                      theta);
    // 构建期望状态向量 s_d = [前望点x, 前望点y, 前望点朝向]
    Eigen::Vector3d s_d(lookahead_pt.x(), lookahead_pt.y(),
                        lookahead_pt.theta());
    // 当前参考输入（上一周期的实际速度，作为 PID 控制的基础）
    Eigen::Vector2d u_r(vt, wt);

    // 根据配置选择无模型 PID 或基于模型的 PID 控制器
    Eigen::Vector2d u = pid_config_.model_based_mode() ?
                            _modelBasedPIDControl(s, s_d, u_r) :
                            _modelFreePIDControl(s, s_d, u_r);

    // 对输出速度进行限幅和规则化，确保不超过机器人的物理限制
    cmd_vel.linear.x = linearRegularization(vt, u[0]);
    cmd_vel.angular.z = angularRegularization(wt, u[1]);
  }

  // ===== 第9步：可视化发布（便于调试） =====
  const auto& visualizer = rmp::common::util::VisualizerPtr::Instance();

  // 发布前瞻点位置（红色小球），在 rviz 中显示追踪效果
  Points3d points;
  points.emplace_back(std::move(lookahead_pt));
  visualizer->publishPoints(points, target_pt_pub_, "map", "lookahead",
                            rmp::common::util::Visualizer::RED, 0.3);

  // 发布机器人当前位姿，便于观察定位漂移
  current_pose_pub_.publish(robot_pose_map);

  return true;
}

/**
 * @brief Execute model-free PID control process
 *        无模型 PID 控制：不依赖机器人运动学模型，直接基于位置误差计算速度增量
 *        通过比例 (P) 消除当前误差、积分 (I) 消除稳态误差、微分 (D) 抑制震荡
 * @param s   当前状态 [x, y, theta]
 * @param s_d 期望状态（来自前瞻点）[x_d, y_d, theta_d]
 * @param u_r 参考输入（当前实际线速度和角速度）[v_r, w_r]
 * @return u  速度命令输出 [v_cmd, w_cmd]
 */
Eigen::Vector2d PIDController::_modelFreePIDControl(Eigen::Vector3d s,
                                                    Eigen::Vector3d s_d,
                                                    Eigen::Vector2d u_r) {
  Eigen::Vector2d u;
  // ===== 第1步：计算状态误差向量 =====
  Eigen::Vector3d e = s_d - s;

  double e_x = e[0];     // 位置误差 x 分量
  double e_y = e[1];     // 位置误差 y 分量
  double e_theta = e[2]; // 朝向误差

  // ===== 第2步：将位置误差转换为期望的线速度和角速度 =====
  // 假设在 control_dt_ 时间内到达目标点，从而计算出所需的速度
  double v_d = std::hypot(e_x, e_y) / control_dt_;  // 期望线速度
  double w_d = e_theta / control_dt_;              // 期望角速度

  // ===== 第3步：对期望速度进行限幅 =====
  if (std::fabs(v_d) > config_.max_linear_velocity()) {
    v_d = std::copysign(config_.max_linear_velocity(), v_d);
  }
  if (std::fabs(w_d) > config_.max_angular_velocity()) {
    w_d = std::copysign(config_.max_angular_velocity(), w_d);
  }

  // ===== 第4步：计算速度跟踪误差（期望速度与实际速度之差）=====
  double e_v = v_d - u_r[0];  // 线速度误差
  double e_w = w_d - u_r[1];  // 角速度误差

  // ===== 第5步：计算积分项（累积误差）=====
  // 积分项用于消除稳态误差，但需配合抗积分饱和机制以避免超调
  i_v_ += e_v * control_dt_;  // 线速度误差积分
  i_w_ += e_w * control_dt_;  // 角速度误差积分

  // ===== 第6步：计算微分项（误差变化率）=====
  // 微分项预测误差的未来趋势，提供阻尼效果，抑制超调和震荡
  double d_v = (e_v - e_v_) / control_dt_;  // 线速度误差微分
  double d_w = (e_w - e_w_) / control_dt_;  // 角速度误差微分

  // 保存当前误差供下一周期计算微分
  e_v_ = e_v;
  e_w_ = e_w;

  // ===== 第7步：PID 公式计算速度增量 =====
  // u_inc = Kp * e + Ki * integral(e) + Kd * d(e)/dt
  double v_inc = pid_config_.p_linear_velocity() * e_v +
                 pid_config_.i_linear_velocity() * i_v_ +
                 pid_config_.d_linear_velocity() * d_v;
  double w_inc = pid_config_.p_angular_velocity() * e_w +
                 pid_config_.i_angular_velocity() * i_w_ +
                 pid_config_.d_angular_velocity() * d_w;

  // ===== 第8步：对速度增量进行限幅，防止单步变化过大 =====
  if (std::fabs(v_inc) > config_.max_linear_velocity_increment()) {
    v_inc = std::copysign(config_.max_linear_velocity_increment(), v_inc);
  }
  if (std::fabs(w_inc) > config_.max_angular_velocity_increment()) {
    w_inc = std::copysign(config_.max_angular_velocity_increment(), w_inc);
  }

  // ===== 第9步：计算最终命令速度 =====
  // 命令速度 = 参考速度 + PID 增量
  double v_cmd = u_r[0] + v_inc;
  // 对线速度做硬限幅，超过最大值则截断，低于最小值（防止静止摩擦）则取最小值
  if (std::fabs(v_cmd) > config_.max_linear_velocity()) {
    v_cmd = std::copysign(config_.max_linear_velocity(), v_cmd);
  } else if (std::fabs(v_cmd) < config_.min_linear_velocity()) {
    v_cmd = std::copysign(config_.min_linear_velocity(), v_cmd);
  }

  // 同理对角速度进行限幅
  double w_cmd = u_r[1] + w_inc;
  if (std::fabs(w_cmd) > config_.max_angular_velocity()) {
    w_cmd = std::copysign(config_.max_angular_velocity(), w_cmd);
  } else if (std::fabs(w_cmd) < config_.min_angular_velocity()) {
    w_cmd = std::copysign(config_.min_angular_velocity(), w_cmd);
  }

  u[0] = v_cmd;
  u[1] = w_cmd;

  return u;
}

/**
 * @brief Execute model-based PID control process
 *        基于模型的 PID 控制：利用机器人运动学模型的逆矩阵 R_inv 将误差直接
 *        映射为控制输入，适用于差速驱动等运动学模型已知的机器人
 * @param s   当前状态 [x, y, theta]
 * @param s_d 期望状态（来自前瞻点）[x_d, y_d, theta_d]
 * @param u_r 参考输入（当前实际速度），此模式中实际未使用
 * @return u  速度命令输出 [v_cmd, w_cmd]
 */
Eigen::Vector2d PIDController::_modelBasedPIDControl(Eigen::Vector3d s,
                                                     Eigen::Vector3d s_d,
                                                     Eigen::Vector2d u_r) {
  Eigen::Vector2d u;
  // 计算状态误差
  Eigen::Vector3d e(s_d - s);

  // ===== 第1步：计算误差的线性变化率 =====
  // sx_dot 为机器人坐标系下误差的变化率，k_feedback 为反馈增益
  Eigen::Vector2d sx_dot(pid_config_.k_feedback() * e[0],
                         pid_config_.k_feedback() * e[1]);

  // ===== 第2步：构建运动学模型的逆矩阵 R_inv =====
  // 对于差速驱动机器人，运动学模型为：
  //   v = v_x * cos(theta) + v_y * sin(theta)
  //   w = (-v_x * sin(theta) + v_y * cos(theta)) / l
  // 其中 l 是机器人中心到前轴的距离
  // 逆矩阵 R_inv 将世界坐标系下的速度 [v_x, v_y] 变换为机器人控制量 [v, w]
  Eigen::Matrix2d R_inv;
  R_inv << std::cos(s[2]), sin(s[2]),
      -std::sin(s[2]) / pid_config_.dist_from_center_to_front_edge(),
      std::cos(s[2]) / pid_config_.dist_from_center_to_front_edge();
  u = R_inv * sx_dot;

  return u;
}
}  // namespace rmp
