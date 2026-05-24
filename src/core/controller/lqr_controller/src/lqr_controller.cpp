/**
 * *********************************************************
 *
 * @file: lqr_controller.cpp
 * @brief: Contains the linear quadratic regulator (LQR) local controller class
 *         包含线性二次调节器(LQR)局部控制器类
 * @author: Yang Haodong
 * @date: 2024-01-12
 * @version: 1.0
 *
 * Copyright (c) 2024, Yang Haodong.
 * All rights reserved.
 *
 * --------------------------------------------------------
 *
 * LQR控制器原理：
 * LQR (Linear Quadratic Regulator) 是一种最优控制方法，通过求解Riccati方程
 * 得到最优反馈增益矩阵K，使系统状态快速且平稳地跟踪参考轨迹。
 * 目标是最小化状态误差和控制能量的加权和。
 *
 * ********************************************************
 */
#include "common/util/log.h"
#include "common/util/visualizer.h"
#include "common/math/math_helper.h"
#include "common/geometry/angles.h"
#include "controller/lqr_controller.h"

// ROS插件lib宏：将此类导出为nav_core::BaseLocalPlanner插件
// 这使得LQR控制器可以通过pluginlib在ROS中动态加载
#include <pluginlib/class_list_macros.h>
PLUGINLIB_EXPORT_CLASS(rmp::controller::LQRController, nav_core::BaseLocalPlanner)

// 使用命名空间，方便后续代码编写
// rmp::common::math 包含数学工具函数
using namespace rmp::common::math;
// rmp::common::geometry 包含角度处理工具
using namespace rmp::common::geometry;

namespace rmp::controller {
/**
 * @brief Construct a new LQR controller object
 *        默认构造函数，初始化所有成员变量为默认值
 *        - initialized_: false，表示控制器尚未初始化
 *        - goal_reached_: false，表示尚未到达目标点
 *        - tf_: nullptr，变换监听器指针初始化为空
 */
LQRController::LQRController() : initialized_(false), goal_reached_(false), tf_(nullptr) {
}

/**
 * @brief Construct a new LQR controller object
 *        带参数构造函数，允许在构造时直接初始化
 * @param name        控制器名称，用于命名空间和参数服务器
 * @param tf          变换监听器指针，用于坐标系转换
 * @param costmap_ros 代价地图ROS接口指针，用于获取障碍物信息
 */
LQRController::LQRController(std::string name, tf2_ros::Buffer* tf,
                             costmap_2d::Costmap2DROS* costmap_ros)
  : LQRController() {  // 调用默认构造函数初始化成员
  initialize(name, tf, costmap_ros);  // 执行实际的初始化操作
}

/**
 * @brief Destroy the LQR controller object
 *        析构函数，目前为空，因为没有需要手动释放的资源
 *        tf_和costmap_ros_由外部管理，不需要在此释放
 */
LQRController::~LQRController() {
}

/**
 * @brief Initialization of the local planner
 *        局部规划器的初始化函数，负责设置控制器所需的所有参数和资源
 * @param name        控制器实例的名称，用于创建私有的节点句柄和参数命名空间
 * @param tf          指向变换监听器的指针，用于在不同坐标系之间进行转换
 * @param costmap_ros 指向代价地图ROS接口的指针，用于获取环境障碍物信息
 */
void LQRController::initialize(std::string name, tf2_ros::Buffer* tf,
                               costmap_2d::Costmap2DROS* costmap_ros) {
  if (!initialized_) {  // 防止重复初始化
    initialized_ = true;  // 标记为已初始化
    tf_ = tf;  // 保存变换监听器指针
    costmap_ros_ = costmap_ros;  // 保存代价地图接口指针

    // 创建私有节点句柄，参数将放在 ~/<name>/ 命名空间下
    ros::NodeHandle nh = ros::NodeHandle("~/" + name);
    
    // 从配置文件中加载LQR控制器的参数
    lqr_config_ = config_.lqr_controller();

    // 构建状态误差权重矩阵Q，用于惩罚跟踪误差
    // Q矩阵为3x3对角矩阵，对应状态[x, y, theta]三个自由度
    // Q_(i,i)值越大，对应状态的跟踪精度要求越高
    Q_ = Eigen::Matrix3d::Zero();
    Q_(0, 0) = lqr_config_.q_matrix_x();   // x方向位置误差权重
    Q_(1, 1) = lqr_config_.q_matrix_y();   // y方向位置误差权重
    Q_(2, 2) = lqr_config_.q_matrix_theta();  // 角度误差权重

    // 构建控制输入权重矩阵R，用于惩罚控制能量消耗
    // R矩阵为2x2对角矩阵，对应控制输入[v, w]（线速度和角速度）
    // R_(i,i)值越大，系统越倾向于使用较小的控制输入
    R_ = Eigen::Matrix2d::Zero();
    R_(0, 0) = lqr_config_.r_matrix_v();    // 线速度控制权重
    R_(1, 1) = lqr_config_.r_matrix_w();    // 角速度控制权重

    // 创建可视化发布者，用于调试和监控
    target_pt_pub_ = nh.advertise<visualization_msgs::Marker>("/target_point", 1);  // 前视点发布者
    current_pose_pub_ = nh.advertise<geometry_msgs::PoseStamped>("/current_pose", 10);  // 机器人位姿发布者

    R_INFO << "LQR controller initialized!";  // 输出初始化成功日志
  } else {
    // 如果已经初始化过，输出警告信息，防止重复初始化
    R_WARN << "LQR controller has already been initialized.";
  }
}

/**
 * @brief Set the plan that the controller is following
 *        设置控制器要跟随的全局路径
 *        当全局规划器生成新路径时会调用此函数
 * @param orig_global_plan 全局规划器生成的路径点序列
 * @return true 如果计划更新成功，false 如果规划器未初始化
 */
bool LQRController::setPlan(
    const std::vector<geometry_msgs::PoseStamped>& orig_global_plan) {
  if (!initialized_) {  // 检查控制器是否已初始化
    R_ERROR << "This planner has not been initialized, please call initialize() before "
               "using this planner";
    return false;
  }

  R_INFO << "Got new plan";  // 记录收到新计划

  // 清空旧路径并保存新路径
  // 路径由一系列PoseStamped组成，每个包含位置(x,y,z)和方向(四元数)
  global_plan_.clear();
  global_plan_ = orig_global_plan;

  // 检查目标点是否发生变化，如果变化则重置相关参数
  // global_plan_.back() 获取路径的最后一个点，即目标点
  if (goal_x_ != global_plan_.back().pose.position.x ||
      goal_y_ != global_plan_.back().pose.position.y) {
    // 更新目标位置
    goal_x_ = global_plan_.back().pose.position.x;
    goal_y_ = global_plan_.back().pose.position.y;
    // 从目标位姿中提取偏航角（绕Z轴旋转角度）
    goal_theta_ = getYawAngle(global_plan_.back());
    // 重置目标到达标志，允许重新检测目标到达
    goal_reached_ = false;
  }

  return true;
}

/**
 * @brief Check if the goal pose has been achieved
 *        检查机器人是否已到达目标位置
 *        目标到达的判定由computeVelocityCommands函数中的goal_reached_标志决定
 * @return true 如果目标已到达，false 如果未到达或控制器未初始化
 */
bool LQRController::isGoalReached() {
  if (!initialized_) {  // 检查控制器是否已初始化
    R_ERROR << "LQR controller has not been initialized";
    return false;
  }

  if (goal_reached_) {  // 如果goal_reached_标志为true，说明已到达目标
    R_INFO << "GOAL Reached!";  // 输出到达目标日志
    return true;
  }
  return false;  // 尚未到达目标
}

/**
 * @brief Given the current position, orientation, and velocity of the robot, compute the
 *        velocity commands
 *        根据机器人当前的位置、姿态和速度计算速度指令
 *        这是控制器的核心函数，每隔控制周期被调用一次
 * @param cmd_vel 将填充速度命令，包括线速度(cmd_vel.linear.x)和角速度(cmd_vel.angular.z)
 * @return true 如果计算成功，false 如果控制器未初始化
 */
bool LQRController::computeVelocityCommands(geometry_msgs::Twist& cmd_vel) {
  if (!initialized_) {  // 检查控制器是否已初始化
    R_ERROR << "LQR controller has not been initialized";
    return false;
  }

  // -------------------- 获取机器人当前状态 --------------------
  
  // 从里程计获取机器人的当前速度（在线速度坐标系下，即机器人本体坐标系）
  // base_odom.twist.twist.linear.x 为前进/后退线速度
  // base_odom.twist.twist.angular.z 为转向角速度
  nav_msgs::Odometry base_odom;
  odom_helper_->getOdom(base_odom);

  // 获取机器人在里程计坐标系中的位置
  geometry_msgs::PoseStamped robot_pose_odom, robot_pose_map;
  costmap_ros_->getRobotPose(robot_pose_odom);
  
  // 将机器人位姿转换到地图坐标系（与全局路径一致的坐标系）
  transformPose(tf_, config_.map_frame(), robot_pose_odom, robot_pose_map);

  // -------------------- 前视点计算 --------------------
  
  // 将全局路径转换到机器人坐标系下，并裁剪已走过的部分
  // prune_plan是裁剪后的路径，只包含机器人前方的路径点
  std::vector<geometry_msgs::PoseStamped> prune_plan = prune(robot_pose_map);

  // 计算当前线速度的欧几里得范数（实际速度大小）
  double vt = std::hypot(base_odom.twist.twist.linear.x, base_odom.twist.twist.linear.y);
  // 获取当前角速度
  double wt = base_odom.twist.twist.angular.z;
  
  // 计算前视距离L（前视时间 × 当前线速度）
  // 前视时间是一个重要参数：值越大，轨迹越平滑但响应越慢；值越小，响应越快但可能不稳定
  // 使用clamp函数将前视距离限制在[最小值, 最大值]范围内
  double L = clamp(std::fabs(vt) * lqr_config_.lookahead_time(),
                   lqr_config_.min_lookahead_dist(), lqr_config_.max_lookahead_dist());

  // -------------------- 获取前视点 --------------------
  
  // 在路径上找到距离为L的前视点
  // lookahead_pt: 前视点的位置(x,y)和切向角theta
  // kappa: 前视点处的路径曲率，用于计算参考角速度
  double kappa;
  Point3d lookahead_pt;
  getLookAheadPoint(L, robot_pose_map, prune_plan, &lookahead_pt, &kappa);

  // -------------------- 判断控制模式 --------------------
  
  // 从机器人位姿中提取当前偏航角（航向角），范围[-π, π]
  double theta = tf2::getYaw(robot_pose_map.pose.orientation);

  // -------------------- 计算速度命令 --------------------
  
  // 模式1：接近目标点，需要先旋转到目标方向
  if (shouldRotateToGoal(robot_pose_map, global_plan_.back())) {
    // 计算朝向误差：当前朝向与目标朝向的差值
    double e_theta = normalizeAngle(goal_theta_ - theta);

    // 姿态已到达目标方向（误差小于阈值）
    if (!shouldRotateToPath(std::fabs(e_theta))) {
      // 停止运动，标记目标已到达
      cmd_vel.linear.x = 0.0;   // 线速度置零
      cmd_vel.angular.z = 0.0;  // 角速度置零
      goal_reached_ = true;     // 设置目标到达标志
    }
    // 姿态未到达，继续旋转
    else {
      cmd_vel.linear.x = 0.0;  // 保持静止，仅旋转
      // 计算角速度：使用angularRegularization确保角速度在合理范围内
      // e_theta / control_dt_ 是期望角速度
      cmd_vel.angular.z = angularRegularization(wt, e_theta / control_dt_);
    }
  }
  // 模式2：正常跟踪路径，使用LQR控制器计算速度
  else {
    // 构建当前状态向量 s = [x, y, theta]
    Eigen::Vector3d s(robot_pose_map.pose.position.x, robot_pose_map.pose.position.y,
                      theta);
    // 构建期望状态向量 s_d（期望前视点的状态）
    Eigen::Vector3d s_d(lookahead_pt.x(), lookahead_pt.y(),
                        lookahead_pt.theta());
    // 构建参考控制输入 u_r = [v, ω]
    // v: 线速度直接使用当前速度
    // ω = v * κ: 根据曲率计算的参考角速度
    Eigen::Vector2d u_r(vt, vt * kappa);
    
    // 调用LQR控制算法，计算最优控制量
    Eigen::Vector2d u = _lqrControl(s, s_d, u_r);

    // 对线速度进行正则化，防止突变
    cmd_vel.linear.x = linearRegularization(vt, u[0]);
    // 对角速度进行正则化，防止突变
    cmd_vel.angular.z = angularRegularization(wt, u[1]);
  }

  // -------------------- 可视化 --------------------
  
  // 获取可视化单例，用于发布调试信息
  const auto& visualizer = rmp::common::util::VisualizerPtr::Instance();

  // 发布前视点，用于RViz中可视化显示
  // 将前视点添加到点集合中
  Points3d points;
  points.emplace_back(std::move(lookahead_pt));
  // 发布到"/target_point"话题，使用红色，尺寸0.3m
  visualizer->publishPoints(points, target_pt_pub_, "map", "lookahead",
                            rmp::common::util::Visualizer::RED, 0.3);

  // 发布机器人当前位姿，用于监控
  current_pose_pub_.publish(robot_pose_map);

  return true;  // 返回成功
}

/**
 * @brief Execute LQR control process
 *        执行LQR控制算法，计算最优控制量
 *        
 *        LQR控制器的核心思想：
 *        1. 定义状态误差 e = s - s_d
 *        2. 构建系统的状态空间模型（离散化）
 *        3. 通过迭代求解离散Riccati方程，得到正定矩阵P
 *        4. 计算反馈增益矩阵 K = -(R + B'PB)^(-1) * B'PA
 *        5. 最优控制量为 u = u_r + K*e
 *        
 * @param s   当前状态向量 [x, y, theta]，机器人当前位置和朝向
 * @param s_d 期望状态向量 [x_d, y_d, theta_d]，前视点的状态
 * @param u_r 参考控制向量 [v, w]，基于曲率的参考线速度和角速度
 * @return u  最终控制向量 [v, w]，经过LQR优化后的线速度和角速度
 */
Eigen::Vector2d LQRController::_lqrControl(Eigen::Vector3d s, Eigen::Vector3d s_d,
                                           Eigen::Vector2d u_r) {
  Eigen::Vector2d u;  // 最终输出的控制量
  Eigen::Vector3d e(s - s_d);  // 计算状态误差向量
  e[2] = normalizeAngle(e[2]);  // 对角度误差进行归一化，限制在[-π, π]范围内
  // 因为角度是周期性的，直接相减可能导致π的误差，需要normalize处理

  // -------------------- 构建离散状态空间模型 --------------------
  
  // 状态转移矩阵A（3x3），描述状态如何随时间变化
  // 对于移动机器人，使用近似线性模型
  // A是对角元素为1的单位矩阵加上一些耦合项
  Eigen::Matrix3d A = Eigen::Matrix3d::Identity();
  // A(0,2)和A(1,2)项描述了由于朝向误差导致的x和y方向的速度耦合
  // u_r[0]是参考线速度，s_d[2]是参考朝向角
  // control_dt_是控制周期
  A(0, 2) = -u_r[0] * sin(s_d[2]) * control_dt_;  // -v*sin(θ_d)*dt
  A(1, 2) = u_r[0] * cos(s_d[2]) * control_dt_;   //  v*cos(θ_d)*dt

  // 控制输入矩阵B（3x2），描述控制输入如何影响状态变化
  // B的第一列对应线速度v对状态的贡献
  // B的第二列对应角速度w对状态的贡献
  Eigen::Matrix<double, 3, 2> B = Eigen::Matrix<double, 3, 2>::Zero();
  // x方向：受线速度v和朝向cos(θ_d)影响
  B(0, 0) = cos(s_d[2]) * control_dt_;   // cos(θ_d)*dt
  // y方向：受线速度v和朝向sin(θ_d)影响
  B(1, 0) = sin(s_d[2]) * control_dt_;   // sin(θ_d)*dt
  // 角度方向：直接受角速度w控制
  B(2, 1) = control_dt_;                 // dt
  
  // B的转置矩阵，用于后续矩阵运算
  Eigen::Matrix<double, 2, 3> B_trans = B.transpose();

  // -------------------- 迭代求解离散Riccati方程 --------------------
  // 
  // 离散Riccati方程：P = Q + A'PA - A'PB(R + B'PB)^(-1)B'PA
  // 
  // 目标：找到一个正定矩阵P，使得性能指标J最小化
  // J = Σ(e'Qe + u'Ru)，即误差和控制能量的加权和
  // 
  // 迭代过程：
  // 1. 初始化P = Q（终端代价矩阵）
  // 2. 迭代计算P_new，直到收敛或达到最大迭代次数
  // 3. 收敛条件：|P_new - P| < ε（solver_eps）
  
  Eigen::Matrix3d P, P_;  // P是上一次迭代的值，P_是当前迭代的值
  P = Q_;  // 初始化P为终端代价矩阵Q
  
  // 迭代求解，直到收敛或达到最大迭代次数
  for (int i = 0; i < lqr_config_.solver_max_iterations(); ++i) {
    // 计算 (R + B'PB) 的逆矩阵
    // 这一项出现在Riccati方程中，代表控制能量约束的影响
    Eigen::Matrix2d temp = R_ + B_trans * P * B;
    
    // 离散Riccati方程的迭代形式
    // P_ = Q + A'PA - A'PB(R + B'PB)^(-1)B'PA
    P_ = Q_ + A.transpose() * P * A -
         A.transpose() * P * B * temp.inverse() * B_trans * P * A;
    
    // 检查收敛条件：矩阵P的每个元素变化量都小于阈值
    // maxCoeff()返回矩阵中绝对值最大的元素
    if ((P - P_).array().abs().maxCoeff() < lqr_config_.solver_eps()) {
      break;  // 已收敛，退出迭代
    }
    P = P_;  // 更新P，准备下一次迭代
  }

  // -------------------- 计算反馈增益并得到最优控制量 --------------------
  
  // 计算反馈增益矩阵K
  // K = -(R + B'P B)^(-1) * B' * P * A
  // 负号是因为我们要最小化性能指标，而非最大化
  Eigen::Matrix<double, 2, 3> K = -(R_ + B_trans * P_ * B).inverse() * B_trans * P_ * A;
  
  // 最终控制量 = 参考控制量 + 反馈控制量
  // u = u_r + K * e
  // 第一项u_r是前馈控制，保证系统沿参考轨迹运动
  // 第二项K*e是反馈控制，修正跟踪误差
  u = u_r + K * e;

  return u;  // 返回计算得到的控制量 [线速度, 角速度]
}

}  // namespace rmp
