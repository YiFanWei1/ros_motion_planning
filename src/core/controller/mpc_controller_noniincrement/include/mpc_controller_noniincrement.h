/**
 * *********************************************************
 *
 * @file: mpc_controller_noniincrement.h
 * @brief: 非增量式 MPC 控制器头文件
 *
 * 与增量式 MPC 的区别：
 * - 非增量式：直接优化控制量 u
 * - 增量式：增广状态，优化控制增量 Δu
 *
 * ********************************************************
 */

#ifndef MPC_CONTROLLER_NONINCREMENT_H_
#define MPC_CONTROLLER_NONINCREMENT_H_

#include <nav_core/base_local_planner.h>
#include <costmap_2d/costmap_2d_ros.h>
#include <tf2_ros/buffer.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/Twist.h>
#include <nav_msgs/Odometry.h>
#include <visualization_msgs/Marker.h>

#include "common/planner_base.h"
#include "common/controller_base.h"

namespace rmp::controller {

/**
 * @brief 非增量式 MPC 局部路径规划器
 *
 * 该控制器实现了非增量式模型预测控制（MPC），用于机器人局部路径跟踪。
 * 与增量式 MPC 相比，它直接优化控制量 u，而不是控制增量 Δu。
 *
 * 工作原理：
 * 1. 获取机器人当前状态和期望轨迹
 * 2. 构建状态空间模型 x(k+1) = A*x(k) + B*u(k)
 * 3. 在预测时域内优化控制序列，最小化状态误差和控制能量
 * 4. 只执行第一个控制量，下一时刻重新优化
 *
 * 典型参数：
 * - 预测时域 Np: 10-20 步
 * - 控制时域 Nc: 5-10 步
 * - 控制周期: 0.1s
 */
class MPCControllerNonIncrement : public nav_core::BaseLocalPlanner {
public:
  /**
   * @brief 构造函数
   */
  MPCControllerNonIncrement();

  /**
   * @brief 析构函数
   */
  ~MPCControllerNonIncrement();

  /**
   * @brief 初始化规划器
   * @param name          规划器的名称
   * @param tf            TF 缓冲区指针
   * @param costmap_ros   代价地图的 ROS 接口指针
   */
  void initialize(
      std::string name,
      tf2_ros::Buffer* tf,
      costmap_2d::Costmap2DROS* costmap_ros) override;

  /**
   * @brief 设置要跟踪的路径
   * @param orig_global_plan 新的路径
   * @return 是否成功
   */
  bool setPlan(
      const std::vector<geometry_msgs::PoseStamped>& orig_global_plan) override;

  /**
   * @brief 检查目标是否到达
   * @return 是否已到达目标
   */
  bool isGoalReached() override;

  /**
   * @brief 计算速度指令
   * @param cmd_vel 输出的速度指令
   * @return 是否成功计算出有效指令
   */
  bool computeVelocityCommands(geometry_msgs::Twist& cmd_vel) override;

private:
  /**
   * @brief 非增量式 MPC 控制算法（核心）
   *
   * 构建并求解 QP 优化问题：
   *   min Σ ||x(k) - x_d(k)||²_Q + Σ ||u(k)||²_R
   *   s.t. u_min ≤ u(k) ≤ u_max
   *
   * @param s     当前状态 [x, y, theta]
   * @param s_d   期望状态 [x_d, y_d, theta_d]
   * @param u_r   参考控制量 [v_r, omega_r]
   * @return u    优化后的控制量 [v, omega]
   */
  Eigen::Vector2d mpcControl(Eigen::Vector3d s,
                              Eigen::Vector3d s_d,
                              Eigen::Vector2d u_r);

  /**
   * @brief 将角度归一化到 [-π, π] 范围
   * @param angle 输入角度
   * @return 归一化后的角度
   */
  double normalizeAngle(double angle);

  /**
   * @brief 对线速度进行限幅
   * @param vt  目标线速度
   * @param v   优化得到的线速度
   * @return 限幅后的线速度
   */
  double linearRegularization(double vt, double v);

  /**
   * @brief 对角速度进行限幅
   * @param wt  目标角速度
   * @param w   优化得到的角速度
   * @return 限幅后的角速度
   */
  double angularRegularization(double wt, double w);

  /**
   * @brief 坐标系变换
   * @param tf           TF 缓冲区
   * @param target_frame 目标坐标系
   * @param in_pose      输入位姿
   * @param out_pose     输出位姿
   * @return 是否成功
   */
  bool transformPose(tf2_ros::Buffer* tf,
                     const std::string& target_frame,
                     const geometry_msgs::PoseStamped& in_pose,
                     geometry_msgs::PoseStamped& out_pose);

  /**
   * @brief 计算前瞻点
   * @param L            前瞻距离
   * @param robot_pose   机器人当前位姿
   * @param plan         全局路径
   * @param lookahead_pt 输出：前瞻点
   * @param kappa        输出：前瞻点处的曲率
   */
  void getLookAheadPoint(double L,
                         const geometry_msgs::PoseStamped& robot_pose,
                         const std::vector<geometry_msgs::PoseStamped>& plan,
                         Point3d* lookahead_pt,
                         double* kappa);

  /**
   * @brief 判断是否需要旋转到目标点
   * @param robot_pose 机器人当前位姿
   * @param goal_pose  目标位姿
   * @return 是否需要旋转
   */
  bool shouldRotateToGoal(const geometry_msgs::PoseStamped& robot_pose,
                          const geometry_msgs::PoseStamped& goal_pose);

  /**
   * @brief 判断是否需要旋转到路径方向
   * @param e_theta 朝向误差
   * @return 是否需要旋转
   */
  bool shouldRotateToPath(double e_theta);

  /**
   * @brief 裁剪全局路径（去除已走过的部分）
   * @param robot_pose 机器人当前位姿
   * @return 裁剪后的路径
   */
  std::vector<geometry_msgs::PoseStamped> prune(const geometry_msgs::PoseStamped& robot_pose);

protected:
  // 初始化标志
  bool initialized_;      // 控制器是否已初始化
  bool goal_reached_;     // 目标是否已到达
  tf2_ros::Buffer* tf_;  // TF 缓冲区
  costmap_2d::Costmap2DROS* costmap_ros_;  // 代价地图

  // MPC 参数
  Eigen::Matrix3d Q_;  // 状态误差权重矩阵（对角）
  Eigen::Matrix2d R_;  // 控制量权重矩阵（对角）
  config::MPCControllerConfig mpc_config_;  // MPC 配置参数

  // 当前目标
  double goal_x_;       // 目标 x 坐标
  double goal_y_;       // 目标 y 坐标
  double goal_theta_;   // 目标朝向角

  // 全局路径
  std::vector<geometry_msgs::PoseStamped> global_plan_;

  // 可视化发布器
  ros::Publisher target_pt_pub_;     // 前瞻点发布
  ros::Publisher current_pose_pub_;  // 当前位姿发布

  // 里程计辅助工具
  rmp::common::OdomHelper* odom_helper_;

  // 控制周期（秒）
  double control_dt_ = 0.1;
};

}  // namespace rmp::controller

#endif  // MPC_CONTROLLER_NONINCREMENT_H_
