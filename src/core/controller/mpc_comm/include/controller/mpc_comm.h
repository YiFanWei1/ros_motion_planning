/**
 * *********************************************************
 *
 * @file: mpc_comm.h
 * @brief: 普通（非增量式）MPC 本地路径规划器头文件
 *
 * 本文件定义 MPCComm 类，实现了 nav_core::BaseLocalPlanner 接口，
 * 用于 ROS Navigation 框架中的局部路径跟踪。
 *
 * 与增量式 MPC（mpc_controller）的核心区别：
 *   - 增量式 MPC：增广状态向量 [e_x, e_y, e_theta, du_v, du_w]，优化控制增量 Δu
 *   - 普通 MPC（本文档）：状态向量 [x, y, theta]，直接优化控制量 [v, w]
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
#ifndef RMP_CONTROLLER_MPC_COMM_H_
#define RMP_CONTROLLER_MPC_COMM_H_

#include <geometry_msgs/PointStamped.h>
#include <tf2/utils.h>

#include <Eigen/Dense>

#include "controller/controller.h"
#include "system_config/controller_protos/mpc_comm.pb.h"

namespace rmp::controller {

/**
 * @brief 普通（非增量式）MPC 局部路径规划器
 *
 * 工作原理：
 *   1. 从全局路径中获取前瞻点作为期望状态
 *   2. 采集机器人当前状态（位置、朝向、速度）
 *   3. 在前瞻点处对自行车模型进行线性化
 *   4. 构建 QP 问题：min ||Y - Yr||²_Q + ||U||²_R
 *   5. OSQP 求解器求解最优控制序列
 *   6. 取第一个控制量 [v, w] 发送给机器人
 *
 * 与增量式 MPC 对比：
 * + 实现更直观，数学推导更简洁
 * + 状态向量更小（3维 vs 5维），QP 问题规模更小
 * - 控制平滑性较差（无增量状态约束）
 * - 抗干扰能力稍弱
 */
class MPCComm : public nav_core::BaseLocalPlanner, Controller {
public:
  /**
   * @brief 默认构造函数
   */
  MPCComm();

  /**
   * @brief 带参数构造函数，同时完成初始化
   * @param name          控制器名称（用于参数命名空间）
   * @param tf            坐标变换缓冲区指针（用于坐标系变换）
   * @param costmap_ros  代价地图指针（用于障碍物信息和机器人定位）
   */
  MPCComm(std::string name, tf2_ros::Buffer* tf,
          costmap_2d::Costmap2DROS* costmap_ros);

  /**
   * @brief 析构函数
   */
  ~MPCComm();

  /**
   * @brief 初始化本地路径规划器
   *
   * 执行以下初始化工作：
   *   - 加载控制器参数（从 protobuf 配置中读取）
   *   - 初始化权重矩阵 Q_ 和 R_
   *   - 创建 ROS 可视化话题发布者
   *
   * @param name          控制器名称
   * @param tf            坐标变换缓冲区指针
   * @param costmap_ros   代价地图 ROS 包装器指针
   */
  void initialize(std::string name, tf2_ros::Buffer* tf,
                  costmap_2d::Costmap2DROS* costmap_ros);

  /**
   * @brief 设置要跟踪的全局路径
   *
   * 当导航规划器生成新路径时会调用此方法。
   * 本方法会：
   *   - 保存新路径到 global_plan_
   *   - 提取目标点位置和朝向
   *   - 重置目标到达标志
   *
   * @param orig_global_plan  全局规划路径（PoseStamped 数组）
   * @return true 表示路径设置成功
   */
  bool setPlan(const std::vector<geometry_msgs::PoseStamped>& orig_global_plan);

  /**
   * @brief 检查目标是否已到达
   *
   * 在 computeVelocityCommands 中会设置 goal_reached_ 标志，
   * 本方法查询该标志并返回结果。
   *
   * @return true 表示目标已到达
   */
  bool isGoalReached();

  /**
   * @brief 根据机器人当前状态计算速度指令（主入口）
   *
   * 这是 Nav2 框架调用控制器的核心方法，每隔控制周期执行一次（通常 10-20 Hz）。
   *
   * 执行流程：
   *   1. 获取里程计数据（当前速度）
   *   2. 获取机器人全局位姿
   *   3. 裁剪全局路径（去除已走过的部分）
   *   4. 计算前瞻距离和前瞻点
   *   5. 处理到达目标前的旋转对齐（特殊模式）
   *   6. 调用 _mpcControl 求解最优速度
   *   7. 对速度进行限幅和平滑处理
   *   8. 发布可视化数据（RViz）
   *
   * @param cmd_vel  输出参数，填充后的速度指令（linear.x=v, angular.z=w）
   * @return true    表示找到有效控制指令
   */
  bool computeVelocityCommands(geometry_msgs::Twist& cmd_vel);

private:
  /**
   * @brief 执行普通 MPC 控制算法（核心求解函数）
   *
   * 与增量式 MPC 的关键区别：
   *   增量式：增广状态 x=[e_x,e_y,e_theta,du_v,du_w]，直接优化 Δu
   *   普通式：状态 x=[x,y,theta]，直接优化 u=[v,w]
   *
   * QP 问题形式：
   *   min  1/2 · U^T · P · U + q^T · U
   *   s.t. lower ≤ A_con · U ≤ upper
   *
   * 原理简述：
   *   ① 对自行车模型 x' = f(x,u) 在前瞻点处线性化
   *      得到离散状态方程：x(k+1) = A · x(k) + B · u(k)
   *   ② 沿预测时域展开，得到预测方程：Y = S_x · x(0) + S_u · U
   *   ③ 构建带权重 Q,R 的目标函数
   *   ④ 添加控制量约束和增量约束
   *   ⑤ OSQP 求解，得到最优控制序列 U*
   *   ⑥ 取 U* 的第一个元素作为输出
   *
   * @param s     当前状态 [x, y, theta]（机器人坐标系或全局坐标系）
   * @param s_d   期望状态 [x_d, y_d, theta_d]（前瞻点的状态）
   * @param u_r   参考控制量 [v_r, w_r]（上一时刻的速度，作为优化起点）
   * @return u    最优控制向量 [v, w]（直接发送给机器人底盘）
   */
  Eigen::Vector2d _mpcControl(Eigen::Vector3d s, Eigen::Vector3d s_d,
                               Eigen::Vector2d u_r);

private:
  /** @brief protobuf 配置结构体（从 yaml/proto 文件加载） */
  pb::controller::MPCComm mpc_config_;

  /** @brief 控制器是否已初始化 */
  bool initialized_;

  /** @brief 目标是否已到达 */
  bool goal_reached_;

  /** @brief 坐标变换缓冲区指针 */
  tf2_ros::Buffer* tf_;

  /**
   * @brief 状态误差权重矩阵 Q（3×3 对角矩阵）
   *
   * Q = diag(q_x, q_y, q_theta)
   *
   * - q_x 越大，x 方向位置误差被惩罚得越重
   * - q_y 越大，y 方向位置误差被惩罚得越重
   * - q_theta 越大，朝向误差被惩罚得越重
   *
   * 调整策略：
   *   - 机器人走直线偏：用大 q_y 强调侧向跟踪
   *   - 机器人原地转：用大 q_theta 强调朝向对齐
   */
  Eigen::Matrix3d Q_;

  /**
   * @brief 控制量权重矩阵 R（2×2 对角矩阵）
   *
   * R = diag(r_v, r_w)
   *
   * - r_v 越大，线速度越小（省能量、平滑）
   * - r_w 越大，角速度越小（转向缓）
   *
   * 注意：普通 MPC 中 R 只能惩罚 u 本身的大小，
   * 如果要惩罚控制增量 Δu，需要额外构造差分约束。
   */
  Eigen::Matrix2d R_;

  /** @brief ROS 话题发布者：发布前瞻点（用于 RViz 可视化） */
  ros::Publisher target_pt_pub_;

  /** @brief ROS 话题发布者：发布机器人当前位姿（用于调试） */
  ros::Publisher current_pose_pub_;

  /** @brief 目标位置 x（地图坐标系） */
  double goal_x_;

  /** @brief 目标位置 y（地图坐标系） */
  double goal_y_;

  /** @brief 目标朝向角（弧度） */
  double goal_theta_;
};

}  // namespace rmp::controller

#endif  // RMP_CONTROLLER_MPC_COMM_H_
