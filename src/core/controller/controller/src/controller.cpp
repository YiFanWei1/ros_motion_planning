/**
 * *********************************************************
 *
 * @file: controller.cpp
 * @brief: Contains the abstract local controller class
 * @author: Yang Haodong
 * @date: 2024-01-20
 * @version: 1.3
 *
 * Copyright (c) 2024, Yang Haodong.
 * All rights reserved.
 *
 * --------------------------------------------------------
 *
 * ********************************************************
 */
#include <tf2/utils.h>

#include "common/geometry/angles.h"
#include "common/geometry/point.h"
#include "common/math/math_helper.h"

#include "controller/controller.h"
#include "system_config/system_config.h"

using namespace rmp::common::math;
using namespace rmp::common::geometry;

namespace rmp::controller {
/**
 * @brief Construct a new Controller object
 *        基类构造函数，完成配置加载和基础组件初始化
 */
Controller::Controller()
  : config_(system_config::SystemConfigPtr::Instance()->configure().controller())
  , costmap_ros_(nullptr) {
  // 根据配置中的控制频率计算控制周期 control_dt_
  // 例如控制频率为 20Hz，则 control_dt_ = 1/20 = 0.05 秒
  control_dt_ = 1.0 / config_.control_frequency();
  // 创建里程计辅助对象，用于从 ROS 获取机器人当前速度（线速度 v 和角速度 w）
  // odom_frame 通常为 "odom"，即里程计坐标系
  odom_helper_ =
      std::make_shared<base_local_planner::OdometryHelperRos>(config_.odom_frame());
}

/**
 * @brief Destroy the Controller object
 *        析构函数，智能指针自动管理资源，无需手动清理
 */
Controller::~Controller() {
  // delete odom_helper_;
}

/**
 * @brief Get the Yaw Angles from PoseStamped
 *        从 PoseStamped 消息中提取四元数并转换为偏航角（Yaw）
 * @param ps  输入的姿态消息，包含位置和朝向（四元数形式）
 * @return    返回偏航角，单位为弧度，范围 [-pi, pi]
 */
double Controller::getYawAngle(geometry_msgs::PoseStamped& ps) {
  // 通过四元数的 (x, y, z, w) 分量计算heading（航向角）
  return quaternionToHeading(ps.pose.orientation.x, ps.pose.orientation.y,
                             ps.pose.orientation.z, ps.pose.orientation.w);
}

/**
 * @brief Whether to reach the target pose through rotation operation
 *        判断机器人当前位置与目标点的距离是否小于阈值，即是否进入"目标点邻域"
 *        进入邻域后，将由 shouldRotateToPath 继续判断是否需要旋转修正朝向
 * @param cur  机器人当前位姿
 * @param goal 目标位姿
 * @return true 如果机器人应执行原地旋转以对准目标朝向
 */
bool Controller::shouldRotateToGoal(const geometry_msgs::PoseStamped& cur,
                                    const geometry_msgs::PoseStamped& goal) {
  // 计算当前点到目标点的欧氏距离，与 goal_dist_tolerance（目标距离容差）比较
  return std::hypot(cur.pose.position.x - goal.pose.position.x,
                    cur.pose.position.y - goal.pose.position.y) <
         config_.goal_dist_tolerance();
}

/**
 * @brief Whether to correct the tracking path with rotation operation
 *        判断机器人当前朝向与目标朝向的角度差是否超过阈值
 *        若超过阈值，说明朝向偏差过大，需要先做原地旋转修正
 * @param angle_to_path 当前朝向与目标朝向之间的角度差（弧度）
 * @return true 如果机器人应执行原地旋转以修正朝向
 */
bool Controller::shouldRotateToPath(double angle_to_path) {
  // 当角度偏差大于 rotate_tolerance（旋转容差）时，返回 true 表示需要旋转
  return angle_to_path > config_.rotate_tolerance();
}

/**
 * @brief linear velocity regularization
 *        对线速度命令进行规则化处理，防止速度突变导致机器人失控
 *        采用增量限幅策略：限制每一步速度变化量的最大值，再对最终速度做硬限幅
 * @param v_in  上一周期实际执行的线速度（当前速度）
 * @param v_d   期望的线速度（由控制器计算得到）
 * @return v    经过规则化处理后的安全线速度
 */
double Controller::linearRegularization(double v_in, double v_d) {
  // 计算速度增量（期望与当前之差）
  double v_inc = v_d - v_in;

  // ===== 增量限幅：防止单步速度变化过大 =====
  // 此限幅值通常设为最大线速度的 20-50%，确保机器人加速/减速过程平滑
  if (std::fabs(v_inc) > config_.max_linear_velocity_increment()) {
    v_inc = std::copysign(config_.max_linear_velocity_increment(), v_inc);
  }

  // 计算命令速度 = 当前速度 + 限幅后的增量
  double v_cmd = v_in + v_inc;

  // ===== 硬限幅：确保命令速度不超出物理限制 =====
  // 超过最大线速度则截断，防止损坏电机
  if (std::fabs(v_cmd) > config_.max_linear_velocity()) {
    v_cmd = std::copysign(config_.max_linear_velocity(), v_cmd);
  } else if (std::fabs(v_cmd) < config_.min_linear_velocity()) {
    // 低于最小线速度时取最小值，防止机器人陷入"粘滞"（摩擦力无法克服）
    // 特别适用于需要机器人完全静止的场景（如旋转到位后）
    v_cmd = std::copysign(config_.min_linear_velocity(), v_cmd);
  }

  return v_cmd;
}

/**
 * @brief angular velocity regularization
 *        对角速度命令进行规则化处理，确保旋转运动平滑且不超限
 *        与线速度规则化类似，但先做期望角速度的限幅，再做增量限幅
 * @param w_in  上一周期实际执行的角速度（当前角速度）
 * @param w_d   期望的角速度
 * @return      经过规则化处理后的安全角速度
 */
double Controller::angularRegularization(double w_in, double w_d) {
  // ===== 第1步：期望角速度限幅 =====
  // 直接限制期望角速度不超过机器人最大旋转速度
  if (std::fabs(w_d) > config_.max_angular_velocity()) {
    w_d = std::copysign(config_.max_angular_velocity(), w_d);
  }

  // 计算角速度增量
  double w_inc = w_d - w_in;

  // ===== 第2步：增量限幅 =====
  // 防止角速度变化过急，尤其在原地旋转修正朝向时，避免机器人晃动
  if (std::fabs(w_inc) > config_.max_angular_velocity_increment()) {
    w_inc = std::copysign(config_.max_angular_velocity_increment(), w_inc);
  }

  // 计算命令角速度
  double w_cmd = w_in + w_inc;

  // ===== 第3步：硬限幅 =====
  // 最终命令速度不能超过最大/最小角速度限制
  if (std::fabs(w_cmd) > config_.max_angular_velocity()) {
    w_cmd = std::copysign(config_.max_angular_velocity(), w_cmd);
  } else if (std::fabs(w_cmd) < config_.min_angular_velocity()) {
    w_cmd = std::copysign(config_.min_angular_velocity(), w_cmd);
  }

  return w_cmd;
}

/**
 * @brief Tranform from in_pose to out_pose with out frame using tf
 *        使用 tf2 库将位姿从源坐标系变换到目标坐标系
 *        例如将 odom 坐标系下的位姿转换到 map 坐标系
 * @param out_frame   目标坐标系名称（如 "map"）
 * @param in_pose     输入位姿（源坐标系）
 * @param out_pose    输出位姿（目标坐标系），通过引用返回
 */
void Controller::transformPose(tf2_ros::Buffer* tf, const std::string out_frame,
                               const geometry_msgs::PoseStamped& in_pose,
                               geometry_msgs::PoseStamped& out_pose) const {
  // 若输入位姿已在目标坐标系中，直接复制，无需变换
  if (in_pose.header.frame_id == out_frame)
    out_pose = in_pose;

  // 调用 tf2 的 transform 方法执行坐标系变换
  tf->transform(in_pose, out_pose, out_frame);
  out_pose.header.frame_id = out_frame;
}

/**
 * @brief Tranform from world map(x, y) to costmap(x, y)
 *        将世界坐标系（地图坐标系）中的坐标转换为代价地图的网格索引
 *        代价地图中每个格子有整数坐标 (mx, my)，对应实际物理尺寸
 * @param wx  世界坐标 x
 * @param wy  世界坐标 y
 * @param mx  输出的代价地图网格 x 索引
 * @param my  输出的代价地图网格 y 索引
 * @return    若转换成功（坐标在代价地图范围内）返回 true
 */
bool Controller::worldToMap(double wx, double wy, int& mx, int& my) {
  unsigned int mx_u, my_u;
  // 调用代价地图的 worldToMap 方法执行转换
  // 该方法会检查坐标是否在代价地图范围内
  bool flag = costmap_ros_->getCostmap()->worldToMap(wx, wy, mx_u, my_u);
  mx = static_cast<int>(mx_u);
  my = static_cast<int>(my_u);
  return flag;
}

/**
 * @brief Prune the path, removing the waypoints that the robot has already passed and
 * distant waypoints
 *        裁剪全局路径：移除机器人已通过的路径点和过于遥远的路径点
 *        这样可以减少后续计算量（尤其在 getLookAheadPoint 中）
 *        同时更新 global_plan_ 自身（向前滑动窗口）
 * @param robot_pose_global 机器人当前位姿（在全局坐标系下）
 * @return                   裁剪后的路径（仅保留机器人后方最近点到终点的子集）
 */
std::vector<geometry_msgs::PoseStamped>
Controller::prune(const geometry_msgs::PoseStamped robot_pose_global) {
  // ===== 定义辅助 lambda 函数：计算两个位姿之间的欧氏距离 =====
  auto calPoseDistance = [](const geometry_msgs::PoseStamped& ps_1,
                            const geometry_msgs::PoseStamped& ps_2) {
    return std::hypot(ps_1.pose.position.x - ps_2.pose.position.x,
                      ps_1.pose.position.y - ps_2.pose.position.y);
  };

  /**
   * @brief 查找第一个累计距离超过阈值的迭代器位置
   *        用于找到代价地图半边长范围内的路径点上限（避免搜索过多历史点）
   * @param begin   路径起点迭代器
   * @param end     路径终点迭代器
   * @param dist    距离计算函数
   * @param cmp_val 累计距离阈值（此处为代价地图半边长）
   * @return        第一个累计距离超过阈值的迭代器位置
   */
  auto firstIntegratedDistance =
      [](std::vector<geometry_msgs::PoseStamped>::iterator begin,
         std::vector<geometry_msgs::PoseStamped>::iterator end,
         std::function<double(const geometry_msgs::PoseStamped&,
                              const geometry_msgs::PoseStamped&)>
             dist,
         double cmp_val) {
        if (begin == end)
          return end;
        double d = 0.0;
        // 沿路径累加相邻点之间的距离，直到超过阈值
        for (auto it = begin; it != end - 1; it++) {
          d += dist(*it, *(it + 1));
          if (d > cmp_val)
            return it + 1;
        }
        return end;
      };

  /**
   * @brief 在路径中找到距离机器人最近的点（返回迭代器）
   *        比较每个路径点到机器人的欧氏距离，返回距离最小的那个
   * @param begin  路径起点迭代器
   * @param end    路径终点迭代器
   * @param cal    计算函数（给定位姿计算某个指标值）
   * @return       最小计算值对应的迭代器位置
   */
  auto getMinFuncVal = [](std::vector<geometry_msgs::PoseStamped>::iterator begin,
                          std::vector<geometry_msgs::PoseStamped>::iterator end,
                          std::function<double(const geometry_msgs::PoseStamped&)> cal) {
    if (begin == end)
      return end;

    // 初始化最小值为起点的计算结果
    auto min_val = cal(*begin);
    auto min_iter = begin;
    // 遍历所有点，寻找最小值
    for (auto it = ++begin; it != end; it++) {
      auto val = cal(*it);
      if (val <= min_val) {
        min_val = val;
        min_iter = it;
      }
    }
    return min_iter;
  };

  // ===== 第1步：限定搜索范围 =====
  // 路径搜索上限 = 代价地图半边长距离内的最后一个路径点
  // 避免在超长路径上做无意义的全量搜索
  auto closest_pose_upper_bound =
      firstIntegratedDistance(global_plan_.begin(), global_plan_.end(), calPoseDistance,
                              costmap_ros_->getCostmap()->getSizeInMetersX() / 2.0);

  // ===== 第2步：在限定的范围内找到最近的路径点 =====
  // 实际取的是 closest_pose_upper_bound 之前的最近路径点作为起始搜索位置
  // 使用 lambda 捕获计算当前路径点到机器人的距离
  auto transform_begin = getMinFuncVal(global_plan_.begin(), closest_pose_upper_bound,
                                       [&](const geometry_msgs::PoseStamped& ps) {
                                         return calPoseDistance(robot_pose_global, ps);
                                       });

  // ===== 第3步：构建裁剪后的路径 =====
  // 从最近的路径点开始到终点，这些是机器人接下来需要追踪的部分
  std::vector<geometry_msgs::PoseStamped> prune_path;
  for (auto it = transform_begin; it < global_plan_.end(); it++)
    prune_path.push_back(*it);

  // ===== 第4步：更新全局路径（滑动窗口）=====
  // 将已通过的路径点从 global_plan_ 中删除，下一周期不再处理
  // 这是避免重复计算和路径点"穿越"机器人的关键机制
  global_plan_.erase(std::begin(global_plan_), transform_begin);

  return prune_path;
}

/**
 * @brief find the point on the path that is exactly the lookahead distance away from the
 * robot
 *        在路径上找到距离机器人恰好为前瞻距离的前瞻点
 *        这是纯几何计算：求路径线段与以机器人为圆心、半径为前瞻距离的圆的交点
 * @param lookahead_dist    前瞻距离 L（由速度和时间常数计算得到）
 * @param robot_pose_global 机器人当前全局位姿
 * @param prune_plan        裁剪后的路径（待搜索的路径段）
 * @param pt                输出参数：找到的前瞻点（含 x, y, theta）
 * @param kappa             输出参数：该点处的路径曲率
 */
void Controller::getLookAheadPoint(
    double lookahead_dist, geometry_msgs::PoseStamped robot_pose_global,
    const std::vector<geometry_msgs::PoseStamped>& prune_plan, Point3d* pt,
    double* kappa) {
  double rx = robot_pose_global.pose.position.x;  // 机器人 x
  double ry = robot_pose_global.pose.position.y;  // 机器人 y

  // ===== 第1步：在路径上找到第一个距离大于前瞻距离的点 =====
  // std::find_if 返回第一个满足条件的迭代器：
  // 该点到机器人的距离 >= 前瞻距离
  auto goal_pose_it = std::find_if(
      prune_plan.begin(), prune_plan.end(), [&](const geometry_msgs::PoseStamped& ps) {
        return std::hypot(ps.pose.position.x - robot_pose_global.pose.position.x,
                          ps.pose.position.y - robot_pose_global.pose.position.y) >=
               lookahead_dist;
      });

  // ===== 第2步：处理边界情况 =====
  // 若整个路径上没有点达到前瞻距离（机器人已非常接近终点）
  // 则直接使用路径终点作为前瞻点，曲率设为 0（直线）
  if (goal_pose_it == prune_plan.end()) {
    goal_pose_it = std::prev(prune_plan.end());
    pt->setX(goal_pose_it->pose.position.x);
    pt->setY(goal_pose_it->pose.position.y);
    // 前瞻点的朝向 = 从机器人指向该点的方向
    pt->setTheta(std::atan2(pt->y() - ry, pt->x() - rx));
    *kappa = 0.0;
  } else {
    // ===== 第3步：几何精确求解交点 =====
    // 已知前一点 (prev_p) 在圆内，后一点 (goal_p) 在圆外
    // 需求线段 prev_p -> goal_p 与圆的精确交点
    // 关键：prev_p 一定在圆内，goal_p 一定在圆外（由 find_if 的搜索特性保证）

    // 获取线段起点坐标
    double px, py;
    double gx = goal_pose_it->pose.position.x;
    double gy = goal_pose_it->pose.position.y;
    if (goal_pose_it == prune_plan.begin()) {
      // 如果第一个点就满足距离条件，则用机器人位置本身作为线段起点
      px = rx;
      py = ry;
    } else {
      auto prev_pose_it = std::prev(goal_pose_it);
      px = prev_pose_it->pose.position.x;
      py = prev_pose_it->pose.position.y;
    }

    // ===== 第4步：变换到机器人局部坐标系 =====
    // 将圆心平移到机器人位置 (0, 0)，简化后续的圆-线段相交计算
    // prev_p 和 goal_p 现在是相对于机器人的坐标
    common::geometry::Vec2d prev_p(px - rx, py - ry);
    common::geometry::Vec2d goal_p(gx - rx, gy - ry);

    // 调用几何工具函数计算圆与线段的交点
    // 可能返回 0、1 或 2 个交点（取决于线段与圆的关系）
    std::vector<rmp::common::geometry::Vec2d> i_points =
        circleSegmentIntersection(prev_p, goal_p, lookahead_dist);

    // ===== 第5步：在所有交点中选择"最接近目标方向"的那个 =====
    // 即：从交点到原始目标点的欧氏距离最小
    double dist_to_goal = std::numeric_limits<double>::max();
    for (const auto& i_point : i_points) {
      // 交点在世界坐标系下的坐标 = 局部坐标 + 机器人位置
      double dist = std::hypot(i_point.x() + rx - gx, i_point.y() + ry - gy);
      if (dist < dist_to_goal) {
        dist_to_goal = dist;
        pt->setX(i_point.x() + rx);
        pt->setY(i_point.y() + ry);
      }
    }

    // ===== 第6步：计算前瞻点处的路径曲率 kappa =====
    // 曲率是路径弯曲程度的度量：kappa = 1/r（r 为曲率半径）
    // 计算方法：由连续三个路径点确定一段圆弧的曲率
    auto next_pose_it = std::next(goal_pose_it);
    if (next_pose_it != prune_plan.end()) {
      // p1: 前一点, p2: 当前点(goal), p3: 下一点
      // arcCenter(p1, p2, p3) 根据三个点计算曲率
      common::geometry::Vec2d p1(px, py), p2(gx, gy),
          p3(next_pose_it->pose.position.x, next_pose_it->pose.position.y);
      *kappa = arcCenter(p1, p2, p3, false);
    } else {
      // 没有下一个点，说明已接近终点，曲率设为 0
      *kappa = 0.0;
    }

    // 设置前瞻点的朝向角 = 线段方向（即从 (px, py) 指向 (gx, gy) 的角度）
    pt->setTheta(std::atan2(gy - py, gx - px));
  }
}

}  // namespace rmp
