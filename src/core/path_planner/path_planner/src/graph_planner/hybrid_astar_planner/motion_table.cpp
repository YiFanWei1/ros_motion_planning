/**
 * *********************************************************
 *
 * @file: motion_table.cpp
 * @brief: Hybrid A* 路径规划的运动学模型实现
 * @author: Yang Haodong
 * @date: 2025-05-04
 * @version: 1.0
 *
 * Copyright (c) 2025, Yang Haodong.
 * All rights reserved.
 *
 * --------------------------------------------------------
 *
 * 运动学模型说明：
 * - 基于 Dubins 模型，假设车辆只能以最小转弯半径前进
 * - 预计算所有可能运动的位移和代价，避免运行时重复计算
 * - 支持多种惩罚因子：方向变化惩罚、非直行惩罚、后退惩罚、回顾惩罚
 * - 将连续空间离散化为有限状态，便于搜索算法处理
 *
 * ********************************************************
 */
#include "common/geometry/curve/dubins_curve.h"
#include "common/geometry/curve/reeds_shepp_curve.h"
#include "path_planner/graph_planner/hybrid_astar_planner/motion_table.h"

using namespace rmp::common::geometry;

namespace rmp::path_planner {
/**
 * @brief 获取给定姿态下的所有运动基元
 * @param pose 当前位姿，包含 x, y 坐标和朝向角度 theta（弧度制）
 * @return 返回从当前位姿可达的所有下一位姿列表（MotionPoses）
 *
 * 运动基元生成原理：
 * - 根据当前朝向角度 theta_bin，确定离散化的方向索引
 * - 对每个预定义的运动基元（直行、左转、右转），计算在该朝向下的实际位移
 * - 使用旋转矩阵将基元从"基坐标系"变换到当前姿态坐标系
 * - 返回的位姿包含：(新x坐标, 新y坐标, 新朝向索引, 转向方向枚举)
 *
 * 旋转公式（逆时针为正）：
 * delta_x = dx * cos(θ) - dy * sin(θ)
 * delta_y = dx * sin(θ) + dy * cos(θ)
 */
MotionPoses HybridAStarMotionTable::getMotionPrimitives(const Point3d& pose) const {
  MotionPoses projections_query;
  const double x = pose.x();
  const double y = pose.y();
  // 将连续角度转换为离散化的方向索引
  const int theta_bin = static_cast<int>(pose.theta());

  // 遍历所有预定义的运动基元
  for (size_t i = 0; i < projections.size(); ++i) {
    // 计算新朝向索引，处理循环边界（角度范围 0 到 num_angle_quantization-1）
    int new_theta = theta_bin + static_cast<int>(projections[i].theta());
    new_theta = (new_theta % num_angle_quantization + num_angle_quantization) %
                num_angle_quantization;

    // 从预计算表中获取在当前朝向下的位移增量
    const double delta_x = delta_xs[i][theta_bin];
    const double delta_y = delta_ys[i][theta_bin];

    // 构建新的位姿
    projections_query.emplace_back(x + delta_x, y + delta_y,
                                   static_cast<double>(new_theta),
                                   projections[i].turn_dir());
  }

  return projections_query;
}

/**
 * @brief 将离散化的朝向索引转换为连续的弧度角度值
 * @param bin_idx 朝向离散化箱的索引
 * @return 对应的弧度角值
 *
 * 转换公式：angle = bin_idx × bin_size
 * 其中 bin_size = 2π / num_angle_quantization
 *
 * @see getOrientationBin() 逆向转换函数
 */
double HybridAStarMotionTable::getAngleFromBin(int bin_idx) const {
  return bin_idx * bin_size;
}

/**
 * @brief 将连续的弧度角度值转换为离散化的朝向索引
 * @param theta 输入的弧度角值
 * @return 对应的离散化朝向索引（范围 0 到 num_angle_quantization-1）
 *
 * 转换步骤：
 * 1. 计算每个箱的大小：bin_size = 2π / num_angle_quantization
 * 2. 用弧度值除以 bin_size 得到箱编号
 * 3. 对结果取整并取模，确保索引在有效范围内
 * 4. 处理负数情况，将其转换为正数索引
 *
 * @see getAngleFromBin() 逆向转换函数
 */
int HybridAStarMotionTable::getOrientationBin(double theta) const {
  // 计算每个方向箱对应的角度大小
  const double bin_size = 2.0 * M_PI / num_angle_quantization;
  // 将弧度转换为箱索引，使用 std::round 进行四舍五入
  int orientation_bin = static_cast<int>(std::round(theta / bin_size));
  // 取模确保索引在有效范围内
  orientation_bin %= num_angle_quantization;
  // 处理负数情况
  if (orientation_bin < 0) {
    orientation_bin += num_angle_quantization;
  }
  return orientation_bin;
}

/**
 * @brief 使用 Dubins 运动基元初始化运动表
 * @param num_angle_quantization_ 角度离散化方向数（如 72 表示每 5° 一个方向）
 * @param min_turning_radius_ 最小转弯半径（像素单位）
 * @param map_width_ 地图宽度（像素）
 * @param curve_sample_ratio_ 曲线采样比率
 * @param change_penalty_ 方向变化惩罚系数
 * @param non_straight_penalty_ 非直行惩罚系数
 * @param reverse_penalty_ 后退惩罚系数
 * @param retrospective_penalty_ 回顾惩罚系数
 *
 * Dubins 模型运动基元包含三种基本运动：
 * 1. FORWARD（直行）：沿当前朝向直线前进
 * 2. LEFT（左转）：以最小转弯半径左转
 * 3. RIGHT（右转）：以最小转弯半径右转
 *
 * 初始化步骤：
 * 1. 保存配置参数
 * 2. 创建 Dubins 曲线生成器（用于解析扩展和启发式计算）
 * 3. 计算角度箱大小和转弯对应的箱数
 * 4. 预定义三种运动基元及其参数
 * 5. 调用 initMotionPrimitives 预计算所有三角函数和位移表
 */
void HybridAStarMotionTable::initDubins(
    int num_angle_quantization_, double min_turning_radius_, int map_width_,
    double curve_sample_ratio_, double change_penalty_, double non_straight_penalty_,
    double reverse_penalty_, double retrospective_penalty_) {
  // 步骤1：保存配置参数
  num_angle_quantization = num_angle_quantization_;
  min_turning_radius = min_turning_radius_;
  map_width = map_width_;
  change_penalty = change_penalty_;
  non_straight_penalty = non_straight_penalty_;
  reverse_penalty = reverse_penalty_;
  // 回顾惩罚转换为奖励系数（1 - penalty）
  travel_distance_reward = 1.0 - retrospective_penalty_;

  // 步骤2：创建 Dubins 曲线生成器
  // curve_sample_ratio_: 曲线的采样密度
  // 1.0 / min_turning_radius: 曲率（曲率 = 1 / 半径）
  curve_gen =
      std::make_unique<DubinsCurve>(curve_sample_ratio_, 1.0 / min_turning_radius);

  // 步骤3：计算角度相关参数
  // 计算一个箱大小对应的弧度值
  bin_size = 2.0 * M_PI / num_angle_quantization;
  // 计算车辆左转或右转 90° 对应的箱数
  // 使用反正弦函数计算：sin(angle/2) = √2 / (2 × min_turning_radius)
  double angle = 2.0 * std::asin(std::sqrt(2.0) / (2 * min_turning_radius));
  // 确保至少转过一个箱
  double increments = (angle < bin_size) ? 1.0 : std::ceil(angle / bin_size);
  // 重新计算实际转角（箱数的整数倍）
  angle = increments * bin_size;

  // 步骤4：预定义三种运动基元
  // 计算转弯运动的位移分量（以最小转弯半径为基准）
  const double d_x = min_turning_radius * std::sin(angle);  // x 方向位移
  const double d_y = min_turning_radius - (min_turning_radius * std::cos(angle));  // y 方向位移
  const double d_dist = std::hypot(d_x, d_y);  // 总位移距离

  // 定义三种运动基元：
  // FORWARD: 直行，距离为 d_dist，角度变化为 0
  // LEFT: 左转，位移为 (d_x, d_y)，角度变化为 +increments
  // RIGHT: 右转，位移为 (d_x, -d_y)，角度变化为 -increments
  projections = { MotionPose(d_dist, 0.0, 0.0, TurnDirection::FORWARD),
                  MotionPose(d_x, d_y, increments, TurnDirection::LEFT),
                  MotionPose(d_x, -d_y, -increments, TurnDirection::RIGHT) };

  // 步骤5：预计算所有运动基元在不同朝向下的位移表
  initMotionPrimitives(angle, d_dist);
}


/**
 * @brief 初始化运动基元表，预计算三角函数值和运动位移
 * @param angle 转弯运动的总转角（弧度）
 * @param d_dist 直行运动的距离
 *
 * 预计算内容：
 * 1. trig_values: 所有离散化角度的 sin 和 cos 值
 * 2. delta_xs: 每个运动基元在每个朝向下对应的 x 位移
 * 3. delta_ys: 每个运动基元在每个朝向下对应的 y 位移
 * 4. travel_costs: 每个运动基元的基础运动代价
 *
 * 预计算的好处：
 * - 运行时无需计算三角函数，只做查表操作
 * - 大幅提升搜索算法的执行效率
 */
void HybridAStarMotionTable::initMotionPrimitives(double angle, double d_dist) {
  // 调整容器大小以存储所有预计算数据
  trig_values.resize(num_angle_quantization);
  delta_xs.resize(projections.size());
  delta_ys.resize(projections.size());

  // 遍历每个运动基元
  for (size_t i = 0; i < projections.size(); ++i) {
    // 为每个基元分配角度数量大小的数组
    delta_xs[i].resize(num_angle_quantization);
    delta_ys[i].resize(num_angle_quantization);

    // 遍历每个离散化的朝向角度
    for (int j = 0; j < num_angle_quantization; ++j) {
      const double theta = bin_size * j;
      const double cos_theta = std::cos(theta);
      const double sin_theta = std::sin(theta);

      // 只在第一个基元时存储三角函数值（其他基元复用）
      if (i == 0) {
        trig_values[j] = { cos_theta, sin_theta };
      }

      // 应用旋转变换，将基元从"基坐标系"变换到当前朝向
      // 旋转矩阵：
      // |cos(θ)  -sin(θ)|
      // |sin(θ)   cos(θ) |
      delta_xs[i][j] = projections[i].x() * cos_theta - projections[i].y() * sin_theta;
      delta_ys[i][j] = projections[i].x() * sin_theta + projections[i].y() * cos_theta;
    }
  }

  // 预计算每个运动基元的基础代价
  travel_costs.resize(projections.size());
  for (size_t i = 0; i < projections.size(); ++i) {
    // 转向运动：代价 = 弧长 = 半径 × 弧度
    if (projections[i].turn_dir() != TurnDirection::FORWARD &&
        projections[i].turn_dir() != TurnDirection::REVERSE) {
      // 计算弧度对应的圆心角
      const double arc_angle = projections[i].theta() * bin_size;
      // 反推转弯半径：d_dist / (2 × sin(arc_angle / 2))
      const double turning_rad = 0.5 * d_dist / std::sin(arc_angle * 0.5);
      // 弧长 = 半径 × 弧度
      travel_costs[i] = turning_rad * arc_angle;
    } else {
      // 直行运动：代价 = 直线距离
      travel_costs[i] = d_dist;
    }
  }
}

}  // namespace rmp
