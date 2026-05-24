/**
 * *********************************************************
 *
 * @file: node_hybrid.cpp
 * @brief: Hybrid A* 规划器的节点类实现
 * @author: Yang Haodong
 * @date: 2025-05-04
 * @version: 1.0
 *
 * Copyright (c) 2025, Yang Haodong.
 * All rights reserved.
 *
 * --------------------------------------------------------
 *
 * NodeHybrid 节点类说明：
 * - 表示 Hybrid A* 搜索图中的一个状态节点
 * - 包含 3D 位姿 (x, y, theta) 和累积代价等属性
 * - 支持父节点指针，用于路径回溯重建
 * - 记录运动基元索引和转向方向，用于代价计算
 *
 * ********************************************************
 */
#include "path_planner/graph_planner/hybrid_astar_planner/node_hybrid.h"

using namespace rmp::common::geometry;

namespace rmp::path_planner
{
/**
 * @brief 构造一个新的 Hybrid 节点
 * @param index 节点在搜索图中的唯一索引，用于标识和快速访问
 *
 * 构造函数初始化列表设置各成员变量的初始值：
 * - parent: 初始为空指针，表示没有父节点
 * - accumulated_cost_: 初始为无穷大，表示该节点尚未被访问
 * - is_visited_: 初始为 false，表示未访问
 * - motion_primitive_index_: 初始为无效值，表示尚未设置运动基元
 * - turn_dir_: 初始为 FORWARD（前向）
 * - pose_: 初始为零位姿 (0, 0, 0)
 */
NodeHybrid::NodeHybrid(const uint64_t index)
  : parent(nullptr)
  , accumulated_cost_(std::numeric_limits<float>::max())
  , index_(index)
  , is_visited_(false)
  , motion_primitive_index_(std::numeric_limits<unsigned int>::max())
  , turn_dir_(TurnDirection::FORWARD)
  , pose_(Point3d())
{
}

/**
 * @brief 析构函数
 *
 * 析构时将父节点指针置空，防止悬挂指针
 */
NodeHybrid::~NodeHybrid()
{
  parent = nullptr;
}

/**
 * @brief 重置节点的所有状态为初始值
 *
 * 用于搜索图清空后重新初始化节点状态，包括：
 * - 清除父节点指针
 * - 重置累积代价为无穷大
 * - 标记为未访问
 * - 重置运动基元索引为无效值
 * - 将位姿重置为原点
 */
void NodeHybrid::reset()
{
  parent = nullptr;
  accumulated_cost_ = std::numeric_limits<float>::max();
  is_visited_ = false;
  motion_primitive_index_ = std::numeric_limits<unsigned int>::max();
  pose_.setX(0.0);
  pose_.setY(0.0);
  pose_.setTheta(0.0);
}

/**
 * @brief 重载相等运算符，用于比较两个节点是否相同
 * @param other 右侧进行比较的节点引用
 * @return 如果两个节点的索引相同返回 true，否则返回 false
 *
 * 节点比较仅基于索引值，不考虑其他属性
 */
bool NodeHybrid::operator==(const NodeHybrid& other) const
{
  return index_ == other.index_;
}

/**
 * @brief 计算从当前节点到子节点的转移代价，考虑运动连续性和各种惩罚因子
 * @param child 子节点指针，用于获取其运动基元信息和转向方向
 * @param motion_table 运动学模型表，包含各种惩罚系数
 * @return 从当前节点到子节点调整后的转移代价
 *
 * 代价计算逻辑：
 * 1. 首节点处理：如果当前节点没有设置运动基元索引（起点），返回基元距离
 * 2. 基础代价：从运动表中查找子节点对应的运动基元代价
 * 3. 转向惩罚：
 *    - 前向/后退运动：无额外惩罚
 *    - 原地转向（掉头）：根据是否与上次转向方向相同施加不同惩罚
 * 4. 后退惩罚：如果子节点是后退相关动作（REV_LEFT/REV_RIGHT/REVERSE），额外惩罚
 *
 * @see TurnDirection 定义了所有可能的转向方向枚举
 */
double NodeHybrid::getTraversalCost(const NodePtr& child, const HybridAStarMotionTable& motion_table) const
{
  // 特殊情况处理：起点节点（没有父节点，无法确定运动基元）
  // 返回第一个运动基元的距离作为估计代价
  if (motion_primitive_index_ == std::numeric_limits<unsigned int>::max())
  {
    return motion_table.projections[0].x();
  }

  double travel_cost = 0.0;
  // 从运动表中获取子节点运动基元的基础代价
  const double travel_cost_raw =
      motion_table.travel_costs[child->motion_primitive_index()] * motion_table.travel_distance_reward;

  // 根据转向方向确定代价
  // FORWARD（前向直行）和 REVERSE（后向直行）代价不变
  if (child->turn_direction() == TurnDirection::FORWARD || child->turn_direction() == TurnDirection::REVERSE)
  {
    travel_cost = travel_cost_raw;
  }
  else
  {
    // 转向运动（左/右转）需要额外惩罚
    // 原地转向（非前进方向的掉头动作）
    if (turn_dir_ == child->turn_direction())
    {
      // 连续同向转向惩罚（相对较小）
      travel_cost = travel_cost_raw * motion_table.non_straight_penalty;
    }
    else
    {
      // 改变转向方向惩罚（更大）
      travel_cost = travel_cost_raw * (motion_table.non_straight_penalty + motion_table.change_penalty);
    }
  }

  // 后退运动额外惩罚
  // REV_LEFT（后退左转）、REV_RIGHT（后退右转）、REVERSE（后退直行）
  if (child->turn_direction() == TurnDirection::REV_LEFT || child->turn_direction() == TurnDirection::REV_RIGHT ||
      child->turn_direction() == TurnDirection::REVERSE)
  {
    travel_cost *= motion_table.reverse_penalty;
  }

  return travel_cost;
}

}  // namespace rmp