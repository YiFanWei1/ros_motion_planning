/**
 * *********************************************************
 *
 * @file: astar_planner.cpp
 * @brief: A* 路径规划器实现，同时兼容 Dijkstra 与 GBFS 两种退化形式
 * @author: Yang Haodong
 * @date: 2023-12-12
 * @version: 1.2
 *
 * Copyright (c) 2024, Yang Haodong.
 * All rights reserved.
 *
 * --------------------------------------------------------
 *
 * 说明：
 * 1. 标准 A* 使用 f(n) = g(n) + h(n)
 * 2. Dijkstra 可视为 h(n) = 0 的 A*
 * 3. GBFS（Greedy Best First Search）可视为只看 h(n)，忽略 g(n)
 *
 * 这份实现通过两个布尔开关，在同一套搜索骨架上切换三种行为。
 *
 * ********************************************************
 */
#include <queue>          // std::priority_queue，用于实现 open list（开放列表）
#include <vector>         // std::vector
#include <unordered_set>  // 当前文件实际上未使用，保留原实现

#include <costmap_2d/cost_values.h>  // costmap 中各种代价值常量，例如致命障碍物阈值

#include "common/structure/node.h"                     // 通用搜索节点结构 Node
#include "path_planner/graph_planner/astar_planner.h"  // AStarPathPlanner 类声明

using namespace rmp::common::geometry;

namespace rmp::path_planner {

// 8 邻域运动模型。
// 每个元素表示一次“原语动作”：
//   { dx, dy, move_cost }
// 其中：
//   - 四连通方向（上、下、左、右）的移动代价为 1.0
//   - 对角方向的移动代价为 sqrt(2)
//
// A* / Dijkstra / GBFS 都共用这一组动作，只是在节点排序依据上不同。
std::vector<AStarPathPlanner::Node> AStarPathPlanner::motions_ = {
  { 0, 1, 1.0 },           { 1, 0, 1.0 },
  { 0, -1, 1.0 },          { -1, 0, 1.0 },
  { 1, 1, std::sqrt(2) },  { 1, -1, std::sqrt(2) },
  { -1, 1, std::sqrt(2) }, { -1, -1, std::sqrt(2) },
};

/**
 * @brief Construct a new AStar object
 * @param costmap_ros  ROS 中封装好的代价地图对象
 * @param dijkstra     是否使用 Dijkstra 形式（即不使用启发式 h）
 * @param gbfs         是否使用 GBFS 形式（即只使用启发式 h）
 */
AStarPathPlanner::AStarPathPlanner(costmap_2d::Costmap2DROS* costmap_ros, bool dijkstra,
                                   bool gbfs)
  : PathPlanner(costmap_ros) {
  // Dijkstra 和 GBFS 不能同时启用。
  //
  // 原因：
  // - Dijkstra 强调“只累计真实代价 g”
  // - GBFS 强调“只依赖启发代价 h”
  // 两者在决策逻辑上互相冲突，因此这里直接回退为标准 A*。
  if (!(dijkstra && gbfs)) {
    is_dijkstra_ = dijkstra;
    is_gbfs_ = gbfs;
  } else {
    is_dijkstra_ = false;
    is_gbfs_ = false;
  }
};

/**
 * @brief A* implementation
 * @param start   起点，世界坐标系下的 (x, y, theta)
 * @param goal    终点，世界坐标系下的 (x, y, theta)
 * @param path    输出路径，返回世界坐标系下的路径点序列
 * @param expand  输出扩展节点，用于可视化搜索过程
 * @return true if path found, else false
 */
bool AStarPathPlanner::plan(const Point3d& start, const Point3d& goal, Points3d* path,
                            Points3d* expand) {
  // 地图坐标系（栅格索引坐标）下的起终点。
  // validityCheck 会把输入的世界坐标转换成 costmap 对应的地图坐标。
  double m_start_x, m_start_y, m_goal_x, m_goal_y;

  // 检查起点和终点是否合法：
  // 1. 是否位于地图范围内
  // 2. 是否能成功从世界坐标转换到地图坐标
  // 若任一点不合法，则直接返回规划失败。
  if ((!validityCheck(start.x(), start.y(), m_start_x, m_start_y)) ||
      (!validityCheck(goal.x(), goal.y(), m_goal_x, m_goal_y))) {
    return false;
  }

  // 用地图坐标构造起点和终点节点。
  Node start_node(m_start_x, m_start_y);
  Node goal_node(m_goal_x, m_goal_y);

  // 为起点和终点设置一维索引 id。
  // id 一般由二维栅格坐标映射而来，后续 closed_list 和 costmap 查询都要用到。
  start_node.set_id(grid2Index(start_node.x(), start_node.y()));
  goal_node.set_id(grid2Index(goal_node.x(), goal_node.y()));

  // 清空输出容器，避免上一次规划结果残留。
  path->clear();
  expand->clear();

  // open_list（开放列表）：
  // 保存“已经发现但还没正式扩展”的节点。
  // 这里使用优先队列，队首始终是总代价最优的节点。
  std::priority_queue<Node, std::vector<Node>, Node::compare_cost> open_list;

  // closed_list（关闭列表）：
  // 保存“已经扩展过”的节点。
  // 这里使用 unordered_map 而不是简单 set，是因为除了判重外，
  // 后续还需要保留节点本体（尤其是 parent id），用于回溯路径。
  std::unordered_map<int, Node> closed_list;

  // 搜索从起点开始，因此先把起点压入 open_list。
  open_list.push(start_node);

  // 主循环：
  // 只要开放列表不为空，就持续取出当前最优节点进行扩展。
  while (!open_list.empty()) {
    // 从 open_list 中取出当前代价最优的节点。
    // 对于标准 A*，通常是 f = g + h 最小；
    // 对于 Dijkstra，则等价于 g 最小；
    // 对于 GBFS，则等价于 h 最小。
    auto current = open_list.top();
    open_list.pop();

    // 由于同一个节点可能被多次压入优先队列（不同父节点、不同代价），
    // 因此真正出队时要判断它是否已经被处理过。
    // 如果已经在 closed_list 中，说明它是过期条目，直接跳过即可。
    if (closed_list.find(current.id()) != closed_list.end())
      continue;

    // 将当前节点加入 closed_list，表示它已经被“正式扩展”。
    closed_list.insert(std::make_pair(current.id(), current));

    // 记录扩展节点，用于后续可视化搜索过程。
    // 这里存的是地图坐标，不是世界坐标。
    expand->emplace_back(current.x(), current.y());

    // 如果当前节点就是目标节点，说明已经找到一条可行路径。
    if (current == goal_node) {
      // 根据 closed_list 中保存的父子关系，从 goal 回溯到 start。
      const auto& backtrace =
          _convertClosedListToPath<Node>(closed_list, start_node, goal_node);

      // 回溯结果通常是从终点往起点追溯出来的，因此这里用反向迭代器倒过来输出。
      for (auto iter = backtrace.rbegin(); iter != backtrace.rend(); ++iter) {
        // 把地图坐标重新转换回世界坐标，供上层控制器 / 可视化模块使用。
        double wx, wy;
        costmap_->mapToWorld(iter->x(), iter->y(), wx, wy);
        path->emplace_back(wx, wy);
      }
      return true;
    }

    // 遍历当前节点的所有邻接动作，逐个扩展相邻节点。
    for (const auto& motion : motions_) {
      // current + motion 表示：
      // 在当前节点基础上，沿某个离散运动原语生成新节点。
      auto node_new = current + motion;

      // 更新新节点的实际代价 g：
      // g(new) = g(current) + motion_cost
      // 这里的 motion_cost 在 motions_ 中已经给定。
      node_new.set_g(current.g() + motion.g());

      // 计算新节点的一维索引 id。
      node_new.set_id(grid2Index(node_new.x(), node_new.y()));

      // 如果新节点已经在 closed_list 中，说明它已经被扩展过，
      // 就没有必要再次处理。
      if (closed_list.find(node_new.id()) != closed_list.end()) {
        continue;
      }

      // 记录新节点的父节点 id。
      // 之后一旦抵达目标，就可以靠 pid 一路回溯出整条路径。
      node_new.set_pid(current.id());

      // 进行边界和障碍物检查。
      //
      // 需要跳过的情况包括：
      // 1. node_new.id() 越界，说明新节点落到地图范围外
      // 2. 新节点处在致命障碍物或高风险区域
      //
      // 第二个复合条件稍微特殊：
      // - costmap_->getCharMap()[node_new.id()] >= lethal_threshold
      //   说明新节点已经达到障碍阈值
      // - 且该代价 >= 当前节点代价
      //   说明它并没有比当前节点更“安全”
      //
      // 这样写的目的，是为了避免当前节点本身已经落在 inflation 区域时，
      // 规划器完全无法向外“逃离”出来。
      if ((node_new.id() < 0) || (node_new.id() >= map_size_) ||
          (costmap_->getCharMap()[node_new.id()] >=
               costmap_2d::LETHAL_OBSTACLE * config_.obstacle_inflation_factor() &&
           costmap_->getCharMap()[node_new.id()] >=
               costmap_->getCharMap()[current.id()])) {
        continue;
      }

      // 如果不是 Dijkstra 模式，就为新节点计算启发式代价 h。
      //
      // 此处使用欧氏距离作为启发式函数：
      // h(n) = hypot(dx, dy)
      //
      // 语义上：
      // - 标准 A*：使用 g + h
      // - Dijkstra：不使用 h，因此这一段被跳过
      if (!is_dijkstra_) {
        node_new.set_h(
            std::hypot(node_new.x() - goal_node.x(), node_new.y() - goal_node.y()));
      }

      // 如果开启 GBFS（Greedy Best First Search），
      // 就把 g 强制设为 0，表示只看启发式代价 h 来做贪心搜索。
      //
      // 这样会更倾向于“朝着目标猛冲”，通常搜索更快，
      // 但不保证找到最优路径，甚至在复杂障碍环境下更容易绕远。
      if (is_gbfs_) {
        node_new.set_g(0.0);
      }
      // 否则：
      // - 标准 A* 保留刚刚累计得到的真实代价 g
      // - Dijkstra 也是保留 g，只是 h 默认为 0

      // 将新节点压入 open_list，等待后续按优先级展开。
      open_list.push(node_new);
    }
  }

  // 如果 open_list 被耗尽仍然没有到达 goal，
  // 说明当前地图条件下不存在可行路径。
  return false;
}
}  // namespace rmp::path_planner
