/**
 * *********************************************************
 *
 * @file: hybrid_astar_planner.cpp
 * @brief: 包含 Hybrid A* 规划器类
 * @author: Yang Haodong
 * @date: 2025-05-04
 * @version: 1.0
 *
 * Copyright (c) 2025, Yang Haodong.
 * All rights reserved.
 *
 * --------------------------------------------------------
 *
 * Hybrid A* 算法简介：
 * - 结合了传统 A* 算法的高效性和连续空间搜索的优点
 * - 通过考虑车辆运动学约束（最小转弯半径）生成可行的曲线路径
 * - 使用 Dubins 曲线作为启发式函数，引导搜索向目标点方向进行
 * - 支持解析扩展（Analytic Expansion）加速搜索过程
 *
 * ********************************************************
 */
#include "common/util/visualizer.h"
#include "common/math/math_helper.h"
#include "common/geometry/collision_checker.h"
#include "path_planner/graph_planner/hybrid_astar_planner/hybrid_astar_planner.h"

using namespace rmp::common::util;
using namespace rmp::common::math;
using namespace rmp::common::geometry;
using namespace rmp::common::structure;

namespace rmp::path_planner {
// 静态成员变量定义，供所有实例共享
// HybridAStarMotionTable：运动学模型表，包含车辆的运动约束和运动基元
HybridAStarMotionTable HybridAStarPathPlanner::motion_table_;

// 定义网格运动模型（8连通方向，用于障碍物启发式计算）
// 每个Node包含：(dx, dy, 代价)
// 0,1: 北, 1,0: 东, 0,-1: 南, -1,0: 西
// 1,1: 东北, 1,-1: 东南, -1,1: 西北, -1,-1: 西南
std::vector<Node<int>> HybridAStarPathPlanner::grid_motions_ = {
  { 0, 1, 1.0 },           { 1, 0, 1.0 },
  { 0, -1, 1.0 },          { -1, 0, 1.0 },
  { 1, 1, std::sqrt(2) },  { 1, -1, std::sqrt(2) },
  { -1, 1, std::sqrt(2) }, { -1, -1, std::sqrt(2) },
};

/**
 * @brief Construct a new Hybrid A* 规划器对象
 * @param costmap_ros  代价地图接口，用于获取环境障碍物信息
 *
 * 构造函数主要完成以下工作：
 * 1. 调用基类构造函数初始化路径规划器
 * 2. 从配置中获取 Hybrid A* 算法参数
 * 3. 将最小转弯半径从实际尺寸转换为像素单位
 * 4. 根据运动模型（DUBINS）初始化运动学模型表
 */
HybridAStarPathPlanner::HybridAStarPathPlanner(costmap_2d::Costmap2DROS* costmap_ros)
  : PathPlanner(costmap_ros) {
  hybrid_astar_config_ = config_.graph_planner().hybrid_astar_planner();
  // 计算最小转弯半径对应的像素数量，用于运动模型初始化
  // 分辨率 = 实际距离 / 像素数，因此像素数 = 实际距离 / 分辨率
  const double minimum_turning_info_in_pixel =
      hybrid_astar_config_.minimum_turning_radius() /
      costmap_ros->getCostmap()->getResolution();

  // 根据运动模型类型初始化运动表
  // DUBINS 模型：假设车辆只能前进，最小转弯半径约束下的曲线运动
  if (hybrid_astar_config_.motion_model() ==
      pb::path_planner::MotionModel::DUBINS_UNSPECIFIED) {
    motion_table_.initDubins(hybrid_astar_config_.dim_3_size(),  // 角度离散化方向数
                             minimum_turning_info_in_pixel,       // 最小转弯半径(像素)
                             costmap_->getSizeInCellsX(),         // 地图宽度
                             hybrid_astar_config_.curve_sample_ratio(),         // 曲线采样比率
                             hybrid_astar_config_.change_penalty(),             // 方向变化惩罚
                             hybrid_astar_config_.non_straight_penalty(),       // 非直行惩罚
                             hybrid_astar_config_.reverse_penalty(),             // 后退惩罚
                             hybrid_astar_config_.retrospective_penalty());     // 回顾惩罚
  } else {
    R_ERROR << "Invalid motion model for HybridAStarPathPlanner";
  }
}

/**
 * @brief 创建从起点到终点的路径，同时记录扩展的节点
 * @param start    起点位姿，格式为 (x, y, theta)，单位为米和弧度
 * @param goal     目标点位置，格式为 (x, y, theta)
 * @param path     输出参数，生成的路径点序列，包含 (x, y, theta)
 * @param expand   输出参数，搜索过程中扩展的所有节点，用于可视化
 * @return true 如果成功生成路径，false 否则
 *
 * 规划流程：
 * 1. 坐标验证：将世界坐标转换为地图坐标，检查是否有效
 * 2. 路径复用：如果目标点未变且上次路径无碰撞，直接复用后半段路径
 * 3. 核心搜索：调用 createPath 执行 Hybrid A* 搜索算法
 * 4. 坐标转换：将地图坐标转回世界坐标
 */
bool HybridAStarPathPlanner::plan(const Point3d& start, const Point3d& goal,
                                  Points3d* path, Points3d* expand) {
  // 将世界坐标转换为地图坐标，并进行有效性验证
  // validityCheck 会检查点是否在地图范围内以及是否处于自由空间
  double m_start_x, m_start_y, m_goal_x, m_goal_y;
  if ((!validityCheck(start.x(), start.y(), m_start_x, m_start_y)) ||
      (!validityCheck(goal.x(), goal.y(), m_goal_x, m_goal_y))) {
    return false;
  }
  path->clear();
  expand->clear();

  // 路径复用机制：如果目标点未变，检查上次路径是否仍然有效
  // 这样可以避免在障碍物未变化时重复搜索，提升实时性
  if ((!last_path_.empty()) && (goal_ == goal)) {
    bool is_collision = false;
    Points3d::iterator closest_iter;
    double min_dist = std::numeric_limits<double>::max();
    // 遍历上次路径的每个点，检查是否与新起点足够接近且无碰撞
    for (auto iter = last_path_.begin(); iter != last_path_.end(); ++iter) {
      unsigned int mx, my;
      costmap_->worldToMap((*iter).x(), (*iter).y(), mx, my);
      // 如果路径点与障碍物碰撞，则需要重新规划
      if (isCollision(grid2Index(mx, my))) {
        is_collision = true;
        break;
      }
      // 找到距离新起点最近的路径点
      double dist = std::hypot((*iter).x() - start.x(), (*iter).y() - start.y());
      if (dist < min_dist) {
        min_dist = dist;
        closest_iter = iter;
      }
    }
    // 路径无碰撞，直接复用从最近点开始的后半段路径
    if (!is_collision) {
      for (auto iter = closest_iter; iter != last_path_.end(); ++iter) {
        path->emplace_back((*iter).x(), (*iter).y(), (*iter).theta());
      }
      last_path_ = *path;
      return true;
    } else {
      // 路径有碰撞，清空旧路径，准备重新规划
      last_path_.clear();
    }
  }

  // 更新目标点（缓存）
  goal_ = goal;
  Points3d path_in_map;

  // 计算起点和目标点的朝向离散化索引
  // Hybrid A* 将连续角度离散化为有限个方向 bins，便于状态空间搜索
  // 使用 getOrientationBin 将弧度值转换为方向索引
  if (createPath({ m_start_x, m_start_y,
                   static_cast<double>(motion_table_.getOrientationBin(start.theta())) },
                 { m_goal_x, m_goal_y,
                   static_cast<double>(motion_table_.getOrientationBin(goal.theta())) },
                 &path_in_map, expand)) {
    // 反转路径顺序（从目标到起点的回溯结果变为从起点到目标）
    for (auto iter = path_in_map.rbegin(); iter != path_in_map.rend(); ++iter) {
      // 将地图坐标转换为世界坐标
      double wx, wy;
      costmap_->mapToWorld(iter->x(), iter->y(), wx, wy);
      path->emplace_back(wx, wy, iter->theta());
    }
    // 缓存路径供下次复用
    last_path_ = *path;
    return true;
  }

  return false;
}

/**
 * @brief 创建从起点到终点的路径，执行 Hybrid A* 核心搜索算法
 * @param start    起点位姿（地图坐标），格式为 (x, y, theta_idx)
 * @param goal     目标点位置（地图坐标），格式为 (x, y, theta_idx)
 * @param path     输出参数，生成的路径点序列
 * @param expand   输出参数，搜索过程中扩展的所有节点
 * @return true 如果成功生成路径，false 否则
 *
 * Hybrid A* 搜索算法主循环：
 * 1. 初始化：将起点加入开放列表，设置累积代价为0
 * 2. 主循环（迭代扩展节点直到找到目标或达到最大迭代次数）：
 *    a) 从开放列表中取出代价最小的节点（Nbest）
 *    b) 标记该节点为已访问（加入关闭列表）
 *    c) 尝试解析扩展：检查是否可以直接用 Dubins 曲线连接到目标
 *    d) 检查是否到达目标或接近目标（达到容差范围）
 *    e) 扩展当前节点的所有有效邻居节点
 *    f) 更新邻居节点的代价和父节点，重新加入开放列表
 * 3. 回溯：根据目标节点的父指针链重建完整路径
 */
bool HybridAStarPathPlanner::createPath(const Point3d& start, const Point3d& goal,
                                        Points3d* path, Points3d* expand) {
  // 清空图结构和优先队列，准备新的搜索
  clearGraph();
  clearQueue();

  // best_heuristic_node_: 记录启发式代价最小的节点，用于在无法精确到达目标时返回近似解
  // 格式为 {启发式代价, 节点索引}
  best_heuristic_node_ = { std::numeric_limits<float>::max(), 0 };

  // 将起点和终点添加到图中，获取对应的节点指针
  // getIndex 将 3D 状态 (x, y, theta_idx) 转换为一维索引
  auto start_node = addToGraph(getIndex(start));
  auto goal_node = addToGraph(getIndex(goal));

  // 预计算障碍物启发式代价图（基于 Dijkstra 算法）
  // obstacle_hmap_[y][x] 表示从 (x,y) 位置到目标点的最小障碍物感知代价
  // 这个启发式引导搜索绕过障碍物区域
  precomputeObstacleHeuristic(goal_node);

  // 将起点加入开放列表（优先队列），使用 f(n) = g(n) + h(n) 排序
  // 初始时 g(start) = 0，因此优先级最高
  addToQueue(0.0, start_node);
  start_node->setAccumulatedCost(0.0);

  // neighbors: 存储当前节点的邻居节点列表
  std::vector<NodeHybrid::NodePtr> neighbors;
  NodeHybrid::NodePtr neighbor = nullptr;

  // 主循环：迭代扩展节点
  int iterations = 0, approach_iterations = 0;
  while (iterations < hybrid_astar_config_.max_iterations() && !queue_.empty()) {
    // 1) 从开放列表中取出代价最小的节点（Nbest = Next Best）
    // 优先队列队首元素即为 f(n) = g(n) + h(n) 最小的节点
    NodeHybrid::NodePtr current_node = queue_.top().second;
    queue_.pop();

    // 记录扩展的节点（用于RViz可视化显示搜索树）
    // 将离散化的角度索引转换回弧度值
    expand->emplace_back(current_node->pose().x(), current_node->pose().y(),
                         motion_table_.getAngleFromBin(current_node->pose().theta()));

    // 2) 检查节点是否已在关闭列表中（可能因其他路径更新而重复取出）
    if (current_node->is_visited()) {
      continue;
    }
    iterations++;

    // 2.1) 标记当前节点为已访问（加入关闭列表）
    current_node->visited();

    // 2.2) 尝试解析扩展：检查是否可以直接用 Dubins 曲线连接当前节点到目标
    // 这是 Hybrid A* 的关键优化，可以跳过大量中间搜索步骤
    NodeHybrid::NodePtr expansion_result = tryAnalyticExpansion(current_node, goal_node);
    if (expansion_result != nullptr) {
      // 解析扩展成功，当前节点指向扩展结果（可能是目标节点）
      current_node = expansion_result;
    }

    // 3) 目标检测：检查是否到达目标节点
    if (current_node == goal_node) {
      // 成功到达目标，回溯重建路径
      return backtracePath(current_node, path);
    } else if (best_heuristic_node_.first <
               hybrid_astar_config_.goal_tolerance()) {
      // 未精确到达但已接近目标区域
      // approach_iterations 用于计数连续接近目标的迭代次数
      approach_iterations++;
      if (approach_iterations >= hybrid_astar_config_.max_approach_iterations()) {
        // 达到最大接近迭代次数，返回启发式最优的节点作为近似解
        NodeHybrid::NodePtr node_ptr = &(graph_.at(best_heuristic_node_.second));
        return backtracePath(node_ptr, path);
      }
    }

    // 4) 扩展当前节点的所有未访问邻居节点
    neighbors.clear();
    // getNeighbors 根据运动学模型生成当前状态下的可达邻居
    getNeighbors(current_node, neighbors);
    for (auto neighbor_iterator = neighbors.begin(); neighbor_iterator != neighbors.end();
         ++neighbor_iterator) {
      neighbor = *neighbor_iterator;

      // 4.1) 计算到达该邻居节点的累积代价 g(n)
      // 累积代价 = 当前节点代价 + 当前节点到邻居的转移代价
      // 转移代价由运动学模型决定，考虑距离、转弯、方向变化等因素
      double g_cost = current_node->accumulated_cost() +
                      current_node->getTraversalCost(neighbor, motion_table_);

      // 4.2) 检查新路径是否比已有路径更优（路径更新条件）
      // 只有当新代价更低时才更新（类似 Dijkstra 的放松操作）
      if (g_cost < neighbor->accumulated_cost()) {
        // 更新邻居节点的累积代价
        neighbor->setAccumulatedCost(g_cost);
        // 设置父节点指针，用于回溯
        neighbor->parent = current_node;
        // 4.3) 将邻居加入开放列表，优先级为 f(n) = g(n) + h(n)
        // lamda_h 参数用于调节启发式权重（>1时为加权A*，加快搜索但可能次优）
        addToQueue(g_cost + hybrid_astar_config_.lamda_h() *
                                getHeuristicCost(neighbor, goal_node),
                   neighbor);
      }
    }
  }

  // 搜索耗尽：如果启发式最优节点在容差范围内，返回该近似解
  if (best_heuristic_node_.first < hybrid_astar_config_.goal_tolerance()) {
    NodeHybrid::NodePtr node_ptr = &(graph_.at(best_heuristic_node_.second));
    return backtracePath(node_ptr, path);
  }

  // 无法找到有效路径
  return false;
}

/**
 * @brief 计算给定节点的组合启发式代价（障碍物启发式和距离启发式的最大值）
 * @param node 当前节点指针
 * @param goal 目标节点指针
 * @return 启发式代价估计值
 *
 * 启发式函数设计原则：
 * - 必须满足 admissibility（可采纳性）：h(n) ≤ h*(n)，即不超过实际最小代价
 * - Hybrid A* 使用最大值的目的是确保启发式不会低估任何一种约束
 *
 * @see getObstacleHeuristic() 获取障碍物感知启发式
 * @see getDistanceHeuristic() 获取基于 Dubins 曲线长度的距离启发式
 */
double HybridAStarPathPlanner::getHeuristicCost(const NodeHybrid::NodePtr& node,
                                                const NodeHybrid::NodePtr& goal) const {
  // 返回两种启发式的最大值，确保满足可采纳性
  return std::max(getObstacleHeuristic(node), getDistanceHeuristic(node, goal));
}

/**
 * @brief 计算给定节点的障碍物启发式代价
 * @param node 当前节点指针
 * @return 从当前节点位置到目标点的最小障碍物感知代价
 *
 * 障碍物启发式原理：
 * - 基于预计算的 Dijkstra 距离图 obstacle_hmap_
 * - 表示在不考虑运动学约束的情况下，绕过障碍物的最短路径代价
 * - 用于引导搜索避开障碍物密集区域
 *
 * @note obstacle_hmap_ 由 precomputeObstacleHeuristic() 在搜索开始前预计算
 */
double
HybridAStarPathPlanner::getObstacleHeuristic(const NodeHybrid::NodePtr& node) const {
  const int x = static_cast<int>(node->pose().x());
  const int y = static_cast<int>(node->pose().y());
  const int height = costmap_->getSizeInCellsY();
  const int width = costmap_->getSizeInCellsX();

  // 边界检查，防止越界访问
  if (x < 0 || x >= width || y < 0 || y >= height) {
    R_ERROR << "Position at " << x << ", " << y << " is out of the map.";
  }

  // 返回从 (x,y) 到目标的预计算最短距离（Dijkstra 代价）
  return obstacle_hmap_[y][x];
}

/**
 * @brief 计算给定节点到目标点的距离启发式代价
 * @param node 当前节点指针
 * @param goal 目标节点指针
 * @return 基于 Dubins 曲线长度的距离估计
 *
 * 距离启发式原理：
 * - 使用 Dubins 曲线生成器计算两状态间的最短无碰撞路径长度
 * - Dubins 曲线假设车辆只能以最小转弯半径前进
 * - 曲线由圆弧和直线段组成，最短路径只有6种可能（LSL, LSR, LRL, RSL, RSR, RLR）
 *
 * @note 如果曲线生成失败（路径完全被障碍物阻塞），返回 -1
 * @see HybridAStarMotionTable::curve_gen 用于实际生成曲线的生成器对象
 */
double HybridAStarPathPlanner::getDistanceHeuristic(
    const NodeHybrid::NodePtr& node, const NodeHybrid::NodePtr& goal) const {
  Points3d motion_path;
  // 构造起点和目标点的 3D 位姿（包含方向信息）
  Point3d from(node->pose().x(), node->pose().y(),
               motion_table_.getAngleFromBin(node->pose().theta()));
  Point3d to(goal->pose().x(), goal->pose().y(),
             motion_table_.getAngleFromBin(goal->pose().theta()));

  // 尝试生成 Dubins 曲线
  if (motion_table_.curve_gen->generation(from, to, motion_path)) {
    // 累加曲线各段长度，计算总路径距离
    double dist = 0.0;
    for (size_t i = 0; i < motion_path.size() - 1; ++i) {
      dist += std::hypot(motion_path[i].x() - motion_path[i + 1].x(),
                         motion_path[i].y() - motion_path[i + 1].y());
    }
    return dist;
  } else {
    // 曲线生成失败，可能是起点和终点相距太远或角度差太大
    R_WARN << "Heuristic curve generation failed.";
    return -1;
  }
}

/**
 * @brief 预计算基于障碍物的启发式代价图
 * @param goal 目标节点指针
 * @return true 如果成功计算，false 如果目标在障碍物中
 *
 * 实现原理（Dijkstra 算法）：
 * 1. 初始化：创建与代价地图同大小的 2D 数组，初始值为无穷大
 * 2. 设置目标点代价为 0，加入优先队列
 * 3. 循环扩展：
 *    - 取出当前代价最小的格子
 *    - 对 8 个方向的邻居进行放松操作
 *    - 如果发现更短路径，更新代价并加入队列
 * 4. 完成后，obstacle_hmap_[y][x] 表示从 (x,y) 到目标的最短网格距离
 *
 * @note 网格距离使用 8 连通邻域，对角线移动代价为 √2
 * @note 不可达的格子（被障碍物完全包围）代价设为 -1
 */
bool HybridAStarPathPlanner::precomputeObstacleHeuristic(
    const NodeHybrid::NodePtr& goal) {
  const int goal_x = static_cast<int>(goal->pose().x());
  const int goal_y = static_cast<int>(goal->pose().y());
  const int height = costmap_->getSizeInCellsY();
  const int width = costmap_->getSizeInCellsX();
  const int idx = grid2Index(goal->pose().x(), goal->pose().y());

  // 确保目标点在自由空间中
  if (isCollision(goal->pose())) {
    R_ERROR << "Goal not in free space";
    return false;
  }

  // 步骤1：初始化启发式地图，所有位置初始代价设为无穷大
  obstacle_hmap_.clear();
  obstacle_hmap_.resize(height);
  for (auto& row : obstacle_hmap_) {
    row.resize(width, std::numeric_limits<double>::infinity());
  }
  // 目标点自身代价为 0
  obstacle_hmap_[goal_y][goal_x] = 0.0;

  // 步骤2：创建 Dijkstra 优先队列
  // QueueElement 格式：{距离代价, {y坐标, x坐标}}
  using QueueElement = std::pair<float, std::pair<int, int>>;
  std::priority_queue<QueueElement, std::vector<QueueElement>, std::greater<>> queue;
  queue.emplace(0.0f, std::make_pair(goal_y, goal_x));

  // 步骤3：Dijkstra 主循环
  while (!queue.empty()) {
    const auto node = queue.top();
    float curr_cost = node.first;
    int y = node.second.first;
    int x = node.second.second;
    queue.pop();

    // 跳过已处理的节点（可能因多次入队而重复）
    if (curr_cost > obstacle_hmap_[y][x]) {
      continue;
    }

    // 遍历 8 个方向的邻居
    for (const auto& motion : grid_motions_) {
      const int ny = y + motion.y();
      const int nx = x + motion.x();

      // 边界检查
      if (nx < 0 || nx >= width || ny < 0 || ny >= height)
        continue;

      // 跳过障碍物格子
      if (isCollision({ static_cast<double>(nx), static_cast<double>(ny) }))
        continue;

      // 计算经过当前节点到达邻居的新代价
      const double new_cost = curr_cost + motion.g();

      // 如果发现更短的路径，则更新
      if (new_cost < obstacle_hmap_[ny][nx]) {
        obstacle_hmap_[ny][nx] = new_cost;
        queue.emplace(new_cost, std::make_pair(ny, nx));
      }
    }
  }

  // 步骤4：后处理，将不可达格子的无穷大代价替换为 -1
  // 这便于后续处理和调试
  for (auto& row : obstacle_hmap_) {
    for (auto& val : row) {
      if (std::isinf(val)) {
        val = -1.0;
      }
    }
  }
  return true;
}

/**
 * @brief 尝试使用解析扩展直接连接当前节点到目标
 * @param node 当前节点指针
 * @param goal 目标节点指针
 * @return 如果扩展成功返回目标节点指针，失败返回 nullptr
 *
 * 解析扩展原理：
 * - 当搜索到目标附近时，尝试用 Dubins 曲线直接连接到目标
 * - 如果曲线完全在自由空间中，则可以跳过中间节点的搜索
 * - 这是 Hybrid A* 算法的重要优化，显著减少搜索节点数量
 *
 * 执行步骤：
 * 1. 检查当前节点到目标的启发式代价是否小于阈值
 * 2. 生成 Dubins 曲线
 * 3. 逐点检查曲线是否与障碍物碰撞
 * 4. 如果无碰撞，创建中间节点链表，并设置父子关系
 */
NodeHybrid::NodePtr HybridAStarPathPlanner::tryAnalyticExpansion(
    const NodeHybrid::NodePtr& node, const NodeHybrid::NodePtr& goal) {
  // 步骤1：距离检查 - 启发式代价过大时跳过解析扩展
  // analytic_expansion_max_length 定义了解析扩展的最大有效距离
  // 将像素单位转换为地图单位（除以分辨率）
  if (getHeuristicCost(node, goal) >
      hybrid_astar_config_.analytic_expansion_max_length() / costmap_->getResolution()) {
    return nullptr;
  }

  // 步骤2：构造起点和目标点，生成 Dubins 曲线
  Points3d motion_path;
  Point3d from(node->pose().x(), node->pose().y(),
               motion_table_.getAngleFromBin(node->pose().theta()));
  Point3d to(goal->pose().x(), goal->pose().y(),
             motion_table_.getAngleFromBin(goal->pose().theta()));
  if (motion_table_.curve_gen->generation(from, to, motion_path)) {
    // 清空之前的扩展节点记录
    expansions_node_.clear();
    NodeHybrid::NodePtr prev = node;  // 前一个节点，用于设置父子关系

    // 步骤3：遍历曲线的中间点（跳过起点和终点）
    for (size_t i = 1; i < motion_path.size() - 1; i++) {
      auto& pose = motion_path[i];
      // 将连续角度转换为离散化的方向索引
      pose.setTheta(motion_table_.getOrientationBin(pose.theta()));

      // 步骤4：碰撞检测 - 任何一点碰撞则扩展失败
      if (isCollision(pose)) {
        return nullptr;
      }

      // 创建新的 Hybrid 节点并设置属性
      NodeHybrid::NodePtr n = new NodeHybrid(getIndex(pose));
      n->setPose(pose);
      n->parent = prev;  // 设置父节点指针，形成链表
      n->visited();      // 标记为已访问，避免后续重复处理
      expansions_node_.push_back(n);
      prev = n;
    }

    // 步骤5：设置目标节点的父指针，完成解析扩展
    goal->parent = prev;
    goal->visited();
    return goal;
  }

  // 曲线生成失败
  return nullptr;
}

/**
 * @brief 从给定节点回溯重建完整路径
 * @param node 路径的终节点（通常是目标节点）
 * @param path 输出参数，重建的路径点序列（包含 x, y, theta）
 * @return true 如果成功重建路径，false 如果节点没有父节点
 *
 * 回溯原理：
 * - 通过父节点指针链表从终点向起点追溯
 * - 每个节点的 parent 指针指向前一个节点
 * - 依次收集所有节点，最后反转得到从起点到终点的路径
 *
 * @note 返回的路径中 theta 为弧度值（而非离散化索引）
 */
bool HybridAStarPathPlanner::backtracePath(NodeHybrid::NodePtr& node, Points3d* path) {
  // 检查节点是否有有效的父节点
  if (!node->parent) {
    return false;
  }

  // 从终点开始，沿着父指针链回溯到起点
  NodeHybrid::NodePtr current_node = node;
  while (current_node->parent) {
    // 收集当前节点位姿
    path->push_back(current_node->pose());
    // 将离散化的角度索引转换为弧度值
    path->back().setTheta(motion_table_.getAngleFromBin(path->back().theta()));
    // 移动到父节点
    current_node = current_node->parent;
  }

  // 添加起点的位姿（最后一个节点，parent 为空）
  path->push_back(current_node->pose());
  path->back().setTheta(motion_table_.getAngleFromBin(path->back().theta()));

  // 此时路径是从终点到起点的顺序，需要在调用处反转
  return true;
}

/**
 * @brief 获取给定节点的所有有效邻居节点
 * @param node      当前节点指针
 * @param neighbors 输出参数，存储所有可达且无碰撞的邻居节点
 *
 * 邻居生成原理：
 * - 根据运动学模型（motion_table_）生成当前状态下的可达运动基元
 * - 运动基元定义了车辆可以从当前状态前进到的离散化下一状态
 * - 对每个候选邻居检查：索引是否有效、是否已访问、是否碰撞
 * - 只有通过所有检查的邻居才会被加入邻居列表
 *
 * @see HybridAStarMotionTable::getMotionPrimitives 用于生成运动基元
 */
void HybridAStarPathPlanner::getNeighbors(const NodeHybrid::NodePtr& node,
                                          std::vector<NodeHybrid::NodePtr>& neighbors) {
  // 计算图索引空间的最大值，用于边界检查
  const uint64_t max_index = static_cast<uint64_t>(costmap_->getSizeInCellsX()) *
                             static_cast<uint64_t>(costmap_->getSizeInCellsY()) *
                             static_cast<uint64_t>(hybrid_astar_config_.dim_3_size());
  NodeHybrid::NodePtr neighbor = nullptr;

  // 获取当前节点姿态对应的运动基元列表
  const auto& projections = motion_table_.getMotionPrimitives(node->pose());
  for (size_t i = 0; i < projections.size(); ++i) {
    // 构造新姿态
    Point3d new_pose(projections[i].x(), projections[i].y(), projections[i].theta());
    const int index = getIndex(new_pose);

    // 检查索引是否在有效范围内
    if (index < max_index) {
      // 将节点添加到图中（如果已存在则返回已有节点）
      neighbor = addToGraph(index);

      // 只处理未访问的节点
      if (!neighbor->is_visited()) {
        neighbor->setPose(new_pose);

        // 检查新姿态是否与障碍物碰撞
        if (!isCollision(neighbor->pose())) {
          // 记录运动基元索引和转向方向（用于计算转移代价）
          neighbor->setMotionPrimitiveIndex(i, projections[i].turn_dir());
          neighbors.push_back(neighbor);
        }
      }
    }
  }
}

/**
 * @brief 碰撞检测：检查给定姿态是否与障碍物碰撞
 * @param pose 待检测的姿态，格式为 (x, y, theta)
 * @return true 如果姿态在障碍物中，false 如果在自由空间
 *
 * 碰撞检测机制：
 * - 调用 collision_checker_ 的 inCollision 方法
 * - 参数 true 表示启用膨胀（inflation）检查
 * - 膨胀机制使机器人沿着障碍物边缘行驶而不贴边
 *
 * @see CollisionChecker 用于实际执行碰撞检测的类
 */
bool HybridAStarPathPlanner::isCollision(const Point3d& pose) {
  return collision_checker_->inCollision(pose.x(), pose.y(), true);
}

/**
 * @brief 将节点添加到搜索图中
 * @param index 节点在图中的唯一索引
 * @return 指向图中该节点的指针
 *
 * 图管理机制：
 * - 使用 unordered_map 存储节点，键为节点索引
 * - 如果节点已存在，直接返回已有节点的引用
 * - 如果节点不存在，创建新节点并设置其初始位姿
 *
 * @note 索引通过 getIndex() 从 3D 位姿 (x, y, theta) 计算得到
 */
NodeHybrid::NodePtr HybridAStarPathPlanner::addToGraph(const uint64_t& index) {
  auto iter = graph_.find(index);
  if (iter != graph_.end()) {
    // 节点已存在，返回已有节点的引用
    return &(iter->second);
  }
  // 节点不存在，创建新节点
  auto node = NodeHybrid(index);
  node.setPose(getPose(index));
  return &(graph_.emplace(index, node).first->second);
}

/**
 * @brief 清空搜索图，释放已搜索节点的内存
 *
 * 清空策略：
 * - 创建空图并与成员变量交换，实现高效清空
 * - 这种方式比逐个删除更高效，因为不需要调用析构函数
 * - 预分配 default_graph_size 大小的空间，减少后续扩容 开销
 */
void HybridAStarPathPlanner::clearGraph() {
  Graph g;
  std::swap(graph_, g);
  graph_.reserve(hybrid_astar_config_.default_graph_size());
}

/**
 * @brief 将节点加入开放列表（优先队列）
 * @param cost 节点的总代价 f(n) = g(n) + h(n)，用于确定优先级
 * @param node 待加入开放列表的节点指针
 *
 * 开放列表机制：
 * - 使用最小堆优先队列实现，按代价升序排列
 * - 队首元素始终是 f(n) 值最小的节点
 * - 节点可能被多次加入（当发现更优路径时）
 */
void HybridAStarPathPlanner::addToQueue(const double& cost, NodeHybrid::NodePtr& node) {
  queue_.emplace(QueueNode(cost, node));
}

/**
 * @brief 清空开放列表（优先队列）
 *
 * 清空策略：
 * - 创建空优先队列并与成员变量交换
 * - 避免逐个弹出元素的额外开销
 */
void HybridAStarPathPlanner::clearQueue() {
  Queue q;
  std::swap(queue_, q);
}

/**
 * @brief 检查给定节点是否到达目标
 * @param node 当前节点指针
 * @param goal 目标节点指针
 * @return true 如果节点在目标容差范围内，false 否则
 *
 * 到达判定条件：
 * - 使用欧几里得距离度量位置差异
 * - 使用角度差度量方向差异
 * - 当位置和角度差异的平方和小于阈值时，认为到达目标
 *
 * @note 阈值使用 kMathEpsilon（极小值），要求精确到达
 */
bool HybridAStarPathPlanner::isReachGoal(const NodeHybrid::NodePtr& node,
                                         const NodeHybrid::NodePtr& goal) const {
  const double dx = node->pose().x() - goal->pose().x();
  const double dy = node->pose().y() - goal->pose().y();
  const double dtheta = node->pose().theta() - goal->pose().theta();
  return (dx * dx + dy * dy + dtheta * dtheta) < kMathEpsilon;
}
}  // namespace rmp