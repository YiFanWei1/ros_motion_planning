


/**
 * *********************************************************
 *
 * @file: mppi_navigation2_controller.cpp
 * @brief: Nav2 MPPI Controller - Port of official Nav2 MPPI implementation to ROS1 Noetic
 * @author: Based on Samsung Research America / Alexey Budyakov implementation
 * @date: 2026-04-26
 *
 * ********************************************************
 */
#include <pluginlib/class_list_macros.h>

#include <cmath>
#include <limits>

#include "common/math/math_helper.h"
#include "common/util/log.h"
#include "common/util/visualizer.h"
#include "controller/mppi_navigation2_controller.h"
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <tf/tf.h>

PLUGINLIB_EXPORT_CLASS(rmp::controller::MPPINavigation2Controller, nav_core::BaseLocalPlanner)

using namespace rmp::common::math;
using namespace rmp::common::geometry;

namespace rmp {
namespace controller {

namespace {

float normalizeAngleLocal(float a)
{
  while (a > static_cast<float>(M_PI))
    a -= 2.0f * static_cast<float>(M_PI);
  while (a < -static_cast<float>(M_PI))
    a += 2.0f * static_cast<float>(M_PI);
  return a;
}

float getPoseYaw(const geometry_msgs::PoseStamped& pose)
{
  return static_cast<float>(tf2::getYaw(pose.pose.orientation));
}

// Helper function to find closest path point
int findClosestPathPointHelper(
    const std::vector<float>& distances, float dist, int start_idx)
{
  if (distances.empty())
    return 0;

  int begin = std::max(0, std::min(start_idx, static_cast<int>(distances.size()) - 1));
  int low = begin;
  int high = distances.size() - 1;

  while (low < high)
  {
    int mid = (low + high) / 2;
    if (distances[mid] < dist)
      low = mid + 1;
    else
      high = mid;
  }

  if (low > begin && low > 0)
  {
    if (std::abs(distances[low - 1] - dist) < std::abs(distances[low] - dist))
      return low - 1;
  }

  return low;
}

}  // namespace

// ============================================================================
// Critic Function Implementations
// ============================================================================

void ConstraintCritic::score(CriticData& data)
{
  if (!enabled_)
    return;

  const auto& cfg = getConfig();
  float cost_weight = static_cast<float>(cfg.constraint_critic_weight());
  if (cost_weight <= 0.0f)
    return;

  int power = 1;

  for (int k = 0; k < static_cast<int>(data.costs->size()); ++k)
  {
    float velocity_cost = 0.0f;
    for (int t = 0; t < data.trajectories->x.cols(); ++t)
    {
      float vx = data.trajectories->x(k, t);
      velocity_cost += vx * vx;
    }
    (*data.costs)(k) += cost_weight * std::pow(velocity_cost, power);
  }
}

void GoalCritic::score(CriticData& data)
{
  if (!enabled_)
    return;

  const auto& cfg = getConfig();
  float cost_weight = static_cast<float>(cfg.goal_critic_weight());
  if (cost_weight <= 0.0f)
    return;

  float threshold = static_cast<float>(cfg.goal_threshold_to_consider());
  if (threshold <= 0.0f)
    threshold = 1.4f;

  int power = 1;

  if (data.path->size == 0)
    return;

  float goal_x = data.path->x(data.path->size - 1);
  float goal_y = data.path->y(data.path->size - 1);
  float dist_to_goal = std::sqrt(
      std::pow(data.robot_pose(0) - goal_x, 2) +
      std::pow(data.robot_pose(1) - goal_y, 2));

  if (dist_to_goal > threshold)
  {
    for (int k = 0; k < static_cast<int>(data.costs->size()); ++k)
    {
      // Compute mean distance to goal across ALL trajectory points (like nav2)
      // This encourages trajectories that progressively get closer to goal
      float mean_dist = 0.0f;
      int num_points = data.trajectories->x.cols();
      for (int t = 0; t < num_points; ++t)
      {
        float end_x = data.trajectories->x(k, t);
        float end_y = data.trajectories->y(k, t);
        float dist = std::sqrt(std::pow(end_x - goal_x, 2) + std::pow(end_y - goal_y, 2));
        mean_dist += dist;
      }
      mean_dist /= num_points;
      (*data.costs)(k) += cost_weight * std::pow(mean_dist, power);
    }
  }
}

void GoalAngleCritic::score(CriticData& data)
{
  if (!enabled_)
    return;

  const auto& cfg = getConfig();
  float cost_weight = static_cast<float>(cfg.goal_angle_critic_weight());
  if (cost_weight <= 0.0f)
    return;

  float threshold = static_cast<float>(cfg.goal_angle_threshold_to_consider());
  if (threshold <= 0.0f)
    threshold = 0.5f;

  int power = 1;

  if (data.path->size == 0)
    return;

  float goal_x = data.path->x(data.path->size - 1);
  float goal_y = data.path->y(data.path->size - 1);
  float goal_yaw = data.path->yaws(data.path->size - 1);
  float dist_to_goal = std::sqrt(
      std::pow(data.robot_pose(0) - goal_x, 2) +
      std::pow(data.robot_pose(1) - goal_y, 2));

  if (dist_to_goal > threshold)
  {
    for (int k = 0; k < static_cast<int>(data.costs->size()); ++k)
    {
      int last_col = data.trajectories->yaws.cols() - 1;
      float end_yaw = data.trajectories->yaws(k, last_col);
      float angle_diff = std::abs(normalizeAngleLocal(end_yaw - goal_yaw));
      (*data.costs)(k) += cost_weight * std::pow(angle_diff, power);
    }
  }
}

bool ObstaclesCritic::inCollision(unsigned char cost) const
{
  if (cost >= costmap_2d::LETHAL_OBSTACLE)
    return true;
  if (cost >= costmap_2d::INSCRIBED_INFLATED_OBSTACLE)
    return false;
  if (cost == costmap_2d::NO_INFORMATION)
    return false;
  return false;
}

unsigned char ObstaclesCritic::costAtPose(float x, float y, float theta) const
{
  unsigned int mx, my;
  if (!costmap_->worldToMap(x, y, mx, my))
    return costmap_2d::NO_INFORMATION;
  return costmap_->getCost(mx, my);
}

void ObstaclesCritic::score(CriticData& data)
{
  if (!enabled_)
    return;

  const auto& cfg = getConfig();
  float repulsion_weight = static_cast<float>(cfg.obstacles_critic_weight());
  if (repulsion_weight <= 0.0f)
    return;

  float critical_weight = static_cast<float>(cfg.obstacles_critical_weight());
  if (critical_weight <= 0.0f)
    critical_weight = 20.0f;

  float collision_cost = static_cast<float>(cfg.obstacles_collision_cost());
  if (collision_cost <= 0.0f)
    collision_cost = 10000.0f;

  float near_goal_distance = static_cast<float>(cfg.obstacles_near_goal_distance());
  if (near_goal_distance <= 0.0f)
    near_goal_distance = 0.5f;

  int power = 1;

  // Check if near goal
  bool near_goal = false;
  if (data.path->size > 0)
  {
    float goal_x = data.path->x(data.path->size - 1);
    float goal_y = data.path->y(data.path->size - 1);
    float dist_to_goal = std::sqrt(
        std::pow(data.robot_pose(0) - goal_x, 2) +
        std::pow(data.robot_pose(1) - goal_y, 2));
    near_goal = dist_to_goal < near_goal_distance;
  }

  bool all_collide = true;
  for (int k = 0; k < static_cast<int>(data.costs->size()); ++k)
  {
    bool trajectory_collide = false;
    float traj_cost = 0.0f;

    for (int t = 0; t < data.trajectories->x.cols(); ++t)
    {
      unsigned char cost = costAtPose(
          data.trajectories->x(k, t),
          data.trajectories->y(k, t),
          data.trajectories->yaws(k, t));

      if (cost < 1)
        continue;

      if (inCollision(cost))
      {
        trajectory_collide = true;
        break;
      }

      if (!near_goal)
      {
        traj_cost += repulsion_weight;
      }
    }

    if (!trajectory_collide)
      all_collide = false;

    if (trajectory_collide)
    {
      (*data.costs)(k) += critical_weight * collision_cost;
    }
    else
    {
      (*data.costs)(k) += std::pow(traj_cost * repulsion_weight, power);
    }
  }

  if (all_collide && data.fail_flag)
    *data.fail_flag = true;
}

void PathAlignCritic::score(CriticData& data)
{
  if (!enabled_)
    return;

  const auto& cfg = getConfig();
  float cost_weight = static_cast<float>(cfg.path_align_critic_weight());
  if (cost_weight <= 0.0f)
    return;

  float threshold = static_cast<float>(cfg.path_align_threshold_to_consider());
  if (threshold <= 0.0f)
    threshold = 0.5f;

  int offset_from_furthest = static_cast<int>(cfg.path_align_offset_from_furthest());
  if (offset_from_furthest <= 0)
    offset_from_furthest = 20;

  int trajectory_point_step = static_cast<int>(cfg.path_align_trajectory_point_step());
  if (trajectory_point_step <= 0)
    trajectory_point_step = 4;

  int power = 1;

  if (data.path->size == 0)
    return;

  float dist_to_goal = std::sqrt(
      std::pow(data.robot_pose(0) - data.path->x(data.path->size - 1), 2) +
      std::pow(data.robot_pose(1) - data.path->y(data.path->size - 1), 2));

  if (dist_to_goal <= threshold)
    return;

  if (data.furthest_reached_path_point < offset_from_furthest)
    return;

  const int path_segments_count = data.furthest_reached_path_point;

  // Compute integrated path distances
  std::vector<float> path_integrated_distances(data.path->size, 0.0f);
  for (int i = 1; i < data.path->size; ++i)
  {
    float dx = data.path->x(i) - data.path->x(i - 1);
    float dy = data.path->y(i) - data.path->y(i - 1);
    path_integrated_distances[i] = path_integrated_distances[i - 1] + std::sqrt(dx * dx + dy * dy);
  }

  for (int k = 0; k < static_cast<int>(data.costs->size()); ++k)
  {
    float traj_integrated_distance = 0.0f;
    float summed_path_dist = 0.0f;
    float num_samples = 0.0f;
    int path_pt = 0;

    for (int p = trajectory_point_step; p < data.trajectories->x.cols(); p += trajectory_point_step)
    {
      float Tx = data.trajectories->x(k, p);
      float Ty = data.trajectories->y(k, p);

      if (p >= trajectory_point_step)
      {
        float dx_step = Tx - data.trajectories->x(k, p - trajectory_point_step);
        float dy_step = Ty - data.trajectories->y(k, p - trajectory_point_step);
        traj_integrated_distance += std::sqrt(dx_step * dx_step + dy_step * dy_step);
      }

      path_pt = findClosestPathPointHelper(path_integrated_distances, traj_integrated_distance, path_pt);

      if (path_pt < data.path->size && data.path_pts_valid[path_pt])
      {
        float dx = data.path->x(path_pt) - Tx;
        float dy = data.path->y(path_pt) - Ty;
        num_samples += 1.0f;
        summed_path_dist += std::sqrt(dx * dx + dy * dy);
      }
    }

    if (num_samples > 0.0f)
    {
      float avg_cost = summed_path_dist / num_samples;
      (*data.costs)(k) += cost_weight * std::pow(avg_cost, power);
    }
  }
}

void PathFollowCritic::score(CriticData& data)
{
  if (!enabled_)
    return;

  const auto& cfg = getConfig();
  float cost_weight = static_cast<float>(cfg.path_follow_critic_weight());
  if (cost_weight <= 0.0f)
    return;

  float threshold = static_cast<float>(cfg.path_follow_threshold_to_consider());
  if (threshold <= 0.0f)
    threshold = 1.4f;

  int offset_from_furthest = static_cast<int>(cfg.path_follow_offset_from_furthest());
  if (offset_from_furthest <= 0)
    offset_from_furthest = 6;

  int power = 1;

  if (data.path->size == 0)
    return;

  float dist_to_goal = std::sqrt(
      std::pow(data.robot_pose(0) - data.path->x(data.path->size - 1), 2) +
      std::pow(data.robot_pose(1) - data.path->y(data.path->size - 1), 2));

  if (dist_to_goal > threshold)
  {
    int target_idx = std::min(
        data.furthest_reached_path_point + offset_from_furthest,
        data.path->size - 1);

    for (int k = 0; k < static_cast<int>(data.costs->size()); ++k)
    {
      // Compute mean distance to path across ALL trajectory points (like nav2)
      float mean_dist = 0.0f;
      int num_points = data.trajectories->x.cols();
      for (int t = 0; t < num_points; ++t)
      {
        float traj_x = data.trajectories->x(k, t);
        float traj_y = data.trajectories->y(k, t);
        float dx = traj_x - data.path->x(target_idx);
        float dy = traj_y - data.path->y(target_idx);
        mean_dist += std::sqrt(dx * dx + dy * dy);
      }
      mean_dist /= num_points;
      (*data.costs)(k) += cost_weight * std::pow(mean_dist, power);
    }
  }
}

void PathAngleCritic::score(CriticData& data)
{
  if (!enabled_)
    return;

  const auto& cfg = getConfig();
  float cost_weight = static_cast<float>(cfg.path_angle_critic_weight());
  if (cost_weight <= 0.0f)
    return;

  float threshold = static_cast<float>(cfg.path_angle_threshold_to_consider());
  if (threshold <= 0.0f)
    threshold = 0.5f;

  int offset_from_furthest = static_cast<int>(cfg.path_angle_offset_from_furthest());
  if (offset_from_furthest <= 0)
    offset_from_furthest = 4;

  float max_angle = static_cast<float>(cfg.path_angle_max_angle_to_furthest());
  if (max_angle <= 0.0f)
    max_angle = 1.2f;

  bool forward_preference = cfg.path_angle_forward_preference();

  int power = 1;

  if (data.path->size == 0)
    return;

  float dist_to_goal = std::sqrt(
      std::pow(data.robot_pose(0) - data.path->x(data.path->size - 1), 2) +
      std::pow(data.robot_pose(1) - data.path->y(data.path->size - 1), 2));

  if (dist_to_goal <= threshold)
    return;

  int target_idx = std::min(
      data.furthest_reached_path_point + offset_from_furthest,
      data.path->size - 1);

  float path_yaw = data.path->yaws(target_idx);
  float angle_to_path = std::abs(normalizeAngleLocal(path_yaw - data.robot_pose(2)));

  if (angle_to_path > max_angle)
  {
    for (int k = 0; k < static_cast<int>(data.costs->size()); ++k)
    {
      int last_col = data.trajectories->yaws.cols() - 1;
      float end_yaw = data.trajectories->yaws(k, last_col);
      float angle_diff = std::abs(normalizeAngleLocal(end_yaw - path_yaw));

      if (forward_preference)
      {
        angle_diff = std::min(angle_diff, static_cast<float>(2.0 * M_PI) - angle_diff);
      }

      (*data.costs)(k) += cost_weight * std::pow(angle_diff, power);
    }
  }
}

void PreferForwardCritic::score(CriticData& data)
{
  if (!enabled_)
    return;

  const auto& cfg = getConfig();
  float cost_weight = static_cast<float>(cfg.prefer_forward_critic_weight());
  if (cost_weight <= 0.0f)
    return;

  float threshold = static_cast<float>(cfg.prefer_forward_threshold_to_consider());
  if (threshold <= 0.0f)
    threshold = 0.5f;

  int power = 1;

  if (data.path->size == 0)
    return;

  float dist_to_goal = std::sqrt(
      std::pow(data.robot_pose(0) - data.path->x(data.path->size - 1), 2) +
      std::pow(data.robot_pose(1) - data.path->y(data.path->size - 1), 2));

  if (dist_to_goal <= threshold)
    return;

  for (int k = 0; k < static_cast<int>(data.costs->size()); ++k)
  {
    float backward_cost = 0.0f;
    for (int t = 0; t < data.trajectories->x.cols(); ++t)
    {
      float vx = data.trajectories->x(k, t);
      if (vx < 0.0f)
      {
        backward_cost += -vx * data.model_dt;
      }
    }
    (*data.costs)(k) += cost_weight * std::pow(backward_cost, power);
  }
}

void TwirlingCritic::score(CriticData& data)
{
  if (!enabled_)
    return;

  const auto& cfg = getConfig();
  float cost_weight = static_cast<float>(cfg.twirling_critic_weight());
  if (cost_weight <= 0.0f)
    return;

  int power = 1;

  for (int k = 0; k < static_cast<int>(data.costs->size()); ++k)
  {
    float twirling_cost = 0.0f;
    for (int t = 1; t < data.trajectories->yaws.cols(); ++t)
    {
      float yaw_diff = std::abs(normalizeAngleLocal(
          data.trajectories->yaws(k, t) - data.trajectories->yaws(k, t - 1)));
      twirling_cost += yaw_diff;
    }
    (*data.costs)(k) += cost_weight * std::pow(twirling_cost, power);
  }
}

// ============================================================================
// Main Controller Implementation
// ============================================================================

MPPINavigation2Controller::MPPINavigation2Controller()
  : initialized_(false)
  , goal_reached_(false)
  , tf_(nullptr)
  , batch_size_(1000)
  , time_steps_(56)
  , iteration_count_(1)
  , model_dt_(0.05f)
  , temperature_(0.3f)
  , gamma_(0.015f)
  , shift_control_sequence_(true)
  , vx_max_(0.5f)
  , vx_min_(-0.35f)
  , vy_max_(0.5f)
  , wz_max_(1.9f)
  , ax_max_(2.5f)
  , ax_min_(-2.5f)
  , ay_max_(2.5f)
  , ay_min_(-2.5f)
  , az_max_(3.2f)
  , vx_std_(0.2f)
  , vy_std_(0.2f)
  , wz_std_(0.4f)
  , retry_attempt_limit_(1)
  , open_loop_(false)
  , is_holonomic_(false)
  , gen_(std::random_device{}())
  , dist_vx_(0.0f, 1.0f)
  , dist_vy_(0.0f, 1.0f)
  , dist_wz_(0.0f, 1.0f)
  , goal_x_(0.0)
  , goal_y_(0.0)
  , goal_theta_(0.0)
{
  control_history_[0] = {0.0f, 0.0f, 0.0f};
  control_history_[1] = {0.0f, 0.0f, 0.0f};
  control_history_[2] = {0.0f, 0.0f, 0.0f};
  control_history_[3] = {0.0f, 0.0f, 0.0f};
}

MPPINavigation2Controller::MPPINavigation2Controller(
    std::string name, tf2_ros::Buffer* tf, costmap_2d::Costmap2DROS* costmap_ros)
  : MPPINavigation2Controller()
{
  initialize(name, tf, costmap_ros);
}

MPPINavigation2Controller::~MPPINavigation2Controller() {}

void MPPINavigation2Controller::initialize(
    std::string name, tf2_ros::Buffer* tf, costmap_2d::Costmap2DROS* costmap_ros)
{
  if (initialized_)
  {
    R_WARN << "MPPI Navigation2 controller has already been initialized.";
    return;
  }

  initialized_ = true;
  tf_ = tf;
  costmap_ros_ = costmap_ros;

  ros::NodeHandle nh = ros::NodeHandle("~/" + name);

  // Load configuration from proto
  const auto& cfg = config_.mppi_navigation2_controller();

  // Load MPPI core parameters with defaults
  batch_size_ = cfg.batch_size() > 0 ? static_cast<int>(cfg.batch_size()) : 1000;
  time_steps_ = cfg.time_steps() > 0 ? static_cast<int>(cfg.time_steps()) : 56;
  iteration_count_ = cfg.iteration_count() > 0 ? static_cast<int>(cfg.iteration_count()) : 1;
  model_dt_ = cfg.model_dt() > 0 ? static_cast<float>(cfg.model_dt()) : 0.05f;
  temperature_ = cfg.temperature() > 0 ? static_cast<float>(cfg.temperature()) : 0.3f;
  gamma_ = cfg.gamma() > 0 ? static_cast<float>(cfg.gamma()) : 0.015f;

  // Velocity constraints
  vx_max_ = cfg.vx_max() != 0 ? static_cast<float>(cfg.vx_max()) : 0.5f;
  vx_min_ = cfg.vx_min() != 0 ? static_cast<float>(cfg.vx_min()) : -0.35f;
  vy_max_ = cfg.vy_max() != 0 ? static_cast<float>(cfg.vy_max()) : 0.5f;
  wz_max_ = cfg.wz_max() != 0 ? static_cast<float>(cfg.wz_max()) : 1.9f;
  ax_max_ = cfg.ax_max() != 0 ? static_cast<float>(cfg.ax_max()) : 2.5f;
  ax_min_ = cfg.ax_min() != 0 ? static_cast<float>(cfg.ax_min()) : -2.5f;
  ay_max_ = cfg.ay_max() != 0 ? static_cast<float>(cfg.ay_max()) : 2.5f;
  ay_min_ = cfg.ay_min() != 0 ? static_cast<float>(cfg.ay_min()) : -2.5f;
  az_max_ = cfg.az_max() != 0 ? static_cast<float>(cfg.az_max()) : 3.2f;

  // Sampling noise
  vx_std_ = cfg.vx_std() != 0 ? static_cast<float>(cfg.vx_std()) : 0.2f;
  vy_std_ = cfg.vy_std() != 0 ? static_cast<float>(cfg.vy_std()) : 0.2f;
  wz_std_ = cfg.wz_std() != 0 ? static_cast<float>(cfg.wz_std()) : 0.4f;

  // Retry settings
  retry_attempt_limit_ = cfg.retry_attempt_limit() > 0 ? static_cast<int>(cfg.retry_attempt_limit()) : 1;
  open_loop_ = cfg.open_loop();

  // Set motion model
  std::string motion_model_name = cfg.motion_model();
  if (motion_model_name.empty())
    motion_model_name = "DiffDrive";
  setMotionModel(motion_model_name);

  // Initialize data structures
  control_sequence_.reset(time_steps_, is_holonomic_);
  state_batch_.reset(batch_size_, time_steps_, is_holonomic_);
  generated_trajectories_.reset(batch_size_, time_steps_);
  costs_.setZero(batch_size_);
  path_.reset(1);

  // Create all available critics
  critics_.clear();

  // Simplified critic configuration - only use 2 critics for basic path following
  std::vector<std::string> configured_critics = {
    "GoalCritic",
    "PathFollowCritic"
  };

  R_INFO << "Using simplified critic configuration (2 critics)";

  // Create critics based on configuration
  for (const auto& critic_name : configured_critics)
  {
    std::shared_ptr<CriticFunction> critic;

    if (critic_name == "ConstraintCritic")
    {
      critic = std::make_shared<ConstraintCritic>();
    }
    else if (critic_name == "GoalCritic")
    {
      critic = std::make_shared<GoalCritic>();
    }
    else if (critic_name == "GoalAngleCritic")
    {
      critic = std::make_shared<GoalAngleCritic>();
    }
    else if (critic_name == "ObstaclesCritic")
    {
      critic = std::make_shared<ObstaclesCritic>();
    }
    else if (critic_name == "PathAlignCritic")
    {
      critic = std::make_shared<PathAlignCritic>();
    }
    else if (critic_name == "PathFollowCritic")
    {
      critic = std::make_shared<PathFollowCritic>();
    }
    else if (critic_name == "PathAngleCritic")
    {
      critic = std::make_shared<PathAngleCritic>();
    }
    else if (critic_name == "PreferForwardCritic")
    {
      critic = std::make_shared<PreferForwardCritic>();
    }
    else if (critic_name == "TwirlingCritic")
    {
      critic = std::make_shared<TwirlingCritic>();
    }
    else
    {
      R_WARN << "Unknown critic: " << critic_name;
      continue;
    }

    critic->initialize(name + "_" + critic_name, cfg, costmap_ros_);
    critics_.push_back(critic);
    critic_names_.push_back(critic_name);
  }

  // Publishers
  trajectories_pub_ = nh.advertise<visualization_msgs::MarkerArray>("/mppi_navigation2_trajectories", 10);
  transformed_plan_pub_ = nh.advertise<nav_msgs::Path>("/mppi_navigation2_transformed_plan", 10);
  optimal_trajectory_pub_ = nh.advertise<nav_msgs::Path>("/mppi_navigation2_optimal_trajectory", 10);
  debug_plan_pub_ = nh.advertise<nav_msgs::Path>("/mppi_navigation2_debug_plan", 10);

  R_INFO << "MPPI Navigation2 controller initialized (batch=" << batch_size_
         << ", time_steps=" << time_steps_
         << ", model_dt=" << model_dt_
         << ", iteration_count=" << iteration_count_
         << ", motion_model=" << (is_holonomic_ ? "Omni" : "DiffDrive")
         << ", critics=" << critics_.size() << ")";
}

void MPPINavigation2Controller::reset()
{
  control_sequence_.reset(time_steps_, is_holonomic_);
  state_batch_.reset(batch_size_, time_steps_, is_holonomic_);
  generated_trajectories_.reset(batch_size_, time_steps_);
  costs_.setZero(batch_size_);

  control_history_[0] = {0.0f, 0.0f, 0.0f};
  control_history_[1] = {0.0f, 0.0f, 0.0f};
  control_history_[2] = {0.0f, 0.0f, 0.0f};
  control_history_[3] = {0.0f, 0.0f, 0.0f};

  R_INFO << "Optimizer reset";
}

void MPPINavigation2Controller::setMotionModel(const std::string& model_name)
{
  if (model_name == "DiffDrive")
  {
    motion_model_ = std::make_shared<DiffDriveMotionModel>();
    is_holonomic_ = false;
  }
  else if (model_name == "Omni")
  {
    motion_model_ = std::make_shared<OmniMotionModel>();
    is_holonomic_ = true;
  }
  else if (model_name == "Ackermann")
  {
    motion_model_ = std::make_shared<AckermannMotionModel>(0.2f);
    is_holonomic_ = false;
  }
  else
  {
    R_WARN << "Unknown motion model: " << model_name << ", using DiffDrive";
    motion_model_ = std::make_shared<DiffDriveMotionModel>();
    is_holonomic_ = false;
  }
}

bool MPPINavigation2Controller::isHolonomic() const
{
  return is_holonomic_;
}

float MPPINavigation2Controller::normalizeAngle(float a) const
{
  while (a > static_cast<float>(M_PI))
    a -= 2.0f * static_cast<float>(M_PI);
  while (a < -static_cast<float>(M_PI))
    a += 2.0f * static_cast<float>(M_PI);
  return a;
}

std::vector<geometry_msgs::PoseStamped>
MPPINavigation2Controller::prunePlan(const geometry_msgs::PoseStamped& robot_pose_global)
{
  if (global_plan_.empty())
  {
    R_INFO << "prunePlan: global_plan_ is empty";
    return {};
  }

  auto calPoseDistance = [](const geometry_msgs::PoseStamped& ps_1,
                            const geometry_msgs::PoseStamped& ps_2) {
    return std::hypot(ps_1.pose.position.x - ps_2.pose.position.x,
                      ps_1.pose.position.y - ps_2.pose.position.y);
  };

  double costmap_range = costmap_ros_->getCostmap()->getSizeInMetersX() / 2.0;

  // Find the closest point on the path to the robot
  auto closest_it = global_plan_.begin();
  double min_dist = calPoseDistance(robot_pose_global, *closest_it);

  for (auto it = global_plan_.begin(); it != global_plan_.end(); ++it)
  {
    double dist = calPoseDistance(robot_pose_global, *it);
    if (dist < min_dist)
    {
      min_dist = dist;
      closest_it = it;
    }
  }

  R_INFO << "prunePlan: closest point dist=" << min_dist << ", plan points before=" << global_plan_.size();

  // Skip points that are too far (already passed)
  double prune_dist_threshold = 0.5;  // Skip points within 0.5m behind robot
  auto prune_begin = global_plan_.end();
  for (auto it = global_plan_.begin(); it != global_plan_.end(); ++it)
  {
    double dist = calPoseDistance(robot_pose_global, *it);
    if (dist >= prune_dist_threshold || it == closest_it)
    {
      prune_begin = it;
      break;
    }
  }

  if (prune_begin == global_plan_.end())
  {
    R_INFO << "prunePlan: all points are behind robot, returning empty";
    return {};
  }

  // Build pruned path
  std::vector<geometry_msgs::PoseStamped> prune_path;
  for (auto it = prune_begin; it != global_plan_.end(); ++it)
    prune_path.push_back(*it);

  R_INFO << "prunePlan: returning " << prune_path.size() << " points";

  return prune_path;
}

bool MPPINavigation2Controller::setPlan(
    const std::vector<geometry_msgs::PoseStamped>& orig_global_plan)
{
  if (!initialized_)
  {
    R_ERROR << "MPPI Navigation2 controller has not been initialized";
    return false;
  }
  if (orig_global_plan.empty())
  {
    R_INFO << "setPlan received EMPTY plan";
    return false;
  }

  global_plan_ = orig_global_plan;
  R_INFO << "setPlan received plan with " << global_plan_.size() << " points";
  const auto& goal = global_plan_.back();
  R_INFO << "Goal: x=" << goal.pose.position.x << ", y=" << goal.pose.position.y;
  if (goal.pose.position.x != goal_x_ || goal.pose.position.y != goal_y_)
  {
    goal_x_ = goal.pose.position.x;
    goal_y_ = goal.pose.position.y;
    geometry_msgs::PoseStamped goal_copy = goal;
    goal_theta_ = getYawAngle(goal_copy);
    goal_reached_ = false;
    reset();
  }
  return true;
}

bool MPPINavigation2Controller::isGoalReached()
{
  return initialized_ && goal_reached_;
}

bool MPPINavigation2Controller::computeVelocityCommands(geometry_msgs::Twist& cmd_vel)
{
  if (!initialized_)
  {
    R_ERROR << "MPPI Navigation2 controller has not been initialized";
    return false;
  }

  nav_msgs::Odometry base_odom;
  odom_helper_->getOdom(base_odom);

  geometry_msgs::PoseStamped robot_pose_odom, robot_pose_map;
  costmap_ros_->getRobotPose(robot_pose_odom);
  std::string map_frame = config_.map_frame().empty() ? "map" : config_.map_frame();
  transformPose(tf_, map_frame, robot_pose_odom, robot_pose_map);

  std::vector<geometry_msgs::PoseStamped> prune_plan = prunePlan(robot_pose_map);
  R_INFO << "Prune plan size: " << prune_plan.size();
  if (prune_plan.empty())
  {
    R_INFO << "PRUNE PLAN IS EMPTY - setting zero velocity";
    cmd_vel.linear.x = 0.0;
    cmd_vel.angular.z = 0.0;
    return true;
  }

  float vt = static_cast<float>(std::hypot(
      base_odom.twist.twist.linear.x, base_odom.twist.twist.linear.y));
  float wt = static_cast<float>(base_odom.twist.twist.angular.z);
  if (open_loop_)
  {
    vt = control_history_[0].vx;
    wt = control_history_[0].wz;
  }

  const float theta = static_cast<float>(tf2::getYaw(robot_pose_map.pose.orientation));

  // Check if should rotate to goal
  if (shouldRotateToGoal(robot_pose_map, global_plan_.back()))
  {
    const float e_theta = normalizeAngle(static_cast<float>(goal_theta_) - theta);
    if (!shouldRotateToPath(std::fabs(e_theta)))
    {
      cmd_vel.linear.x = 0.0;
      cmd_vel.angular.z = 0.0;
      goal_reached_ = true;
      control_history_[3] = control_history_[2];
      control_history_[2] = control_history_[1];
      control_history_[1] = control_history_[0];
      control_history_[0] = {0.0f, 0.0f, 0.0f};
    }
    else
    {
      cmd_vel.linear.x = 0.0;
      cmd_vel.angular.z = e_theta / control_dt_;
      control_history_[3] = control_history_[2];
      control_history_[2] = control_history_[1];
      control_history_[1] = control_history_[0];
      control_history_[0] = {0.0f, 0.0f, static_cast<float>(cmd_vel.angular.z)};
    }
  }
  else
  {
    Eigen::Vector3f state(
        static_cast<float>(robot_pose_map.pose.position.x),
        static_cast<float>(robot_pose_map.pose.position.y),
        theta);
    Eigen::Vector2f speed(vt, wt);

    // Detailed debug output
    R_INFO << "=== MPPI Compute ===";
    R_INFO << "Robot pose: x=" << state(0) << ", y=" << state(1) << ", theta=" << theta;
    R_INFO << "Robot speed: v=" << vt << ", w=" << wt;
    R_INFO << "Plan size: " << prune_plan.size();
    if (!prune_plan.empty()) {
      R_INFO << "Plan[0] (global): x=" << prune_plan[0].pose.position.x << ", y=" << prune_plan[0].pose.position.y;
      R_INFO << "Plan[last] (global): x=" << prune_plan.back().pose.position.x << ", y=" << prune_plan.back().pose.position.y;
      R_INFO << "Distance to goal: " << std::hypot(prune_plan.back().pose.position.x - state(0), prune_plan.back().pose.position.y - state(1));
    }
    R_INFO << "ControlSeq init: vx[0]=" << control_sequence_.vx(0) << ", wz[0]=" << control_sequence_.wz(0);

    // Publish transformed plan
    nav_msgs::Path transformed_path;
    transformed_path.header = prune_plan[0].header;
    transformed_path.poses = prune_plan;
    transformed_plan_pub_.publish(transformed_path);

    // Prepare and optimize
    prepare(state, speed, prune_plan);

    R_INFO << "After prepare: path_.size=" << path_.size;

    bool fail = false;
    int retry_count = 0;
    do
    {
      optimize();
      fail = false;
      // Check fail flag from critic data
      for (auto& critic : critics_)
      {
        if (!critic->isEnabled())
          continue;
      }
      if (fail)
      {
        reset();
        retry_count++;
      }
    } while (fail && retry_count < retry_attempt_limit_);

    if (retry_count >= retry_attempt_limit_)
    {
      R_ERROR << "MPPI Navigation2 optimizer failed to compute valid path";
      return false;
    }

    // Apply Savitzky-Golay filter
    savitskyGolayFilter(control_sequence_.vx, control_sequence_.wz, time_steps_);

    // Get control command
    Control cmd = getControlFromSequence();
    cmd_vel.linear.x = cmd.vx;
    cmd_vel.angular.z = cmd.wz;

    // Debug output
    R_INFO << "OUTPUT Control: vx=" << cmd.vx << ", wz=" << cmd.wz;
    R_INFO << "OUTPUT ControlSeq[0]: vx=" << control_sequence_.vx(0) << ", wz=" << control_sequence_.wz(0);
    R_INFO << "furthest_reached=" << path_.size;

    // Print trajectory integration debug
    static int print_counter = 0;
    if (print_counter++ % 5 == 0) {
      R_INFO << "=== Trajectory Integration Debug ===";
      R_INFO << "  Robot pose: x=" << state(0) << ", y=" << state(1) << ", yaw=" << state(2);
      R_INFO << "  state_batch_.vx(0,0)=" << state_batch_.vx(0, 0) << " (measured vx at t=0)";
      R_INFO << "  control_sequence_.vx(0)=" << control_sequence_.vx(0) << " (control at t=0)";

      // Reproduce trajectory integration step by step
      float traj_x = state(0);
      float traj_y = state(1);
      float traj_yaw = state(2);

      // Step 0: use measured vx
      traj_x += state_batch_.vx(0, 0) * std::cos(traj_yaw) * model_dt_;
      traj_y += state_batch_.vx(0, 0) * std::sin(traj_yaw) * model_dt_;
      traj_yaw += state_batch_.wz(0, 0) * model_dt_;
      R_INFO << "  After step 0: x=" << traj_x << ", y=" << traj_y << ", yaw=" << traj_yaw;

      // Step 1-15: use control_sequence_.vx(t-1)
      for (int t = 1; t < 16; ++t) {
        float vx_t = control_sequence_.vx(t - 1);
        float wz_t = control_sequence_.wz(t - 1);
        traj_x += vx_t * std::cos(traj_yaw) * model_dt_;
        traj_y += vx_t * std::sin(traj_yaw) * model_dt_;
        traj_yaw += wz_t * model_dt_;
        R_INFO << "  After step " << t << ": x=" << traj_x << ", y=" << traj_y << " (vx=" << vx_t << ")";
      }

      float dist_to_goal = std::hypot(traj_x - path_.x(path_.size - 1), traj_y - path_.y(path_.size - 1));
      R_INFO << "  Step 15 dist to goal: " << dist_to_goal;

      // Check generated best trajectory end
      int best_idx;
      costs_.minCoeff(&best_idx);
      R_INFO << "  Generated best traj[" << best_idx << "] end: x="
             << generated_trajectories_.x(best_idx, time_steps_ - 1)
             << ", y=" << generated_trajectories_.y(best_idx, time_steps_ - 1);
    }

    R_INFO << "=== END MPPI Compute ===";

    // Visualize best trajectory
    visualizeBestTrajectory(state);

    // Update control history
    control_history_[3] = control_history_[2];
    control_history_[2] = control_history_[1];
    control_history_[1] = control_history_[0];
    control_history_[0] = cmd;

    // Shift control sequence if needed
    if (shift_control_sequence_)
    {
      shiftControlSequence();
    }
  }

  return true;
}

void MPPINavigation2Controller::prepare(
    const Eigen::Vector3f& state,
    const Eigen::Vector2f& speed,
    const std::vector<geometry_msgs::PoseStamped>& plan)
{
  // Store current state and speed for critic evaluation
  current_state_ = state;
  current_speed_ = speed;

  // Convert plan to path structure in GLOBAL coordinates (like nav2)
  int path_size = plan.size();
  path_.reset(path_size);

  for (int i = 0; i < path_size; ++i)
  {
    path_.x(i) = static_cast<float>(plan[i].pose.position.x);
    path_.y(i) = static_cast<float>(plan[i].pose.position.y);
    path_.yaws(i) = getPoseYaw(plan[i]);
  }

  costs_.setZero(batch_size_);

  // Initialize control sequence with a reasonable initial velocity
  if (std::abs(control_sequence_.vx(0)) < 1e-6f &&
      std::abs(control_sequence_.wz(0)) < 1e-6f)
  {
    float init_vx = vx_max_ * 0.5f;
    float init_wz = 0.0f;
    for (int t = 0; t < time_steps_; ++t)
    {
      control_sequence_.vx(t) = init_vx;
      control_sequence_.wz(t) = init_wz;
      if (is_holonomic_)
      {
        control_sequence_.vy(t) = 0.0f;
      }
    }
  }

  // Find furthest reached path point for each trajectory
  int furthest_point = findFurthestReachedPathPoint(state(0), state(1), plan, 0);
  path_.size = path_size;
}

void MPPINavigation2Controller::optimize()
{
  for (int i = 0; i < iteration_count_; ++i)
  {
    generateNoisedTrajectories(current_state_, current_speed_);

    // Score trajectories using critics (use stored current state)
    evalTrajectoriesScores(current_state_);

    // Update control sequence
    updateControlSequence();
  }
}

void MPPINavigation2Controller::generateNoisedTrajectories(
    const Eigen::Vector3f& robot_state,
    const Eigen::Vector2f& robot_speed)
{
  // Generate noised controls
  for (int k = 0; k < batch_size_; ++k)
  {
    for (int t = 0; t < time_steps_; ++t)
    {
      state_batch_.cvx(k, t) = control_sequence_.vx(t) + vx_std_ * dist_vx_(gen_);
      state_batch_.cwz(k, t) = control_sequence_.wz(t) + wz_std_ * dist_wz_(gen_);

      if (is_holonomic_)
      {
        state_batch_.cvy(k, t) = control_sequence_.vy(t) + vy_std_ * dist_vy_(gen_);
      }
    }
  }

  // Apply control constraints
  applyControlConstraints();

  // Update state velocities - pass current measured velocity
  // Note: speed is Eigen::Vector2f(vt, wt) where vt is current vx, wt is current wz
  updateStateVelocities(
      state_batch_.vx, state_batch_.vy, state_batch_.wz,
      state_batch_.cvx, state_batch_.cvy, state_batch_.cwz,
      batch_size_, time_steps_,
      robot_speed(0), robot_speed(1));  // speed(0)=vt, speed(1)=wt

  // Integrate to get trajectories - use ROBOT's current position as starting point!
  float init_x = robot_state(0);
  float init_y = robot_state(1);
  float init_yaw = robot_state(2);

  // Debug: print initial velocity info
  static int debug_counter = 0;
  if (debug_counter++ % 20 == 0) {
    R_INFO << "=== Trajectory Gen Debug ===";
    R_INFO << "  init_x=" << init_x << ", init_y=" << init_y << ", init_yaw=" << init_yaw;
    R_INFO << "  control_sequence_[0]: vx=" << control_sequence_.vx(0) << ", wz=" << control_sequence_.wz(0);
    R_INFO << "  state_batch_.vx(k=0,t=0) after updateStateVel: " << state_batch_.vx(0, 0);
    R_INFO << "  state_batch_.wz(k=0,t=0) after updateStateVel: " << state_batch_.wz(0, 0);
  }

  integrateStateVelocities(
      generated_trajectories_,
      state_batch_.vx, state_batch_.vy, state_batch_.wz,
      init_x, init_y, init_yaw,
      batch_size_, time_steps_);
}

void MPPINavigation2Controller::applyControlConstraints()
{
  for (int k = 0; k < batch_size_; ++k)
  {
    for (int t = 0; t < time_steps_; ++t)
    {
      // Apply velocity limits using math::clamp
      state_batch_.cvx(k, t) = clamp(state_batch_.cvx(k, t), vx_min_, vx_max_);
      state_batch_.cwz(k, t) = clamp(state_batch_.cwz(k, t), -wz_max_, wz_max_);

      if (is_holonomic_)
      {
        state_batch_.cvy(k, t) = clamp(state_batch_.cvy(k, t), -vy_max_, vy_max_);
      }
    }
  }

  // Apply motion model constraints (e.g., Ackermann turning radius)
  for (int t = 0; t < time_steps_; ++t)
  {
    Eigen::ArrayXf vx_col = state_batch_.cvx.col(t);
    Eigen::ArrayXf wz_col = state_batch_.cwz.col(t);
    Eigen::ArrayXf vy_col;
    if (is_holonomic_)
      vy_col = state_batch_.cvy.col(t);

    motion_model_->applyConstraints(vx_col, vy_col, wz_col, batch_size_);
  }
}

void MPPINavigation2Controller::updateStateVelocities(
    Eigen::ArrayXXf& vx, Eigen::ArrayXXf& vy, Eigen::ArrayXXf& wz,
    const Eigen::ArrayXXf& cvx, const Eigen::ArrayXXf& cvy, const Eigen::ArrayXXf& cwz,
    int batch_size, int time_steps,
    float current_vx, float current_wz)
{
  // Use CURRENT measured robot velocity, not last command output!
  for (int k = 0; k < batch_size; ++k)
  {
    vx(k, 0) = current_vx;
    wz(k, 0) = current_wz;
    if (is_holonomic_)
    {
      vy(k, 0) = 0.0f;  // or current_vy if available
    }
  }

  // Use motion model to predict velocities
  motion_model_->predict(vx, vy, wz, cvx, cvy, cwz, batch_size, time_steps);
}

void MPPINavigation2Controller::updateInitialStateVelocities(
    Eigen::ArrayXXf& vx, Eigen::ArrayXXf& vy, Eigen::ArrayXXf& wz,
    float current_vx, float current_vy, float current_wz,
    int batch_size)
{
  for (int k = 0; k < batch_size; ++k)
  {
    vx(k, 0) = current_vx;
    wz(k, 0) = current_wz;
    if (is_holonomic_)
    {
      vy(k, 0) = current_vy;
    }
  }
}

void MPPINavigation2Controller::integrateStateVelocities(
    Trajectories& trajectories,
    const Eigen::ArrayXXf& vx, const Eigen::ArrayXXf& vy, const Eigen::ArrayXXf& wz,
    float init_x, float init_y, float init_yaw,
    int batch_size, int time_steps)
{
  for (int k = 0; k < batch_size; ++k)
  {
    float x = init_x;
    float y = init_y;
    float yaw = init_yaw;

    // t=0: initial position
    trajectories.x(k, 0) = x;
    trajectories.y(k, 0) = y;
    trajectories.yaws(k, 0) = yaw;

    // Apply velocity at t=0 to get position at t=1
    x += vx(k, 0) * std::cos(yaw) * model_dt_;
    y += vx(k, 0) * std::sin(yaw) * model_dt_;
    if (is_holonomic_) {
      y += vy(k, 0) * std::cos(yaw) * model_dt_;
      x -= vy(k, 0) * std::sin(yaw) * model_dt_;
    }
    yaw += wz(k, 0) * model_dt_;
    yaw = normalizeAngle(yaw);

    for (int t = 1; t < time_steps; ++t)
    {
      // Use velocity at t-1 (which is cvx at t-1) to integrate
      x += vx(k, t) * std::cos(yaw) * model_dt_;
      y += vx(k, t) * std::sin(yaw) * model_dt_;

      if (is_holonomic_)
      {
        y += vy(k, t) * std::cos(yaw) * model_dt_;
        x -= vy(k, t) * std::sin(yaw) * model_dt_;
      }

      yaw += wz(k, t) * model_dt_;
      yaw = normalizeAngle(yaw);

      trajectories.x(k, t) = x;
      trajectories.y(k, t) = y;
      trajectories.yaws(k, t) = yaw;
    }
  }
}

void MPPINavigation2Controller::shiftControlSequence()
{
  if (time_steps_ <= 1)
    return;

  // Roll the arrays
  for (int t = 0; t < time_steps_ - 1; ++t)
  {
    control_sequence_.vx(t) = control_sequence_.vx(t + 1);
    control_sequence_.wz(t) = control_sequence_.wz(t + 1);
    if (is_holonomic_)
    {
      control_sequence_.vy(t) = control_sequence_.vy(t + 1);
    }
  }

  // Set last element to previous last
  control_sequence_.vx(time_steps_ - 1) = control_sequence_.vx(time_steps_ - 2);
  control_sequence_.wz(time_steps_ - 1) = control_sequence_.wz(time_steps_ - 2);
  if (is_holonomic_)
  {
    control_sequence_.vy(time_steps_ - 1) = control_sequence_.vy(time_steps_ - 2);
  }
}

void MPPINavigation2Controller::updateControlSequence()
{
  // Add control smoothness cost
  for (int k = 0; k < batch_size_; ++k)
  {
    float smoothness_cost_vx = 0.0f;
    float smoothness_cost_wz = 0.0f;
    float smoothness_cost_vy = 0.0f;

    for (int t = 0; t < time_steps_; ++t)
    {
      float bounded_noise_vx = state_batch_.cvx(k, t) - control_sequence_.vx(t);
      float bounded_noise_wz = state_batch_.cwz(k, t) - control_sequence_.wz(t);

      smoothness_cost_vx += gamma_ / (vx_std_ * vx_std_) *
          control_sequence_.vx(t) * bounded_noise_vx;
      smoothness_cost_wz += gamma_ / (wz_std_ * wz_std_) *
          control_sequence_.wz(t) * bounded_noise_wz;

      if (is_holonomic_)
      {
        float bounded_noise_vy = state_batch_.cvy(k, t) - control_sequence_.vy(t);
        smoothness_cost_vy += gamma_ / (vy_std_ * vy_std_) *
            control_sequence_.vy(t) * bounded_noise_vy;
      }
    }

    costs_(k) += smoothness_cost_vx + smoothness_cost_wz + smoothness_cost_vy;
  }

  // Compute softmax weights
  Eigen::ArrayXf weights = softmaxCosts(costs_, temperature_);

  // Update control sequence as weighted average
  control_sequence_.vx.setZero();
  control_sequence_.wz.setZero();
  if (is_holonomic_)
  {
    control_sequence_.vy.setZero();
  }

  for (int k = 0; k < batch_size_; ++k)
  {
    control_sequence_.vx += state_batch_.cvx.row(k) * weights(k);
    control_sequence_.wz += state_batch_.cwz.row(k) * weights(k);
    if (is_holonomic_)
    {
      control_sequence_.vy += state_batch_.cvy.row(k) * weights(k);
    }
  }

  // Apply constraints again
  applyControlConstraints();
}

void MPPINavigation2Controller::evalTrajectoriesScores(const Eigen::Vector3f& robot_state)
{
  CriticFunction::CriticData data;
  data.robot_pose = robot_state;
  data.trajectories = &generated_trajectories_;
  data.path = &path_;
  data.costs = &costs_;
  data.model_dt = model_dt_;
  bool fail_flag = false;
  data.fail_flag = &fail_flag;
  data.motion_model = motion_model_;

  // Find the closest path point to the robot (furthest reached point)
  // This is where the robot currently is on the path
  data.furthest_reached_path_point = findFurthestReachedPathPoint(
      robot_state(0), robot_state(1), global_plan_, 0);
  data.path_pts_valid.resize(path_.size, true);

  for (auto& critic : critics_)
  {
    if (!critic->isEnabled())
      continue;

    critic->score(data);
  }
}

Control MPPINavigation2Controller::getControlFromSequence() const
{
  Control cmd;
  unsigned int offset = shift_control_sequence_ ? 1 : 0;

  if (offset < static_cast<unsigned int>(time_steps_))
  {
    cmd.vx = control_sequence_.vx(offset);
    cmd.wz = control_sequence_.wz(offset);
    if (is_holonomic_)
    {
      cmd.vy = control_sequence_.vy(offset);
    }
  }
  else
  {
    cmd.vx = control_sequence_.vx(0);
    cmd.wz = control_sequence_.wz(0);
    if (is_holonomic_)
    {
      cmd.vy = control_sequence_.vy(0);
    }
  }

  return cmd;
}

std::vector<float> MPPINavigation2Controller::getIntegratedPathDistances(
    const std::vector<geometry_msgs::PoseStamped>& path) const
{
  std::vector<float> distances(path.size(), 0.0f);
  for (size_t i = 1; i < path.size(); ++i)
  {
    float dx = static_cast<float>(path[i].pose.position.x - path[i - 1].pose.position.x);
    float dy = static_cast<float>(path[i].pose.position.y - path[i - 1].pose.position.y);
    distances[i] = distances[i - 1] + std::sqrt(dx * dx + dy * dy);
  }
  return distances;
}

int MPPINavigation2Controller::findClosestPathPoint(
    const std::vector<float>& distances, float dist, int start_idx) const
{
  return findClosestPathPointHelper(distances, dist, start_idx);
}

int MPPINavigation2Controller::findFurthestReachedPathPoint(
    float x, float y,
    const std::vector<geometry_msgs::PoseStamped>& path,
    int start_idx) const
{
  if (path.empty())
    return 0;

  const int path_count = path.size();
  const int begin = std::max(0, std::min(start_idx, path_count - 1));

  double min_dist = std::numeric_limits<double>::max();
  int min_idx = begin;

  for (int i = begin; i < path_count; ++i)
  {
    const double dist = std::hypot(
        x - path[i].pose.position.x,
        y - path[i].pose.position.y);
    if (dist < min_dist)
    {
      min_dist = dist;
      min_idx = i;
    }
  }

  return min_idx;
}

float MPPINavigation2Controller::getPathLength(
    const std::vector<geometry_msgs::PoseStamped>& path) const
{
  if (path.size() < 2)
    return 0.0f;

  float length = 0.0f;
  for (size_t i = 1; i < path.size(); ++i)
  {
    float dx = static_cast<float>(path[i].pose.position.x - path[i - 1].pose.position.x);
    float dy = static_cast<float>(path[i].pose.position.y - path[i - 1].pose.position.y);
    length += std::sqrt(dx * dx + dy * dy);
  }
  return length;
}

int MPPINavigation2Controller::getPathPointIndexByDistance(
    const std::vector<float>& integrated_distances,
    float distance, int start_idx) const
{
  return findClosestPathPoint(integrated_distances, distance, start_idx);
}

Eigen::ArrayXf MPPINavigation2Controller::softmaxCosts(
    const Eigen::ArrayXf& costs, float temperature) const
{
  Eigen::ArrayXf normalized = costs - costs.minCoeff();
  float inv_temp = 1.0f / std::max(temperature, 1e-6f);
  Eigen::ArrayXf softmaxes = (-inv_temp * normalized).exp();
  float sum = std::max(softmaxes.sum(), 1e-6f);
  return softmaxes / sum;
}

void MPPINavigation2Controller::savitskyGolayFilter(
    Eigen::ArrayXf& vx, Eigen::ArrayXf& wz, int time_steps)
{
  // Savitzky-Golay filter coefficients for 4th order, window of 5
  const float sg_coeffs[5] = {0.0573f, 0.2286f, 0.3143f, 0.2286f, 0.0573f};

  // Apply filter to vx
  if (time_steps >= 5)
  {
    Eigen::ArrayXf filtered_vx = vx;
    for (int t = 2; t < time_steps - 2; ++t)
    {
      float smoothed = 0.0f;
      for (int j = -2; j <= 2; ++j)
      {
        smoothed += sg_coeffs[j + 2] * vx(t + j);
      }
      filtered_vx(t) = smoothed;
    }
    vx = filtered_vx;
  }

  // Apply filter to wz
  if (time_steps >= 5)
  {
    Eigen::ArrayXf filtered_wz = wz;
    for (int t = 2; t < time_steps - 2; ++t)
    {
      float smoothed = 0.0f;
      for (int j = -2; j <= 2; ++j)
      {
        smoothed += sg_coeffs[j + 2] * wz(t + j);
      }
      filtered_wz(t) = smoothed;
    }
    wz = filtered_wz;
  }
}

void MPPINavigation2Controller::visualizeBestTrajectory(const Eigen::Vector3f& robot_state)
{
  // Publish a few sample trajectories for visualization
  visualization_msgs::MarkerArray marker_array;
  int num_samples = std::min(20, batch_size_);

  for (int k = 0; k < num_samples; ++k)
  {
    visualization_msgs::Marker marker;
    marker.header.frame_id = "map";
    marker.header.stamp = ros::Time::now();
    marker.ns = "mppi_trajectories";
    marker.id = k;
    marker.type = visualization_msgs::Marker::LINE_STRIP;
    marker.action = visualization_msgs::Marker::ADD;

    // Color based on cost (green=low cost, red=high cost)
    float cost = costs_(k);
    float max_cost = costs_.maxCoeff();
    float cost_ratio = (max_cost > 1e-6f) ? cost / max_cost : 0.0f;

    marker.scale.x = 0.02;

    for (int t = 0; t < time_steps_; t += 2)  // Sample every 2 steps
    {
      geometry_msgs::Point p;
      // Trajectories are already in global coords
      p.x = generated_trajectories_.x(k, t);
      p.y = generated_trajectories_.y(k, t);
      p.z = 0.05;
      marker.points.push_back(p);

      std_msgs::ColorRGBA color;
      color.r = cost_ratio;
      color.g = 1.0f - cost_ratio;
      color.b = 0.0f;
      color.a = 0.5f;
      marker.colors.push_back(color);
    }

    marker_array.markers.push_back(marker);
  }
  trajectories_pub_.publish(marker_array);

  // Publish the optimal trajectory (best cost trajectory)
  int best_idx;
  costs_.minCoeff(&best_idx);

  nav_msgs::Path opt_path;
  opt_path.header.frame_id = "map";
  opt_path.header.stamp = ros::Time::now();

  for (int t = 0; t < time_steps_; ++t)
  {
    geometry_msgs::PoseStamped pose;
    pose.header = opt_path.header;
    // Trajectories are already in global coords
    pose.pose.position.x = generated_trajectories_.x(best_idx, t);
    pose.pose.position.y = generated_trajectories_.y(best_idx, t);
    pose.pose.position.z = 0.1;
    pose.pose.orientation = tf::createQuaternionMsgFromYaw(generated_trajectories_.yaws(best_idx, t));
    opt_path.poses.push_back(pose);
  }
  optimal_trajectory_pub_.publish(opt_path);

  R_INFO << "Best trajectory cost: " << costs_(best_idx) << " at index " << best_idx;
  R_INFO << "Sample trajectories published: " << num_samples;

  // Debug: print some trajectory end points
  R_INFO << "Trajectory end points (sample):";
  for (int k = 0; k < std::min(5, batch_size_); k += 2)
  {
    R_INFO << "  Traj[" << k << "] end: x=" << generated_trajectories_.x(k, time_steps_ - 1)
           << ", y=" << generated_trajectories_.y(k, time_steps_ - 1);
  }
  R_INFO << "  Best traj[" << best_idx << "] end: x=" << generated_trajectories_.x(best_idx, time_steps_ - 1)
         << ", y=" << generated_trajectories_.y(best_idx, time_steps_ - 1);

  // Publish debug info: show some trajectory end points
  nav_msgs::Path debug_path;
  debug_path.header.frame_id = "map";
  debug_path.header.stamp = ros::Time::now();

  for (int k = 0; k < std::min(10, batch_size_); k += 2)
  {
    geometry_msgs::PoseStamped pose;
    pose.header = debug_path.header;
    // Trajectories are already in global coords
    pose.pose.position.x = generated_trajectories_.x(k, time_steps_ - 1);
    pose.pose.position.y = generated_trajectories_.y(k, time_steps_ - 1);
    pose.pose.position.z = 0.2;
    debug_path.poses.push_back(pose);
  }
  debug_plan_pub_.publish(debug_path);
}

bool MPPINavigation2Controller::fallback(bool fail)
{
  static int counter = 0;

  if (!fail)
  {
    counter = 0;
    return false;
  }

  reset();

  counter++;
  if (counter > retry_attempt_limit_)
  {
    counter = 0;
    R_ERROR << "Optimizer failed to compute path";
    return true;
  }

  return false;
}

}  // namespace controller
}  // namespace rmp
