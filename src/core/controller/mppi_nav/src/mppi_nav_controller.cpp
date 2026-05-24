/**
 * *********************************************************
 *
 * @file: mppi_nav_controller.cpp
 * @brief: Nav2-inspired MPPI local planner for ROS1 move_base
 * @author: OpenAI Codex
 * @date: 2026-04-25
 *
 * ********************************************************
 */
#include <pluginlib/class_list_macros.h>

#include <cmath>
#include <limits>

#include "common/math/math_helper.h"
#include "common/util/log.h"
#include "common/util/visualizer.h"
#include "controller/mppi_nav_controller.h"
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

PLUGINLIB_EXPORT_CLASS(rmp::controller::MPPINavController, nav_core::BaseLocalPlanner)

using namespace rmp::common::math;
using namespace rmp::common::geometry;

namespace rmp::controller {

namespace {

float normalizeAngleLocal(float a) {
  while (a > static_cast<float>(M_PI)) a -= 2.0f * static_cast<float>(M_PI);
  while (a < -static_cast<float>(M_PI)) a += 2.0f * static_cast<float>(M_PI);
  return a;
}

float getPoseYaw(const geometry_msgs::PoseStamped& pose) {
  return static_cast<float>(tf2::getYaw(pose.pose.orientation));
}

float getPathHeadingDelta(
    const std::vector<geometry_msgs::PoseStamped>& path,
    int start_idx,
    int end_idx) {
  if (path.empty()) {
    return 0.0f;
  }

  const int start = std::max(0, std::min(start_idx, static_cast<int>(path.size()) - 1));
  const int end = std::max(0, std::min(end_idx, static_cast<int>(path.size()) - 1));
  return normalizeAngleLocal(getPoseYaw(path[end]) - getPoseYaw(path[start]));
}

}  // namespace

MPPINavController::MPPINavController()
  : initialized_(false)
  , goal_reached_(false)
  , tf_(nullptr)
  , batch_size_(0)
  , time_steps_(0)
  , iteration_count_(1)
  , model_dt_(0.05f)
  , gen_(std::random_device{}())
  , dist_(0.0f, 1.0f)
  , last_v_(0.0f)
  , last_w_(0.0f)
  , turn_direction_locked_(false)
  , turn_direction_sign_(0)
  , goal_x_(0.0)
  , goal_y_(0.0)
  , goal_theta_(0.0) {}

MPPINavController::MPPINavController(
    std::string name, tf2_ros::Buffer* tf, costmap_2d::Costmap2DROS* costmap_ros)
  : MPPINavController() {
  initialize(name, tf, costmap_ros);
}

MPPINavController::~MPPINavController() {}

void MPPINavController::initialize(
    std::string name, tf2_ros::Buffer* tf, costmap_2d::Costmap2DROS* costmap_ros) {
  if (initialized_) {
    R_WARN << "MPPI Nav controller has already been initialized.";
    return;
  }

  initialized_ = true;
  tf_ = tf;
  costmap_ros_ = costmap_ros;

  ros::NodeHandle nh = ros::NodeHandle("~/" + name);
  mppi_nav_config_ = config_.mppi_nav_controller();

  batch_size_ = static_cast<int>(mppi_nav_config_.batch_size());
  time_steps_ = static_cast<int>(mppi_nav_config_.time_steps());
  iteration_count_ = static_cast<int>(mppi_nav_config_.iteration_count());
  model_dt_ = static_cast<float>(mppi_nav_config_.model_dt());

  control_sequence_.reset(time_steps_);
  state_batch_.reset(batch_size_, time_steps_);
  generated_trajectories_.reset(batch_size_, time_steps_);
  costs_.setZero(batch_size_);
  sampled_controls_.resize(batch_size_);
  for (auto& control : sampled_controls_) {
    control.reset(time_steps_);
  }

  target_pt_pub_ = nh.advertise<visualization_msgs::Marker>("/target_point", 10);
  current_pose_pub_ = nh.advertise<geometry_msgs::PoseStamped>("/current_pose", 10);
  optimal_traj_pub_ = nh.advertise<nav_msgs::Path>("/mppi_nav_optimal_trajectory", 10);
  optimal_traj_compat_pub_ = nh.advertise<nav_msgs::Path>("/optimal_trajectory", 10);

  R_INFO << "MPPI Nav controller initialized (batch=" << batch_size_
         << ", time_steps=" << time_steps_
         << ", model_dt=" << model_dt_
         << ", iteration_count=" << iteration_count_ << ")";
}

void MPPINavController::reset() {
  control_sequence_.reset(time_steps_);
  state_batch_.reset(batch_size_, time_steps_);
  generated_trajectories_.reset(batch_size_, time_steps_);
  costs_.setZero(batch_size_);
  last_v_ = 0.0f;
  last_w_ = 0.0f;
  turn_direction_locked_ = false;
  turn_direction_sign_ = 0;
}

bool MPPINavController::setPlan(
    const std::vector<geometry_msgs::PoseStamped>& orig_global_plan) {
  if (!initialized_) {
    R_ERROR << "MPPI Nav controller has not been initialized";
    return false;
  }
  if (orig_global_plan.empty()) {
    return false;
  }

  global_plan_ = orig_global_plan;
  const auto& goal = global_plan_.back();
  if (goal.pose.position.x != goal_x_ || goal.pose.position.y != goal_y_) {
    goal_x_ = goal.pose.position.x;
    goal_y_ = goal.pose.position.y;
    geometry_msgs::PoseStamped goal_copy = goal;
    goal_theta_ = getYawAngle(goal_copy);
    goal_reached_ = false;
    reset();
  }
  return true;
}

bool MPPINavController::isGoalReached() {
  return initialized_ && goal_reached_;
}

bool MPPINavController::computeVelocityCommands(geometry_msgs::Twist& cmd_vel) {
  if (!initialized_) {
    R_ERROR << "MPPI Nav controller has not been initialized";
    return false;
  }

  nav_msgs::Odometry base_odom;
  odom_helper_->getOdom(base_odom);

  geometry_msgs::PoseStamped robot_pose_odom, robot_pose_map;
  costmap_ros_->getRobotPose(robot_pose_odom);
  transformPose(tf_, config_.map_frame(), robot_pose_odom, robot_pose_map);

  std::vector<geometry_msgs::PoseStamped> prune_plan = prune(robot_pose_map);
  if (prune_plan.empty()) {
    cmd_vel.linear.x = 0.0;
    cmd_vel.angular.z = 0.0;
    return true;
  }

  float vt = static_cast<float>(std::hypot(
      base_odom.twist.twist.linear.x, base_odom.twist.twist.linear.y));
  float wt = static_cast<float>(base_odom.twist.twist.angular.z);
  if (mppi_nav_config_.open_loop()) {
    vt = last_v_;
    wt = last_w_;
  }

  const double lookahead_dist = clamp(
      std::fabs(vt) * mppi_nav_config_.lookahead_time(),
      mppi_nav_config_.min_lookahead_dist(),
      mppi_nav_config_.max_lookahead_dist());

  double kappa = 0.0;
  Point3d lookahead_pt;
  getLookAheadPoint(lookahead_dist, robot_pose_map, prune_plan, &lookahead_pt, &kappa);

  const float theta = static_cast<float>(tf2::getYaw(robot_pose_map.pose.orientation));
  if (shouldRotateToGoal(robot_pose_map, global_plan_.back())) {
    const float e_theta = normalizeAngle(static_cast<float>(goal_theta_) - theta);
    if (!shouldRotateToPath(std::fabs(e_theta))) {
      cmd_vel.linear.x = 0.0;
      cmd_vel.angular.z = 0.0;
      goal_reached_ = true;
      last_v_ = 0.0f;
      last_w_ = 0.0f;
    } else {
      cmd_vel.linear.x = 0.0;
      cmd_vel.angular.z = e_theta / control_dt_;
      last_v_ = 0.0f;
      last_w_ = static_cast<float>(cmd_vel.angular.z);
    }
  } else {
    Eigen::Vector3f state(
        static_cast<float>(robot_pose_map.pose.position.x),
        static_cast<float>(robot_pose_map.pose.position.y),
        theta);
    Eigen::Vector3f goal_pt(
        static_cast<float>(lookahead_pt.x()),
        static_cast<float>(lookahead_pt.y()),
        static_cast<float>(lookahead_pt.theta()));

    const Eigen::Vector2f control = runOptimizer(state, goal_pt, prune_plan);
    cmd_vel.linear.x = control[0];
    cmd_vel.angular.z = control[1];
    last_v_ = control[0];
    last_w_ = control[1];

    nav_msgs::Path path_msg;
    path_msg.header.frame_id = config_.map_frame();
    path_msg.header.stamp = ros::Time::now();
    for (int i = 0; i < time_steps_; ++i) {
      geometry_msgs::PoseStamped ps;
      ps.header = path_msg.header;
      ps.pose.position.x = generated_trajectories_.x(0, i);
      ps.pose.position.y = generated_trajectories_.y(0, i);
      tf2::Quaternion q;
      q.setRPY(0.0, 0.0, generated_trajectories_.yaws(0, i));
      ps.pose.orientation.x = q.x();
      ps.pose.orientation.y = q.y();
      ps.pose.orientation.z = q.z();
      ps.pose.orientation.w = q.w();
      path_msg.poses.push_back(ps);
    }
    optimal_traj_pub_.publish(path_msg);
    optimal_traj_compat_pub_.publish(path_msg);
  }

  Points3d points;
  points.emplace_back(std::move(lookahead_pt));
  rmp::common::util::VisualizerPtr::Instance()->publishPoints(
      points, target_pt_pub_, "map", "lookahead",
      rmp::common::util::Visualizer::RED, 0.3);
  current_pose_pub_.publish(robot_pose_map);
  return true;
}

NavControlSequence MPPINavController::shiftControlSequence(const NavControlSequence& sequence) const {
  NavControlSequence shifted;
  shifted.reset(time_steps_);
  if (time_steps_ == 0) {
    return shifted;
  }
  shifted.vx = sequence.vx;
  shifted.wz = sequence.wz;
  if (time_steps_ > 1) {
    shifted.vx.head(time_steps_ - 1) = sequence.vx.tail(time_steps_ - 1);
    shifted.wz.head(time_steps_ - 1) = sequence.wz.tail(time_steps_ - 1);
  }
  shifted.vx(time_steps_ - 1) = sequence.vx(time_steps_ - 1);
  shifted.wz(time_steps_ - 1) = sequence.wz(time_steps_ - 1);
  return shifted;
}

void MPPINavController::applyControlSequenceConstraints(
    NavControlSequence& sequence, float last_v, float last_w) const {
  const float vx_max = static_cast<float>(mppi_nav_config_.vx_max());
  const float vx_min = static_cast<float>(mppi_nav_config_.vx_min());
  const float wz_max = static_cast<float>(mppi_nav_config_.wz_max());
  const float max_delta_vx = model_dt_ * static_cast<float>(mppi_nav_config_.ax_max());
  const float min_delta_vx = model_dt_ * static_cast<float>(mppi_nav_config_.ax_min());
  const float max_delta_wz = model_dt_ * static_cast<float>(mppi_nav_config_.az_max());

  float vx_prev = clamp(last_v, vx_min, vx_max);
  float wz_prev = clamp(last_w, -wz_max, wz_max);
  for (int i = 0; i < time_steps_; ++i) {
    float vx = clamp(sequence.vx(i), vx_min, vx_max);
    if (vx_prev > 0.0f) {
      vx = clamp(vx, vx_prev + min_delta_vx, vx_prev + max_delta_vx);
    } else {
      vx = clamp(vx, vx_prev - max_delta_vx, vx_prev - min_delta_vx);
    }

    float wz = clamp(sequence.wz(i), -wz_max, wz_max);
    wz = clamp(wz, wz_prev - max_delta_wz, wz_prev + max_delta_wz);

    sequence.vx(i) = vx;
    sequence.wz(i) = wz;
    vx_prev = vx;
    wz_prev = wz;
  }
}

void MPPINavController::generateNoisedControls(const NavControlSequence& base_sequence) {
  const float vx_std = static_cast<float>(mppi_nav_config_.vx_std());
  const float wz_std = static_cast<float>(mppi_nav_config_.wz_std());
  for (int k = 0; k < batch_size_; ++k) {
    sampled_controls_[k].vx = base_sequence.vx;
    sampled_controls_[k].wz = base_sequence.wz;
    for (int t = 0; t < time_steps_; ++t) {
      sampled_controls_[k].vx(t) += vx_std * dist_(gen_);
      sampled_controls_[k].wz(t) += wz_std * dist_(gen_);
    }
    applyControlSequenceConstraints(sampled_controls_[k], last_v_, last_w_);
  }
}

void MPPINavController::updateStateVelocities(float current_v, float current_w) {
  state_batch_.reset(batch_size_, time_steps_);
  for (int k = 0; k < batch_size_; ++k) {
    if (time_steps_ <= 0) {
      continue;
    }

    state_batch_.vx(k, 0) = current_v;
    state_batch_.wz(k, 0) = current_w;
    for (int t = 0; t < time_steps_ - 1; ++t) {
      state_batch_.cvx(k, t) = sampled_controls_[k].vx(t);
      state_batch_.cwz(k, t) = sampled_controls_[k].wz(t);
      const float prev_v = state_batch_.vx(k, t);
      const float prev_w = state_batch_.wz(k, t);
      const float max_delta_vx = model_dt_ * static_cast<float>(mppi_nav_config_.ax_max());
      const float min_delta_vx = model_dt_ * static_cast<float>(mppi_nav_config_.ax_min());
      const float max_delta_wz = model_dt_ * static_cast<float>(mppi_nav_config_.az_max());

      float next_v = clamp(sampled_controls_[k].vx(t),
                           static_cast<float>(mppi_nav_config_.vx_min()),
                           static_cast<float>(mppi_nav_config_.vx_max()));
      if (prev_v > 0.0f) {
        next_v = clamp(next_v, prev_v + min_delta_vx, prev_v + max_delta_vx);
      } else {
        next_v = clamp(next_v, prev_v - max_delta_vx, prev_v - min_delta_vx);
      }

      float next_w = clamp(sampled_controls_[k].wz(t),
                           -static_cast<float>(mppi_nav_config_.wz_max()),
                           static_cast<float>(mppi_nav_config_.wz_max()));
      next_w = clamp(next_w, prev_w - max_delta_wz, prev_w + max_delta_wz);

      state_batch_.vx(k, t + 1) = next_v;
      state_batch_.wz(k, t + 1) = next_w;
    }

    if (time_steps_ > 0) {
      const int last_idx = time_steps_ - 1;
      state_batch_.cvx(k, last_idx) = sampled_controls_[k].vx(last_idx);
      state_batch_.cwz(k, last_idx) = sampled_controls_[k].wz(last_idx);
    }
  }
}

void MPPINavController::integrateTrajectories(const Eigen::Vector3f& state) {
  generated_trajectories_.reset(batch_size_, time_steps_);
  for (int k = 0; k < batch_size_; ++k) {
    float x = state(0);
    float y = state(1);
    float yaw = state(2);
    for (int t = 0; t < time_steps_; ++t) {
      const float vx = state_batch_.vx(k, t);
      const float wz = state_batch_.wz(k, t);
      if (std::fabs(wz) < 1e-6f) {
        x += vx * std::cos(yaw) * model_dt_;
        y += vx * std::sin(yaw) * model_dt_;
      } else {
        const float r = vx / wz;
        x += r * (std::sin(yaw + wz * model_dt_) - std::sin(yaw));
        y += -r * (std::cos(yaw + wz * model_dt_) - std::cos(yaw));
      }
      yaw = normalizeAngle(yaw + wz * model_dt_);
      generated_trajectories_.x(k, t) = x;
      generated_trajectories_.y(k, t) = y;
      generated_trajectories_.yaws(k, t) = yaw;
    }
  }
}

void MPPINavController::updateTurnDirectionPreference(
    const Eigen::Vector3f& state,
    const Eigen::Vector3f& goal_pt) {
  const float goal_heading_error = normalizeAngle(goal_pt[2] - state[2]);
  const float goal_bearing = std::atan2(goal_pt[1] - state[1], goal_pt[0] - state[0]);
  const float bearing_error = normalizeAngle(goal_bearing - state[2]);

  if (std::fabs(goal_heading_error) > 2.75f || std::fabs(bearing_error) > 2.75f) {
    if (!turn_direction_locked_) {
      float direction_signal = 0.0f;
      if (std::fabs(bearing_error) > 0.2f) {
        direction_signal = bearing_error;
      } else {
        direction_signal = goal_heading_error;
      }
      turn_direction_sign_ = direction_signal >= 0.0f ? 1 : -1;
      turn_direction_locked_ = true;
    }
  } else if (std::fabs(goal_heading_error) < 0.55f && std::fabs(bearing_error) < 0.55f) {
    turn_direction_locked_ = false;
    turn_direction_sign_ = 0;
  }
}

void MPPINavController::scoreTrajectories(
    const Eigen::Vector3f& state,
    const Eigen::Vector3f& goal_pt,
    const std::vector<geometry_msgs::PoseStamped>& prune_plan) {
  costs_.setZero(batch_size_);
  updateTurnDirectionPreference(state, goal_pt);
  const double local_path_length = getPathLength(prune_plan);
  const bool near_goal = local_path_length < mppi_nav_config_.goal_angle_threshold();
  const float gamma = static_cast<float>(mppi_nav_config_.gamma());
  const float vx_std = static_cast<float>(mppi_nav_config_.vx_std());
  const float wz_std = static_cast<float>(mppi_nav_config_.wz_std());
  const float gamma_vx = gamma / std::max(vx_std * vx_std, 1e-6f);
  const float gamma_wz = gamma / std::max(wz_std * wz_std, 1e-6f);
  const auto path_integrated_distances = getIntegratedPathDistances(prune_plan);
  const float desired_cruise_speed = 0.85f * static_cast<float>(mppi_nav_config_.vx_max());

  for (int k = 0; k < batch_size_; ++k) {
    float integrated_negative_v = 0.0f;
    float traj_distance = 0.0f;
    int last_path_idx = 0;
    float align_cost = 0.0f;
    int align_samples = 0;
    float avg_speed = 0.0f;
    float avg_abs_wz = 0.0f;
    for (int t = 0; t < time_steps_; ++t) {
      if (t > 0) {
        const float dx_step = generated_trajectories_.x(k, t) - generated_trajectories_.x(k, t - 1);
        const float dy_step = generated_trajectories_.y(k, t) - generated_trajectories_.y(k, t - 1);
        traj_distance += std::sqrt(dx_step * dx_step + dy_step * dy_step);
      }

      const int search_idx = getPathPointIndexByDistance(
          path_integrated_distances, traj_distance, last_path_idx);
      const int ref_idx = std::min(
          search_idx + 6,
          std::max(0, static_cast<int>(prune_plan.size()) - 1));
      const auto& ref_pose = prune_plan[ref_idx];
      last_path_idx = search_idx;

      const float dx_path = generated_trajectories_.x(k, t) - static_cast<float>(ref_pose.pose.position.x);
      const float dy_path = generated_trajectories_.y(k, t) - static_cast<float>(ref_pose.pose.position.y);
      const float dist_path = std::sqrt(dx_path * dx_path + dy_path * dy_path);
      const float yaw_path = std::fabs(normalizeAngle(
          generated_trajectories_.yaws(k, t) -
          static_cast<float>(tf2::getYaw(ref_pose.pose.orientation))));
      const float dx_goal = generated_trajectories_.x(k, t) - goal_pt[0];
      const float dy_goal = generated_trajectories_.y(k, t) - goal_pt[1];
      const float dist_goal = std::sqrt(dx_goal * dx_goal + dy_goal * dy_goal);

      const double obstacle_cost = getObstacleCost(
          generated_trajectories_.x(k, t),
          generated_trajectories_.y(k, t));
      costs_(k) += static_cast<float>(mppi_nav_config_.obstacle_weight()) * obstacle_cost;

      if (!near_goal && (t % 4 == 0 || t == time_steps_ - 1)) {
        align_cost += dist_path + 0.5f * yaw_path;
        align_samples++;
      }

      avg_speed += std::max(0.0f, state_batch_.vx(k, t));
      avg_abs_wz += std::fabs(state_batch_.wz(k, t));

      if (state_batch_.vx(k, t) < 0.0f) {
        integrated_negative_v += -state_batch_.vx(k, t) * model_dt_;
      }

      if (turn_direction_locked_ && turn_direction_sign_ != 0) {
        const float wz = state_batch_.wz(k, t);
        if (wz * static_cast<float>(turn_direction_sign_) < -0.05f) {
          costs_(k) += 25.0f * std::fabs(wz);
        }
      }
    }

    const int furthest_idx = std::min(
        last_path_idx + 6,
        std::max(0, static_cast<int>(prune_plan.size()) - 1));
    const float end_dx = generated_trajectories_.x(k, time_steps_ - 1) -
        static_cast<float>(prune_plan[furthest_idx].pose.position.x);
    const float end_dy = generated_trajectories_.y(k, time_steps_ - 1) -
        static_cast<float>(prune_plan[furthest_idx].pose.position.y);
    costs_(k) += static_cast<float>(mppi_nav_config_.path_follow_weight()) *
        std::sqrt(end_dx * end_dx + end_dy * end_dy);

    if (!near_goal && align_samples > 0) {
      costs_(k) += static_cast<float>(mppi_nav_config_.path_align_weight()) *
          (align_cost / static_cast<float>(align_samples));
    }

    const float end_goal_dx = generated_trajectories_.x(k, time_steps_ - 1) - goal_pt[0];
    const float end_goal_dy = generated_trajectories_.y(k, time_steps_ - 1) - goal_pt[1];
    costs_(k) += static_cast<float>(mppi_nav_config_.goal_weight()) *
        std::sqrt(end_goal_dx * end_goal_dx + end_goal_dy * end_goal_dy);

    if (near_goal) {
      const float goal_heading_error =
          std::fabs(normalizeAngle(generated_trajectories_.yaws(k, time_steps_ - 1) - goal_pt[2]));
      costs_(k) += static_cast<float>(mppi_nav_config_.goal_angle_weight()) * goal_heading_error;
    }

    const float mean_speed = avg_speed / static_cast<float>(std::max(time_steps_, 1));
    const float mean_abs_wz = avg_abs_wz / static_cast<float>(std::max(time_steps_, 1));
    const float end_path_heading = static_cast<float>(
        tf2::getYaw(prune_plan[furthest_idx].pose.orientation));
    const float end_heading_error = std::fabs(normalizeAngle(
        generated_trajectories_.yaws(k, time_steps_ - 1) - end_path_heading));
    const float speed_deficit = std::max(0.0f, desired_cruise_speed - mean_speed);
    const int future_idx = std::min(
        furthest_idx + 8,
        std::max(0, static_cast<int>(prune_plan.size()) - 1));
    const float future_heading_change = std::fabs(
        getPathHeadingDelta(prune_plan, furthest_idx, future_idx));
    if (!near_goal && end_heading_error < 0.2f) {
      costs_(k) -= 12.0f * mean_speed;
      costs_(k) += 4.0f * speed_deficit;
    } else if (!near_goal && end_heading_error < 0.35f) {
      costs_(k) -= 6.0f * mean_speed;
      costs_(k) += 6.0f * speed_deficit;
    } else if (!near_goal) {
      costs_(k) += 8.0f * speed_deficit;
    }

    if (!near_goal && future_heading_change < 0.12f) {
      costs_(k) += 10.0f * mean_abs_wz;
      if (end_heading_error < 0.12f) {
        costs_(k) += 14.0f * std::fabs(state_batch_.wz(k, time_steps_ - 1));
      }
    }

    costs_(k) += static_cast<float>(mppi_nav_config_.prefer_forward_weight()) * integrated_negative_v;

    const auto& sampled = sampled_controls_[k];
    costs_(k) += gamma_vx * ((sampled.vx - control_sequence_.vx) * control_sequence_.vx).sum();
    costs_(k) += gamma_wz * ((sampled.wz - control_sequence_.wz) * control_sequence_.wz).sum();
  }
}

void MPPINavController::updateControlSequence() {
  const auto weights = softmaxCosts(costs_, static_cast<float>(mppi_nav_config_.temperature()));
  control_sequence_.vx.setZero();
  control_sequence_.wz.setZero();
  for (int k = 0; k < batch_size_; ++k) {
    control_sequence_.vx += sampled_controls_[k].vx * weights(k);
    control_sequence_.wz += sampled_controls_[k].wz * weights(k);
  }
  applyControlSequenceConstraints(control_sequence_, last_v_, last_w_);
}

Eigen::Vector2f MPPINavController::runOptimizer(
    const Eigen::Vector3f& state,
    const Eigen::Vector3f& goal_pt,
    const std::vector<geometry_msgs::PoseStamped>& prune_plan) {
  control_sequence_ = shiftControlSequence(control_sequence_);

  if (!prune_plan.empty()) {
    const int preview_idx = std::min(8, std::max(0, static_cast<int>(prune_plan.size()) - 1));
    const float path_heading_now = getPoseYaw(prune_plan.front());
    const float preview_heading = getPoseYaw(prune_plan[preview_idx]);
    const float path_heading_error = std::fabs(normalizeAngle(path_heading_now - state[2]));
    const float preview_heading_delta = std::fabs(getPathHeadingDelta(prune_plan, 0, preview_idx));

    if (preview_heading_delta < 0.12f && path_heading_error < 0.2f) {
      control_sequence_.wz *= 0.15f;
      for (int t = 0; t < time_steps_; ++t) {
        if (std::fabs(control_sequence_.wz(t)) < 0.03f) {
          control_sequence_.wz(t) = 0.0f;
        }
        control_sequence_.vx(t) = std::max(
            control_sequence_.vx(t),
            0.7f * static_cast<float>(mppi_nav_config_.vx_max()));
      }
      turn_direction_locked_ = false;
      turn_direction_sign_ = 0;
    } else if (preview_heading_delta < 0.2f && path_heading_error < 0.3f) {
      control_sequence_.wz *= 0.45f;
    }
  }

  applyControlSequenceConstraints(control_sequence_, last_v_, last_w_);

  for (int i = 0; i < iteration_count_; ++i) {
    generateNoisedControls(control_sequence_);
    updateStateVelocities(last_v_, last_w_);
    integrateTrajectories(state);
    scoreTrajectories(state, goal_pt, prune_plan);
    updateControlSequence();
  }

  generated_trajectories_.reset(1, time_steps_);
  for (int t = 0; t < time_steps_; ++t) {
    float x = (t == 0) ? state(0) : generated_trajectories_.x(0, t - 1);
    float y = (t == 0) ? state(1) : generated_trajectories_.y(0, t - 1);
    float yaw = (t == 0) ? state(2) : generated_trajectories_.yaws(0, t - 1);
    const float vx = control_sequence_.vx(t);
    const float wz = control_sequence_.wz(t);
    if (std::fabs(wz) < 1e-6f) {
      x += vx * std::cos(yaw) * model_dt_;
      y += vx * std::sin(yaw) * model_dt_;
    } else {
      const float r = vx / wz;
      x += r * (std::sin(yaw + wz * model_dt_) - std::sin(yaw));
      y += -r * (std::cos(yaw + wz * model_dt_) - std::cos(yaw));
    }
    yaw = normalizeAngle(yaw + wz * model_dt_);
    generated_trajectories_.x(0, t) = x;
    generated_trajectories_.y(0, t) = y;
    generated_trajectories_.yaws(0, t) = yaw;
  }

  return Eigen::Vector2f(control_sequence_.vx(0), control_sequence_.wz(0));
}

MPPINavController::PathPoint MPPINavController::getNearestPathPoint(
    float x, float y,
    const std::vector<geometry_msgs::PoseStamped>& path,
    int start_idx, int search_len) const {
  PathPoint point{0, 0.0f, 0.0f, 0.0f};
  if (path.empty()) {
    return point;
  }

  const int path_count = static_cast<int>(path.size());
  const int begin = std::max(0, std::min(start_idx, path_count - 1));
  const int end = search_len < 0 ? path_count : std::min(begin + search_len, path_count);
  double min_dist = std::numeric_limits<double>::max();
  int min_idx = begin;
  for (int i = begin; i < end; ++i) {
    const double dist = std::hypot(
        x - path[i].pose.position.x,
        y - path[i].pose.position.y);
    if (dist < min_dist) {
      min_dist = dist;
      min_idx = i;
    }
  }

  point.idx = min_idx;
  point.x = static_cast<float>(path[min_idx].pose.position.x);
  point.y = static_cast<float>(path[min_idx].pose.position.y);
  point.theta = static_cast<float>(tf2::getYaw(path[min_idx].pose.orientation));
  return point;
}

std::vector<float> MPPINavController::getIntegratedPathDistances(
    const std::vector<geometry_msgs::PoseStamped>& path) const {
  std::vector<float> distances(path.size(), 0.0f);
  for (size_t i = 1; i < path.size(); ++i) {
    const float dx = static_cast<float>(path[i].pose.position.x - path[i - 1].pose.position.x);
    const float dy = static_cast<float>(path[i].pose.position.y - path[i - 1].pose.position.y);
    distances[i] = distances[i - 1] + std::sqrt(dx * dx + dy * dy);
  }
  return distances;
}

int MPPINavController::getPathPointIndexByDistance(
    const std::vector<float>& integrated_distances,
    float distance,
    int start_idx) const {
  if (integrated_distances.empty()) {
    return 0;
  }

  const int begin = std::max(0, std::min(start_idx, static_cast<int>(integrated_distances.size()) - 1));
  auto it = std::lower_bound(integrated_distances.begin() + begin, integrated_distances.end(), distance);
  if (it == integrated_distances.end()) {
    return static_cast<int>(integrated_distances.size()) - 1;
  }
  return static_cast<int>(std::distance(integrated_distances.begin(), it));
}

double MPPINavController::getPathLength(const std::vector<geometry_msgs::PoseStamped>& path) const {
  if (path.size() < 2) {
    return 0.0;
  }
  double length = 0.0;
  for (size_t i = 1; i < path.size(); ++i) {
    length += std::hypot(
        path[i].pose.position.x - path[i - 1].pose.position.x,
        path[i].pose.position.y - path[i - 1].pose.position.y);
  }
  return length;
}

double MPPINavController::getObstacleCost(float x, float y) const {
  unsigned int mx, my;
  if (!costmap_ros_->getCostmap()->worldToMap(x, y, mx, my)) {
    return 1000.0;
  }
  const unsigned char cost = costmap_ros_->getCostmap()->getCost(mx, my);
  if (cost >= costmap_2d::LETHAL_OBSTACLE) {
    return 1e4;
  }
  if (cost >= costmap_2d::INSCRIBED_INFLATED_OBSTACLE) {
    const double factor = static_cast<double>(cost - costmap_2d::INSCRIBED_INFLATED_OBSTACLE) /
        static_cast<double>(costmap_2d::LETHAL_OBSTACLE - costmap_2d::INSCRIBED_INFLATED_OBSTACLE);
    return 100.0 * factor * factor;
  }
  if (cost >= costmap_2d::NO_INFORMATION) {
    return 50.0;
  }
  return 0.0;
}

Eigen::ArrayXf MPPINavController::softmaxCosts(const Eigen::ArrayXf& costs, float temperature) const {
  Eigen::ArrayXf normalized = costs - Eigen::ArrayXf::Constant(costs.rows(), costs.minCoeff());
  const float inv_temp = 1.0f / std::max(temperature, 1e-6f);
  Eigen::ArrayXf softmaxes = (-inv_temp * normalized).exp();
  const float sum = std::max(softmaxes.sum(), 1e-6f);
  return softmaxes / sum;
}

}  // namespace rmp::controller
