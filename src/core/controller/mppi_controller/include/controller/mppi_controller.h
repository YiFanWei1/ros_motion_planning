/**
 * *********************************************************
 *
 * @file: mppi_controller.h
 * @brief: Contains the Model Predictive Path Integral control (MPPI) local controller class
 * @author: Yang Haodong, inspired by nav2_mppi_controller
 * @date: 2024-01-31
 * @version: 2.0
 *
 * Copyright (c) 2024, Yang Haodong.
 * All rights reserved.
 *
 * --------------------------------------------------------
 *
 * ********************************************************
 */
#ifndef RMP_CONTROLLER_MPPI_CONTROLLER_H_
#define RMP_CONTROLLER_MPPI_CONTROLLER_H_

#include <tf2_ros/buffer.h>
#include <costmap_2d/costmap_2d_ros.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/Twist.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>

#include <Eigen/Dense>
#include <algorithm>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "common/geometry/point.h"
#include "controller/controller.h"
#include "system_config/controller_protos/mppi_controller.pb.h"

namespace rmp {
namespace controller {

struct TrajectoryBatch {
  int batch_size;
  int time_steps;
  Eigen::Matrix3Xf poses;       // 3 x batch_size x time_steps
  Eigen::Matrix2Xf controls;    // 2 x batch_size x time_steps
  Eigen::VectorXf costs;        // batch_size

  TrajectoryBatch() : batch_size(0), time_steps(0) {}

  TrajectoryBatch(int batch, int steps)
    : batch_size(batch), time_steps(steps),
      poses(3, batch * steps),
      controls(2, batch * steps),
      costs(batch) {
    poses.setZero();
    controls.setZero();
    costs.setZero();
  }

  inline Eigen::Map<Eigen::Matrix3Xf> pose(int batch_idx) {
    return Eigen::Map<Eigen::Matrix3Xf>(
        poses.data() + batch_idx * time_steps * 3, 3, time_steps);
  }

  inline Eigen::Map<Eigen::Matrix2Xf> control(int batch_idx) {
    return Eigen::Map<Eigen::Matrix2Xf>(
        controls.data() + batch_idx * time_steps * 2, 2, time_steps);
  }

  inline float& cost(int batch_idx) { return costs(batch_idx); }

  void reset(int batch, int steps) {
    batch_size = batch;
    time_steps = steps;
    poses.resize(3, batch * steps);
    controls.resize(2, batch * steps);
    costs.resize(batch);
    poses.setZero();
    controls.setZero();
    costs.setZero();
  }
};

struct DiffDriveMotionModel {
  float vx_max_{0.5f}, vx_min_{-0.35f}, wz_max_{1.9f};
  float ax_max_{2.5f}, ax_min_{-2.5f}, az_max_{3.5f};
  float model_dt_{0.05f};

  void initialize(
      float vx_max, float vx_min, float wz_max,
      float ax_max, float ax_min, float az_max,
      float model_dt);

  void simulate(
      const Eigen::Ref<const Eigen::Vector3f>& state,
      const Eigen::Ref<const Eigen::Matrix2Xf>& controls,
      int t,
      Eigen::Ref<Eigen::Matrix3Xf> trajectories,
      float last_vx) const;

  static float normalizeAngle(float a) {
    while (a > static_cast<float>(M_PI)) a -= 2.0f * static_cast<float>(M_PI);
    while (a < -static_cast<float>(M_PI)) a += 2.0f * static_cast<float>(M_PI);
    return a;
  }
};

/**
 * @brief A class implementing a local planner using MPPI
 *
 * MPPI (Model Predictive Path Integral control) is a sampling-based optimal
 * control algorithm. It draws many candidate trajectory samples, evaluates
 * each via critic cost functions (tracking, obstacle, smoothness, goal, etc.),
 * computes softmax weights over the costs, and returns the weighted-average
 * of the sampled controls as the optimal action.
 */
class MPPIController : public nav_core::BaseLocalPlanner, Controller {
public:
  MPPIController();
  MPPIController(std::string name, tf2_ros::Buffer* tf,
                 costmap_2d::Costmap2DROS* costmap_ros);
  ~MPPIController();

  void initialize(std::string name, tf2_ros::Buffer* tf,
                  costmap_2d::Costmap2DROS* costmap_ros) override;

  bool setPlan(const std::vector<geometry_msgs::PoseStamped>& orig_global_plan) override;
  bool isGoalReached() override;
  bool computeVelocityCommands(geometry_msgs::Twist& cmd_vel) override;

private:
  void reset();

  void applyInputSaturation(float& v, float& w) const;

  void applySpeedConstraints(Eigen::Ref<Eigen::Matrix2Xf> controls, float last_v, float last_w);

  Eigen::Vector2f runMppi(
      const Eigen::Vector3f& state,
      const Eigen::Vector3f& goal_pt,
      const std::vector<geometry_msgs::PoseStamped>& prune_plan);

  double getObstacleCost(float x, float y);

  Eigen::Matrix2Xf generateShiftedControls(
      const Eigen::Ref<const Eigen::Matrix2Xf>& nominal,
      float last_v, float last_w);

  Eigen::Matrix2Xf movingAverageFilter(
      const Eigen::Ref<const Eigen::Matrix2Xf>& controls,
      int window_size) const;

  double computePathLength(
      const std::vector<geometry_msgs::PoseStamped>& path) const;

  static float normalizeAngle(float a) {
    while (a > static_cast<float>(M_PI)) a -= 2.0f * static_cast<float>(M_PI);
    while (a < -static_cast<float>(M_PI)) a += 2.0f * static_cast<float>(M_PI);
    return a;
  }

  struct PathPoint {
    int idx;
    float x, y, theta, v;
  };

  PathPoint getNearestWaypointOnPath(
      float x, float y,
      const std::vector<geometry_msgs::PoseStamped>& path,
      int start_idx, int search_len, bool update_idx);

private:
  pb::controller::MPPIController mppi_config_;

  bool initialized_;
  bool goal_reached_;
  tf2_ros::Buffer* tf_;

  int batch_size_;
  int time_steps_;
  float model_dt_;

  Eigen::Matrix2Xf control_sequence_;
  std::vector<Eigen::Matrix2Xf> noise_buffer_;
  std::mt19937 gen_;
  std::normal_distribution<float> dist_;

  TrajectoryBatch batch_;

  float last_v_;
  float last_w_;
  float command_v_;
  float command_w_;

  ros::Publisher target_pt_pub_;
  ros::Publisher current_pose_pub_;
  ros::Publisher trajectory_pub_;
  ros::Publisher optimal_traj_pub_;
  ros::Publisher optimal_traj_marker_pub_;

  int optimal_traj_marker_id_;

  double goal_x_, goal_y_, goal_theta_;

  int nearest_waypoint_idx_;

  DiffDriveMotionModel motion_model_;
};

}  // namespace controller
}  // namespace rmp
#endif
