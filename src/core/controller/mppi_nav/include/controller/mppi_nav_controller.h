/**
 * *********************************************************
 *
 * @file: mppi_nav_controller.h
 * @brief: Nav2-inspired MPPI local planner for ROS1 move_base
 * @author: OpenAI Codex
 * @date: 2026-04-25
 *
 * ********************************************************
 */
#ifndef RMP_CONTROLLER_MPPI_NAV_CONTROLLER_H_
#define RMP_CONTROLLER_MPPI_NAV_CONTROLLER_H_

#include <tf2_ros/buffer.h>
#include <costmap_2d/costmap_2d_ros.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/Twist.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>

#include <Eigen/Dense>
#include <algorithm>
#include <memory>
#include <random>
#include <vector>

#include "controller/controller.h"
#include "system_config/controller_protos/mppi_nav_controller.pb.h"

namespace rmp {
namespace controller {

struct NavControlSequence {
  Eigen::ArrayXf vx;
  Eigen::ArrayXf wz;

  void reset(int time_steps) {
    vx.setZero(time_steps);
    wz.setZero(time_steps);
  }
};

struct NavStateBatch {
  Eigen::ArrayXXf vx;
  Eigen::ArrayXXf wz;
  Eigen::ArrayXXf cvx;
  Eigen::ArrayXXf cwz;

  void reset(int batch_size, int time_steps) {
    vx.setZero(batch_size, time_steps);
    wz.setZero(batch_size, time_steps);
    cvx.setZero(batch_size, time_steps);
    cwz.setZero(batch_size, time_steps);
  }
};

struct NavTrajectories {
  Eigen::ArrayXXf x;
  Eigen::ArrayXXf y;
  Eigen::ArrayXXf yaws;

  void reset(int batch_size, int time_steps) {
    x.setZero(batch_size, time_steps);
    y.setZero(batch_size, time_steps);
    yaws.setZero(batch_size, time_steps);
  }
};

class MPPINavController : public nav_core::BaseLocalPlanner, Controller {
public:
  MPPINavController();
  MPPINavController(std::string name, tf2_ros::Buffer* tf,
                    costmap_2d::Costmap2DROS* costmap_ros);
  ~MPPINavController();

  void initialize(std::string name, tf2_ros::Buffer* tf,
                  costmap_2d::Costmap2DROS* costmap_ros) override;

  bool setPlan(const std::vector<geometry_msgs::PoseStamped>& orig_global_plan) override;
  bool isGoalReached() override;
  bool computeVelocityCommands(geometry_msgs::Twist& cmd_vel) override;

private:
  struct PathPoint {
    int idx;
    float x;
    float y;
    float theta;
  };

  void reset();

  NavControlSequence shiftControlSequence(const NavControlSequence& sequence) const;
  void applyControlSequenceConstraints(NavControlSequence& sequence, float last_v, float last_w) const;
  void generateNoisedControls(const NavControlSequence& base_sequence);
  void updateStateVelocities(float current_v, float current_w);
  void integrateTrajectories(const Eigen::Vector3f& state);
  void updateTurnDirectionPreference(
      const Eigen::Vector3f& state,
      const Eigen::Vector3f& goal_pt);
  void scoreTrajectories(
      const Eigen::Vector3f& state,
      const Eigen::Vector3f& goal_pt,
      const std::vector<geometry_msgs::PoseStamped>& prune_plan);
  void updateControlSequence();
  Eigen::Vector2f runOptimizer(
      const Eigen::Vector3f& state,
      const Eigen::Vector3f& goal_pt,
      const std::vector<geometry_msgs::PoseStamped>& prune_plan);

  PathPoint getNearestPathPoint(
      float x, float y,
      const std::vector<geometry_msgs::PoseStamped>& path,
      int start_idx = 0, int search_len = -1) const;
  std::vector<float> getIntegratedPathDistances(
      const std::vector<geometry_msgs::PoseStamped>& path) const;
  int getPathPointIndexByDistance(
      const std::vector<float>& integrated_distances,
      float distance,
      int start_idx = 0) const;
  double getPathLength(const std::vector<geometry_msgs::PoseStamped>& path) const;
  double getObstacleCost(float x, float y) const;
  Eigen::ArrayXf softmaxCosts(const Eigen::ArrayXf& costs, float temperature) const;

  static float normalizeAngle(float a) {
    while (a > static_cast<float>(M_PI)) a -= 2.0f * static_cast<float>(M_PI);
    while (a < -static_cast<float>(M_PI)) a += 2.0f * static_cast<float>(M_PI);
    return a;
  }

private:
  pb::controller::MPPINavController mppi_nav_config_;

  bool initialized_;
  bool goal_reached_;
  tf2_ros::Buffer* tf_;

  int batch_size_;
  int time_steps_;
  int iteration_count_;
  float model_dt_;

  NavControlSequence control_sequence_;
  NavStateBatch state_batch_;
  NavTrajectories generated_trajectories_;
  Eigen::ArrayXf costs_;
  std::vector<NavControlSequence> sampled_controls_;

  std::mt19937 gen_;
  std::normal_distribution<float> dist_;

  float last_v_;
  float last_w_;
  bool turn_direction_locked_;
  int turn_direction_sign_;

  ros::Publisher target_pt_pub_;
  ros::Publisher current_pose_pub_;
  ros::Publisher optimal_traj_pub_;
  ros::Publisher optimal_traj_compat_pub_;

  double goal_x_, goal_y_, goal_theta_;
};

}  // namespace controller
}  // namespace rmp

#endif
