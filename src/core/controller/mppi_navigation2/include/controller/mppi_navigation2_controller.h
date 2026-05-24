/**
 * *********************************************************
 *
 * @file: mppi_navigation2_controller.h
 * @brief: Nav2 MPPI Controller - Port of official Nav2 MPPI implementation to ROS1 Noetic
 * @author: Based on Samsung Research America / Alexey Budyakov implementation
 * @date: 2026-04-26
 *
 * ********************************************************
 */
#ifndef RMP_CONTROLLER_MPPI_NAVIGATION2_CONTROLLER_H_
#define RMP_CONTROLLER_MPPI_NAVIGATION2_CONTROLLER_H_

#include <tf2_ros/buffer.h>
#include <costmap_2d/costmap_2d_ros.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/Twist.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <visualization_msgs/MarkerArray.h>

#include <Eigen/Dense>
#include <algorithm>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include <array>

#include "controller/controller.h"
#include "system_config/controller_protos/mppi_navigation2_controller.pb.h"

namespace rmp {
namespace controller {

/**
 * @brief Control command structure
 */
struct Control
{
  float vx{0.0f};
  float vy{0.0f};
  float wz{0.0f};
};

/**
 * @brief Control sequence for prediction horizon
 */
struct ControlSequence
{
  Eigen::ArrayXf vx;
  Eigen::ArrayXf vy;
  Eigen::ArrayXf wz;

  void reset(int time_steps, bool is_holonomic)
  {
    vx.setZero(time_steps);
    if (is_holonomic)
    {
      vy.setZero(time_steps);
    }
    wz.setZero(time_steps);
  }
};

/**
 * @brief State batch for parallel trajectory rollout
 */
struct StateBatch
{
  Eigen::ArrayXXf vx;
  Eigen::ArrayXXf vy;
  Eigen::ArrayXXf wz;
  Eigen::ArrayXXf cvx;
  Eigen::ArrayXXf cvy;
  Eigen::ArrayXXf cwz;

  void reset(int batch_size, int time_steps, bool is_holonomic)
  {
    vx.setZero(batch_size, time_steps);
    vy.setZero(batch_size, time_steps);
    wz.setZero(batch_size, time_steps);
    cvx.setZero(batch_size, time_steps);
    cvy.setZero(batch_size, time_steps);
    cwz.setZero(batch_size, time_steps);
  }
};

/**
 * @brief Generated trajectories from sampling
 */
struct Trajectories
{
  Eigen::ArrayXXf x;
  Eigen::ArrayXXf y;
  Eigen::ArrayXXf yaws;

  void reset(int batch_size, int time_steps)
  {
    x.setZero(batch_size, time_steps);
    y.setZero(batch_size, time_steps);
    yaws.setZero(batch_size, time_steps);
  }
};

/**
 * @brief Path structure for trajectory scoring
 */
struct Path
{
  Eigen::ArrayXf x;
  Eigen::ArrayXf y;
  Eigen::ArrayXf yaws;
  int size{0};

  void reset(int path_size)
  {
    x.setZero(path_size);
    y.setZero(path_size);
    yaws.setZero(path_size);
    size = path_size;
  }
};

/**
 * @brief Motion model types
 */
enum class MotionModel
{
  DIFF_DRIVE,
  OMINDIRECTIONAL,
  ACKERMANN
};

/**
 * @brief Abstract motion model interface
 */
class MotionModelBase
{
public:
  virtual ~MotionModelBase() = default;
  virtual bool isHolonomic() const = 0;
  virtual void predict(
      Eigen::ArrayXXf& vx, Eigen::ArrayXXf& vy, Eigen::ArrayXXf& wz,
      const Eigen::ArrayXXf& cvx, const Eigen::ArrayXXf& cvy, const Eigen::ArrayXXf& cwz,
      int batch_size, int time_steps) const = 0;
  virtual void applyConstraints(
      Eigen::ArrayXf& vx, Eigen::ArrayXf& vy, Eigen::ArrayXf& wz,
      int time_steps) const = 0;
};

/**
 * @brief Differential drive motion model
 */
class DiffDriveMotionModel : public MotionModelBase
{
public:
  bool isHolonomic() const override { return false; }

  void predict(
      Eigen::ArrayXXf& vx, Eigen::ArrayXXf& vy, Eigen::ArrayXXf& wz,
      const Eigen::ArrayXXf& cvx, const Eigen::ArrayXXf& cvy, const Eigen::ArrayXXf& cwz,
      int batch_size, int time_steps) const override
  {
    for (int k = 0; k < batch_size; ++k)
    {
      for (int t = 1; t < time_steps; ++t)
      {
        vx(k, t) = cvx(k, t - 1);
        wz(k, t) = cwz(k, t - 1);
      }
    }
  }

  void applyConstraints(
      Eigen::ArrayXf& vx, Eigen::ArrayXf& vy, Eigen::ArrayXf& wz,
      int time_steps) const override
  {
    // No additional constraints for diff drive
  }
};

/**
 * @brief Omnidirectional motion model
 */
class OmniMotionModel : public MotionModelBase
{
public:
  bool isHolonomic() const override { return true; }

  void predict(
      Eigen::ArrayXXf& vx, Eigen::ArrayXXf& vy, Eigen::ArrayXXf& wz,
      const Eigen::ArrayXXf& cvx, const Eigen::ArrayXXf& cvy, const Eigen::ArrayXXf& cwz,
      int batch_size, int time_steps) const override
  {
    for (int k = 0; k < batch_size; ++k)
    {
      for (int t = 1; t < time_steps; ++t)
      {
        vx(k, t) = cvx(k, t - 1);
        vy(k, t) = cvy(k, t - 1);
        wz(k, t) = cwz(k, t - 1);
      }
    }
  }

  void applyConstraints(
      Eigen::ArrayXf& vx, Eigen::ArrayXf& vy, Eigen::ArrayXf& wz,
      int time_steps) const override
  {
    // No additional constraints for omni
  }
};

/**
 * @brief Ackermann motion model with minimum turning radius
 */
class AckermannMotionModel : public MotionModelBase
{
public:
  AckermannMotionModel(float min_turning_radius)
    : min_turning_r_(min_turning_radius) {}

  bool isHolonomic() const override { return false; }

  void predict(
      Eigen::ArrayXXf& vx, Eigen::ArrayXXf& vy, Eigen::ArrayXXf& wz,
      const Eigen::ArrayXXf& cvx, const Eigen::ArrayXXf& cvy, const Eigen::ArrayXXf& cwz,
      int batch_size, int time_steps) const override
  {
    for (int k = 0; k < batch_size; ++k)
    {
      for (int t = 1; t < time_steps; ++t)
      {
        vx(k, t) = cvx(k, t - 1);
        wz(k, t) = cwz(k, t - 1);
      }
    }
  }

  void applyConstraints(
      Eigen::ArrayXf& vx, Eigen::ArrayXf& vy, Eigen::ArrayXf& wz,
      int time_steps) const override
  {
    for (int t = 0; t < time_steps; ++t)
    {
      float abs_vx = std::abs(vx(t));
      float abs_wz = std::abs(wz(t));
      if (abs_wz > 1e-6f && abs_vx / abs_wz < min_turning_r_)
      {
        wz(t) = (vx(t) >= 0.0f ? 1.0f : -1.0f) * abs_vx / min_turning_r_;
      }
    }
  }

private:
  float min_turning_r_;
};

/**
 * @brief Base critic class for trajectory scoring
 */
class CriticFunction
{
public:
  virtual ~CriticFunction() = default;

  struct CriticData
  {
    Eigen::Vector3f robot_pose;
    Eigen::Vector2f robot_speed;
    Trajectories* trajectories;
    Path* path;
    Eigen::ArrayXf* costs;
    float model_dt;
    bool* fail_flag;
    std::shared_ptr<MotionModelBase> motion_model;

    // Path tracking info
    int furthest_reached_path_point;
    std::vector<bool> path_pts_valid;

    CriticData()
      : robot_pose(Eigen::Vector3f::Zero()),
        robot_speed(Eigen::Vector2f::Zero()),
        trajectories(nullptr),
        path(nullptr),
        costs(nullptr),
        model_dt(0.05f),
        fail_flag(nullptr),
        motion_model(nullptr),
        furthest_reached_path_point(0) {}
  };

  void initialize(
      const std::string& name,
      const pb::controller::MPPINavigation2Controller& config,
      costmap_2d::Costmap2DROS* costmap_ros)
  {
    name_ = name;
    config_ = &config;
    costmap_ros_ = costmap_ros;
    costmap_ = costmap_ros->getCostmap();
    enabled_ = true;
  }

  virtual void score(CriticData& data) = 0;

  void setEnabled(bool enabled) { enabled_ = enabled; }
  bool isEnabled() const { return enabled_; }

  const pb::controller::MPPINavigation2Controller& getConfig() const { return *config_; }

protected:
  std::string name_;
  const pb::controller::MPPINavigation2Controller* config_;
  costmap_2d::Costmap2DROS* costmap_ros_;
  costmap_2d::Costmap2D* costmap_;
  bool enabled_;
};

/**
 * @brief Constraint critic - penalizes trajectories violating constraints
 */
class ConstraintCritic : public CriticFunction
{
public:
  void score(CriticData& data) override;
};

/**
 * @brief Goal critic - rewards trajectories reaching the goal
 */
class GoalCritic : public CriticFunction
{
public:
  void score(CriticData& data) override;
};

/**
 * @brief Goal angle critic - rewards trajectories aligned with goal heading
 */
class GoalAngleCritic : public CriticFunction
{
public:
  void score(CriticData& data) override;
};

/**
 * @brief Obstacles critic - penalizes trajectories near obstacles
 */
class ObstaclesCritic : public CriticFunction
{
public:
  void score(CriticData& data) override;

private:
  bool inCollision(unsigned char cost) const;
  unsigned char costAtPose(float x, float y, float theta) const;
};

/**
 * @brief Path align critic - rewards trajectories aligned with the path
 */
class PathAlignCritic : public CriticFunction
{
public:
  void score(CriticData& data) override;
};

/**
 * @brief Path follow critic - rewards trajectories following the path
 */
class PathFollowCritic : public CriticFunction
{
public:
  void score(CriticData& data) override;
};

/**
 * @brief Path angle critic - rewards trajectories with correct path angle
 */
class PathAngleCritic : public CriticFunction
{
public:
  void score(CriticData& data) override;
};

/**
 * @brief Prefer forward critic - penalizes backward motion
 */
class PreferForwardCritic : public CriticFunction
{
public:
  void score(CriticData& data) override;
};

/**
 * @brief Twirling critic - penalizes excessive rotation
 */
class TwirlingCritic : public CriticFunction
{
public:
  void score(CriticData& data) override;
};

/**
 * @brief Main MPPI Navigation2 Controller
 */
class MPPINavigation2Controller : public nav_core::BaseLocalPlanner, Controller
{
public:
  MPPINavigation2Controller();
  MPPINavigation2Controller(
      std::string name, tf2_ros::Buffer* tf,
      costmap_2d::Costmap2DROS* costmap_ros);
  ~MPPINavigation2Controller();

  void initialize(
      std::string name, tf2_ros::Buffer* tf,
      costmap_2d::Costmap2DROS* costmap_ros) override;

  bool setPlan(const std::vector<geometry_msgs::PoseStamped>& orig_global_plan) override;
  bool isGoalReached() override;
  bool computeVelocityCommands(geometry_msgs::Twist& cmd_vel) override;

private:
  // Core MPPI methods
  void reset();
  void optimize();
  void prepare(
      const Eigen::Vector3f& state,
      const Eigen::Vector2f& speed,
      const std::vector<geometry_msgs::PoseStamped>& plan);

  // Trajectory generation
  void generateNoisedTrajectories(const Eigen::Vector3f& robot_state, const Eigen::Vector2f& robot_speed);
  void applyControlConstraints();
  void updateStateVelocities(Eigen::ArrayXXf& vx, Eigen::ArrayXXf& vy, Eigen::ArrayXXf& wz,
                             const Eigen::ArrayXXf& cvx, const Eigen::ArrayXXf& cvy, const Eigen::ArrayXXf& cwz,
                             int batch_size, int time_steps,
                             float current_vx, float current_wz);
  void updateInitialStateVelocities(Eigen::ArrayXXf& vx, Eigen::ArrayXXf& vy, Eigen::ArrayXXf& wz,
                                    float current_vx, float current_vy, float current_wz,
                                    int batch_size);
  void integrateStateVelocities(
      Trajectories& trajectories,
      const Eigen::ArrayXXf& vx, const Eigen::ArrayXXf& vy, const Eigen::ArrayXXf& wz,
      float init_x, float init_y, float init_yaw,
      int batch_size, int time_steps);

  // Control sequence update
  void shiftControlSequence();
  void updateControlSequence();
  Control getControlFromSequence() const;

  // Scoring
  void evalTrajectoriesScores(const Eigen::Vector3f& robot_state);

  // Utility methods
  std::vector<geometry_msgs::PoseStamped> prunePlan(const geometry_msgs::PoseStamped& robot_pose_global);
  void setMotionModel(const std::string& model_name);
  bool isHolonomic() const;
  float normalizeAngle(float a) const;
  float getPathLength(const std::vector<geometry_msgs::PoseStamped>& path) const;
  int getPathPointIndexByDistance(
      const std::vector<float>& integrated_distances,
      float distance, int start_idx) const;
  std::vector<float> getIntegratedPathDistances(
      const std::vector<geometry_msgs::PoseStamped>& path) const;
  int findClosestPathPoint(const std::vector<float>& distances, float dist, int start_idx) const;
  int findFurthestReachedPathPoint(
      float x, float y,
      const std::vector<geometry_msgs::PoseStamped>& path,
      int start_idx) const;
  Eigen::ArrayXf softmaxCosts(const Eigen::ArrayXf& costs, float temperature) const;
  void savitskyGolayFilter(Eigen::ArrayXf& vx, Eigen::ArrayXf& wz, int time_steps);
  void visualizeBestTrajectory(const Eigen::Vector3f& robot_state);

  // Fallback handling
  bool fallback(bool fail);

private:
  // Configuration
  pb::controller::Controller config_;

  // State
  bool initialized_;
  bool goal_reached_;
  tf2_ros::Buffer* tf_;
  std::vector<geometry_msgs::PoseStamped> global_plan_;

  // MPPI parameters
  int batch_size_;
  int time_steps_;
  int iteration_count_;
  float model_dt_;
  float temperature_;
  float gamma_;
  bool shift_control_sequence_;

  // Velocity constraints
  float vx_max_, vx_min_, vy_max_, wz_max_;
  float ax_max_, ax_min_, ay_max_, ay_min_, az_max_;

  // Sampling noise
  float vx_std_, vy_std_, wz_std_;

  // Retry settings
  int retry_attempt_limit_;
  bool open_loop_;

  // Motion model
  std::shared_ptr<MotionModelBase> motion_model_;
  bool is_holonomic_;

  // Data structures
  ControlSequence control_sequence_;
  std::array<Control, 4> control_history_;
  StateBatch state_batch_;
  Trajectories generated_trajectories_;
  Path path_;
  Eigen::ArrayXf costs_;

  // Critics
  std::vector<std::shared_ptr<CriticFunction>> critics_;
  std::vector<std::string> critic_names_;

  // Random number generation
  std::mt19937 gen_;
  std::normal_distribution<float> dist_vx_, dist_vy_, dist_wz_;

  // Publishers
  ros::Publisher trajectories_pub_;
  ros::Publisher transformed_plan_pub_;
  ros::Publisher optimal_trajectory_pub_;
  ros::Publisher debug_plan_pub_;

  // Goal tracking
  double goal_x_, goal_y_, goal_theta_;

  // Current state for critic evaluation
  Eigen::Vector3f current_state_;
  Eigen::Vector2f current_speed_;
};

}  // namespace controller
}  // namespace rmp

#endif  // RMP_CONTROLLER_MPPI_NAVIGATION2_CONTROLLER_H_
