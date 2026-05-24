#include <ros/ros.h>
#include <nav_msgs/Path.h>
#include <geometry_msgs/Twist.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>

class PlanSubscriber
{
public:
    PlanSubscriber()
        : tf_buffer_()
        , tf_listener_(tf_buffer_)
        , nh_("~")
    {
        // Load parameters
        nh_.param("cmd_topic", cmd_topic_, std::string("cmd_vel"));
        nh_.param("plan_topic", plan_topic_, std::string("/move_base/NavfnROS/plan"));

        // Subscribe to plan
        plan_sub_ = nh_.subscribe(plan_topic_, 1, &PlanSubscriber::planCallback, this);

        // Publisher for cmd_vel (disabled)
        // cmd_pub_ = nh_.advertise<geometry_msgs::Twist>(cmd_topic_, 1);

        ROS_INFO("Plan subscriber started. Plan topic: %s, Cmd disabled.", plan_topic_.c_str());
    }

    void planCallback(const nav_msgs::Path::ConstPtr& msg)
    {
        ROS_INFO("Received plan with %zu points", msg->poses.size());
        if (!msg->poses.empty()) {
            auto& last = msg->poses.back().pose;
            ROS_INFO("Plan goal: (%.2f, %.2f)", last.position.x, last.position.y);
        }
        // Your MPPI code can process this plan here
    }

    void run()
    {
        ros::spin();
    }

private:
    ros::NodeHandle nh_;
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;
    ros::Subscriber plan_sub_;
    ros::Publisher cmd_pub_;
    std::string cmd_topic_;
    std::string plan_topic_;
};

int main(int argc, char** argv)
{
    ros::init(argc, argv, "plan_subscriber");
    PlanSubscriber node;
    node.run();
    return 0;
}
