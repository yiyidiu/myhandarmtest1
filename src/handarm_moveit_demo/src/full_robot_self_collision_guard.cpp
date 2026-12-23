#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ros/ros.h>
#include <ros/callback_queue.h>
#include <sensor_msgs/JointState.h>
#include <geometry_msgs/PoseStamped.h>
#include <std_msgs/Bool.h>
#include <std_msgs/Float64MultiArray.h>
#include <std_msgs/Float64.h>
#include <std_msgs/String.h>
#include <std_srvs/SetBool.h>
#include <trajectory_msgs/JointTrajectory.h>
#include <handarm_moveit_demo/HandCommand.h>
#include <moveit_msgs/PlanningScene.h>
#include <moveit_msgs/GetPlanningScene.h>
#include <Eigen/SVD>
#include <qpOASES.hpp>

#include <geometric_shapes/shapes.h>
#include <geometric_shapes/mesh_operations.h>
#include <moveit/collision_detection_fcl/collision_common.h>
#include <fcl/narrowphase/collision.h>
#include <fcl/narrowphase/distance.h>
#include <moveit/collision_detection/collision_tools.h>
#include <moveit/planning_scene/planning_scene.h>
#include <moveit/robot_model/joint_model.h>
#include <moveit/robot_model/link_model.h>
#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit_msgs/GetStateValidity.h>
#include <srdfdom/model.h>

namespace
{
// FCL 0.6's sphere/triangle routine returns each point in its shape frame.
// Query the specific shape pairs so their transforms and ordering are known.
// This avoids six complete-scene finite-difference queries per control tick.
bool robotPairWorldPoints(const moveit::core::RobotState& state,
                          const collision_detection::DistanceResultsData& contact,
                          Eigen::Vector3d* points)
{
  const auto model = state.getRobotModel();
  if (!model->hasLinkModel(contact.link_names[0]) || !model->hasLinkModel(contact.link_names[1]))
    return false;
  const auto* a = model->getLinkModel(contact.link_names[0]);
  const auto* b = model->getLinkModel(contact.link_names[1]);
  double best = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < a->getShapes().size(); ++i)
    for (std::size_t j = 0; j < b->getShapes().size(); ++j)
    {
      const auto ga = collision_detection::createCollisionGeometry(a->getShapes()[i], a, i);
      const auto gb = collision_detection::createCollisionGeometry(b->getShapes()[j], b, j);
      if (!ga || !gb) return false;
      const auto& ta = state.getCollisionBodyTransform(a, i);
      const auto& tb = state.getCollisionBodyTransform(b, j);
      fcl::DistanceResultd result;
      fcl::distance(ga->collision_geometry_.get(), ta, gb->collision_geometry_.get(), tb,
                    fcl::DistanceRequestd(true), result);
      if (!std::isfinite(result.min_distance) || result.min_distance < 0.0) return false;
      if (result.min_distance >= best) continue;
      const bool first_is_a = result.o1 == ga->collision_geometry_.get();
      if (!first_is_a && result.o1 != gb->collision_geometry_.get()) return false;
      Eigen::Vector3d pa = result.nearest_points[first_is_a ? 0 : 1];
      Eigen::Vector3d pb = result.nearest_points[first_is_a ? 1 : 0];
      const bool sphere_mesh =
          (a->getShapes()[i]->type == shapes::SPHERE && b->getShapes()[j]->type == shapes::MESH) ||
          (b->getShapes()[j]->type == shapes::SPHERE && a->getShapes()[i]->type == shapes::MESH);
      if (sphere_mesh)
      {
        pa = ta * pa;
        pb = tb * pb;
      }
      if (!pa.allFinite() || !pb.allFinite() ||
          std::abs((pa-pb).norm() - result.min_distance) > 1e-5) return false;
      points[0] = pa; points[1] = pb; best = result.min_distance;
    }
  return std::isfinite(best) && std::abs(best - contact.distance) <= 1e-5;
}

constexpr double kApproachMargin = 0.005;  // metres, nonadjacent links
const std::vector<std::string> kDefaultRequiredJointNames = {
  "joint_1", "joint_2", "joint_3", "joint_4", "joint_5",
  "joint_6", "f1j1", "f1j2", "f2j1", "f3j2",
};

const std::vector<std::string> kDefaultArmJointNames = {
  "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6",
};

const std::vector<std::string> kDefaultHandReferenceJointNames = {
  "f1j1", "f1j2", "f2j1", "f3j2",
};

const std::vector<double> kDefaultHandReferencePositions = {
  0.051, 0.0317, 0.0227, 0.0363,
};

std::string pairText(const collision_detection::CollisionResult& result)
{
  if (result.contacts.empty())
    return "unknown,unknown";
  const auto& names = result.contacts.begin()->first;
  return names.first + "," + names.second;
}
}  // namespace

class FullRobotSelfCollisionGuard
{
public:
  FullRobotSelfCollisionGuard()
    : private_nh_("~")
    , loader_(private_nh_.param<std::string>("robot_description", "robot_description"))
    , model_(loader_.getModel())
  {
    if (!model_)
      throw std::runtime_error("cannot load MoveIt robot model");

    // The same checks apply to every assembly. Only links, housing geometry
    // and speed envelopes come from the installed model.
    if (!private_nh_.getParam("maximum_linear_speed_norm_mps", projected_linear_limit_) ||
        !private_nh_.getParam("maximum_angular_speed_norm_radps", projected_angular_limit_) ||
        !(projected_linear_limit_ > 0. && projected_linear_limit_ <= 0.45 &&
          projected_angular_limit_ > 0. && projected_angular_limit_ <= 3.0))
      throw std::runtime_error("Missing or invalid Cartesian velocity limits");
    if (!private_nh_.getParam("joint_housing", housing_) || housing_.size() != 2 ||
        !private_nh_.getParam("palm_link", palm_link_) || !model_->hasLinkModel(palm_link_) ||
        !private_nh_.getParam("digit_tips", digit_tips_) || digit_tips_.size() < 2 ||
        !private_nh_.getParam("palm_margin_links", margin_links_) || margin_links_.empty())
      throw std::runtime_error("Missing palm, distal assemblies or permanent joint housing");
    thumb_tip_ = digit_tips_.back();
    if (!nh_.getParam("/arm_trajectory_period_s", trajectory_period_) ||
        !std::isfinite(trajectory_period_) || trajectory_period_ <= 0.)
      throw std::runtime_error("Missing or invalid controller trajectory period");
    for (const auto& name : margin_links_)
      if (!model_->hasLinkModel(name)) throw std::runtime_error("Unknown protected link: " + name);
    arm_group_ = private_nh_.param<std::string>("arm_group", "abbarm");
    private_nh_.getParam("grasp_contact_links", grasp_contact_links_);
    exact_abb_palm_ = private_nh_.param("use_abb_visual_palm", true);
    private_nh_.param<std::string>("joint_state_topic", joint_state_topic_, "/joint_states");
    double state_hz = 0.;
    const auto feedback_ns = ros::names::parentNamespace(nh_.resolveName(joint_state_topic_));
    if (!nh_.getParam(ros::names::append(feedback_ns, "joint_state_controller/publish_rate"), state_hz) ||
        !std::isfinite(state_hz) || state_hz <= 0.)
      throw std::runtime_error("QP requires the joint-state controller feedback rate");
    state_period_ = 1. / state_hz;
    // Joint-rate limits alone do not bound the velocity of the tool:
    // a coordinated trajectory can transiently lose cancellation. Leave
    // the same interpolation + feedback headroom as for the joint bounds.
    double linear_accel = 0., angular_accel = 0.;
    if (!nh_.getParam("/moveit_servo_output_adapter/maximum_linear_acceleration_mps2", linear_accel) ||
        !nh_.getParam("/moveit_servo_output_adapter/maximum_angular_acceleration_radps2", angular_accel) ||
        !(linear_accel > 0. && angular_accel > 0.))
      throw std::runtime_error("Missing or invalid Cartesian accelerations");
    linear_reference_limit_ = projected_linear_limit_ - (state_period_ + trajectory_period_) * linear_accel;
    angular_reference_limit_ = projected_angular_limit_ - (state_period_ + trajectory_period_) * angular_accel;
    if (!(linear_reference_limit_ > 0. && angular_reference_limit_ > 0.))
      throw std::runtime_error("Interpolation consumes the Cartesian speed envelope");
    private_nh_.param<std::string>("service_name", service_name_,
                                   "/full_robot_self_collision_guard/check_state_validity");
    private_nh_.param("state_timeout_s", state_timeout_s_, 0.25);
    private_nh_.param("status_rate_hz", status_rate_hz_, 50.0);
    private_nh_.param("inverse_damping", inverse_damping_, 0.0);
    private_nh_.param("independent_palm_rotation_axes", independent_palm_rotation_axes_, false);
    private_nh_.param("verify_self_detour_constraint", verify_self_detour_constraint_, false);
    private_nh_.param("reserve_hardware_stopping_distance", reserve_hardware_stopping_distance_, false);
    private_nh_.param("allow_partial_spatial_rotation", allow_partial_spatial_rotation_, false);
    private_nh_.param("direct_velocity_execution", direct_velocity_execution_, false);
    private_nh_.param<std::string>(
        "raw_velocity_topic", raw_velocity_topic_,
        "/full_robot_self_collision_guard/raw_arm_velocity");
    private_nh_.param<std::string>(
        "safe_velocity_topic", safe_velocity_topic_,
        "/abbarm_velocity_controller/command");
    private_nh_.param<std::string>(
        "hand_motion_service", hand_motion_service_,
        "/full_robot_self_collision_guard/set_hand_motion_active");
    private_nh_.param<std::string>(
        "hand_command_topic", hand_command_topic_,
        "/controller_gazebo_hand/command");
    private_nh_.param("command_timeout_s", command_timeout_s_, 0.10);
    private_nh_.param(
        "enable_swept_command_gate", enable_swept_command_gate_, true);
    // The EGM emulation is a position-reference plant, so zeroing qdot does
    // not stop it instantaneously.  Keep enough look-ahead for reference
    // re-anchoring plus closed-loop braking under the configured speed cap.
    private_nh_.param("prediction_horizon_s", prediction_horizon_s_, 0.40);
    private_nh_.param("maximum_prediction_step_rad",
                      maximum_prediction_step_rad_, 0.01);
    private_nh_.param("maximum_prediction_samples",
                      maximum_prediction_samples_, 256);
    private_nh_.param("measured_joint_limit_tolerance_rad",
                      measured_joint_limit_tolerance_rad_, 0.0);
    private_nh_.param("recover_simulated_hand_limit_transients",
                      recover_simulated_hand_limit_transients_, false);
    if (!private_nh_.getParam("required_joint_names", required_joint_names_))
      required_joint_names_ = kDefaultRequiredJointNames;
    if (!private_nh_.getParam("arm_joint_names", arm_joint_names_))
      arm_joint_names_ = kDefaultArmJointNames;
    private_nh_.param("simulated_arm_stop_deflection_rad", simulated_arm_stop_deflection_rad_, 0.);
    if (!std::isfinite(simulated_arm_stop_deflection_rad_) || simulated_arm_stop_deflection_rad_ < 0. ||
        simulated_arm_stop_deflection_rad_ > .001)
      throw std::runtime_error("invalid simulated_arm_stop_deflection_rad");
    private_nh_.param("redundant_joint_centering_rad_s", redundant_joint_centering_rad_s_, 0.);
    if (!std::isfinite(redundant_joint_centering_rad_s_) || redundant_joint_centering_rad_s_ < 0.)
      throw std::runtime_error("invalid redundant_joint_centering_rad_s");
    if (private_nh_.hasParam("joint_motion_weights") &&
        (!private_nh_.getParam("joint_motion_weights", joint_motion_weights_) ||
         joint_motion_weights_.size() != arm_joint_names_.size() ||
         !std::all_of(joint_motion_weights_.begin(), joint_motion_weights_.end(),
                      [](double weight) { return std::isfinite(weight) && weight >= 0.0; })))
      throw std::runtime_error("Expected a finite nonnegative joint_motion_weight per arm joint");
    if (!private_nh_.getParam(
            "hand_reference_joint_names", hand_reference_joint_names_))
      hand_reference_joint_names_ = kDefaultHandReferenceJointNames;
    if (!private_nh_.getParam(
            "initial_hand_reference", initial_hand_reference_))
      initial_hand_reference_ = kDefaultHandReferencePositions;
    if (!(std::isfinite(state_timeout_s_) && state_timeout_s_ > 0.0 &&
          std::isfinite(status_rate_hz_) && status_rate_hz_ >= 20.0 &&
          std::isfinite(command_timeout_s_) && command_timeout_s_ > 0.0 &&
          std::isfinite(prediction_horizon_s_) && prediction_horizon_s_ >= 0.02 &&
          std::isfinite(maximum_prediction_step_rad_) &&
          maximum_prediction_step_rad_ > 0.0 &&
          maximum_prediction_step_rad_ <= 0.02 &&
          maximum_prediction_samples_ >= 1 &&
          maximum_prediction_samples_ <= 256 &&
          std::isfinite(measured_joint_limit_tolerance_rad_) &&
          measured_joint_limit_tolerance_rad_ >= 0.0 &&
          measured_joint_limit_tolerance_rad_ <= 0.02))
      throw std::runtime_error("invalid guard timing parameters");

    validateRequiredJoints();
    validateArmJoints();
    validateHandReference();
    for (const auto& name : arm_joint_names_)
    {
      const auto& bounds = model_->getVariableBounds(name);
      operating_lower_limits_.push_back(bounds.min_position_);
      operating_upper_limits_.push_back(bounds.max_position_);
    }
    scene_.reset(new planning_scene::PlanningScene(model_));
    strict_acm_.reset(new collision_detection::AllowedCollisionMatrix(
        scene_->getAllowedCollisionMatrix()));
    configureStrictAllowedCollisionMatrix();
    prepareMarginPairs();
    configureExactPalmContacts();
    latest_state_.reset(new moveit::core::RobotState(model_));
    latest_state_->setToDefaultValues();
    latest_state_->update();

    private_nh_.param("geometric_command_filter", geometric_command_filter_, false);
    if (geometric_command_filter_)
    {
      nh_.param("/shared_teleop/control/constrained_velocity_projection",
                constrained_velocity_projection_, false);
      if (constrained_velocity_projection_)
        for (std::size_t i = 0; i < arm_joint_names_.size(); ++i)
        {
          std::vector<double> degrees;
          if (!nh_.getParam("/shared_teleop/control/operational_joint_limits_deg/" +
                            arm_joint_names_[i], degrees)) continue;
          if (degrees.size() != 2 || !std::isfinite(degrees[0]) ||
              !std::isfinite(degrees[1]) || degrees[0] >= degrees[1])
            throw std::runtime_error("invalid operational joint limits: " + arm_joint_names_[i]);
          operating_lower_limits_[i] = std::max(operating_lower_limits_[i], degrees[0]*M_PI/180.0);
          operating_upper_limits_[i] = std::min(operating_upper_limits_[i], degrees[1]*M_PI/180.0);
          if (operating_lower_limits_[i] >= operating_upper_limits_[i])
            throw std::runtime_error("empty operational joint range: " + arm_joint_names_[i]);
        }
      std::string solver;
      nh_.param<std::string>("/shared_teleop/control/joint_velocity_solver", solver, "qp");
      if (solver != "qp" && solver != "servo")
        throw std::runtime_error("joint_velocity_solver must be qp or servo");
      use_servo_solver_ = solver == "servo";
      if (use_servo_solver_ && !constrained_velocity_projection_)
        throw std::runtime_error("servo comparison requires the modern shared safety/reference profile");
      nh_.param("/shared_teleop/control/position_accommodation_m",
                position_accommodation_m_, 0.0);
      if (!std::isfinite(position_accommodation_m_) || position_accommodation_m_ < 0.0)
        throw std::runtime_error("position accommodation must be finite and nonnegative");
      target_pose_subscriber_ = nh_.subscribe<geometry_msgs::PoseStamped>(
          "/shared_teleop/pose_target", 1,
          [this](const geometry_msgs::PoseStampedConstPtr& message) {
            if (message->header.frame_id != "base_link") return;
            const auto& p = message->pose.position;
            Eigen::Vector3d position(p.x, p.y, p.z);
            if (!position.allFinite()) return;
            operator_target_position_ = position;
            operator_target_received_ = ros::WallTime::now();
            have_operator_target_ = true;
          });
      double side_degrees = 90.0;
      nh_.param("/shared_teleop/mapping/maximum_side_rotation_deg", side_degrees, 90.0);
      maximum_side_angle_ = side_degrees * M_PI / 180.0;
      if (!std::isfinite(maximum_side_angle_) || maximum_side_angle_ <= 0.0 ||
          maximum_side_angle_ > M_PI)
        throw std::runtime_error("invalid operator side-angle bound");
      robot_zero_subscriber_ = nh_.subscribe<geometry_msgs::PoseStamped>(
          "/shared_teleop/robot_zero_pose", 1,
          [this](const geometry_msgs::PoseStampedConstPtr& message) {
            if (message->header.frame_id != "base_link") return;
            const auto& q = message->pose.orientation;
            Eigen::Quaterniond rotation(q.w, q.x, q.y, q.z);
            if (!rotation.coeffs().allFinite() || rotation.norm() < 1e-6) return;
            robot_zero_rotation_ = rotation.normalized().toRotationMatrix();
            have_robot_zero_ = true;
            position_accommodation_active_ = false;
          });
      bool simulation = false;
      nh_.param("/use_sim_time", simulation, false);
      if (constrained_velocity_projection_ && !simulation)
        throw std::runtime_error("constrained velocity projection is Gazebo-only");
      nh_.param("/shared_teleop/control/collision_guard_enter_scale",
                proximity_enter_scale_, 0.20);
      nh_.param("/shared_teleop/control/collision_guard_release_scale",
                proximity_release_scale_, 0.80);
      nh_.param("/servo_server/lower_singularity_threshold", singularity_soft_, 17.0);
      nh_.param("/servo_server/hard_stop_singularity_threshold", singularity_hard_, 30.0);
      nh_.param("/servo_server/joint_limit_margin", joint_limit_margin_, 0.08);
      proximity_scale_subscriber_ = nh_.subscribe<std_msgs::Float64>(
          "/servo_server/internal/collision_velocity_scale", 1,
          [this](const std_msgs::Float64ConstPtr& message) {
            if (!std::isfinite(message->data)) return;
            collision_scale_ = std::max(0.0, std::min(1.0, message->data));
            if (message->data <= proximity_enter_scale_)
              proximity_recovery_active_ = true;
            else if (message->data >= proximity_release_scale_)
              proximity_recovery_active_ = false;
          });
      planning_scene_client_ = nh_.serviceClient<moveit_msgs::GetPlanningScene>(
          "/get_planning_scene");
      geometric_command_publisher_ = nh_.advertise<handarm_moveit_demo::HandCommand>(
          "/shared_teleop/geometrically_limited_command", 1);
      geometric_diagnostic_publisher_ = nh_.advertise<std_msgs::String>(
          "/shared_teleop/geometric_filter_diagnostics", 1);
      geometric_command_subscriber_ = nh_.subscribe(
          "/shared_teleop/shaped_command", 1,
          &FullRobotSelfCollisionGuard::filterCartesianCommand, this,
          ros::TransportHints().tcpNoDelay());
      planning_scene_subscriber_ = nh_.subscribe<moveit_msgs::PlanningScene>(
          "/move_group/monitored_planning_scene", 1,
          [this](const moveit_msgs::PlanningSceneConstPtr& message) {
            if (!message->is_diff || have_scene_snapshot_)
              have_scene_snapshot_ = loadScene(*message);
          }, ros::VoidConstPtr(), ros::TransportHints().tcpNoDelay());
    }

    if (!constrained_velocity_projection_ || !enable_swept_command_gate_)
      throw std::runtime_error("Teleoperation requires the combined arm and hand collision check");
    safe_publisher_ = nh_.advertise<std_msgs::Bool>(
        "/full_robot_self_collision_guard/safe", 1, true);
    diagnostic_publisher_ = nh_.advertise<std_msgs::String>(
        "/full_robot_self_collision_guard/diagnostic", 1, true);
    emergency_stop_publisher_ = nh_.advertise<std_msgs::Bool>(
        "/shared_teleop/emergency_stop", 1, true);
    emergency_stop_subscriber_ = nh_.subscribe<std_msgs::Bool>(
        "/shared_teleop/emergency_stop", 1,
        [this](const std_msgs::BoolConstPtr& message) {
          if (message->data && !fault_latched_) latchFault("EXTERNAL_EMERGENCY_STOP");
        });
    safe_velocity_publisher_ = nh_.advertise<std_msgs::Float64MultiArray>(
        safe_velocity_topic_, 1, false);
    command_safe_publisher_ = nh_.advertise<std_msgs::Bool>(
        "/full_robot_self_collision_guard/command_safe", 1, true);
    command_diagnostic_publisher_ = nh_.advertise<std_msgs::String>(
        "/full_robot_self_collision_guard/command_diagnostic", 1, true);
    if (constrained_velocity_projection_)
    {
      // Receiving feedback must not wait behind a swept geometry check.
      // This thread only stores the latest arm/hand samples. RobotState,
      // scene access and validation remain on the original control thread.
      ros::NodeHandle feedback_nh(nh_);
      feedback_nh.setCallbackQueue(&feedback_queue_);
      state_subscriber_ = feedback_nh.subscribe<sensor_msgs::JointState>(
          joint_state_topic_, 4,
          [this](const sensor_msgs::JointStateConstPtr& message) {
            std::lock_guard<std::mutex> lock(feedback_mutex_);
            const bool arm = std::any_of(message->name.begin(), message->name.end(),
                [this](const std::string& name) {
                  return std::find(arm_joint_names_.begin(), arm_joint_names_.end(), name) !=
                         arm_joint_names_.end();
                });
            pending_states_[arm ? 0 : 1] = message;
            pending_state_received_[arm ? 0 : 1] = ros::WallTime::now();
          }, ros::VoidConstPtr(), ros::TransportHints().tcpNoDelay());
      feedback_spinner_.reset(new ros::AsyncSpinner(1, &feedback_queue_));
      feedback_spinner_->start();
    }
    else
      state_subscriber_ = nh_.subscribe<sensor_msgs::JointState>(
          joint_state_topic_, 2,
          [this](const sensor_msgs::JointStateConstPtr& message) {
            applyJointState(message, ros::WallTime::now());
          }, ros::VoidConstPtr(), ros::TransportHints().tcpNoDelay());
    raw_velocity_subscriber_ = nh_.subscribe(
        raw_velocity_topic_, 1,
        &FullRobotSelfCollisionGuard::rawVelocityCallback, this,
        ros::TransportHints().tcpNoDelay());
    hand_command_subscriber_ = nh_.subscribe(
        hand_command_topic_, 1,
        &FullRobotSelfCollisionGuard::handCommandCallback, this,
        ros::TransportHints().tcpNoDelay());
    if (constrained_velocity_projection_)
    {
      checked_hand_publisher_ = nh_.advertise<trajectory_msgs::JointTrajectory>(
          hand_command_topic_, 1);
      hand_safety_diagnostic_publisher_ = nh_.advertise<std_msgs::String>(
          "/full_robot_self_collision_guard/hand_diagnostic", 1, true);
      requested_hand_subscriber_ = nh_.subscribe(
          "/full_robot_self_collision_guard/requested_hand_command", 1,
          &FullRobotSelfCollisionGuard::requestedHandCommandCallback, this,
          ros::TransportHints().tcpNoDelay());
    }
    const auto arm_reference_topic = direct_velocity_execution_ ? std::string() :
        private_nh_.param<std::string>("arm_position_reference_topic", "");
    if (direct_velocity_execution_)
    {
      const std::vector<double> acceleration{8.0, 8.0, 8.0, 12.0, 12.0, 16.0};
      for (std::size_t i = 0; i < arm_joint_names_.size(); ++i)
        reference_acceleration_[arm_joint_names_[i]] = acceleration.at(i);
    }
    if (!arm_reference_topic.empty())
    {
      if (constrained_velocity_projection_)
      {
        std::vector<double> following_limits;
        if (!nh_.getParam("/egm_position_reference_adapter/maximum_following_error_rad",
                          following_limits) || following_limits.size() != arm_joint_names_.size() ||
            !std::all_of(following_limits.begin(), following_limits.end(),
                         [](double x) { return std::isfinite(x) && x > 0.0; }))
          throw std::runtime_error("QP requires the position adapter's following-error limits");
        for (std::size_t i = 0; i < following_limits.size(); ++i)
          reference_following_error_[arm_joint_names_[i]] = following_limits[i];
        const double reference_rate_hz = nh_.param<double>(
            "/egm_position_reference_adapter/rate_hz", 250.0);
        if (!std::isfinite(reference_rate_hz) || reference_rate_hz <= 0.0)
          throw std::runtime_error("QP requires a positive position reference publication rate");
        reference_step_s_ = 1.0 / reference_rate_hz;
      }
      std::vector<double> accelerations;
      if (nh_.getParam("/egm_position_reference_adapter/maximum_acceleration", accelerations) &&
          accelerations.size() == arm_joint_names_.size())
        for (std::size_t i = 0; i < accelerations.size(); ++i)
          if (std::isfinite(accelerations[i]) && accelerations[i] > 0.0)
            reference_acceleration_[arm_joint_names_[i]] = accelerations[i];
      ros::NodeHandle reference_nh(nh_);
      if (constrained_velocity_projection_)
        reference_nh.setCallbackQueue(&feedback_queue_);
      arm_reference_subscriber_ = reference_nh.subscribe<std_msgs::Float64MultiArray>(
          arm_reference_topic, 1,
          [this](const std_msgs::Float64MultiArrayConstPtr& message) {
            if ((message->data.size() != arm_joint_names_.size() &&
                 message->data.size() != 2 * arm_joint_names_.size()) ||
                !std::all_of(message->data.begin(), message->data.end(),
                             [](double x) { return std::isfinite(x); })) return;
            if (constrained_velocity_projection_)
            {
              // The reference integrator keeps running while the solver is
              // busy. Receive its positions AND ramp velocities alongside
              // joint feedback; do not queue them behind the geometry check.
              std::lock_guard<std::mutex> lock(feedback_mutex_);
              pending_arm_reference_ = message;
              return;
            }
            std::lock_guard<std::mutex> lock(mutex_);
            for (std::size_t i = 0; i < arm_joint_names_.size(); ++i)
            {
              latest_arm_reference_[arm_joint_names_[i]] = message->data[i];
              if (message->data.size() == 2 * arm_joint_names_.size())
                latest_reference_velocity_[arm_joint_names_[i]] = message->data[i + arm_joint_names_.size()];
            }
          }, ros::VoidConstPtr(), ros::TransportHints().tcpNoDelay());
    }
    service_ = nh_.advertiseService(
        service_name_, &FullRobotSelfCollisionGuard::checkCandidate, this);
    hand_motion_service_server_ = nh_.advertiseService(
        hand_motion_service_,
        &FullRobotSelfCollisionGuard::setHandMotionActive, this);
    status_timer_ = nh_.createTimer(
        ros::Duration(1.0 / status_rate_hz_),
        &FullRobotSelfCollisionGuard::statusTimer, this);

    publishStatus(false, "WAITING_FOR_COMPLETE_JOINT_STATE");
    publishCommandStatus(false, "WAITING_FOR_COMPLETE_JOINT_STATE");
    publishZeroVelocity();
    ROS_WARN_STREAM("Strict full-robot self-collision guard armed on "
                    << joint_state_topic_ << "; candidate service="
                    << service_name_ << "; MoveIt/FCL velocity gate="
                    << raw_velocity_topic_ << " -> " << safe_velocity_topic_
                    << "; swept command gate="
                    << (enable_swept_command_gate_ ? "enabled" :
                        "disabled (MoveIt Servo is authoritative)"));
  }

  ~FullRobotSelfCollisionGuard()
  {
    if (feedback_spinner_) feedback_spinner_->stop();
  }

private:
  void refreshRobotFeedback()
  {
    std::array<sensor_msgs::JointStateConstPtr, 2> messages;
    std::array<ros::WallTime, 2> received;
    std_msgs::Float64MultiArrayConstPtr reference;
    {
      std::lock_guard<std::mutex> lock(feedback_mutex_);
      messages.swap(pending_states_);
      received = pending_state_received_;
      reference.swap(pending_arm_reference_);
    }
    if (reference)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (std::size_t i = 0; i < arm_joint_names_.size(); ++i)
      {
        latest_arm_reference_[arm_joint_names_[i]] = reference->data[i];
        if (reference->data.size() == 2 * arm_joint_names_.size())
          latest_reference_velocity_[arm_joint_names_[i]] = reference->data[i + arm_joint_names_.size()];
      }
    }
    // Gazebo publishes arm and finger states separately on /joint_states.
    // One latest-message slot would discard one half. Merge the newest of
    // BOTH before evaluating the complete physical arm/hand configuration.
    if (messages[0] && messages[1])
    {
      const int first = received[0] < received[1] ? 0 : 1;
      applyJointState(messages[first], received[first], false);
      applyJointState(messages[1-first], received[1-first]);
    }
    else
      for (int i = 0; i < 2; ++i)
        if (messages[i]) applyJointState(messages[i], received[i]);
    if (direct_velocity_execution_)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (latest_state_ && latest_state_->hasVelocities())
        for (const auto& name : arm_joint_names_)
          latest_reference_velocity_[name] = latest_state_->getVariableVelocity(name);
    }
  }

  struct Clearance
  {
    double self;
    double world;
  };

  double armMargin(const moveit::core::RobotState& state, std::string* nearest = nullptr) const
  {
    double result = std::numeric_limits<double>::max();
    for (std::size_t i = 0; i < arm_joint_names_.size(); ++i)
    {
      const auto& name = arm_joint_names_[i];
      const auto& bounds = model_->getVariableBounds(name);
      if (!bounds.position_bounded_) continue;
      const double q = state.getVariablePosition(name);
      const double margin = std::min(q - operating_lower_limits_[i], operating_upper_limits_[i] - q);
      if (margin < result)
      {
        result = margin;
        if (nearest) *nearest = name;
      }
    }
    return result;
  }

  Clearance clearance(const moveit::core::RobotState& state, std::string* closest_pair = nullptr) const
  {
    collision_detection::DistanceRequest request;
    request.group_name = arm_group_;
    // Without signed distances FCL reports the same -1 sentinel for every
    // penetrating pose. That hides an increasing-clearance retreat from a
    // shallow contact and can leave Servo's zero collision scale latched.
    // Keep the existing non-worsening test, using actual penetration depth.
    request.enable_signed_distance = true;
    request.enableGroup(model_);
    request.acm = &scene_->getAllowedCollisionMatrix();
    collision_detection::DistanceResult self, world;
    scene_->getCollisionEnv()->distanceSelf(request, self, state);
    scene_->getCollisionEnv()->distanceRobot(request, world, state);
    if (closest_pair)
      *closest_pair = self.minimum_distance.link_names[0] + "," + self.minimum_distance.link_names[1];
    return { self.minimum_distance.distance, world.minimum_distance.distance };
  }

  void preserveMeasuredHandDeflection(const moveit::core::RobotState& measured,
                                     moveit::core::RobotState& predicted) const
  {
    // The Gazebo adaptive hand reports passive joints that deflect under
    // contact. Moving an arm joint, or predicting a small hand increment,
    // must not replace that observed shape by an instant rigid-mimic shape.
    for (const auto* joint : model_->getMimicJointModels())
    {
      const auto* source = joint->getMimic();
      if (joint->getVariableCount() != 1 || source->getVariableCount() != 1) continue;
      const auto& name = joint->getVariableNames()[0];
      const auto& source_name = source->getVariableNames()[0];
      predicted.setVariablePosition(name, measured.getVariablePosition(name) +
          joint->getMimicFactor() * (predicted.getVariablePosition(source_name) -
                                   measured.getVariablePosition(source_name)));
    }
  }

  bool loadScene(const moveit_msgs::PlanningScene& message)
  {
    return scene_->usePlanningSceneMsg(message) &&
           scene_->getWorld()->hasObject("teleop_ground");
  }

  bool robotWorldContact(const std::string& first, const std::string& second) const
  {
    // Existing world contact may separate; it must not disable every escape
    // direction. The normal and swept-depth checks still reject pressing in.
    // Self contact is never classified here or permitted by this exception.
    return (model_->hasLinkModel(first) && scene_->getWorld()->hasObject(second)) ||
           (model_->hasLinkModel(second) && scene_->getWorld()->hasObject(first));
  }

  collision_detection::CollisionResult worldContacts(moveit::core::RobotState& state) const
  {
    state.updateCollisionBodyTransforms();
    collision_detection::CollisionRequest request;
    request.group_name = arm_group_;
    request.contacts = true;
    request.max_contacts = 200;
    request.max_contacts_per_pair = 20;
    collision_detection::CollisionResult result;
    scene_->getCollisionEnv()->checkRobotCollision(request, result, state,
        scene_->getAllowedCollisionMatrix());
    return result;
  }

  bool projectJointVelocity(moveit::core::RobotState& state,
                            const Eigen::MatrixXd& jacobian,
                            const Eigen::Matrix<double, 6, 1>& requested,
                            std::vector<double>& velocity,
                            std::size_t& constraint_count,
                            std::string& reason, int* self_constraint_active = nullptr) const
  {
    std::vector<std::size_t> nearby_self_rows;
    // Differential IK with velocity-damper inequalities, as used in NEO and
    // constrained differential IK. Unlike the legacy clearance conjunction,
    // a still-distant object can be approached while escaping a close wrist.
    // This is a local velocity controller, not a global obstacle planner.
    const auto* group = model_->getJointModelGroup(arm_group_);
    const int n = static_cast<int>(arm_joint_names_.size());
    std::vector<Eigen::RowVectorXd> rows;
    std::vector<double> lower;
    state.updateCollisionBodyTransforms();
    collision_detection::DistanceRequest request;
    request.group_name = arm_group_;
    request.enableGroup(model_);
    request.enable_nearest_points = true;
    request.enable_signed_distance = true;
    request.type = collision_detection::DistanceRequestType::SINGLE;
    request.distance_threshold = 0.06;
    const double approach_rate = 5.0;
    // FCL's signed-distance nearest points can coincide inside a contact.
    // Use the actual contact normal (body 1 toward body 2) there. Its
    // derivative was checked against the recorded 09:23 fingertip contact.
    // This does not allow penetration: the swept check below must establish
    // that every existing finger/object contact gets shallower, with no new
    // contact. World contacts must separate; self contacts remain stops.
    const auto contacts = worldContacts(state);
    if (contacts.contact_count >= 200 || (contacts.collision && contacts.contacts.empty()))
    {
      reason = "WORLD_CONTACT_DETAILS_UNAVAILABLE";
      return false;
    }
    for (const auto& pair : contacts.contacts)
    {
      if (!robotWorldContact(pair.first.first, pair.first.second))
      {
        reason = "CURRENT_CONTACT:" + pair.first.first + "," + pair.first.second;
        return false;
      }
      for (const auto& contact : pair.second)
      {
        if (!contact.normal.allFinite() || contact.normal.norm() < 1e-9 ||
            !contact.pos.allFinite())
        {
          reason = "COLLISION_NORMAL_UNAVAILABLE";
          return false;
        }
        const bool first_is_link = contact.body_type_1 == collision_detection::BodyType::ROBOT_LINK;
        const auto* link = model_->getLinkModel(first_is_link ? contact.body_name_1 : contact.body_name_2);
        Eigen::MatrixXd point_jacobian;
        if (!link || !state.getJacobian(group, link,
            state.getGlobalLinkTransform(link).inverse() * contact.pos, point_jacobian))
        {
          reason = "COLLISION_JACOBIAN_UNAVAILABLE";
          return false;
        }
        rows.push_back((first_is_link ? -1.0 : 1.0) * contact.normal.normalized().transpose() *
                       point_jacobian.topRows(3));
        lower.push_back(0.0);  // Retain only directions that do not press farther in.
      }
    }
    for (bool self : { true, false })
    {
      request.acm = self ? arm_distance_acm_.get() : &scene_->getAllowedCollisionMatrix();
      collision_detection::DistanceResult distances;
      if (self) scene_->getCollisionEnv()->distanceSelf(request, distances, state);
      else scene_->getCollisionEnv()->distanceRobot(request, distances, state);
      std::vector<collision_detection::DistanceResult> perturbed_distances;
      const double derivative_step = 1e-5;
      auto has_shape = [&](const std::string& name, shapes::ShapeType type) {
        if (model_->hasLinkModel(name))
        {
          for (const auto& shape : model_->getLinkModel(name)->getShapes())
            if (shape->type == type) return true;
        }
        else if (const auto object = scene_->getWorld()->getObject(name))
          for (const auto& shape : object->shapes_)
            if (shape->type == type) return true;
        return false;
      };
      for (const auto& pair : distances.distances)
      {
        for (const auto& contact : pair.second)
        {
          if (!std::isfinite(contact.distance) || contact.distance > request.distance_threshold) continue;
          if (contact.distance < 0.0)
          {
            if (!self && robotWorldContact(contact.link_names[0], contact.link_names[1]) &&
                contacts.contacts.count(std::minmax(contact.link_names[0], contact.link_names[1])))
              continue;  // Constrained by the contact normal above, then checked over the full step.
            reason = "CURRENT_CONTACT:" + contact.link_names[0] + "," + contact.link_names[1];
            return false;
          }
          Eigen::RowVectorXd gradient = Eigen::RowVectorXd::Zero(n);
          Eigen::Vector3d world_points[2] = {contact.nearest_points[0], contact.nearest_points[1]};
          Eigen::Vector3d separation = world_points[0] - world_points[1];
          const bool mesh_sphere =
              (has_shape(contact.link_names[0], shapes::MESH) && has_shape(contact.link_names[1], shapes::SPHERE)) ||
              (has_shape(contact.link_names[1], shapes::MESH) && has_shape(contact.link_names[0], shapes::SPHERE));
          bool numerical = mesh_sphere || !separation.allFinite() ||
              std::abs(separation.norm() - contact.distance) > 1e-5;
          if (numerical && robotPairWorldPoints(state, contact, world_points))
          {
            separation = world_points[0] - world_points[1];
            numerical = false;
          }
          // Retain the distance-only fallback for unsupported geometry;
          // normal robot mesh/sphere pairs now use exact known shape frames.
          if (numerical)
          {
            if (perturbed_distances.empty())
            {
              perturbed_distances.resize(n);
              auto probe_request = request;
              probe_request.distance_threshold += 0.001;
              for (int joint = 0; joint < n; ++joint)
              {
                auto probe = state;
                probe.setVariablePosition(arm_joint_names_[joint],
                    state.getVariablePosition(arm_joint_names_[joint]) + derivative_step);
                probe.update();
                if (self) scene_->getCollisionEnv()->distanceSelf(probe_request, perturbed_distances[joint], probe);
                else scene_->getCollisionEnv()->distanceRobot(probe_request, perturbed_distances[joint], probe);
              }
            }
            for (int joint = 0; joint < n; ++joint)
            {
              const auto found = perturbed_distances[joint].distances.find(pair.first);
              if (found == perturbed_distances[joint].distances.end() || found->second.empty())
              {
                reason = "COLLISION_DISTANCE_DERIVATIVE_UNAVAILABLE";
                return false;
              }
              gradient[joint] = (found->second.front().distance - contact.distance) / derivative_step;
            }
          }
          else
          {
            if (separation.norm() < 1e-9)
            {
              reason = "COLLISION_NORMAL_UNAVAILABLE";
              return false;
            }
            const Eigen::Vector3d normal = separation.normalized();
            for (int side = 0; side < 2; ++side)
            {
              if (contact.body_types[side] != collision_detection::BodyType::ROBOT_LINK) continue;
              const auto* link = model_->getLinkModel(contact.link_names[side]);
              if (!link || group->getUpdatedLinkModelsSet().count(link) == 0) continue;
              const Eigen::Vector3d point =
                  state.getGlobalLinkTransform(link).inverse() * world_points[side];
              Eigen::MatrixXd point_jacobian;
              if (!state.getJacobian(group, link, point, point_jacobian))
              {
                reason = "COLLISION_JACOBIAN_UNAVAILABLE";
                return false;
              }
              gradient += (side == 0 ? 1.0 : -1.0) * normal.transpose() * point_jacobian.topRows(3);
            }
          }
          if (!gradient.allFinite()) { reason = "NONFINITE_COLLISION_GRADIENT"; return false; }
          if (gradient.norm() < 1e-10) continue;  // This pair cannot change under arm motion.
          // A reference trajectory is not the measured robot. Reserve the
          // observed joint following error projected onto this pair's gap,
          // instead of treating a nominal 1 mm gap as exact while tracking.
          double tracking_margin = 0.0;
          double closing_speed = 0.0;
          double braking_time = 0.0;
          for (int joint = 0; joint < n; ++joint)
            {
              const auto reference = latest_arm_reference_.find(arm_joint_names_[joint]);
              if (reference != latest_arm_reference_.end())
                tracking_margin += std::abs(gradient[joint]) * std::abs(
                    reference->second - state.getVariablePosition(arm_joint_names_[joint]));
              const auto speed = latest_reference_velocity_.find(arm_joint_names_[joint]);
              const auto acceleration = reference_acceleration_.find(arm_joint_names_[joint]);
              if (speed != latest_reference_velocity_.end())
              {
                closing_speed -= gradient[joint] * speed->second;
                if (acceleration != reference_acceleration_.end() && acceleration->second > 0.0)
                  braking_time = std::max(braking_time,
                      std::abs(speed->second) / acceleration->second);
              }
            }
          // The measured 1 mm tangency was exhausted by tracking lag and
          // curved motion before the next command. Reserve the travel of the
          // already committed, acceleration-limited velocity while braking.
          // Normal close assembly pairs keep their established 1 mm margin;
          // moving non-adjacent arm/hand surfaces retain 5 mm plus this
          // measured-motion reserve. Binary self checks remain unchanged.
          const double clearance_margin = selfClearanceMargin(
              contact.link_names[0], contact.link_names[1]);
          const double braking_margin = std::max(0.0, closing_speed) * (0.5 * braking_time + 0.02);
          if (self_constraint_active && self && contact.distance < .012)
            nearby_self_rows.push_back(rows.size());
          rows.push_back(gradient);
          lower.push_back(-approach_rate * std::max(0.0,
              contact.distance - clearance_margin - tracking_margin - braking_margin));
        }
      }
    }
    if (have_robot_zero_)
    {
      // A bounded target alone did not bound the measured side angle: the
      // recorded arm passed -99 deg while its target remained at -88 deg.
      // Constrain the derivative of the ACTUAL C-relative angle inside the
      // same IK problem, including committed reference motion while braking.
      const Eigen::Vector3d tool_z = state.getGlobalLinkTransform("tool0").linear().col(2);
      const Eigen::Vector3d normal = robot_zero_rotation_.transpose() * tool_z;
      const double denominator = normal.y()*normal.y() + normal.z()*normal.z();
      Eigen::Matrix3d skew;
      skew << 0.0, -tool_z.z(), tool_z.y(),
              tool_z.z(), 0.0, -tool_z.x(),
              -tool_z.y(), tool_z.x(), 0.0;
      const Eigen::MatrixXd normal_jacobian =
          -robot_zero_rotation_.transpose() * skew * jacobian.bottomRows(3);
      if (denominator > 1e-6)
      {
        const double angle = std::atan2(-normal.y(), normal.z());
        const Eigen::RowVectorXd angle_gradient =
            (-normal.z()*normal_jacobian.row(1) + normal.y()*normal_jacobian.row(2)) / denominator;
        for (double sign : {-1.0, 1.0})
        {
          double following_margin = 0.0, outward_speed = 0.0, braking_time = 0.0;
          for (int joint = 0; joint < n; ++joint)
          {
            const auto reference = latest_arm_reference_.find(arm_joint_names_[joint]);
            if (reference != latest_arm_reference_.end())
              following_margin += std::abs(angle_gradient[joint]) * std::abs(
                  reference->second - state.getVariablePosition(arm_joint_names_[joint]));
            const auto rate = latest_reference_velocity_.find(arm_joint_names_[joint]);
            const auto acceleration = reference_acceleration_.find(arm_joint_names_[joint]);
            if (rate != latest_reference_velocity_.end())
            {
              outward_speed += sign * angle_gradient[joint] * rate->second;
              if (acceleration != reference_acceleration_.end() && acceleration->second > 0.0)
                braking_time = std::max(braking_time, std::abs(rate->second) / acceleration->second);
            }
          }
          const double reserve = following_margin +
              std::max(0.0, outward_speed) * (0.5*braking_time + 0.02);
          rows.push_back(-sign * angle_gradient);
          lower.push_back(-approach_rate * std::max(0.0,
              maximum_side_angle_ - sign*angle - 0.5*M_PI/180.0 - reserve));
        }
      }
      else if (maximum_side_angle_ <= M_PI/2.0 + 1e-8)
      {
        // At +/-90 deg tilt the Euler side angle is undefined. Its <=90
        // domain is still the closed hemisphere normal.z >= 0; do not divide
        // by the vanishing projection or invent a large angular correction.
        rows.push_back(normal_jacobian.row(2));
        lower.push_back(-approach_rate * std::max(0.0, normal.z()));
      }
    }
    const std::size_t linear_speed_rows = rows.size();
    const double requested_linear_speed = requested.head(3).norm();
    const bool accommodation_enabled = position_accommodation_m_ > 0.0;
    if (accommodation_enabled && (!have_operator_target_ ||
        (ros::WallTime::now() - operator_target_received_).toSec() > 0.20))
    {
      reason = "WAITING_FOR_CURRENT_POSE_TARGET";
      return false;
    }
    Eigen::Vector3d position_upper = Eigen::Vector3d::Constant(requested_linear_speed);
    const Eigen::Vector3d position_error =
        state.getGlobalLinkTransform("tool0").translation() - operator_target_position_;
    if (accommodation_enabled)
    {
      // Borrow space only once translation has arrived near its target.
      // Large fresh translations need the ordinary progress policy instead
      // of pursuing orientation while leaving a distant position behind.
      // Hysteresis keeps the allowed accommodation itself from switching
      // the policy off at the edge of its envelope.
      const double error = position_error.cwiseAbs().maxCoeff();
      if (error > 1.5 * position_accommodation_m_)
        position_accommodation_active_ = false;
      else if (error < 0.5 * position_accommodation_m_ && requested.tail(3).norm() > 1e-9)
        position_accommodation_active_ = true;
    }
    const bool position_envelope = accommodation_enabled && position_accommodation_active_;
    // A tiny position correction cannot authorize a fast sideways excursion
    // to achieve rotation. Directional progress alone admits arbitrarily
    // large perpendicular velocity, which accumulates drift at finite dt.
    // Retain transverse retreat freedom, bounded by the requested speed.
    for (int axis = 0; axis < 3; ++axis)
    {
      rows.push_back(jacobian.row(axis));
      if (!position_envelope)
        lower.push_back(-requested_linear_speed);
      else
      {
        // The envelope is anchored to the operator's target, not to every
        // new robot sample. Reserve committed following/braking motion.
        // Outside the envelope only non-worsening motion is allowed; a
        // moving or unreachable hand target must never force a snap-back.
        double following = 0.0, speed = 0.0, brake_time = 0.0;
        for (int joint = 0; joint < n; ++joint)
        {
          const auto reference = latest_arm_reference_.find(arm_joint_names_[joint]);
          if (reference != latest_arm_reference_.end())
            following += std::abs(jacobian(axis, joint)) * std::abs(
                reference->second - state.getVariablePosition(arm_joint_names_[joint]));
          const auto rate = latest_reference_velocity_.find(arm_joint_names_[joint]);
          const auto acceleration = reference_acceleration_.find(arm_joint_names_[joint]);
          if (rate != latest_reference_velocity_.end())
          {
            speed += jacobian(axis, joint) * rate->second;
            if (acceleration != reference_acceleration_.end() && acceleration->second > 0.0)
              brake_time = std::max(brake_time, std::abs(rate->second) / acceleration->second);
          }
        }
        const double positive_reserve = following + std::max(0.0, speed) * (0.5*brake_time + 0.02);
        const double negative_reserve = following + std::max(0.0, -speed) * (0.5*brake_time + 0.02);
        lower.push_back(-approach_rate * std::max(0.0,
            position_accommodation_m_ + position_error[axis] - negative_reserve));
        position_upper[axis] = approach_rate * std::max(0.0,
            position_accommodation_m_ - position_error[axis] - positive_reserve);
      }
    }
    const std::size_t collision_rows = rows.size();
    // Require progress toward each requested task, rather than fixing the
    // sign of every world-axis component. At the recorded folded wrist the
    // latter admits almost only zero: a coordinated retreat needs a small
    // transverse component before it can follow the direct Cartesian ray.
    // Position and rotation must each make nonnegative directional progress.
    // An unrequested task remains fixed (e.g. no rotation during translation).
    for (int block = 0; block < 2; ++block)
    {
      if (block == 0 && position_envelope) continue;
      const Eigen::Vector3d direction = requested.segment<3>(3 * block);
      if (direction.norm() > 1e-9)
      {
        rows.push_back(direction.normalized().transpose() * jacobian.middleRows(3 * block, 3));
        lower.push_back(0.0);
        if (block == 0)
        {
          // Keep transverse corrections smaller than forward progress.
          // A purely tangential escape around a fixed position target is
          // not a user translation command; at finite dt it spirals away.
          const Eigen::Vector3d forward = direction.normalized();
          const Eigen::Vector3d across = forward.unitOrthogonal();
          const Eigen::Vector3d other = forward.cross(across);
          for (const auto& lateral : {across, other})
            for (double sign : {-1.0, 1.0})
            {
              rows.push_back((forward + sign * lateral).transpose() * jacobian.topRows(3));
              lower.push_back(0.0);
            }
        }
      }
      else
        for (int axis = 3 * block; axis < 3 * block + 3; ++axis)
        {
          rows.push_back(jacobian.row(axis));
          lower.push_back(0.0);
        }
    }
    constraint_count = rows.size();
    Eigen::MatrixXd weighted_jacobian = jacobian;
    Eigen::VectorXd target = requested;
    // Compare fractions of the existing linear/angular speed caps, not
    // metres with radians. Palm angle intervals below prevent unwanted
    // rotation while allowing position and rotation to share joint motion.
    const double position_task_scale = projected_angular_limit_ / projected_linear_limit_;
    weighted_jacobian.topRows(3) *= position_task_scale;
    target.head(3) *= position_task_scale;
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> hessian =
        weighted_jacobian.transpose() * weighted_jacobian;
    hessian.diagonal().array() += std::max(1e-6, inverse_damping_ * inverse_damping_);
    // Robot-specific cost on joint rates in the redundant differential IK.
    for (std::size_t i = 0; i < joint_motion_weights_.size(); ++i)
      hessian(i,i) += joint_motion_weights_[i] * joint_motion_weights_[i];
    // Task normalization must include the weak-direction regularizer. The
    // position task was multiplied by 6.67 while these thresholds retained
    // their old scale: at the recorded nearly straight elbow the solver
    // repeatedly reversed joint_2/3, even for a constant Cartesian target.
    // Use the same scale here; strong directions retain the original cost.
    const double weak_direction_threshold = 0.06 * position_task_scale;
    const double weak_direction_damping = 0.08 * position_task_scale;
    Eigen::JacobiSVD<Eigen::MatrixXd> task_svd(weighted_jacobian, Eigen::ComputeFullV);
    for (Eigen::Index i = 0; i < task_svd.singularValues().size(); ++i)
    {
      const double ratio = task_svd.singularValues()[i] / weak_direction_threshold;
      const double damping_squared = weak_direction_damping * weak_direction_damping *
          std::max(0.0, 1.0 - ratio * ratio);
      hessian.noalias() += damping_squared * task_svd.matrixV().col(i) *
                          task_svd.matrixV().col(i).transpose();
    }
    Eigen::VectorXd gradient = -weighted_jacobian.transpose() * target;
    if (redundant_joint_centering_rad_s_ > 0. && n > 6 && target.norm() > 1e-4)
    {
      // Bias only the redundant directions of a moving Cartesian task. Saturated
      // wrists can otherwise leave the elbow straight throughout the next turn.
      const auto null_basis = task_svd.matrixV().rightCols(n - 6);
      const Eigen::MatrixXd projector = null_basis * null_basis.transpose();
      Eigen::VectorXd preferred = Eigen::VectorXd::Zero(n);
      for (int i = 0; i < n; ++i)
      {
        const auto& bound = model_->getVariableBounds(arm_joint_names_[i]);
        if (!bound.position_bounded_) continue;
        const double fraction = (2. * state.getVariablePosition(arm_joint_names_[i])
            - bound.max_position_ - bound.min_position_) / (bound.max_position_ - bound.min_position_);
        preferred[i] = -redundant_joint_centering_rad_s_ * std::pow(std::max(-1., std::min(1., fraction)), 5);
      }
      hessian += 0.7 * projector;
      gradient -= 0.7 * std::min(1., target.norm()) * projector * preferred;
    }
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> matrix(rows.size(), n);
    for (std::size_t i = 0; i < rows.size(); ++i) matrix.row(i) = rows[i];
    std::vector<double> lb(n), ub(n), upper(rows.size(), qpOASES::INFTY);
    for (int axis = 0; axis < 3; ++axis)
      upper[linear_speed_rows + axis] = position_upper[axis];
    std::size_t task_row = collision_rows;
    for (int block = 0; block < 2; ++block)
    {
      if (block == 0 && position_envelope) continue;
      if (requested.segment<3>(3 * block).norm() > 1e-9)
        task_row += block == 0 ? 5 : 1;
      else
        for (int axis = 0; axis < 3; ++axis)
          upper[task_row++] = 0.0;
    }
    for (int i = 0; i < n; ++i)
    {
      const auto& bound = model_->getVariableBounds(arm_joint_names_[i]);
      const double q = state.getVariablePosition(arm_joint_names_[i]);
      // A sample can already be one feedback period old when the
      // controller starts interpolating the new waypoint. Reserve both
      // intervals at the acceleration bound. Keep full braking distance.
      const auto accel_limit = reference_acceleration_.find(arm_joint_names_[i]);
      const double reserve = accel_limit == reference_acceleration_.end() ? 0.0 :
          (trajectory_period_ + state_period_) * accel_limit->second;
      const double speed = std::max(0., (bound.velocity_bounded_ ? bound.max_velocity_ : 1.0)-reserve);
      lb[i] = -speed; ub[i] = speed;
      if (bound.position_bounded_)
      {
        double lower_reserve = 0.0, upper_reserve = 0.0;
        if (reserve_hardware_stopping_distance_ || operating_lower_limits_[i] > bound.min_position_ + 1e-9 ||
            operating_upper_limits_[i] < bound.max_position_ - 1e-9)
        {
          // Stop before the working boundary, accounting for reference
          // tracking lag and the motion already committed during braking.
          const auto reference = latest_arm_reference_.find(arm_joint_names_[i]);
          const double following = reference == latest_arm_reference_.end() ? 0.0 :
              std::abs(reference->second - q);
          const auto rate = latest_reference_velocity_.find(arm_joint_names_[i]);
          const auto acceleration = reference_acceleration_.find(arm_joint_names_[i]);
          const double speed_now = rate == latest_reference_velocity_.end() ? 0.0 : rate->second;
          const double brake_time = acceleration == reference_acceleration_.end() ? 0.0 :
              std::abs(speed_now) / acceleration->second;
          lower_reserve = following + std::max(0.0, -speed_now)*(0.5*brake_time + 0.02);
          upper_reserve = following + std::max(0.0, speed_now)*(0.5*brake_time + 0.02);
        }
        lb[i] = std::max(lb[i], std::min(0.0, approach_rate *
                    (operating_lower_limits_[i] + joint_limit_margin_ + lower_reserve - q)));
        ub[i] = std::min(ub[i], std::max(0.0, approach_rate *
                    (operating_upper_limits_[i] - joint_limit_margin_ - upper_reserve - q)));
      }
      // Plan within the SAME reference lead that the execution adapter can
      // accept. Otherwise one saturated wrist joint stops the whole checked
      // step after optimization, including feasible motion of other joints.
      // External deflection never authorizes moving an old reference: zero
      // remains feasible, with only error-reducing motion beyond the limit.
      const auto reference = latest_arm_reference_.find(arm_joint_names_[i]);
      const auto following = reference_following_error_.find(arm_joint_names_[i]);
      if (reference != latest_arm_reference_.end() && following != reference_following_error_.end())
      {
        const double error = reference->second - q;
        // The lead changes at qdot_reference - qdot_measured. Treating the
        // moving robot as stationary imposed an unrelated absolute speed
        // cap (e.g. 0.02 rad / 0.08 s) during ordinary following. Zero remains
        // admissible under an external deflection; it must not force the
        // reference to chase the load. The geometric sweep still checks qdot.
        const double measured_rate = state.hasVelocities() ?
            state.getVariableVelocity(arm_joint_names_[i]) : 0.0;
        lb[i] = std::max(lb[i], std::min(0.0, measured_rate +
            (-following->second - error) / prediction_horizon_s_));
        ub[i] = std::min(ub[i], std::max(0.0, measured_rate +
            (following->second - error) / prediction_horizon_s_));
        // The executor also checks lead against CURRENT measured position,
        // before any predicted feedback motion occurs. Contact jitter made
        // measured_rate large enough to buy outward velocity at an already
        // saturated wrist joint. Its rejected step then scaled ALL six
        // joints to zero, including a feasible retreat. Enforce both time
        // scales here; zero remains feasible after external deflection.
        // Using one publication step avoids imposing an unrelated slow
        // absolute speed cap during normal following over the full horizon.
        lb[i] = std::max(lb[i], std::min(0.0,
            (-following->second - error) / reference_step_s_));
        ub[i] = std::min(ub[i], std::max(0.0,
            (following->second - error) / reference_step_s_));
      }
    }
    qpOASES::Options options;
    options.setToReliable();
    // Zero satisfies every velocity interval. Starting all joints on their
    // lower speed bound made the recorded feasible QP cycle for 100 steps;
    // an inactive, zero-speed start solves that same QP without cycling.
    options.initialStatusBounds = qpOASES::ST_INACTIVE;
    options.printLevel = qpOASES::PL_NONE;
    // An unreachable position must not buy translation by tipping the palm.
    // A positive dot product with the requested angular velocity was not
    // enough: it allowed large perpendicular angular velocities. The Sep 10
    // recording reached 27 degrees of orientation error on an almost level
    // target. Bound each requested palm angle rate below; unrequested axes
    // remain fixed. Other profiles retain the angular-first hierarchy.
    if (requested.tail(3).norm() > 1e-9)
    {
      const std::size_t angular_row = collision_rows +
          (position_envelope ? 0 : requested.head(3).norm() > 1e-9 ? 5 : 3);
      Eigen::MatrixXd angular_jacobian = jacobian.bottomRows(3);
      Eigen::Vector3d angular_target = requested.tail(3);
      bool ordered_axes = false;
      if (independent_palm_rotation_axes_ && have_robot_zero_)
      {
        const Eigen::Matrix3d relative = robot_zero_rotation_.transpose() *
            state.getGlobalLinkTransform("tool0").linear();
        const double ct = std::hypot(relative(1, 2), relative(2, 2));
        if (ct > 1e-4)
        {
          const double side = std::atan2(-relative(1, 2), relative(2, 2));
          const double ss = std::sin(side), cs = std::cos(side);
          const double st = relative(0, 2);
          Eigen::Matrix3d spatial_to_rates;
          spatial_to_rates << 1.0, ss*st/ct, -cs*st/ct,
                              0.0, cs, ss,
                              0.0, -ss/ct, cs/ct;
          spatial_to_rates = (spatial_to_rates * robot_zero_rotation_.transpose()).eval();
          angular_jacobian = spatial_to_rates * jacobian.bottomRows(3);
          angular_target = spatial_to_rates * requested.tail(3);
          ordered_axes = true;
        }
      }
      const bool partial_spatial = allow_partial_spatial_rotation_ && have_robot_zero_ && !ordered_axes;
      if (partial_spatial)
      {
        // Keep the full SO(3) target/error. At a constraint, a blocked component
        // must not veto every other angular component via omega=lambda*error.
        // Express the spatial angular error in the fixed tool-C basis, without
        // an Euler decomposition (and without its +/-90-degree chart).
        angular_jacobian = robot_zero_rotation_.transpose() * jacobian.bottomRows(3);
        angular_target = robot_zero_rotation_.transpose() * requested.tail(3);
      }
      const bool bounded_components = ordered_axes || partial_spatial;
      if (bounded_components)
      {
        // Each requested palm angle may slow independently at a constraint.
        // An unreachable roll must not erase a feasible yaw/tilt. Zero axes
        // stay zero, and no axis may reverse or exceed its requested rate.
        // Replace (rather than duplicate) the old angular progress row.
        matrix.conservativeResize(angular_row + 3, n);
        lower.resize(angular_row + 3);
        upper.resize(angular_row + 3);
        for (int axis = 0; axis < 3; ++axis)
        {
          matrix.row(angular_row + axis) = angular_jacobian.row(axis);
          lower[angular_row + axis] = std::min(0.0, angular_target[axis]);
          upper[angular_row + axis] = std::max(0.0, angular_target[axis]);
        }
      }
      else
      {
        // Other profiles and the undefined +/-90-degree tilt chart retain
        // the previous exact spatial rotation direction.
        const Eigen::Vector3d angular_direction = requested.tail(3).normalized();
        const Eigen::Vector3d angular_normal = angular_direction.unitOrthogonal();
        const Eigen::Vector3d angular_binormal = angular_direction.cross(angular_normal);
        matrix.conservativeResize(rows.size() + 2, n);
        lower.resize(rows.size() + 2, 0.0);
        upper.resize(rows.size() + 2, 0.0);
        matrix.row(rows.size()) = angular_normal.transpose() * jacobian.bottomRows(3);
        matrix.row(rows.size() + 1) = angular_binormal.transpose() * jacobian.bottomRows(3);
      }
      if (!bounded_components)
      {
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> angular_hessian =
            angular_jacobian.transpose() * angular_jacobian;
        // Both levels need the same weak-direction regularization. Otherwise
        // exact first-level angular tracking can demand opposing, near-limit
        // wrist velocities at a singularity, which level two cannot undo.
        angular_hessian += hessian - weighted_jacobian.transpose() * weighted_jacobian;
        const Eigen::VectorXd angular_gradient =
            -angular_jacobian.transpose() * angular_target;
        qpOASES::QProblem angular_problem(n, static_cast<int>(lower.size()), qpOASES::HST_POSDEF);
        angular_problem.setOptions(options);
        qpOASES::int_t angular_iterations = 100;
        std::vector<double> angular_solution(n, 0.0);
        const auto angular_result = angular_problem.init(
            angular_hessian.data(), angular_gradient.data(), matrix.data(),
            lb.data(), ub.data(), lower.data(), upper.data(), angular_iterations);
        if (angular_result != qpOASES::SUCCESSFUL_RETURN ||
            angular_problem.getPrimalSolution(angular_solution.data()) != qpOASES::SUCCESSFUL_RETURN)
        {
          reason = "CONSTRAINED_ANGULAR_SOLVE_FAILED:" + std::to_string(static_cast<int>(angular_result));
          return false;
        }
        const Eigen::Vector3d angular_task = jacobian.bottomRows(3) *
            Eigen::Map<Eigen::VectorXd>(angular_solution.data(), n);
        // Replace the single angular-progress row, avoiding redundant equality
        // constraints. Collision and positional-progress rows are unchanged.
        matrix.conservativeResize(angular_row + 3, n);
        lower.resize(angular_row + 3);
        upper.resize(angular_row + 3);
        for (int axis = 0; axis < 3; ++axis)
        {
          matrix.row(angular_row + axis) = jacobian.row(3 + axis);
          lower[angular_row + axis] = angular_task[axis];
          upper[angular_row + axis] = angular_task[axis];
        }
      }
      // Do not freeze a first-stage angular optimum for ordered palm axes.
      // At a wrist limit that optimum can consume every feasible joint
      // direction and force translation to zero. The existing normalized
      // 6-D objective instead shares motion, subject to the angle intervals:
      // no unrequested rotation, reversal, or faster-than-requested angle.
      constraint_count = lower.size();
    }
    qpOASES::QProblem problem(n, static_cast<int>(lower.size()), qpOASES::HST_POSDEF);
    problem.setOptions(options);
    qpOASES::int_t iterations = 100;
    const auto result = problem.init(hessian.data(), gradient.data(),
        rows.empty() ? nullptr : matrix.data(), lb.data(), ub.data(),
        rows.empty() ? nullptr : lower.data(), rows.empty() ? nullptr : upper.data(), iterations);
    velocity.assign(n, 0.0);
    if (result != qpOASES::SUCCESSFUL_RETURN ||
        problem.getPrimalSolution(velocity.data()) != qpOASES::SUCCESSFUL_RETURN)
    {
      reason = "CONSTRAINED_VELOCITY_SOLVE_FAILED:" + std::to_string(static_cast<int>(result));
      return false;
    }
    Eigen::Map<Eigen::VectorXd> solved(velocity.data(), n);
    if (!solved.allFinite()) { reason = "NONFINITE_PROJECTED_VELOCITY"; return false; }
    if (self_constraint_active)
    {
      // A permanent assembly gap is not evidence that self-clearance blocked
      // the command. Check the dual of each nearby self-distance inequality.
      std::vector<double> dual(n + lower.size());
      if (problem.getDualSolution(dual.data()) == qpOASES::SUCCESSFUL_RETURN)
        *self_constraint_active = std::any_of(nearby_self_rows.begin(), nearby_self_rows.end(),
            [&](std::size_t row) { return std::abs(dual[n + row]) > 1e-7; }) ? 1 : 0;
    }
    const Eigen::VectorXd twist = jacobian * solved;
    const double scale = std::max({1.0, twist.head(3).norm() / linear_reference_limit_,
                                   twist.tail(3).norm() / angular_reference_limit_});
    solved /= scale;  // Zero is feasible, so uniform reduction preserves all inequalities.
    reason = "SAFE";
    return true;
  }

  std::map<std::string, double> fingerObjectClearances(moveit::core::RobotState& state) const
  {
    // Release is complete only after actual finger surfaces have separated,
    // not merely because the OPEN joint command has finished. Query these
    // pairs independently of the temporarily allowed grasp contacts.
    const auto fingers = grasp_contact_links_.empty() ?
        std::vector<std::string>{"f1link2", "f1link3", "f2link1", "f2link2", "f3link2", "f3link3"} :
        grasp_contact_links_;
    const std::set<std::string> targets{
        "target_object", "ground_object_left", "ground_object_right"};
    std::set<const moveit::core::LinkModel*> active;
    collision_detection::AllowedCollisionMatrix acm(scene_->getAllowedCollisionMatrix());
    std::map<std::string, double> result;
    for (const auto& name : scene_->getWorld()->getObjectIds())
    {
      if (targets.count(name)) result[name] = 0.02;  // No pair within 20 mm means clear.
      for (const auto& finger : fingers) acm.setEntry(finger, name, targets.count(name) == 0);
    }
    for (const auto& name : fingers)
      if (model_->hasLinkModel(name)) active.insert(model_->getLinkModel(name));
    collision_detection::DistanceRequest request;
    request.active_components_only = &active;
    request.acm = &acm;
    request.enable_signed_distance = true;
    request.type = collision_detection::DistanceRequestType::SINGLE;
    request.distance_threshold = 0.02;
    collision_detection::DistanceResult distances;
    state.updateCollisionBodyTransforms();
    scene_->getCollisionEnv()->distanceRobot(request, distances, state);
    for (const auto& pair : distances.distances)
      for (const auto& entry : pair.second)
        for (const auto& name : entry.link_names)
          if (targets.count(name) && std::isfinite(entry.distance))
            result[name] = std::min(result[name], entry.distance);
    return result;
  }

  // Check the actual shaped command immediately before MoveIt Servo. A
  // shaper after this gate could reintroduce an obsolete blocked approach.
  void filterCartesianCommand(const handarm_moveit_demo::HandCommandConstPtr& message)
  {
    if (use_servo_solver_)
    {
      // Actual MoveIt Servo computes qdot. Keep the modern feedback thread,
      // hand checking and timed swept gate; do not restore legacy filters.
      latest_servo_input_ = message;
      if (!message->valid)
      {
        publishZeroVelocity();
        publishCommandStatus(false, "INPUT_INVALID");
      }
      geometric_command_publisher_.publish(*message);
      return;
    }
    processCartesianCommand(message, nullptr);
  }

  void processCartesianCommand(const handarm_moveit_demo::HandCommandConstPtr& message,
                               const std::vector<double>* servo_solution)
  {
    const auto entry_began = ros::WallTime::now();
    const double exact_palm_began_ms = exact_palm_total_ms_;
    const double collision_began_ms = proxy_collision_total_ms_;
    const auto prediction_samples_began = prediction_samples_total_;
    refreshRobotFeedback();
    const auto began = ros::WallTime::now();
    auto output = *message;
    Eigen::Matrix<double, 6, 1> requested;
    requested << message->twist.linear.x, message->twist.linear.y,
        message->twist.linear.z, message->twist.angular.x,
        message->twist.angular.y, message->twist.angular.z;
    Eigen::Matrix<double, 6, 1> selected = Eigen::Matrix<double, 6, 1>::Zero();
    Eigen::Matrix<double, 6, 1> measured = Eigen::Matrix<double, 6, 1>::Zero();
    std::string reason = "INPUT_INVALID";
    std::vector<double> projected_joint_velocity;
    bool projected_command_safe = false;
    double projected_deadline = 0.0;
    double projected_motion_deadline = 0.0, state_age_at_check_s = 0.0;
    double projection_ms = 0.0, prediction_ms = 0.0;
    std::size_t projection_constraint_count = 0;
    std::map<std::string, double> finger_object_clearance;
    Clearance current{ 0.0, 0.0 };
    double condition = 0.0, nearest_margin = 0.0;
    std::string nearest_joint, closest_self_pair;
    int self_constraint_active = -1;
    bool singularity_limited = false;
    bool joint_limit_limited = false;
    bool reset_singularity_allowed = false;
    bool reset_joint_limit_allowed = false;
    std::array<bool, 3> recovery_limited_axes{{false, false, false}};
    bool recovery_rotation_limited = false;
    double retreat_gain = 1.0;
    moveit::core::RobotState state(model_);
    std::map<std::string, double> hand_reference;
    std::map<std::string, double> arm_reference;
    bool ready;
    std::string readiness_reason;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ready = have_complete_state_ && have_scene_snapshot_ && !fault_latched_ &&
          !hand_motion_active_ &&
          (began - latest_state_wall_time_).toSec() <= state_timeout_s_;
      // A latched collision must not masquerade as missing robot feedback.
      // Keep the physical fault visible to the controller and recorder.
      if (fault_latched_) readiness_reason = fault_reason_;
      else if (!have_complete_state_)
        readiness_reason = transient_state_reason_.empty() ? "WAITING_FOR_COMPLETE_JOINT_STATE" : transient_state_reason_;
      else if (!have_scene_snapshot_) readiness_reason = "WAITING_FOR_PLANNING_SCENE";
      else if (hand_motion_active_) readiness_reason = "HAND_MOTION_INTERLOCK_ACTIVE";
      else if (!ready) readiness_reason = "JOINT_STATE_TIMEOUT";
      state = *latest_state_;
      hand_reference = latest_hand_reference_;
      arm_reference = latest_arm_reference_;
      projected_deadline = latest_state_wall_time_.toSec() + prediction_horizon_s_;
      state_age_at_check_s = (began - latest_state_wall_time_).toSec();
      if (constrained_velocity_projection_)
      {
        // The Gazebo reference integrator and this swept trajectory both
        // use simulation seconds. A wall-clock 80 ms expiry stopped the
        // reference early whenever rendering slowed simulation. Keep the
        // SAME motion horizon, starting at the measured joint-state stamp,
        // and retain separate wall-clock communication/state watchdogs.
        projected_motion_deadline = latest_state_ros_time_.toSec() + prediction_horizon_s_;
        projected_deadline = std::min(
            latest_state_wall_time_.toSec() + state_timeout_s_,
            began.toSec() + command_timeout_s_);
      }
    }
    const double age = (ros::Time::now() - message->header.stamp).toSec();
    // /clock is delivered independently to each process. Allow at most one
    // 50 Hz command period of simulation clock skew, without re-stamping old
    // commands or extending their 150 ms stale-input limit.
    const double future_tolerance = ros::Time::isSimTime() ? 0.02 : 0.0;
    if (!ready)
    {
      output.valid = false;
      reason = readiness_reason;
    }
    else if (message->valid && requested.allFinite() && age >= -future_tolerance && age <= 0.15 &&
             message->header.frame_id == "base_link")
    {
      current = clearance(state, &closest_self_pair);
      if (constrained_velocity_projection_)
        finger_object_clearance = fingerObjectClearances(state);
      // This guard sees the full compliant hand. It must recognize its own
      // contact state even when Servo's independently updated scene/hand
      // snapshot reports scale 1. Permit a checked, non-worsening partial
      // retreat; do not require clearing the entire contact in one probe.
      if (current.self < 0.0 || current.world < 0.0)
        proximity_recovery_active_ = true;
      Clearance selected_clearance = current;
      const auto* group = model_->getJointModelGroup(arm_group_);
      Eigen::MatrixXd jacobian;
      state.getJacobian(group, model_->getLinkModel("tool0"),
                        Eigen::Vector3d::Zero(), jacobian);
      std::vector<double> joint_velocity;
      state.copyJointGroupVelocities(group, joint_velocity);
      measured = jacobian * Eigen::Map<Eigen::VectorXd>(
          joint_velocity.data(), joint_velocity.size());
      Eigen::JacobiSVD<Eigen::MatrixXd> svd(
          jacobian, Eigen::ComputeThinU | Eigen::ComputeThinV);
      const auto singular = svd.singularValues();
      Eigen::VectorXd inverse_values = singular;
      for (Eigen::Index i = 0; i < inverse_values.size(); ++i)
        inverse_values[i] = inverse_damping_ > 0.0 ?
            singular[i] / (singular[i] * singular[i] + inverse_damping_ * inverse_damping_) :
            (singular[i] > 1e-12 ? 1.0 / singular[i] : 0.0);
      const Eigen::MatrixXd inverse = svd.matrixV() * inverse_values.asDiagonal() * svd.matrixU().transpose();
      condition = singular[0] / std::max(1.0e-12, singular[singular.size() - 1]);
      const double current_margin = armMargin(state, &nearest_joint);
      nearest_margin = current_margin;
      double selected_condition = condition, selected_margin = current_margin;
      joint_limit_limited = current_margin <= joint_limit_margin_ + 0.01;
      // Status 1 can persist after leaving a singularity. Use current
      // geometry, and flag only the strongly attenuated part of Servo's
      // existing range; do not lower its approach/stop thresholds.
      singularity_limited = inverse_damping_ <= 0.0 && condition >= singularity_hard_ - proximity_enter_scale_ *
          (singularity_hard_ - singularity_soft_);
      std::vector<double> position;
      state.copyJointGroupPositions(group, position);
      bool swept_rejected = false;
      const auto admissible = [&](const Eigen::Matrix<double, 6, 1>& velocity,
                                  Clearance* predicted_clearance = nullptr,
                                  double* predicted_condition = nullptr,
                                  double* predicted_margin = nullptr) {
        swept_rejected = false;
        Eigen::VectorXd step = inverse * velocity * 0.06;
        if (!step.allFinite()) return false;
        // A small directional probe; downstream swept checks own the full
        // braking horizon. Keep it local even near ill-conditioned poses.
        const double largest = step.cwiseAbs().maxCoeff();
        if (largest > 0.01) step *= 0.01 / largest;
        auto candidate = state;
        auto predicted = position;
        for (std::size_t i = 0; i < predicted.size(); ++i) predicted[i] += step[i];
        candidate.setJointGroupPositions(group, predicted);
        preserveMeasuredHandDeflection(state, candidate);
        candidate.update();
        // This probe changes arm joints only. The unchanged compliant hand
        // has already passed the measured-state bound tolerance above. In
        // the side-grasp replay f2j1=-0.00017 rad (normal contact deflection)
        // made an all-joint, zero-tolerance check reject every arm direction.
        // Keep predicted arm limits exact without reclassifying that valid
        // hand measurement as a new out-of-bounds arm command.
        if (!candidate.satisfiesBounds(group, 0.0)) return false;
        const double next_margin = armMargin(candidate);
        Eigen::MatrixXd next_jacobian;
        candidate.getJacobian(group, model_->getLinkModel("tool0"),
                              Eigen::Vector3d::Zero(), next_jacobian);
        Eigen::JacobiSVD<Eigen::MatrixXd> next_svd(next_jacobian);
        const auto next_singular = next_svd.singularValues();
        const double next_condition = next_singular[0] /
            std::max(1e-12, next_singular[next_singular.size() - 1]);
        if (predicted_condition) *predicted_condition = next_condition;
        if (predicted_margin) *predicted_margin = next_margin;
        if (next_margin < std::min(current_margin, joint_limit_margin_) - 1e-6)
          return false;
        if (inverse_damping_ <= 0.0 && condition >= singularity_hard_ && next_condition > condition + 1e-6)
          return false;
        const Clearance next = clearance(candidate);
        if (predicted_clearance) *predicted_clearance = next;
        // Use the downstream arm/hand collision test here as well, before
        // selecting feasible Cartesian components. Otherwise this layer can
        // approve all axes while the final gate rejects their combination.
        if (enable_swept_command_gate_)
        {
          Eigen::VectorXd joint_rates = inverse * velocity;
          double utilization = 1.0;
          for (std::size_t i = 0; i < arm_joint_names_.size(); ++i)
          {
            const auto& bounds = model_->getVariableBounds(arm_joint_names_[i]);
            if (bounds.velocity_bounded_)
              utilization = std::max(utilization,
                  std::abs(joint_rates[i]) / bounds.max_velocity_);
          }
          joint_rates /= utilization;
          std::vector<double> rates(joint_rates.data(),
                                    joint_rates.data() + joint_rates.size());
          std::string swept_reason;
          if (!predictedVelocityIsSafe(rates, state, hand_reference, arm_reference, swept_reason))
          {
            swept_rejected = true;
            return false;
          }
        }
        if (!proximity_recovery_active_)
          return next.self >= 0.0 && next.world >= 0.0;
        // Preserve room for a retreat once Servo is strongly attenuating.
        // Allowing a still-clear approach here was directly tested: at the
        // elevated side pose, extra rotation drove scale below 0.01 and made
        // subsequent side/down translation almost stationary. Keep feasible
        // retreat components available instead of spending that clearance.
        return next.self >= std::min(current.self, 0.01) - 1.0e-6 &&
               next.world >= std::min(current.world, 0.03) - 1.0e-6;
      };
      // A direction can be safe while the requested 80 ms travel is too long.
      // Reduce only such swept-path failures, preserving the requested twist
      // direction. Never turn a worsening local collision/limit direction into
      // an accepted command by merely making its probe smaller.
      const auto admissible_at_safe_speed = [&](Eigen::Matrix<double, 6, 1>& velocity,
                                                Clearance* next,
                                                double* next_condition,
                                                double* next_margin) {
        const Eigen::VectorXd rates = inverse * velocity;
        double utilization = 1.0;
        for (std::size_t i = 0; i < arm_joint_names_.size(); ++i)
        {
          const auto& bounds = model_->getVariableBounds(arm_joint_names_[i]);
          if (bounds.velocity_bounded_)
            utilization = std::max(utilization, std::abs(rates[i]) / bounds.max_velocity_);
        }
        velocity /= utilization;
        for (int attempt = 0; attempt < 4; ++attempt)
        {
          if (admissible(velocity, next, next_condition, next_margin)) return true;
          if (!swept_rejected) return false;
          velocity *= 0.5;
        }
        return false;
      };
      if (constrained_velocity_projection_)
      {
        const auto projection_began = ros::WallTime::now();
        if (servo_solution)
        {
          projected_joint_velocity = *servo_solution;
          projected_command_safe = projected_joint_velocity.size() == arm_joint_names_.size() &&
              std::all_of(projected_joint_velocity.begin(), projected_joint_velocity.end(),
                          [](double value) { return std::isfinite(value); });
          reason = projected_command_safe ? "SAFE_SERVO_SOLUTION" : "INVALID_SERVO_SOLUTION";
        }
        else
          projected_command_safe = projectJointVelocity(state, jacobian, requested,
              projected_joint_velocity, projection_constraint_count, reason,
              verify_self_detour_constraint_ ? &self_constraint_active : nullptr);
        projection_ms = (ros::WallTime::now() - projection_began).toSec() * 1000.0;
        if (projected_command_safe)
        {
          // Validate from the robot/reference actually reached during the
          // solve, not from a snapshot taken before 10--25 ms of computation.
          // Keep the same checked horizon; refresh its origin and deadlines.
          refreshRobotFeedback();
          std::lock_guard<std::mutex> lock(mutex_);
          state_age_at_check_s = (ros::WallTime::now() - latest_state_wall_time_).toSec();
          if (fault_latched_ || !have_complete_state_ || state_age_at_check_s > state_timeout_s_)
          {
            projected_command_safe = false;
            reason = "ROBOT_FEEDBACK_CHANGED_DURING_SOLVE";
          }
          else
          {
            state = *latest_state_;
            hand_reference = latest_hand_reference_;
            arm_reference = latest_arm_reference_;
            projected_motion_deadline = latest_state_ros_time_.toSec() + prediction_horizon_s_;
            projected_deadline = std::min(latest_state_wall_time_.toSec() + state_timeout_s_,
                ros::WallTime::now().toSec() + command_timeout_s_);
          }
        }
        const auto prediction_began = ros::WallTime::now();
        if (projected_command_safe)
          projected_command_safe = predictedVelocityIsSafe(projected_joint_velocity,
              state, hand_reference, arm_reference, reason);
        bool clearance_speed_reduced = false;
        if (!projected_command_safe && projected_joint_velocity.size() == arm_joint_names_.size() &&
            reason.find("PREDICTED_SELF_CLEARANCE:") == 0)
        {
          // A finite curved step can overshoot the QP's tangent clearance
          // bound by micrometres. Don't turn every such result into a full
          // stop: retain the coordinated joint direction at a checked lower
          // speed. Keep the same gap, feedback snapshot and expiry; actual
          // collisions/limits still reject the command without this retry.
          auto slower = projected_joint_velocity;
          for (int attempt = 0; attempt < 3; ++attempt)
          {
            for (double& rate : slower) rate *= 0.5;
            if (predictedVelocityIsSafe(slower, state, hand_reference, arm_reference, reason))
            {
              projected_joint_velocity = slower;
              projected_command_safe = true;
              clearance_speed_reduced = true;
              if (verify_self_detour_constraint_) self_constraint_active = 1;
              break;
            }
            if (reason.find("PREDICTED_SELF_CLEARANCE:") != 0) break;
          }
        }
        prediction_ms = (ros::WallTime::now() - prediction_began).toSec() * 1000.0;
        if (!projected_command_safe && projected_joint_velocity.size() == arm_joint_names_.size() &&
            (reason.find("PREDICTED_SELF_COLLISION:") == 0 ||
             reason.find("PREDICTED_SELF_CLEARANCE:") == 0))
        {
          // Changing wrist velocity cannot separate two parts of the same
          // hand. Brake the fingers if the prior segment alone is unsafe,
          // then recheck the combined arm motion before letting it proceed.
          const std::string names = reason.substr(reason.find(':') + 1);
          const auto comma = names.find(',');
          const auto end = names.find(':');
          const std::string first = names.substr(0, comma);
          const std::string second = comma == std::string::npos ? "" :
              names.substr(comma + 1, end == std::string::npos ? end : end - comma - 1);
          if ((linkMovesWithHand(first) || linkMovesWithHand(second)) &&
              handMotionNeedsBrake(state, hand_reference, arm_reference))
          {
            // An earlier accepted opening can become unsafe as the arm
            // moves. Stopping qdot alone leaves that motor trajectory
            // running. Brake the hand as well, then retain any checked arm
            // escape with the frozen fingers. Never clear a measured fault.
            if (!brakeHandAtFeedback()) return;
            // Recheck the arm from this same pose. The original motion
            // and command deadlines remain in force.
            state = *latest_state_;
            arm_reference = latest_arm_reference_;
            std_msgs::String hand_status;
            hand_status.data = "HAND_PATH_SELF_COLLISION:" + first + "," + second;
            hand_safety_diagnostic_publisher_.publish(hand_status);
            hand_reference = frozen_hand_safety_target_;
            projected_command_safe = predictedVelocityIsSafe(projected_joint_velocity,
                state, hand_reference, arm_reference, reason);
          }
        }
        bool translation_retreat = false;
        if (!servo_solution && !projected_command_safe && requested.head<3>().norm() > 1e-9 &&
            (reason.find("PREDICTED_WORLD_COLLISION:") == 0 ||
             reason.find("CONTACT_NOT_SEPARATING:") == 0))
        {
          // At the recorded table contact, the combined rotation/translation
          // QP was locally tangent, but its acceleration-limited trajectory
          // pressed the fingertip farther in. Translation alone separated
          // safely. Rejecting that one combined solution must not discard
          // the operator's feasible exit. Preserve the original pose target;
          // hold angular velocity only for this checked execution step.
          auto linear = requested;
          linear.tail<3>().setZero();
          std::vector<double> retreat_velocity;
          std::size_t retreat_constraints = 0;
          std::string retreat_reason;
          if (projectJointVelocity(state, jacobian, linear, retreat_velocity,
                  retreat_constraints, retreat_reason) &&
              predictedVelocityIsSafe(retreat_velocity, state, hand_reference,
                  arm_reference, retreat_reason))
          {
            projected_joint_velocity = std::move(retreat_velocity);
            projection_constraint_count = retreat_constraints;
            self_constraint_active = -1;
            projected_command_safe = true;
            translation_retreat = true;
          }
        }
        if (projected_command_safe)
        {
          selected = jacobian * Eigen::Map<Eigen::VectorXd>(projected_joint_velocity.data(),
                                                         projected_joint_velocity.size());
          reason = clearance_speed_reduced ? "SELF_CLEARANCE_SPEED_REDUCED" :
              translation_retreat ? "TRANSLATION_ALLOWED_ROTATION_WOULD_PRESS_WORLD" :
              (selected - requested).norm() < 1e-5 ?
              "FULL_COMMAND_ALLOWED" :
              (selected.head<3>().norm() < 1e-4 && selected.tail<3>().norm() < 1e-3 &&
               (requested.head<3>().norm() > .005 || requested.tail<3>().norm() > .025)) ?
              "NO_FEASIBLE_CARTESIAN_PROGRESS" : "FEASIBLE_TRANSLATION_AND_ROTATION";
        }
      }
      else
      {
      auto full = requested;
      if (requested.norm() <= 1.0e-12 || admissible_at_safe_speed(full, &selected_clearance,
                                                   &selected_condition, &selected_margin))
      {
        selected = full;
        reason = (full - requested).norm() > 1e-9 ? "DIRECTION_ALLOWED_SPEED_REDUCED" : "FULL_COMMAND_ALLOWED";
      }
      else
      {
        Eigen::Matrix<double, 6, 1> linear = requested, angular = requested;
        linear.tail<3>().setZero();
        angular.head<3>().setZero();
        if (linear.norm() > 1.0e-12 && admissible_at_safe_speed(linear, &selected_clearance,
                                                &selected_condition, &selected_margin))
        {
          selected = linear;
          reason = "TRANSLATION_ALLOWED_ROTATION_BLOCKED";
        }
        else
        {
          // One approach axis must not suppress a different, feasible escape
          // axis. Retain requested Cartesian components only, and recheck the
          // complete retained combination after each addition.
          std::vector<int> axes{ 0, 1, 2 };
          std::stable_sort(axes.begin(), axes.end(), [&](int a, int b) {
            return std::abs(requested[a]) > std::abs(requested[b]);
          });
          for (int axis : axes)
          {
            if (std::abs(requested[axis]) <= 1.0e-12) continue;
            auto candidate = selected;
            candidate[axis] = requested[axis];
            Clearance next;
            double next_condition, next_margin;
            if (admissible_at_safe_speed(candidate, &next, &next_condition, &next_margin))
            {
              selected = candidate;
              selected_clearance = next;
              selected_condition = next_condition;
              selected_margin = next_margin;
            }
          }
          reason = selected.norm() > 1e-12 ? "FEASIBLE_TRANSLATION_COMPONENTS" : "APPROACH_BLOCKED";
        }
        Clearance next;
        double next_condition, next_margin;
        Eigen::Matrix<double, 6, 1> combined = selected + angular;
        if (angular.norm() > 1.0e-12 && admissible_at_safe_speed(combined, &next,
                                                   &next_condition, &next_margin))
        {
          selected = combined;
          selected_clearance = next;
          selected_condition = next_condition;
          selected_margin = next_margin;
          reason = "FEASIBLE_TRANSLATION_AND_ROTATION";
        }
      }
      }
      if (selected.norm() > 1e-9)
      {
        reset_singularity_allowed = selected_condition < condition - 1e-5 ||
            (!singularity_limited && selected_condition < singularity_hard_);
        reset_joint_limit_allowed = selected_margin > current_margin + 1e-6 ||
            selected_margin > joint_limit_margin_;
      }
      // Near a joint/singularity limit, do not shrink all six target axes.
      // Attribute an unexecuted excursion only to a requested component
      // which moves farther into the active constraint. A simultaneous
      // lowering/retreat component must keep its full hand mapping.
      const bool approaching_singularity = singularity_limited &&
          selected_condition > condition + 1e-6;
      const bool approaching_joint_limit = joint_limit_limited &&
          selected_margin < current_margin - 1e-6;
      for (int axis = 0; axis < 4; ++axis)
      {
        Eigen::Matrix<double, 6, 1> component = Eigen::Matrix<double, 6, 1>::Zero();
        if (axis < 3) component[axis] = requested[axis];
        else component.tail<3>() = requested.tail<3>();
        // Slowing a still-executing direction must not collapse its C mapping
        // as if it were blocked. Recovery removes accumulated targets only for
        // directions actually rejected here or worsening an active hard limit.
        bool limited = axis < 3 ?
            (std::abs(requested[axis]) > 1e-9 && selected[axis] * requested[axis] <= 1e-12) :
            (requested.tail<3>().norm() > 1e-9 && selected.tail<3>().norm() <= 1e-9);
        if (!limited && component.norm() > 1e-9 &&
            (approaching_singularity || approaching_joint_limit))
        {
          double next_condition = condition, next_margin = current_margin;
          admissible(component, nullptr, &next_condition, &next_margin);
          limited = (approaching_singularity && next_condition > condition + 1e-6) ||
                    (approaching_joint_limit && next_margin < current_margin - 1e-6);
        }
        if (axis < 3) recovery_limited_axes[axis] = limited;
        else recovery_rotation_limited = limited;
      }
      const bool exiting_proximity =
          (current.self < 0.01 && selected_clearance.self > current.self + 1.0e-6) ||
          (current.world < 0.03 && selected_clearance.world > current.world + 1.0e-6);
      if (proximity_recovery_active_ && exiting_proximity && selected.norm() > 1e-12)
      {
        // Suggest compensation upstream of acceleration shaping. The next
        // shaped command is independently rechecked here before publication.
        // Servo checks the actual retreat direction before applying its
        // proximity scale. Multiplying the upstream target by five stored
        // an excessive request that could burst through when the band ended.
        retreat_gain = 1.0;
        reason += "_CLEARANCE_INCREASING_RETREAT";
      }
    }
    else output.valid = false;
    if (constrained_velocity_projection_)
    {
      // This constrained backend is the sole joint-velocity producer. Any
      // enabled Servo monitor must not veto an already checked escape with
      // its direction-blind scalar. QP-only launch omits that unused monitor.
      last_raw_command_wall_time_ = began;
      have_raw_command_ = true;
      if (projected_command_safe && ros::WallTime::now().toSec() < projected_deadline &&
          ros::Time::now().toSec() < projected_motion_deadline)
      {
        std_msgs::Float64MultiArray safe;
        safe.data = projected_joint_velocity;
        safe.data.push_back(projected_deadline);
        safe.data.push_back(projected_motion_deadline);
        safe_velocity_publisher_.publish(safe);
        publishCommandStatus(true, "SAFE_CONSTRAINED_VELOCITY");
      }
      else
      {
        selected.setZero();
        if (projected_command_safe) reason = "PREDICTION_EXPIRED_BEFORE_PUBLICATION";
        publishZeroVelocity();
        publishCommandStatus(false, reason);
      }
    }
    output.twist.linear.x = selected[0]; output.twist.linear.y = selected[1];
    output.twist.linear.z = selected[2]; output.twist.angular.x = selected[3];
    output.twist.angular.y = selected[4]; output.twist.angular.z = selected[5];
    // Sending a checked Servo result back into Servo would create a loop.
    // Only the original shaped command is forwarded in filterCartesianCommand.
    if (!servo_solution) geometric_command_publisher_.publish(output);
    std::ostringstream stream;
    const bool translation_limited = output.valid &&
        (selected.head<3>() - requested.head<3>()).norm() > 1e-9;
    const bool rotation_limited = output.valid &&
        (selected.tail<3>() - requested.tail<3>()).norm() > 1e-9;
    stream << "{\"reason\":\"" << reason << "\",\"self_distance_m\":" << current.self
           << ",\"nearest_self_pair\":\"" << closest_self_pair << "\""
           << ",\"self_constraint_active\":" << ((!projected_command_safe || self_constraint_active < 0) ?
                 "null" : self_constraint_active ? "true" : "false")
           << ",\"nearest_arm_joint\":\"" << nearest_joint << "\""
           << ",\"nearest_operating_limit_rad\":" << (nearest_joint.empty() ? "null" : std::to_string(nearest_margin))
           << ",\"joint_velocity_solver\":\"" << (use_servo_solver_ ? "servo" : "qp") << "\""
           << ",\"processing_includes_solver\":" << (servo_solution ? "false" : "true")
           << ",\"constrained_velocity_projection\":" << (constrained_velocity_projection_ ? "true" : "false")
           << ",\"independent_palm_rotation_axes\":" << (independent_palm_rotation_axes_ ? "true" : "false")
           << ",\"allow_partial_spatial_rotation\":" << (allow_partial_spatial_rotation_ ? "true" : "false")
           << ",\"direct_velocity_execution\":" << (direct_velocity_execution_ ? "true" : "false")
           << ",\"side_limit_reference_ready\":" << (have_robot_zero_ ? "true" : "false")
           << ",\"maximum_side_angle_deg\":" << maximum_side_angle_ * 180.0/M_PI
           << ",\"position_accommodation_m\":" << position_accommodation_m_
           << ",\"position_accommodation_active\":" << (position_accommodation_active_ ? "true" : "false")
           << ",\"projection_constraints\":" << projection_constraint_count
           << ",\"prediction_samples\":" << prediction_samples_total_ - prediction_samples_began
           << ",\"feedback_refresh_ms\":" << (began - entry_began).toSec() * 1000.0
           << ",\"exact_palm_ms\":" << exact_palm_total_ms_ - exact_palm_began_ms
           << ",\"proxy_collision_ms\":" << proxy_collision_total_ms_ - collision_began_ms
           << ",\"input_age_s\":" << age
           << ",\"input_valid\":" << (message->valid ? "true" : "false")
           << ",\"state_age_at_check_ms\":"
           << state_age_at_check_s * 1000.0
           << ",\"projection_ms\":" << (servo_solution ? "null" : std::to_string(projection_ms))
           << ",\"prediction_ms\":" << prediction_ms
           << ",\"prediction_remaining_ms\":"
           << (projected_deadline - ros::WallTime::now().toSec()) * 1000.0
           << ",\"prediction_motion_remaining_ms\":"
           << (projected_motion_deadline - ros::Time::now().toSec()) * 1000.0
           << ",\"world_distance_m\":" << current.world << ",\"processing_ms\":"
           << (ros::WallTime::now() - began).toSec() * 1000.0
           << ",\"filtered\":" << ((selected - requested).norm() > 1e-9 ? "true" : "false")
           << ",\"translation_limited\":"
           << (translation_limited ? "true" : "false")
           << ",\"rotation_limited\":"
           << (rotation_limited ? "true" : "false")
           << ",\"jacobian_condition\":" << condition
           << ",\"singularity_limited\":" << (singularity_limited ? "true" : "false")
           << ",\"joint_limit_limited\":" << (joint_limit_limited ? "true" : "false")
           << ",\"retreat_gain\":" << retreat_gain
           << ",\"reset_singularity_allowed\":" << (reset_singularity_allowed ? "true" : "false")
           << ",\"reset_joint_limit_allowed\":" << (reset_joint_limit_allowed ? "true" : "false")
           << ",\"recovery_rotation_limited\":" << (recovery_rotation_limited ? "true" : "false")
           << ",\"recovery_limited_axes\":[";
    for (int i = 0; i < 3; ++i)
      stream << (i ? "," : "") << (recovery_limited_axes[i] ? "true" : "false");
    stream << "]"
           << ",\"translation_limited_axes\":[";
    for (int i = 0; i < 3; ++i)
      stream << (i ? "," : "") << (output.valid && std::abs(selected[i] - requested[i]) > 1e-9 ? "true" : "false");
    stream << "],\"requested_velocity\":[";
    for (int i = 0; i < 6; ++i) stream << (i ? "," : "") << requested[i];
    stream << "],\"approved_velocity\":[";
    for (int i = 0; i < 6; ++i) stream << (i ? "," : "") << selected[i];
    stream << "],\"measured_velocity\":[";
    for (int i = 0; i < 6; ++i) stream << (i ? "," : "") << measured[i];
    stream << "],\"finger_object_clearance_m\":{";
    bool first_clearance = true;
    for (const auto& item : finger_object_clearance)
    {
      stream << (first_clearance ? "" : ",") << "\"" << item.first << "\":" << item.second;
      first_clearance = false;
    }
    stream << "}}";
    std_msgs::String diagnostic; diagnostic.data = stream.str();
    geometric_diagnostic_publisher_.publish(diagnostic);
  }

  const moveit::core::LinkModel* nearestCollisionAncestor(
      const moveit::core::LinkModel* link) const
  {
    if (!link)
      return nullptr;
    const moveit::core::LinkModel* parent = link->getParentLinkModel();
    while (parent && parent->getShapes().empty())
      parent = parent->getParentLinkModel();
    return parent;
  }

  bool areAdjacentCollisionBodies(const moveit::core::LinkModel* first,
                                  const moveit::core::LinkModel* second) const
  {
    return first && second &&
        (nearestCollisionAncestor(first) == second ||
         nearestCollisionAncestor(second) == first);
  }

  void configureStrictAllowedCollisionMatrix()
  {
    const srdf::ModelConstSharedPtr& semantic = model_->getSRDF();
    if (!semantic)
      throw std::runtime_error("MoveIt semantic model is unavailable");

    std::size_t adjacent_count = 0;
    std::size_t reenabled_count = 0;
    for (const srdf::Model::CollisionPair& pair :
         semantic->getDisabledCollisionPairs())
    {
      const moveit::core::LinkModel* first =
          model_->getLinkModel(pair.link1_);
      const moveit::core::LinkModel* second =
          model_->getLinkModel(pair.link2_);
      if (!first || !second)
        throw std::runtime_error(
            "SRDF disabled collision pair references an unknown link: " +
            pair.link1_ + "," + pair.link2_);

      if (pair.reason_ == "Adjacent")
      {
        // Only consecutive collision bodies are allowed to remain exempt.
        // Fixed, geometry-free helper links (for example flange) are skipped
        // exactly as MoveIt's collision model skips them.
        if (!areAdjacentCollisionBodies(first, second))
          throw std::runtime_error(
              "SRDF Adjacent exemption is not kinematically adjacent: " +
              pair.link1_ + "," + pair.link2_);
        ++adjacent_count;
        continue;
      }
      // A single permanent joint volume must be declared by both the SRDF
      // and the physical assembly. No general palm exemption.
      if (pair.reason_ == "JointHousing" && !exact_abb_palm_ &&
          pair.link1_ == housing_[0] && pair.link2_ == housing_[1])
        continue;
      if (pair.reason_ == "GraspContact" &&
          std::find(grasp_contact_links_.begin(), grasp_contact_links_.end(), pair.link1_) != grasp_contact_links_.end() &&
          std::find(grasp_contact_links_.begin(), grasp_contact_links_.end(), pair.link2_) != grasp_contact_links_.end())
        continue;
      if (pair.reason_ == "StructuralAdjacent")
      {
        // Servo uses one global proximity threshold, so a few normal assembly
        // clearances are excluded from proximity scaling. Binary safety checks
        // must still test them and therefore re-enable them here.
        strict_acm_->setEntry(pair.link1_, pair.link2_, false);
        ++reenabled_count;
        continue;
      }
      throw std::runtime_error(
          "unsafe SRDF collision exemption is forbidden: " + pair.link1_ +
          "," + pair.link2_ + " reason=" + pair.reason_);
    }
    ROS_INFO_STREAM("Strict MoveIt ACM loaded: " << adjacent_count
                    << " true adjacent exemptions; " << reenabled_count
                    << " structural proximity pairs re-enabled");
    // Only the arm velocity optimization uses this distance-query matrix.
    // Bodies carried by the same last arm joint have zero relative-distance
    // derivative with respect to every arm DOF (e.g. finger versus palm).
    // Previously these expensive mesh distances were computed, differentiated
    // and only then discarded by gradient.norm()==0. Keep ALL these pairs in
    // strict_acm_ for measured-state, hand-motion and swept collision checks.
    arm_distance_acm_.reset(new collision_detection::AllowedCollisionMatrix(*strict_acm_));
    const auto arm_carrier = [this](const moveit::core::LinkModel* link) {
      for (auto* ancestor = link; ancestor; ancestor = ancestor->getParentLinkModel())
      {
        const auto* joint = ancestor->getParentJointModel();
        if (joint && std::find(arm_joint_names_.begin(), arm_joint_names_.end(),
                               joint->getName()) != arm_joint_names_.end())
          return joint;
      }
      return static_cast<const moveit::core::JointModel*>(nullptr);
    };
    const auto& links = model_->getLinkModelsWithCollisionGeometry();
    for (std::size_t i = 0; i < links.size(); ++i)
      for (std::size_t j = i + 1; j < links.size(); ++j)
        if (arm_carrier(links[i]) == arm_carrier(links[j]))
          arm_distance_acm_->setEntry(links[i]->getName(), links[j]->getName(), true);
    // The extra 5 mm sweep concerns non-adjacent moving bodies. Normal
    // assembly clearances retain their 1 mm local constraint and binary
    // swept checks; repeatedly querying their large close meshes would
    // consume the command's checked motion horizon before it can execute.
    swept_margin_acm_.reset(new collision_detection::AllowedCollisionMatrix(*arm_distance_acm_));
    // Arm motion alone preserves palm/finger gaps. Digit actuation does
    // not, so include the distal assembly of every digit in the sweep.
    {
      const double max_overlap = private_nh_.param("maximum_grasp_overlap_m", 0.0002);
      if (!std::isfinite(max_overlap) || max_overlap < 0. || max_overlap > .001)
        throw std::runtime_error("Invalid grasp contact allowance");
      grasp_overlap_m_ = max_overlap;
      grasp_acm_.reset(new collision_detection::AllowedCollisionMatrix(model_->getLinkModelNames(), true));
      const collision_detection::DecideContactFn light_contact =
          [max_overlap](collision_detection::Contact& c) {
            return std::isfinite(c.depth) && std::abs(c.depth) <= max_overlap;
          };
      for (const auto& pair : semantic->getDisabledCollisionPairs())
        if (pair.reason_ == "GraspContact")
          grasp_acm_->setEntry(pair.link1_, pair.link2_, light_contact);
      for (const auto& tip : digit_tips_)
      {
        auto& digit = palm_checks_[tip];
        digit.palm_links.reset(new collision_detection::AllowedCollisionMatrix(model_->getLinkModelNames(), true));
        const auto* link = model_->getLinkModel(tip);
        for (; link && link->getName() != palm_link_; link = link->getParentLinkModel())
        {
          // Check the whole distal assembly. Proximal pivots have only
          // assembly clearance at rest and retain their strict collision test.
          if (std::find(margin_links_.begin(), margin_links_.end(), link->getName()) != margin_links_.end())
          {
            swept_margin_acm_->setEntry(palm_link_, link->getName(), false);
            digit.palm_links->setEntry(palm_link_, link->getName(), false);
          }
          digit_for_link_[link->getName()] = tip;
          if (link->getParentJointModel()->getVariableCount())
            digit.joints.push_back(link->getParentJointModel()->getName());
        }
        if (!link || digit.joints.empty()) throw std::runtime_error("Invalid palm chain: " + tip);
      }
    }
    for (const auto& pair : model_->getSRDF()->getDisabledCollisionPairs())
      if (pair.reason_ == "StructuralAdjacent")
        swept_margin_acm_->setEntry(pair.link1_, pair.link2_, true);
  }

  void validateRequiredJoints()
  {
    if (required_joint_names_.empty())
      throw std::runtime_error("required_joint_names cannot be empty");
    std::set<std::string> unique;
    for (const std::string& name : required_joint_names_)
    {
      if (!unique.insert(name).second)
        throw std::runtime_error("required_joint_names contains a duplicate");
      if (std::find(model_->getVariableNames().begin(),
                    model_->getVariableNames().end(), name) ==
          model_->getVariableNames().end())
        throw std::runtime_error("required joint variable is absent: " + name);
      const moveit::core::JointModel* joint = model_->getJointOfVariable(name);
      if (!joint || joint->getMimic())
        throw std::runtime_error("required joints must be independent variables: " + name);
    }
  }

  void validateArmJoints()
  {
    const auto* arm = model_->getJointModelGroup(arm_group_);
    if (!arm || arm->getVariableNames() != arm_joint_names_)
      throw std::runtime_error("arm_joint_names must match the ordered MoveIt arm group");
    std::set<std::string> unique;
    for (const std::string& name : arm_joint_names_)
    {
      if (!unique.insert(name).second)
        throw std::runtime_error("arm_joint_names contains a duplicate");
      const auto& variables = model_->getVariableNames();
      if (std::find(variables.begin(), variables.end(), name) == variables.end())
        throw std::runtime_error("arm velocity joint is absent: " + name);
      const moveit::core::JointModel* joint = model_->getJointOfVariable(name);
      if (!joint || joint->getMimic())
        throw std::runtime_error("arm velocity joints must be independent: " + name);
    }
  }

  void validateHandReference()
  {
    if (hand_reference_joint_names_.empty() ||
        hand_reference_joint_names_.size() != initial_hand_reference_.size())
      throw std::runtime_error(
          "hand reference names and initial positions must be non-empty and equal-sized");
    std::set<std::string> unique;
    for (std::size_t index = 0;
         index < hand_reference_joint_names_.size(); ++index)
    {
      const std::string& name = hand_reference_joint_names_[index];
      const double value = initial_hand_reference_[index];
      if (!unique.insert(name).second)
        throw std::runtime_error("hand reference contains a duplicate: " + name);
      if (std::find(required_joint_names_.begin(), required_joint_names_.end(),
                    name) == required_joint_names_.end())
        throw std::runtime_error(
            "hand reference joint is not a required joint: " + name);
      if (std::find(arm_joint_names_.begin(), arm_joint_names_.end(), name) !=
          arm_joint_names_.end())
        throw std::runtime_error("arm joint cannot be a hand reference: " + name);
      const moveit::core::JointModel* joint = model_->getJointOfVariable(name);
      if (!joint || joint->getMimic() || !std::isfinite(value) ||
          !joint->satisfiesPositionBounds(&value, 0.0))
        throw std::runtime_error(
            "invalid initial hand reference for joint: " + name);
      latest_hand_reference_[name] = value;
    }
  }

  bool positionsSatisfyBounds(const moveit::core::RobotState& state,
                              double bounds_tolerance_rad,
                              std::string* error,
                              const moveit::core::RobotState* accepted_start = nullptr) const
  {
    bool valid = true;
    std::ostringstream details;
    details << "joint limit violation";
    for (const moveit::core::JointModel* joint : model_->getActiveJointModels())
    {
      const bool arm = std::find(arm_joint_names_.begin(), arm_joint_names_.end(),
                                 joint->getName()) != arm_joint_names_.end();
      const double tolerance = arm ?
          std::min(bounds_tolerance_rad, simulated_arm_stop_deflection_rad_) : bounds_tolerance_rad;
      if (joint->satisfiesPositionBounds(
              state.getVariablePositions() + joint->getFirstVariableIndex(), tolerance))
        continue;
      if (accepted_start && joint->getVariableCount() == 1)
      {
        const auto& name = joint->getVariableNames().front();
        const auto& bound = model_->getVariableBounds(name);
        const double before = accepted_start->getVariablePosition(name);
        const double after = state.getVariablePosition(name);
        const bool hand = std::find(hand_reference_joint_names_.begin(), hand_reference_joint_names_.end(), name)
                            != hand_reference_joint_names_.end();
        if (hand && recover_simulated_hand_limit_transients_ &&
            after >= std::min(bound.min_position_, before) - 1e-9 &&
            after <= std::max(bound.max_position_, before) + 1e-9) continue;
        // Gazebo can settle a few microradians beyond an arm stop. A
        // stationary or returning joint must not veto every other digit.
        // An in-range measurement can never acquire an out-of-range target.
        if (arm && simulated_arm_stop_deflection_rad_ > 0.)
        {
          const double excess = std::max(bound.min_position_-before, before-bound.max_position_);
          if (excess > 0. && excess <= simulated_arm_stop_deflection_rad_ &&
              after >= std::min(bound.min_position_, before) - 1e-12 &&
              after <= std::max(bound.max_position_, before) + 1e-12) continue;
        }
      }
      valid = false;
      const std::vector<std::string>& names = joint->getVariableNames();
      const std::vector<moveit::core::VariableBounds>& bounds =
          joint->getVariableBounds();
      for (std::size_t index = 0; index < names.size(); ++index)
      {
        const double value = state.getVariablePosition(names[index]);
        if (bounds[index].position_bounded_ &&
            (value < bounds[index].min_position_ - tolerance ||
             value > bounds[index].max_position_ + tolerance))
        {
          details << ":" << names[index] << "=" << value
                  << " not_in[" << bounds[index].min_position_
                  << "," << bounds[index].max_position_ << "]";
        }
      }
    }
    if (!valid && error)
      *error = details.str();
    return valid;
  }

  bool onlyHandPositionLimitsViolated(const moveit::core::RobotState& state) const
  {
    bool hand_violation = false;
    for (const auto* joint : model_->getActiveJointModels())
    {
      if (joint->satisfiesPositionBounds(
              state.getVariablePositions() + joint->getFirstVariableIndex(),
              measured_joint_limit_tolerance_rad_))
        continue;
      for (const auto& name : joint->getVariableNames())
        if (std::find(hand_reference_joint_names_.begin(),
                      hand_reference_joint_names_.end(), name) ==
            hand_reference_joint_names_.end())
          return false;
      hand_violation = true;
    }
    return hand_violation;
  }

  bool applyIndependentPositions(const sensor_msgs::JointState& message,
                                 moveit::core::RobotState& state,
                                 bool require_complete,
                                 double bounds_tolerance_rad,
                                 std::string& error) const
  {
    if (message.name.size() != message.position.size())
    {
      error = "joint name/position length mismatch";
      return false;
    }
    std::map<std::string, double> values;
    for (std::size_t index = 0; index < message.name.size(); ++index)
    {
      const std::string& name = message.name[index];
      const double value = message.position[index];
      if (!values.emplace(name, value).second)
      {
        error = "duplicate joint variable: " + name;
        return false;
      }
      if (!std::isfinite(value))
      {
        error = "non-finite joint position: " + name;
        return false;
      }
    }

    if (require_complete)
    {
      for (const std::string& name : required_joint_names_)
      {
        if (values.find(name) == values.end())
        {
          error = "incomplete joint state; missing " + name;
          return false;
        }
      }
    }

    bool applied = false;
    for (const auto& item : values)
    {
      if (std::find(model_->getVariableNames().begin(),
                    model_->getVariableNames().end(), item.first) ==
          model_->getVariableNames().end())
      {
        error = "unknown joint variable: " + item.first;
        return false;
      }
      const moveit::core::JointModel* joint = model_->getJointOfVariable(item.first);
      // A caller commands only independent variables. setVariablePosition()
      // then updates all corresponding mimic variables deterministically.
      if (!joint || joint->getMimic())
      {
        if (require_complete)
          continue;  // Ignore measured mimic joints from Gazebo.
        error = "candidate may not directly command mimic joint: " + item.first;
        return false;
      }
      state.setVariablePosition(item.first, item.second);
      applied = true;
    }
    if (!applied)
    {
      error = "no independent joint positions supplied";
      return false;
    }
    state.update();
    // RobotState::satisfiesBounds() also checks stored velocity bounds.  The
    // state retains measured velocities for coast prediction, so using the
    // generic API here can reject a perfectly legal measured position merely
    // because a noisy velocity estimate exceeds the URDF velocity limit.
    if (!positionsSatisfyBounds(state, bounds_tolerance_rad, &error))
      return false;
    return true;
  }

  struct ExactContactMesh
  {
    const moveit::core::LinkModel* link{nullptr};
    shapes::ShapeConstPtr shape;
    collision_detection::FCLGeometryConstPtr geometry;
  };

  ExactContactMesh loadExactContactMesh(const std::string& name) const
  {
    ExactContactMesh mesh;
    mesh.link = model_->getLinkModel(name);
    if (!mesh.link || mesh.link->getVisualMeshFilename().empty())
      throw std::runtime_error("missing original contact mesh: " + name);
    mesh.shape.reset(shapes::createMeshFromResource(
        mesh.link->getVisualMeshFilename(), mesh.link->getVisualMeshScale()));
    if (!mesh.shape)
      throw std::runtime_error("cannot load original contact mesh: " + name);
    mesh.geometry = collision_detection::createCollisionGeometry(mesh.shape, mesh.link, 0);
    if (!mesh.geometry)
      throw std::runtime_error("cannot construct original contact geometry: " + name);
    mesh.geometry->collision_geometry_->computeLocalAABB();
    return mesh;
  }

  void configureExactPalmContacts()
  {
    proxy_self_acm_.reset(new collision_detection::AllowedCollisionMatrix(*strict_acm_));
    if (!exact_abb_palm_) return;  // This hand uses its URDF collision shapes directly.
    exact_palm_ = loadExactContactMesh("handbase_link");
    for (const std::string name : {"f1link2", "f1link3", "f2link1", "f2link2", "f3link2", "f3link3"})
    {
      collision_detection::AllowedCollision::Type type;
      if (strict_acm_->getEntry("handbase_link", name, type) &&
          type == collision_detection::AllowedCollision::ALWAYS) continue;
      exact_palm_fingers_.push_back(loadExactContactMesh(name));
      // Replace this proxy check with the original-mesh test below. These
      // pairs are not exempted from measured or swept collision protection.
      proxy_self_acm_->setEntry("handbase_link", name, true);
    }
  }

  bool collisionFree(moveit::core::RobotState& state,
                     collision_detection::CollisionResult& result) const
  {
    collision_detection::CollisionRequest request;
    request.contacts = true;
    request.max_contacts = 1;
    request.max_contacts_per_pair = 1;
    const auto proxy_began = ros::WallTime::now();
    scene_->checkSelfCollision(request, result, state, *proxy_self_acm_);
    proxy_collision_total_ms_ += (ros::WallTime::now() - proxy_began).toSec() * 1000.0;
    if (result.collision) return false;
    if (!exact_abb_palm_) return true;
    // Arm-only changes cannot alter any palm/finger contact. Reuse only an
    // EXACT same eight-angle configuration; no rounding or angle tolerance.
    // Other arm/hand collision pairs were still checked above on every call.
    const std::array<double, 8> hand_angles = {{
        state.getVariablePosition("f1j1"), state.getVariablePosition("f3j1"),
        state.getVariablePosition("f1j2"), state.getVariablePosition("f1j3"),
        state.getVariablePosition("f2j1"), state.getVariablePosition("f2j2"),
        state.getVariablePosition("f3j2"), state.getVariablePosition("f3j3")}};
    {
      std::lock_guard<std::mutex> lock(exact_palm_cache_mutex_);
      if (std::find(exact_palm_safe_angles_.begin(), exact_palm_safe_angles_.end(),
                    hand_angles) != exact_palm_safe_angles_.end()) return true;
    }
    // A coarse palm grid caused two permanent stops at configurations where
    // the original surfaces were still separated. Original-mesh AABBs are a
    // cheap conservative broad phase; testing them independently of the proxy
    // also avoids missing a true contact where vertex rounding shrinks it.
    const auto palm_transform = state.getGlobalLinkTransform(exact_palm_.link) *
        exact_palm_.link->getVisualMeshOrigin();
    const fcl::Transform3d identity = fcl::Transform3d::Identity();
    const auto& palm_bounds = exact_palm_.geometry->collision_geometry_->aabb_local;
    for (const auto& finger : exact_palm_fingers_)
    {
      // Work in the palm frame and rotate the local box's actual extents.
      // FCL's default rotated-object box uses a bounding sphere, causing
      // unnecessary original-mesh queries during ordinary wrist rotation.
      const fcl::Transform3d transform = palm_transform.inverse() *
          state.getGlobalLinkTransform(finger.link) * finger.link->getVisualMeshOrigin();
      const auto& local = finger.geometry->collision_geometry_->aabb_local;
      const Eigen::Vector3d center = transform * local.center();
      const Eigen::Vector3d half = transform.linear().cwiseAbs() *
          ((local.max_ - local.min_) * 0.5);
      if (!palm_bounds.overlap(fcl::AABBd(center - half, center + half))) continue;
      fcl::CollisionResultd precise;
      const auto exact_began = ros::WallTime::now();
      fcl::collide(exact_palm_.geometry->collision_geometry_.get(), identity,
                   finger.geometry->collision_geometry_.get(), transform,
                   fcl::CollisionRequestd(1, true), precise);
      exact_palm_total_ms_ += (ros::WallTime::now() - exact_began).toSec() * 1000.0;
      if (!precise.isCollision()) continue;
      const auto& hit = precise.getContact(0);
      collision_detection::Contact contact;
      contact.body_name_1 = exact_palm_.link->getName();
      contact.body_name_2 = finger.link->getName();
      contact.body_type_1 = contact.body_type_2 = collision_detection::BodyType::ROBOT_LINK;
      contact.pos = palm_transform * hit.pos;
      contact.normal = palm_transform.linear() * hit.normal;
      contact.depth = hit.penetration_depth;
      result.collision = true;
      result.contact_count = 1;
      result.contacts[std::minmax(contact.body_name_1, contact.body_name_2)].push_back(contact);
      return false;
    }
    {
      std::lock_guard<std::mutex> lock(exact_palm_cache_mutex_);
      exact_palm_safe_angles_.push_front(hand_angles);
      if (exact_palm_safe_angles_.size() > 32) exact_palm_safe_angles_.pop_back();
    }
    return true;
  }

  std::string stateText(const moveit::core::RobotState& state) const
  {
    std::ostringstream stream;
    stream << "q=[";
    for (std::size_t index = 0; index < required_joint_names_.size(); ++index)
    {
      if (index)
        stream << ",";
      stream << required_joint_names_[index] << "="
             << state.getVariablePosition(required_joint_names_[index]);
    }
    stream << "]:qd=[";
    for (std::size_t index = 0; index < required_joint_names_.size(); ++index)
    {
      if (index)
        stream << ",";
      stream << required_joint_names_[index] << "="
             << (state.hasVelocities() ?
                    state.getVariableVelocity(required_joint_names_[index]) :
                    0.0);
    }
    stream << "]";
    return stream.str();
  }

  void latchFault(const std::string& reason)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!fault_latched_)
    {
      fault_latched_ = true;
      fault_reason_ = reason;
      // Stop both controllers here, even if no further camera packet arrives.
      publishZeroVelocity();
      publishCommandStatus(false, reason);
      publishStatus(false, reason);
      if (constrained_velocity_projection_ && have_complete_state_)
        publishHandHold(*latest_state_, true);
      std_msgs::Bool stop;
      stop.data = true;
      emergency_stop_publisher_.publish(stop);
      ROS_ERROR_STREAM("FULL-ROBOT SAFETY FAULT LATCHED: " << reason);
    }
  }

  void publishZeroVelocity()
  {
    std_msgs::Float64MultiArray zero;
    zero.data.assign(arm_joint_names_.size(), 0.0);
    zero.data.push_back(0.0);  // private safe-command contract: expired now
    safe_velocity_publisher_.publish(zero);
  }

  void publishCommandStatus(bool safe, const std::string& detail)
  {
    std_msgs::Bool status;
    status.data = safe;
    command_safe_publisher_.publish(status);
    std_msgs::String diagnostic;
    diagnostic.data = detail;
    command_diagnostic_publisher_.publish(diagnostic);
  }

  std::set<std::pair<std::string, std::string>> housing_sweeps_;
  double housing_sweep_margin_ = 0.;

  double selfClearanceMargin(const std::string& first, const std::string& second) const
  {
    if (housing_sweeps_.count(std::minmax(first, second))) return housing_sweep_margin_;
    for (const auto& pair : model_->getSRDF()->getDisabledCollisionPairs())
      if (pair.reason_ == "StructuralAdjacent" &&
          ((pair.link1_ == first && pair.link2_ == second) ||
           (pair.link2_ == first && pair.link1_ == second))) return 0.001;
    return kApproachMargin;
  }

  // Broad phase for margin queries. A box containing a URDF shape cannot
  // be farther from another such box than the shapes themselves.
  using Gaps = std::map<std::pair<std::string, std::string>, double>;
  struct Body
  {
    const moveit::core::LinkModel* link;
    std::size_t index;
    collision_detection::FCLGeometryConstPtr shape;
  };
  std::vector<Body> bodies_;
  std::vector<std::pair<std::size_t, std::size_t>> margin_pairs_;
  void prepareMarginPairs()
  {
    // A relieving hand waypoint can differ from the IK request. Include
    // configured housings in the existing swept check of the final motion.
    if (private_nh_.hasParam("moving_housings") || private_nh_.hasParam("base_housings"))
    {
      std::vector<std::string> moving, bases;
      if (!private_nh_.getParam("housing_sweep_margin_m", housing_sweep_margin_) ||
          !(housing_sweep_margin_ > 0. && housing_sweep_margin_ <= kApproachMargin) ||
          !private_nh_.getParam("moving_housings", moving) || moving.empty() ||
          !private_nh_.getParam("base_housings", bases) || bases.empty())
        throw std::runtime_error("Missing hand housing clearance group");
      for (const auto& a : moving)
        for (const auto& b : bases)
        {
          if (a == b || !model_->hasLinkModel(a) || !model_->hasLinkModel(b) ||
              model_->getLinkModel(a)->getShapes().empty() || model_->getLinkModel(b)->getShapes().empty())
            throw std::runtime_error("Invalid hand housing pair: " + a + " " + b);
          // Keep every existing margin. Only add the hand model's
          // clearance to pairs previously omitted from distance sweeps.
          collision_detection::AllowedCollision::Type type;
          if (swept_margin_acm_->getEntry(a, b, type) && type == collision_detection::AllowedCollision::ALWAYS)
          {
            housing_sweeps_.insert(std::minmax(a, b));
            swept_margin_acm_->setEntry(a, b, false);
          }
        }
    }
    for (const auto* link : model_->getLinkModelsWithCollisionGeometry())
      for (std::size_t i = 0; i < link->getShapes().size(); ++i)
      {
        auto geometry = collision_detection::createCollisionGeometry(link->getShapes()[i], link, i);
        if (!geometry) throw std::runtime_error("Missing collision geometry: " + link->getName());
        for (std::size_t j = 0; j < bodies_.size(); ++j)
        {
          const auto* other = bodies_[j].link;
          collision_detection::AllowedCollision::Type type;
          if (other == link || (swept_margin_acm_->getEntry(link->getName(), other->getName(), type) &&
                                type == collision_detection::AllowedCollision::ALWAYS)) continue;
          margin_pairs_.emplace_back(j, bodies_.size());
        }
        bodies_.push_back({link, i, geometry});
      }
  }

  Gaps currentGaps(const moveit::core::RobotState& state) const
  {
    Gaps gaps;
    std::vector<const moveit::core::AttachedBody*> attached;
    state.getAttachedBodies(attached);
    const auto& env = scene_->getCollisionEnv();
    const auto& padding = env->getLinkPadding();
    const auto& scales = env->getLinkScale();
    if (bodies_.empty() || !attached.empty() ||
        std::any_of(padding.begin(), padding.end(), [](const auto& p) { return p.second != 0.; }) ||
        std::any_of(scales.begin(), scales.end(), [](const auto& p) { return p.second != 1.; }))
    {
      // Only original rigid URDF shapes have cached local boxes.
      collision_detection::DistanceRequest request;
      request.group_name = arm_group_;
      request.enableGroup(model_);
      request.acm = swept_margin_acm_.get();
      request.type = collision_detection::DistanceRequestType::SINGLE;
      request.distance_threshold = kApproachMargin;
      collision_detection::DistanceResult result;
      env->distanceSelf(request, result, state);
      for (const auto& pair : result.distances)
        for (const auto& hit : pair.second)
          gaps[std::minmax(hit.link_names[0], hit.link_names[1])] = hit.distance;
      return gaps;
    }
    // The cap prunes distant BVH branches. Only distances inside the
    // configured margin are needed. Keep an extra micrometre for roundoff.
    const double cap = kApproachMargin + 1.e-6;
    std::vector<fcl::AABBd> boxes;
    boxes.reserve(bodies_.size());
    for (const auto& part : bodies_)
    {
      const auto& tf = state.getCollisionBodyTransform(part.link, part.index);
      const auto& local = part.shape->collision_geometry_->aabb_local;
      const Eigen::Vector3d center = tf * local.center();
      const Eigen::Vector3d half = tf.linear().cwiseAbs() * ((local.max_ - local.min_) * 0.5) +
                                   Eigen::Vector3d::Constant(0.5 * cap);
      boxes.emplace_back(center - half, center + half);
    }
    for (const auto& pair : margin_pairs_)
    {
      if (!boxes[pair.first].overlap(boxes[pair.second])) continue;
      const auto& a = bodies_[pair.first];
      const auto& b = bodies_[pair.second];
      fcl::DistanceResultd result;
      result.min_distance = cap;
      const double d = fcl::distance(a.shape->collision_geometry_.get(), state.getCollisionBodyTransform(a.link, a.index),
                                     b.shape->collision_geometry_.get(), state.getCollisionBodyTransform(b.link, b.index),
                                     fcl::DistanceRequestd(), result);
      if (d >= kApproachMargin && std::isfinite(d)) continue;
      const auto key = std::minmax(a.link->getName(), b.link->getName());
      const double distance = std::isfinite(d) ? d : -1.;
      const auto inserted = gaps.emplace(key, distance);
      if (!inserted.second) inserted.first->second = std::min(inserted.first->second, distance);
    }
    return gaps;
  }

  bool predictedVelocityIsSafe(const std::vector<double>& velocity,
                               moveit::core::RobotState& start,
                               const std::map<std::string, double>& hand_reference,
                               const std::map<std::string, double>& arm_reference,
                               std::string& reason, bool check_world = true,
                               const std::map<std::string, double>* requested_hand_effort = nullptr,
                               double hand_duration = 0.) const
  {
    // The local QP damper preserves clearance only to first order. A curved
    // wrist motion could pass its tangent inequality and the old binary-only
    // sweep, consuming the whole 5 mm before the next update could brake.
    // Apply the SAME pair margins over the actual bounded reference path.
    // A robot already inside a margin may still escape without first having
    // to clear it in one step. This is not an exemption from binary checks.
    Gaps starting_gaps;
    if (constrained_velocity_projection_)
    {
      const auto retain_existing_gap = [&](const moveit::core::RobotState& snapshot) {
        for (const auto& gap : currentGaps(snapshot))
        {
          if (gap.second < 0.) continue;
          auto old = starting_gaps.emplace(gap);
          if (!old.second) old.first->second = std::min(old.first->second, gap.second);
        }
      };
      retain_existing_gap(start);
      // The already-issued reference can lie a few micrometres inside the
      // nominal margin while the measured robot is outside it. Even zero
      // new velocity then crosses the nominal line. Compare an escape with
      // BOTH existing states, not a fictitious reference with no lead.
      // The QP retains the 5 mm approach bound; binary swept checks remain.
      auto held_reference = start;
      for (const auto& reference : arm_reference)
        held_reference.setVariablePosition(reference.first, reference.second);
      preserveMeasuredHandDeflection(start, held_reference);
      held_reference.update();
      retain_existing_gap(held_reference);
    }
    // An incidental fingertip contact must not make every retreat impossible.
    // Compare contact depth along the actual bounded reference prediction;
    // merely remaining in contact for the first part of a retreat is not a
    // reason to reject it. Never permit a new pair or a deeper existing pair.
    std::map<std::pair<std::string, std::string>, double> starting_contacts;
    if (constrained_velocity_projection_ && check_world)
    {
      const auto contacts = worldContacts(start);
      if (contacts.contact_count >= 200 || (contacts.collision && contacts.contacts.empty()))
      {
        reason = "WORLD_CONTACT_DETAILS_UNAVAILABLE";
        return false;
      }
      for (const auto& pair : contacts.contacts)
      {
        if (!robotWorldContact(pair.first.first, pair.first.second))
        {
          reason = "CURRENT_CONTACT:" + pair.first.first + "," + pair.first.second;
          return false;
        }
        for (const auto& contact : pair.second)
          starting_contacts[pair.first] = std::max(starting_contacts[pair.first], contact.depth);
      }
    }
    // Match the EGM reference integrator. A stopped actuator with an 8 rad/s²
    // acceleration limit can advance only 0.0256 rad in 80 ms, not the 0.35
    // rad implied by instantly applying a new 4.36 rad/s request. Include the
    // existing position lead and both acceleration and reversal/braking.
    double coordinated_ramp_s = 0.0;
    if (constrained_velocity_projection_)
      for (std::size_t i = 0; i < arm_joint_names_.size(); ++i)
      {
        const auto initial = latest_reference_velocity_.find(arm_joint_names_[i]);
        const auto acceleration = reference_acceleration_.find(arm_joint_names_[i]);
        if (initial != latest_reference_velocity_.end() && acceleration != reference_acceleration_.end())
          coordinated_ramp_s = std::max(coordinated_ramp_s,
              std::abs(velocity[i] - initial->second) / acceleration->second);
      }
    const auto reference_travel = [this, coordinated_ramp_s](const std::string& name, double target, double t) {
      const auto initial = latest_reference_velocity_.find(name);
      const auto acceleration = reference_acceleration_.find(name);
      if (initial == latest_reference_velocity_.end() || acceleration == reference_acceleration_.end())
        return target * t;
      const double v0 = initial->second;
      if (constrained_velocity_projection_ && coordinated_ramp_s > 1e-12)
      {
        const double ramp = std::min(t, coordinated_ramp_s);
        return v0 * ramp + 0.5 * (target - v0) * ramp * ramp / coordinated_ramp_s +
               target * (t - ramp);
      }
      const double a = std::copysign(acceleration->second, target - v0);
      const double ramp = std::min(t, std::abs(target - v0) / acceleration->second);
      return v0 * ramp + 0.5 * a * ramp * ramp + target * (t - ramp);
    };
    const auto check_scenario = [this, &start, &reason, &arm_reference, &reference_travel,
                                &starting_gaps,
                                &starting_contacts, check_world, &hand_reference, hand_duration](
        const std::map<std::string, double>& predicted_velocity,
        const std::string& source) -> bool
    {
      double maximum_travel = 0.0, hand_travel = 0.;
      for (const auto& item : predicted_velocity)
      {
        if (hand_duration > 0. && hand_reference.count(item.first))
        {
          hand_travel = std::max(hand_travel,
              std::abs(hand_reference.at(item.first) - start.getVariablePosition(item.first)));
          continue;
        }
        const auto reference = arm_reference.find(item.first);
        const double lead = reference == arm_reference.end() ? 0.0 :
            reference->second - start.getVariablePosition(item.first);
        double speed_bound = std::abs(item.second);
        const auto initial = latest_reference_velocity_.find(item.first);
        const auto acceleration = reference_acceleration_.find(item.first);
        if (initial != latest_reference_velocity_.end() && acceleration != reference_acceleration_.end())
        {
          const double v0 = initial->second;
          const double end = v0 + std::max(-acceleration->second * prediction_horizon_s_,
              std::min(acceleration->second * prediction_horizon_s_, item.second - v0));
          speed_bound = std::max(std::abs(v0), std::abs(end));
        }
        maximum_travel = std::max(maximum_travel,
            std::abs(lead) + speed_bound * prediction_horizon_s_);
      }
      // A position segment may finish before or after the arm horizon.
      // Sweep both up to the first endpoint, then hold that endpoint fixed
      // and check the full remaining motion. Any fresh arm motion is itself
      // checked against the then-current hand state and committed target.
      const double hand_time = hand_duration > 0. ? hand_duration : prediction_horizon_s_;
      const double split = std::min(prediction_horizon_s_, hand_time);
      const double end_time = std::max(prediction_horizon_s_, hand_time);
      const double arm_part = split / prediction_horizon_s_;
      const double hand_part = split / hand_time;
      const std::size_t first_count = std::max<std::size_t>(1, std::ceil(
          std::max(maximum_travel * arm_part, hand_travel * hand_part) / maximum_prediction_step_rad_));
      const std::size_t samples = first_count + static_cast<std::size_t>(std::ceil(
          std::max(maximum_travel * (1.-arm_part), hand_travel * (1.-hand_part)) / maximum_prediction_step_rad_));
      if (samples > static_cast<std::size_t>(maximum_prediction_samples_))
      {
        reason = "PREDICTION_RESOLUTION_LIMIT";
        return false;
      }
      prediction_samples_total_ += samples;
      moveit::core::RobotState candidate(start);
      auto previous_contacts = starting_contacts;
      // The recorded boundary retries repeatedly failed at sample 7/7:
      // checking each rejected prefix first spent most of the 80 ms motion
      // horizon before publishing the eventually safe slower command.
      // In self-only operation, bounds/collision/clearance checks of these
      // fixed states are independent. Reject an unsafe endpoint first, then
      // still check EVERY remaining sample before approving the trajectory.
      // Keep chronological order for world-contact separation, whose depth
      // monotonicity uses previous_contacts. No horizon/margin is relaxed.
      const bool endpoint_first = scene_->getWorld()->getObjectIds().empty() &&
                                  starting_contacts.empty();
      for (std::size_t order = 0; order < samples; ++order)
      {
        const std::size_t sample = endpoint_first ?
            (order == 0 ? samples : order) : order + 1;
        const double elapsed = sample <= first_count ? split * sample / first_count :
            split + (end_time - split) * (sample - first_count) / (samples - first_count);
        const double prediction_time = std::min(elapsed, prediction_horizon_s_);
        candidate = start;
        for (const auto& item : predicted_velocity)
        {
          if (hand_duration > 0. && hand_reference.count(item.first))
          {
            const double from = start.getVariablePosition(item.first);
            candidate.setVariablePosition(item.first, from + std::min(1., elapsed / hand_time) *
                                          (hand_reference.at(item.first) - from));
            continue;
          }
          const auto reference = arm_reference.find(item.first);
          const double lead = reference == arm_reference.end() ? 0.0 :
              reference->second - start.getVariablePosition(item.first);
          candidate.setVariablePosition(
              item.first,
              start.getVariablePosition(item.first) +
                  lead * prediction_time / prediction_horizon_s_ +
                  reference_travel(item.first, item.second, prediction_time));
        }
        preserveMeasuredHandDeflection(start, candidate);
        candidate.update();
        std::string bounds_error;
        if (!positionsSatisfyBounds(candidate, 0.0, &bounds_error,
            constrained_velocity_projection_ && ros::Time::isSimTime() &&
                (recover_simulated_hand_limit_transients_ || simulated_arm_stop_deflection_rad_ > 0.) ? &start : nullptr))
        {
          std::ostringstream stream;
          stream << "PREDICTED_JOINT_LIMIT:" << bounds_error
                 << ":sample=" << sample << "/"
                 << samples << ":source=" << source;
          reason = stream.str();
          return false;
        }
        collision_detection::CollisionResult result;
        if (!collisionFree(candidate, result))
        {
          std::ostringstream stream;
          stream << "PREDICTED_SELF_COLLISION:" << pairText(result)
                 << ":sample=" << sample << "/" << samples
                 << ":source=" << source;
          reason = stream.str();
          return false;
        }
        if (constrained_velocity_projection_)
        {
          for (const auto& gap : currentGaps(candidate))
          {
            double margin = selfClearanceMargin(gap.first.first, gap.first.second);
            const auto initial_gap = starting_gaps.find(gap.first);
            if (initial_gap != starting_gaps.end()) margin = std::min(margin, initial_gap->second);
            if (!std::isfinite(gap.second) || gap.second < margin - 1e-6)
            {
              std::ostringstream detail;
              detail << "PREDICTED_SELF_CLEARANCE:" << gap.first.first << "," << gap.first.second
                     << ":distance=" << gap.second << ":required=" << margin
                     << ":sample=" << sample << "/" << samples;
              reason = detail.str();
              return false;
            }
          }
        }
        if (constrained_velocity_projection_ && check_world)
        {
          const auto world_result = worldContacts(candidate);
          if (world_result.contact_count >= 200 ||
              (world_result.collision && world_result.contacts.empty()))
          {
            reason = "WORLD_CONTACT_DETAILS_UNAVAILABLE";
            return false;
          }
          // A finger already stopped by the object cannot continue through
          // it at its unloaded motor-reference speed. In the recorded pose
          // that extrapolation invented another 0.44 mm of penetration and
          // vetoed an upward arm retreat. Keep the complete commanded-hand
          // check for every NEW pair; assess escape from an existing finger
          // contact using the measured compliant hand carried by the arm.
          for (const auto& pair : world_result.contacts)
          {
            if (starting_contacts.count(pair.first) == 0)
            {
              reason = "PREDICTED_WORLD_COLLISION:" + pair.first.first + "," + pair.first.second;
              return false;
            }
          }
          auto retreat_contacts = world_result;
          if (!starting_contacts.empty())
          {
            auto loaded_hand = candidate;
            for (const auto& name : model_->getVariableNames())
              if (std::find(arm_joint_names_.begin(), arm_joint_names_.end(), name) == arm_joint_names_.end())
                loaded_hand.setVariablePosition(name, start.getVariablePosition(name));
            // Restore passive deflection after independent variables, whose
            // updates can propagate the model's unloaded mimic relation.
            for (const auto* joint : model_->getMimicJointModels())
              for (const auto& name : joint->getVariableNames())
                loaded_hand.setVariablePosition(name, start.getVariablePosition(name));
            loaded_hand.update();
            collision_detection::CollisionResult loaded_self;
            if (!collisionFree(loaded_hand, loaded_self))
            {
              reason = "PREDICTED_SELF_COLLISION:" + pairText(loaded_self);
              return false;
            }
            retreat_contacts = worldContacts(loaded_hand);
            if (retreat_contacts.contact_count >= 200 ||
                (retreat_contacts.collision && retreat_contacts.contacts.empty()))
            {
              reason = "WORLD_CONTACT_DETAILS_UNAVAILABLE";
              return false;
            }
          }
          auto next_contacts = starting_contacts;
          for (auto& pair : next_contacts) pair.second = 0.0;
          for (const auto& pair : retreat_contacts.contacts)
          {
            const auto previous = previous_contacts.find(pair.first);
            double depth = 0.0;
            for (const auto& contact : pair.second) depth = std::max(depth, contact.depth);
            if (previous == previous_contacts.end() || depth > previous->second + 1e-7)
            {
              std::ostringstream detail;
              detail << "PREDICTED_WORLD_COLLISION:" << pair.first.first << "," << pair.first.second
                     << ":depth=" << depth << ":previous="
                     << (previous == previous_contacts.end() ? 0.0 : previous->second)
                     << ":sample=" << sample << "/" << samples;
              reason = detail.str();
              return false;
            }
            next_contacts[pair.first] = depth;
          }
          previous_contacts = next_contacts;
        }
      }
      for (const auto& pair : starting_contacts)
      {
        if (previous_contacts.at(pair.first) > std::max(0.0, pair.second - 1e-6))
        {
          reason = "CONTACT_NOT_SEPARATING:" + pair.first.first + "," + pair.first.second;
          return false;
        }
      }
      return true;
    };

    // Servo already checks its own arm command against its planning scene.
    // This strict ACM adds only the full arm/hand geometry Servo intentionally
    // exempts.  Evaluate one combined future (arm command plus the current
    // hand reference); extrapolating noisy measured finger velocities as
    // separate scenarios caused false joint-limit stops and hundreds of FCL
    // calls in a single 20 ms control period.
    std::map<std::string, double> combined_future;
    for (const std::string& name : required_joint_names_)
      combined_future[name] = 0.0;
    for (std::size_t index = 0; index < arm_joint_names_.size(); ++index)
      combined_future[arm_joint_names_[index]] = velocity[index];
    for (const auto& target : hand_reference)
    {
      const auto& bounds = model_->getVariableBounds(target.first);
      const auto& effort = requested_hand_effort ? *requested_hand_effort : latest_hand_effort_;
      const auto motor = effort.find(target.first);
      // Positive direct torque continues closing until object contact or the
      // existing mechanical limit. The old position target is only metadata
      // in this mode: using it predicted an opening from 80 toward 49 degrees
      // while the motors were still closing. Keep the bounded-rate prediction,
      // but use the actual mode and original travel endpoint.
      const double endpoint = motor != effort.end() && motor->second > 0.0 &&
          bounds.position_bounded_ ? bounds.max_position_ : target.second;
      const double requested_rate =
          (endpoint - start.getVariablePosition(target.first)) /
          prediction_horizon_s_;
      // A contact-preloaded finger cannot reach its empty-hand CLOSE target
      // instantaneously. Predict at its bounded commanded speed, so holding
      // an object does not invent a much more folded hand in the next 80 ms.
      const double maximum_rate = bounds.velocity_bounded_ ?
          bounds.max_velocity_ : std::abs(requested_rate);
      combined_future[target.first] =
          std::max(-maximum_rate, std::min(maximum_rate, requested_rate));
    }

    if (!check_scenario(combined_future, "STRICT_ARM_HAND_FUTURE"))
      return false;
    reason = "SAFE";
    return true;
  }

  void rawVelocityCallback(const std_msgs::Float64MultiArrayConstPtr& message)
  {
    if (use_servo_solver_)
    {
      if (latest_servo_input_)
        processCartesianCommand(latest_servo_input_, &message->data);
      return;
    }
    if (constrained_velocity_projection_) return;
    if (message->data.size() != arm_joint_names_.size())
    {
      publishZeroVelocity();
      publishCommandStatus(false, "MALFORMED_VELOCITY_COMMAND_SIZE");
      ROS_ERROR_STREAM_THROTTLE(
          1.0, "MoveIt velocity gate rejected command with "
          << message->data.size() << " values; expected "
          << arm_joint_names_.size());
      return;
    }
    std::vector<double> velocity(message->data.begin(), message->data.end());
    if (!std::all_of(velocity.begin(), velocity.end(),
                     [](double value) { return std::isfinite(value); }))
    {
      publishZeroVelocity();
      publishCommandStatus(false, "NONFINITE_VELOCITY_COMMAND");
      ROS_ERROR_STREAM_THROTTLE(
          1.0, "MoveIt velocity gate rejected a non-finite command");
      return;
    }

    moveit::core::RobotState start(model_);
    bool ready = false;
    bool hand_motion_active = false;
    double prediction_valid_until_wall_s = 0.0;
    std::map<std::string, double> hand_reference;
    std::map<std::string, double> arm_reference;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const double state_age = have_complete_state_ ?
          (ros::WallTime::now() - latest_state_wall_time_).toSec() :
          std::numeric_limits<double>::infinity();
      ready = have_complete_state_ && !fault_latched_ &&
              state_age <= state_timeout_s_;
      hand_motion_active = hand_motion_active_;
      hand_reference = latest_hand_reference_;
      arm_reference = latest_arm_reference_;
      prediction_valid_until_wall_s = latest_state_wall_time_.toSec() + prediction_horizon_s_;
      if (ready)
        start = *latest_state_;
      last_raw_command_wall_time_ = ros::WallTime::now();
      have_raw_command_ = true;
    }
    if (!ready)
    {
      publishZeroVelocity();
      publishCommandStatus(false, "CURRENT_STATE_UNSAFE_OR_STALE");
      return;
    }
    if (hand_motion_active)
    {
      publishZeroVelocity();
      publishCommandStatus(false, "HAND_MOTION_INTERLOCK_ACTIVE");
      return;
    }

    std::string reason;
    if (enable_swept_command_gate_ && !predictedVelocityIsSafe(
            velocity, start, hand_reference, arm_reference, reason))
    {
      publishZeroVelocity();
      publishCommandStatus(false, reason);
      ROS_WARN_STREAM_THROTTLE(
          0.5, "MoveIt/FCL blocked predicted arm command: " << reason
          << "; " << stateText(start));
      return;
    }
    std_msgs::Float64MultiArray safe = *message;
    // Computation and ROS delivery consume this horizon; receipt must not
    // restart its clock. The EGM integrator independently stops at expiry,
    // including when this checker is busy and cannot publish a fresh Bool.
    if (ros::WallTime::now().toSec() >= prediction_valid_until_wall_s)
    {
      publishZeroVelocity();
      publishCommandStatus(false, "PREDICTION_EXPIRED_BEFORE_PUBLICATION");
      return;
    }
    safe.data.push_back(prediction_valid_until_wall_s);
    safe_velocity_publisher_.publish(safe);
    publishCommandStatus(true, "SAFE");
  }

  bool decodeHandCommand(const trajectory_msgs::JointTrajectoryConstPtr& message,
                         std::map<std::string, double>& accepted) const
  {
    if (message->points.empty())
    {
      ROS_ERROR_STREAM_THROTTLE(
          1.0, "Collision guard rejected empty hand trajectory");
      return false;
    }
    const trajectory_msgs::JointTrajectoryPoint& point =
        message->points.back();
    if (point.positions.size() != message->joint_names.size())
    {
      ROS_ERROR_STREAM_THROTTLE(
          1.0, "Collision guard rejected malformed hand trajectory");
      return false;
    }
    std::map<std::string, double> values;
    for (std::size_t index = 0; index < message->joint_names.size(); ++index)
    {
      if (!values.emplace(
              message->joint_names[index], point.positions[index]).second ||
          !std::isfinite(point.positions[index]))
      {
        ROS_ERROR_STREAM_THROTTLE(
            1.0, "Collision guard rejected invalid hand trajectory value");
        return false;
      }
    }
    for (const std::string& name : hand_reference_joint_names_)
    {
      const auto value = values.find(name);
      if (value == values.end())
      {
        ROS_ERROR_STREAM_THROTTLE(
            1.0, "Collision guard rejected incomplete hand trajectory");
        return false;
      }
      const moveit::core::JointModel* joint = model_->getJointOfVariable(name);
      if (!joint->satisfiesPositionBounds(&value->second, 0.0))
      {
        ROS_ERROR_STREAM_THROTTLE(
            1.0, "Collision guard rejected out-of-bounds hand trajectory");
        return false;
      }
      accepted[name] = value->second;
    }
    return true;
  }

  bool decodeHandEffort(const trajectory_msgs::JointTrajectoryConstPtr& message,
                        std::map<std::string, double>& accepted) const
  {
    accepted.clear();
    const auto& effort = message->points.back().effort;
    if (effort.empty()) return true;  // Position/open mode.
    if (effort.size() != message->joint_names.size()) return false;
    for (std::size_t i = 0; i < effort.size(); ++i)
    {
      if (!std::isfinite(effort[i]) || effort[i] < 0.0) return false;
      accepted[message->joint_names[i]] = effort[i];
    }
    return true;
  }

  void handCommandCallback(const ros::MessageEvent<const trajectory_msgs::JointTrajectory>& event)
  {
    // This node commits its checked target before publishing. Re-reading an
    // older message from our own publisher could roll that reference back
    // while the physical hand has already received the newer target.
    if (constrained_velocity_projection_ && event.getPublisherName() == ros::this_node::getName()) return;
    const auto& message = event.getMessage();
    std::map<std::string, double> accepted;
    if (!decodeHandCommand(message, accepted)) return;
    std::map<std::string, double> effort;
    if (!decodeHandEffort(message, effort)) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      latest_hand_reference_ = accepted;
      latest_hand_effort_ = effort;
    }
  }

  bool linkMovesWithHand(const std::string& name) const
  {
    if (!model_->hasLinkModel(name)) return false;
    const auto* link = model_->getLinkModel(name);
    while (link)
    {
      const auto* joint = link->getParentJointModel();
      if (joint && std::find(hand_reference_joint_names_.begin(),
            hand_reference_joint_names_.end(), joint->getName()) != hand_reference_joint_names_.end())
        return true;
      link = link->getParentLinkModel();
    }
    return false;
  }

  std::map<std::string, double> measuredHandReference(const moveit::core::RobotState& state) const
  {
    std::map<std::string, double> target;
    for (const auto& name : hand_reference_joint_names_)
    {
      const auto& bound = model_->getVariableBounds(name);
      target[name] = std::max(bound.min_position_,
          std::min(bound.max_position_, state.getVariablePosition(name)));
    }
    return target;
  }

  bool handMotionNeedsBrake(moveit::core::RobotState& state,
                            const std::map<std::string, double>& hand_reference,
                            const std::map<std::string, double>& arm_reference) const
  {
    // Preserve an existing grasp preload when only the ARM direction is
    // unsafe. Change the finger target only if continuing it is unsafe even
    // with the arm stopping, and freezing the fingers resolves that hazard.
    const std::vector<double> stop_arm(arm_joint_names_.size(), 0.0);
    std::string reason;
    if (predictedVelocityIsSafe(stop_arm, state, hand_reference, arm_reference, reason, true))
      return false;
    return predictedVelocityIsSafe(stop_arm, state, measuredHandReference(state),
                                    arm_reference, reason, true);
  }

  // Only the control thread calls this after a failed path check. The
  // sweep and the independent brake test may span several encoder cycles.
  // Replaying their starting pose as a 4 ms hold would reverse moving
  // joints. Consume and validate pending feedback before choosing the
  // hold position. Fault and timeout handlers retain their own stop path.
  bool brakeHandAtFeedback()
  {
    refreshRobotFeedback();
    if (fault_latched_ || !have_complete_state_)
    {
      publishZeroVelocity();
      publishCommandStatus(false, fault_latched_ ? fault_reason_ : transient_state_reason_);
      return false;
    }
    publishHandHold(*latest_state_, true);
    return true;
  }

  void publishHandHold(const moveit::core::RobotState& state, bool reanchor = false)
  {
    if (!hand_safety_holding_ || reanchor)
    {
      frozen_hand_safety_target_ = measuredHandReference(state);
      hand_safety_holding_ = true;
    }
    trajectory_msgs::JointTrajectory hold;
    hold.header.stamp = ros::Time(0);  // start on receipt, never as an expired segment
    hold.joint_names = hand_reference_joint_names_;
    trajectory_msgs::JointTrajectoryPoint point;
    for (const auto& name : hold.joint_names) point.positions.push_back(frozen_hand_safety_target_.at(name));
    // An arm stop or stale camera observation must not unload a held object.
    // Preserve the accepted motor mode/torque as well as the position target.
    if (!latest_hand_effort_.empty())
      for (const auto& name : hold.joint_names) point.effort.push_back(latest_hand_effort_.at(name));
    // Replace the old motor trajectory immediately; a slow interpolation
    // from its old OPEN target would keep opening while nominally holding.
    point.time_from_start = ros::Duration(0.004);
    hold.points.push_back(point);
    latest_hand_reference_ = frozen_hand_safety_target_;
    checked_hand_publisher_.publish(hold);
  }

  struct PalmCheck
  {
    std::unique_ptr<collision_detection::AllowedCollisionMatrix> palm_links;
    std::vector<std::string> joints;
  };
  std::map<std::string, PalmCheck> palm_checks_;
  std::map<std::string, std::string> digit_for_link_;
  std::unique_ptr<collision_detection::AllowedCollisionMatrix> grasp_acm_;
  double grasp_overlap_m_{ 0. };

  // Check only inter-digit contacts explicitly identified for grasping.
  // The other self-collision pairs remain subject to the strict stop.
  Gaps graspDepths(moveit::core::RobotState& probe) const
  {
    collision_detection::CollisionRequest request;
    request.contacts = true;
    request.max_contacts = 2048;
    request.max_contacts_per_pair = 32;
    collision_detection::CollisionResult result;
    scene_->checkSelfCollision(request, result, probe, *grasp_acm_);
    Gaps depths;
    if (result.contact_count >= request.max_contacts || (result.collision && result.contacts.empty()))
      depths[{"", ""}] = std::numeric_limits<double>::infinity();
    for (const auto& pair : result.contacts)
      for (const auto& hit : pair.second)
        depths[pair.first] = std::isfinite(hit.depth) ?
            std::max(depths[pair.first], std::abs(hit.depth)) : std::numeric_limits<double>::infinity();
    return depths;
  }

  // Owned by the hand command callback. A new waypoint can replace a
  // relief move before the two physical links have actually separated.
  Gaps::key_type relief_pair_;

  double graspSeparation(const moveit::core::RobotState& pose, const Gaps::key_type& pair) const
  {
    collision_detection::AllowedCollisionMatrix only_pair(model_->getLinkModelNames(), true);
    only_pair.setEntry(pair.first, pair.second, false);
    collision_detection::DistanceRequest query;
    query.acm = &only_pair;
    collision_detection::DistanceResult result;
    scene_->getCollisionEnv()->distanceSelf(query, result, pose);
    return result.minimum_distance.distance;
  }

  // If the requested endpoint really separates the obstructing links,
  // try a single bounded step out of a crossing. Keep thumb components
  // relieving the contact; substitute motion toward the configured open
  // hand only on axes where it reduces this same pair's penetration.
  bool yieldThumb(moveit::core::RobotState& impact, const Gaps::key_type& pair,
                  const std::map<std::string, double>& requested,
                  const std::map<std::string, double>& measured,
                  std::map<std::string, double>& waypoint, double duration, double travel) const
  {
    auto goal = impact;
    for (const auto& item : requested) goal.setVariablePosition(item.first, item.second);
    goal.update();
    const double gap = graspSeparation(goal, pair);
    // A positive inter-digit aperture can be smaller than the palm
    // clearance. Keep the contact band itself out of the yield logic.
    if (!(gap > grasp_overlap_m_ && gap < std::numeric_limits<double>::max())) return false;

    const auto depth = [&]() {
      impact.update();
      const auto depths = graspDepths(impact);
      if (depths.count({"", ""})) return std::numeric_limits<double>::infinity();
      return depths.count(pair) ? depths.at(pair) : 0.;
    };
    const double before = depth();
    if (!std::isfinite(before) || before <= 0.) return false;
    bool moved = false;
    for (const auto& name : palm_checks_.at(thumb_tip_).joints)
    {
      const auto& bounds = model_->getVariableBounds(name);
      const double from = measured.at(name), at_hit = impact.getVariablePosition(name);
      const auto relieves = [&](double delta) {
        const double probe = at_hit + std::max(-maximum_prediction_step_rad_,
                                              std::min(maximum_prediction_step_rad_, delta));
        impact.setVariablePosition(name, std::max(bounds.min_position_, std::min(bounds.max_position_, probe)));
        const bool better = depth() < before;
        impact.setVariablePosition(name, at_hit);
        return better;
      };
      if (!relieves(waypoint.at(name)-from))
      {
        const auto index = std::find(hand_reference_joint_names_.begin(), hand_reference_joint_names_.end(), name)
                           - hand_reference_joint_names_.begin();
        // Only a local displacement was tested above. Do not extrapolate
        // a substituted open-hand axis across an entire slow grasp segment
        // while the other axes are still at the loaded pose.
        const double limit = std::min({travel, maximum_prediction_step_rad_,
                                       0.5 * duration * bounds.max_velocity_});
        const double open = std::max(-limit, std::min(limit, initial_hand_reference_.at(index)-from));
        waypoint[name] = from + (relieves(open) ? open : 0.);
      }
      moved |= waypoint.at(name) != from;
    }
    return moved;
  }

  // Limit the actual position waypoint, not just the prediction. An unchecked
  // tail of a long segment must never continue after a camera dropout.
  std::string limitHandStep(const moveit::core::RobotState& start,
                            std::map<std::string, double>& target, double& duration)
  {
    const auto measured = measuredHandReference(start);
    const auto requested = target;
    double largest_delta = 0., fastest = 0.;
    for (const auto& item : target)
    {
      largest_delta = std::max(largest_delta, std::abs(item.second - measured.at(item.first)));
      const auto& bounds = model_->getVariableBounds(item.first);
      if (bounds.velocity_bounded_)
      {
        fastest = std::max(fastest, bounds.max_velocity_);
        // The reference already reserves a quarter of the rated velocity.
        // Feedback also includes travel in flight. Only credit speed already
        // measured toward this target, never on startup or reversal. Bound
        // each member of a coupled group by its own physical velocity.
        const double delta = item.second - measured.at(item.first);
        const double rate = start.hasVelocities() ? start.getVariableVelocity(item.first) : 0.;
        const double progress = delta*rate > 0. ? std::abs(rate) : 0.;
        const double allowed = std::min(bounds.max_velocity_, .75*bounds.max_velocity_ + progress);
        duration = std::max(duration, std::abs(delta) / allowed);
      }
    }
    // Preserve slow ramps, but do not commit more travel in one segment
    // than the fastest digit could perform within the arm check horizon.
    const double fraction = std::min({1., state_timeout_s_ / duration,
        fastest * prediction_horizon_s_ / std::max(largest_delta, 1.e-12)});
    duration *= fraction;
    for (auto& item : target)
      item.second = measured.at(item.first) + fraction * (item.second - measured.at(item.first));

    // A yielding finger can be closer to the palm in each observation.
    // Do not ratchet its safety boundary inward with every loaded sample.
    const auto& anchor = latest_hand_reference_;
    // Shorten only an approaching digit. All other joint targets retain
    // their original coordinated motion. The full sweep below still checks
    // the resulting path, including all intermediate samples and other links.
    // These checks concern only relative hand geometry. Use a common arm
    // transform to keep roundoff at the contact boundary independent of yaw.
    moveit::core::RobotState probe(model_);
    probe.setToDefaultValues();
    std::set<std::string> limited;
    for (const auto& check : palm_checks_)
    {
      const auto& digit = check.second;
      const double margin = selfClearanceMargin(palm_link_, check.first);
      collision_detection::DistanceRequest request;
      request.acm = digit.palm_links.get();
      request.distance_threshold = margin;
      const auto gap = [&]() {
        probe.update();
        collision_detection::DistanceResult result;
        scene_->getCollisionEnv()->distanceSelf(request, result, probe);
        return result.minimum_distance.distance;
      };
      for (const auto& name : digit.joints) probe.setVariablePosition(name, target.at(name));
      const double end = gap();
      if (end >= margin) continue;

      // A single scale on all axes can freeze even a separating motion at
      // the boundary. Retain axes whose removal would reduce clearance.
      // Recheck the combination because these rotations are not additive.
      auto base = anchor;
      for (const auto& name : digit.joints)
      {
        probe.setVariablePosition(name, anchor.at(name));
        if (gap() < end) base[name] = target.at(name);
        probe.setVariablePosition(name, target.at(name));
      }
      const auto interpolate = [&](double scale) {
        for (const auto& name : digit.joints)
          probe.setVariablePosition(name, base.at(name) + scale * (target.at(name) - base.at(name)));
      };
      interpolate(0.);
      double floor = margin;
      if (gap() < floor)
      {
        base = anchor;
        interpolate(0.);
        floor = std::min(margin, gap());
        if (end >= floor) continue;
      }
      double lo = 0., hi = 1.;
      for (int i = 0; i < 9; ++i)
      {
        const double mid = (lo + hi) / 2.;
        interpolate(mid);
        if (gap() >= floor) lo = mid;
        else hi = mid;
      }
      interpolate(lo);
      for (const auto& name : digit.joints)
        target[name] = probe.getVariablePosition(name);
      limited.insert(check.first);
    }
    // A finger can pass through another even when the final pose is open.
    // Check the path from measured joints. Preserve a separating move from
    // an already loaded pair. Shorten only the two involved digits at the
    // first pressure boundary, then recheck their new timing with the rest.
    std::set<std::string> affected;
    for (const auto& item : measured) probe.setVariablePosition(item.first, item.second);
    probe.update();
    const auto limit_relief = [&]() {
      // A relief move can reverse one thumb axis while faster,
      // unchanged axes still close against the other finger. Keep the
      // same half-speed reserve on the entire obstructing pair. Scale
      // the checked direction together, preserving the tendon split.
      const std::set<std::string> tips{digit_for_link_.at(relief_pair_.first),
                                       digit_for_link_.at(relief_pair_.second)};
      double scale = 1.;
      for (const auto& tip : tips)
        for (const auto& name : palm_checks_.at(tip).joints)
        {
          const auto& bounds = model_->getVariableBounds(name);
          const double distance = std::abs(target.at(name) - measured.at(name));
          if (bounds.velocity_bounded_ && distance > 0.)
            scale = std::min(scale, 0.5 * duration * bounds.max_velocity_ / distance);
        }
      if (scale < 1.)
        for (const auto& tip : tips)
          for (const auto& name : palm_checks_.at(tip).joints)
            target[name] = measured.at(name) + scale * (target.at(name) - measured.at(name));
    };
    if (!relief_pair_.first.empty())
    {
      if (graspSeparation(probe, relief_pair_) >= kApproachMargin)
        relief_pair_ = {};
      else
        limit_relief();
    }
    const auto loaded = graspDepths(probe);
    if (loaded.count({"", ""}))
    {
      target = measured;
      return "HAND_GRASP_HOLD";
    }
    std::pair<std::string, std::string> obstruction;
    const auto pressure = [&](double fraction, std::set<std::string>* blocked) {
      for (const auto& item : target)
      {
        const double from = measured.at(item.first);
        probe.setVariablePosition(item.first, from + fraction * (item.second - from));
      }
      probe.update();
      bool hit = false;
      for (const auto& pair : graspDepths(probe))
      {
        const auto before = loaded.find(pair.first);
        if (before != loaded.end() && std::isfinite(before->second) &&
            pair.second <= before->second + 1.e-7) continue;
        hit = true;
        if (!blocked) break;
        if (pair.first.first.empty() || !std::isfinite(pair.second)) return true;
        if (pair.first.first == thumb_tip_ || pair.first.second == thumb_tip_)
          obstruction = pair.first;
        blocked->insert(digit_for_link_.at(pair.first.first));
        blocked->insert(digit_for_link_.at(pair.first.second));
      }
      return hit;
    };
    bool yielding = false;
    for (std::size_t pass = 0; ; ++pass)
    {
      double travel = 0.;
      for (const auto& item : target)
        travel = std::max(travel, std::abs(item.second - measured.at(item.first)));
      const int count = std::max(1, static_cast<int>(std::ceil(travel / maximum_prediction_step_rad_)));
      std::set<std::string> blocked;
      obstruction = {};
      int k = 1;
      for (; k <= count; ++k)
        if (pressure(static_cast<double>(k) / count, &blocked)) break;
      if (k > count) break;
      if (blocked.empty() || pass >= palm_checks_.size() + yielding)
      {
        target = measured;
        return "HAND_GRASP_HOLD";
      }
      if (!yielding && !obstruction.first.empty() && !limited.count(thumb_tip_))
      {
        const auto old = target;
        if (yieldThumb(probe, obstruction, requested, measured, target, duration, travel) &&
            !pressure(static_cast<double>(k) / count, nullptr))
        {
          relief_pair_ = obstruction;
          limit_relief();
          // Repeat the entire pressure sweep, then the arm, palm and
          // scene checks before publishing this one replacement waypoint.
          yielding = true;
          continue;
        }
        target = old;
      }
      double lo = static_cast<double>(k-1) / count, hi = static_cast<double>(k) / count;
      for (int i = 0; i < 6; ++i)
      {
        const double mid = (lo + hi) / 2.;
        if (pressure(mid, nullptr)) hi = mid;
        else lo = mid;
      }
      for (const auto& tip : blocked)
        for (const auto& name : palm_checks_.at(tip).joints)
          target[name] = measured.at(name) + lo * (target.at(name) - measured.at(name));
      affected.insert(blocked.begin(), blocked.end());
      limited.insert(blocked.begin(), blocked.end());
    }
    std::string result;
    for (const auto& tip : limited)
      result += (result.empty() ? (affected.empty() ? "HAND_PALM_LIMIT:" : "HAND_GRASP_LIMIT:") : ",") + tip;
    return result.empty() && yielding ? "HAND_GRASP_YIELD:" + thumb_tip_ : result;
  }

  void requestedHandCommandCallback(const trajectory_msgs::JointTrajectoryConstPtr& message)
  {
    std::map<std::string, double> target;
    refreshRobotFeedback();
    const bool valid = message->points.size() == 1 && decodeHandCommand(message, target);
    double duration = valid ? message->points.front().time_from_start.toSec() : 0.;
    const double age = message->header.stamp.isZero() ? 0. :
        (ros::Time::now() - message->header.stamp).toSec();
    if (!valid || message->header.stamp.isZero() || duration <= 0. || age < -0.02 ||
        age > command_timeout_s_ || message->joint_names.size() != target.size() ||
        !message->points.front().effort.empty() || !message->points.front().velocities.empty() ||
        !message->points.front().accelerations.empty())
    {
      if (have_complete_state_ && !fault_latched_) publishHandHold(*latest_state_);
      std_msgs::String status;
      status.data = "HAND_COMMAND_INVALID_OR_EXPIRED";
      hand_safety_diagnostic_publisher_.publish(status);
      return;
    }
    std::map<std::string, double> effort;
    if (!decodeHandEffort(message, effort)) return;
    const bool was_gripping = std::any_of(latest_hand_effort_.begin(), latest_hand_effort_.end(),
        [](const auto& item) { return item.second > 0.0; });
    const bool requests_grip = std::any_of(effort.begin(), effort.end(),
        [](const auto& item) { return item.second > 0.0; });
    if (was_gripping && !requests_grip)
    {
      // Explicit release unloads all three motors immediately, even if the
      // opening path must wait for arm feedback/self-collision clearance.
      latest_hand_effort_.clear();
      for (const auto& name : hand_reference_joint_names_) latest_hand_effort_[name] = 0.0;
      if (have_complete_state_)
        publishHandHold(*latest_state_, true);
      else
      {
        auto unload = *message;
        unload.points.front().effort.assign(unload.joint_names.size(), 0.0);
        checked_hand_publisher_.publish(unload);
      }
    }
    std::string reason;
    const bool ready = have_complete_state_ && have_scene_snapshot_ && !fault_latched_ &&
        (ros::WallTime::now() - latest_state_wall_time_).toSec() <= state_timeout_s_;
    const auto began = ros::WallTime::now();
    // Check the position segment together with the arm reference already
    // in flight, including collisions against the planning scene.
    std::vector<double> arm_rates(arm_joint_names_.size(), 0.0);
    for (std::size_t i = 0; i < arm_joint_names_.size(); ++i)
    {
      const auto found = latest_reference_velocity_.find(arm_joint_names_[i]);
      if (found != latest_reference_velocity_.end()) arm_rates[i] = found->second;
    }
    std::string limited;
    if (ready) limited = limitHandStep(*latest_state_, target, duration);
    bool safe = ready && predictedVelocityIsSafe(arm_rates, *latest_state_, target,
        latest_arm_reference_, reason, true, &effort, duration);
    if (safe && ((ros::Time::now() - latest_state_ros_time_).toSec() >= prediction_horizon_s_ ||
                 (latest_state_ros_time_ - ros::Time::now()).toSec() > 0.02 ||
                 (ros::WallTime::now() - began).toSec() >= command_timeout_s_))
    {
      safe = false;
      reason = "HAND_CHECK_EXPIRED";
    }
    if (safe)
    {
      // Commit the checked hand reference before the next arm solve; the
      // physical hand never receives the unchecked request.
      if (hand_safety_holding_ || target != latest_hand_reference_)
      {
        latest_hand_reference_ = target;
        latest_hand_effort_ = effort;
        hand_safety_holding_ = false;
        auto checked = *message;
        {
          checked.header.stamp = ros::Time(0);
          checked.points.front().time_from_start = ros::Duration(duration);
          for (std::size_t i = 0; i < checked.joint_names.size(); ++i)
            checked.points.front().positions[i] = target.at(checked.joint_names[i]);
        }
        checked_hand_publisher_.publish(checked);
      }
    }
    else
    {
      if (!ready) reason = "HAND_WAITING_FOR_SAFE_ROBOT_STATE";
      if (have_complete_state_ && !ready)
        publishHandHold(*latest_state_);
      else if (ready && handMotionNeedsBrake(*latest_state_, latest_hand_reference_, latest_arm_reference_))
        brakeHandAtFeedback();
    }
    std_msgs::String diagnostic;
    diagnostic.data = safe ? (limited.empty() ? "HAND_PATH_ALLOWED" : limited) :
        reason.find("PREDICTED_SELF_COLLISION:") == 0 ?
        "HAND_PATH_SELF_COLLISION:" + reason.substr(std::string("PREDICTED_SELF_COLLISION:").size()) : reason;
    hand_safety_diagnostic_publisher_.publish(diagnostic);
  }

  bool setHandMotionActive(std_srvs::SetBool::Request& request,
                           std_srvs::SetBool::Response& response)
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      hand_motion_active_ = request.data;
    }
    if (request.data)
      publishZeroVelocity();
    response.success = true;
    response.message = request.data ?
        "arm velocity interlocked for collision-checked hand motion" :
        "arm velocity interlock released";
    ROS_WARN_STREAM("Full-robot motion interlock: hand_motion_active="
                    << (request.data ? "true" : "false"));
    return true;
  }

  void applyJointState(const sensor_msgs::JointStateConstPtr& message,
                       const ros::WallTime& received_at,
                       bool validate_complete_state = true)
  {
    // /joint_states may be split across several publishers.  The physical
    // grasp hand, for example, publishes its eight joints independently from
    // gazebo_ros_control's six arm joints.  Validate each fragment first, then
    // merge only independent variables into a short-lived snapshot.  A
    // complete state is accepted only while every required fragment is fresh.
    // A publisher pause makes the output fail closed until fresh fragments
    // arrive again; it is not a permanent robot fault by itself.
    if (message->name.size() != message->position.size())
    {
      latchFault("INVALID_JOINT_STATE:joint name/position length mismatch");
      return;
    }
    if (!message->velocity.empty() &&
        message->name.size() != message->velocity.size())
    {
      latchFault("INVALID_JOINT_STATE:joint name/velocity length mismatch");
      return;
    }
    std::map<std::string, double> updates;
    for (std::size_t index = 0; index < message->name.size(); ++index)
    {
      const std::string& name = message->name[index];
      const double value = message->position[index];
      if (!updates.emplace(name, value).second)
      {
        latchFault("INVALID_JOINT_STATE:duplicate joint variable: " + name);
        return;
      }
      if (!std::isfinite(value))
      {
        latchFault("INVALID_JOINT_STATE:non-finite joint position: " + name);
        return;
      }
      if (!message->velocity.empty() &&
          !std::isfinite(message->velocity[index]))
      {
        latchFault("INVALID_JOINT_STATE:non-finite joint velocity: " + name);
        return;
      }
      if (std::find(model_->getVariableNames().begin(),
                    model_->getVariableNames().end(), name) ==
          model_->getVariableNames().end())
      {
        latchFault("INVALID_JOINT_STATE:unknown joint variable: " + name);
        return;
      }
    }

    ros::Time measured_at = message->header.stamp;
    const double age = (ros::Time::now() - measured_at).toSec();
    if (measured_at.isZero() || age < -0.02 ||
        age >= prediction_horizon_s_ || measured_at < latest_state_ros_time_)
    {
      // Never anchor a hold to an out-of-order observation.
      if (have_complete_state_ && !fault_latched_) publishHandHold(*latest_state_);
      have_complete_state_ = false;
      transient_state_reason_ = "JOINT_STATE_TIMESTAMP_INVALID";
      publishZeroVelocity();
      publishCommandStatus(false, fault_latched_ ? fault_reason_ : transient_state_reason_);
      return;
    }
    sensor_msgs::JointState merged;
    moveit::core::RobotState candidate(model_);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      candidate = *latest_state_;
      for (const auto& item : updates)
      {
        const moveit::core::JointModel* joint =
            model_->getJointOfVariable(item.first);
        if (!joint)
          continue;
        double measured_velocity = 0.0;
        const auto previous_position =
            latest_independent_positions_.find(item.first);
        const auto previous_stamp = latest_joint_wall_times_.find(item.first);
        if (!message->velocity.empty())
        {
          const auto message_index = std::find(
              message->name.begin(), message->name.end(), item.first) -
              message->name.begin();
          measured_velocity = message->velocity[message_index];
        }
        else if (previous_position != latest_independent_positions_.end() &&
                 previous_stamp != latest_joint_wall_times_.end())
        {
          const double dt = (received_at - previous_stamp->second).toSec();
          if (dt > 1.0e-4 && dt <= state_timeout_s_)
            measured_velocity = (item.second - previous_position->second) / dt;
        }
        latest_independent_positions_[item.first] = item.second;
        latest_independent_velocities_[item.first] = measured_velocity;
        latest_joint_wall_times_[item.first] = received_at;
        latest_joint_ros_times_[item.first] = message->header.stamp;
      }
      if (!validate_complete_state) return;
      for (const std::string& name : required_joint_names_)
      {
        const auto position = latest_independent_positions_.find(name);
        const auto stamp = latest_joint_wall_times_.find(name);
        if (position == latest_independent_positions_.end() ||
            stamp == latest_joint_wall_times_.end() ||
            (received_at - stamp->second).toSec() > state_timeout_s_)
          return;
        merged.name.push_back(name);
        measured_at = std::min(measured_at, latest_joint_ros_times_.at(name));
        merged.position.push_back(position->second);
        const auto measured_velocity =
            latest_independent_velocities_.find(name);
        merged.velocity.push_back(
            measured_velocity == latest_independent_velocities_.end() ?
                0.0 : measured_velocity->second);
      }
      // Sensor observations of passive joints are not commands to those
      // joints. Preserve them after processing the independent variables.
      for (const auto* joint : model_->getMimicJointModels())
      {
        for (const auto& name : joint->getVariableNames())
        {
          const auto position = latest_independent_positions_.find(name);
          if (position == latest_independent_positions_.end()) continue;
          if ((received_at - latest_joint_wall_times_.at(name)).toSec() > state_timeout_s_) return;
          merged.name.push_back(name);
          measured_at = std::min(measured_at, latest_joint_ros_times_.at(name));
          merged.position.push_back(position->second);
          merged.velocity.push_back(latest_independent_velocities_.at(name));
        }
      }
    }
    std::string error;
    bool valid_positions = applyIndependentPositions(
            merged, candidate, true, measured_joint_limit_tolerance_rad_, error);
    {
      for (std::size_t i = 0; i < merged.name.size(); ++i)
        if (model_->getJointOfVariable(merged.name[i])->getMimic())
          candidate.setVariablePosition(merged.name[i], merged.position[i]);
      candidate.update();
      valid_positions = positionsSatisfyBounds(candidate, measured_joint_limit_tolerance_rad_, &error);
    }
    // A large stop overrun is not an acceptable geometry sample.
    // Small simulation errors are already covered by the measurement tolerance.
    if (!valid_positions)
    {
      latchFault("INVALID_JOINT_STATE:" + error);
      return;
    }
    for (std::size_t index = 0; index < merged.name.size(); ++index)
      candidate.setVariableVelocity(merged.name[index], merged.velocity[index]);

    collision_detection::CollisionResult result;
    if (!collisionFree(candidate, result))
    {
      latchFault("SELF_COLLISION:" + pairText(result) + ":" +
                 stateText(candidate));
      return;
    }
    if (have_scene_snapshot_)
    {
      const auto contacts = worldContacts(candidate);
      if (contacts.collision)
      {
        latchFault("WORLD_COLLISION:" + pairText(contacts));
        return;
      }
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      *latest_state_ = candidate;
      latest_state_wall_time_ = received_at;
      latest_state_ros_time_ = measured_at;
      have_complete_state_ = true;
      transient_state_reason_.clear();
    }
  }

  bool checkCandidate(moveit_msgs::GetStateValidity::Request& request,
                      moveit_msgs::GetStateValidity::Response& response)
  {
    moveit::core::RobotState candidate(model_);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const double age = have_complete_state_ ?
          (ros::WallTime::now() - latest_state_wall_time_).toSec() :
          std::numeric_limits<double>::infinity();
      if (fault_latched_ || !have_complete_state_ || age > state_timeout_s_ ||
          (geometric_command_filter_ && !have_scene_snapshot_))
      {
        response.valid = false;
        return true;
      }
      candidate = *latest_state_;
    }

    const sensor_msgs::JointState& overrides = request.robot_state.joint_state;
    if (!overrides.name.empty() || !overrides.position.empty())
    {
      std::string error;
      if (!applyIndependentPositions(overrides, candidate, false, 0.0, error))
      {
        ROS_WARN_STREAM_THROTTLE(1.0, "Rejected strict collision query: " << error);
        response.valid = false;
        return true;
      }
    }

    collision_detection::CollisionResult result;
    response.valid = collisionFree(candidate, result);
    if (response.valid && have_scene_snapshot_)
    {
      result = worldContacts(candidate);
      response.valid = !result.collision;
    }
    if (!response.valid)
    {
      for (const auto& contact_pair : result.contacts)
      {
        for (const collision_detection::Contact& contact : contact_pair.second)
        {
          moveit_msgs::ContactInformation message;
          collision_detection::contactToMsg(contact, message);
          message.header.frame_id = model_->getModelFrame();
          message.header.stamp = ros::Time::now();
          response.contacts.push_back(message);
        }
      }
    }
    return true;
  }

  void publishStatus(bool safe, const std::string& detail)
  {
    std_msgs::Bool status;
    status.data = safe;
    safe_publisher_.publish(status);
    std_msgs::String diagnostic;
    diagnostic.data = detail;
    diagnostic_publisher_.publish(diagnostic);
  }

  void statusTimer(const ros::TimerEvent&)
  {
    refreshRobotFeedback();
    // The monitored topic normally publishes diffs. Obtain one complete
    // starting snapshot, then apply its subsequent diffs in the subscriber.
    if (geometric_command_filter_ && !have_scene_snapshot_ &&
        (ros::WallTime::now() - last_scene_request_).toSec() >= 1.0)
    {
      last_scene_request_ = ros::WallTime::now();
      if (planning_scene_client_.exists())
      {
        moveit_msgs::GetPlanningScene request;
        request.request.components.components = 1023;
        if (planning_scene_client_.call(request))
          have_scene_snapshot_ = loadScene(request.response.scene);
      }
    }
    bool have_state;
    bool fault;
    double age;
    std::string detail;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      have_state = have_complete_state_;
      fault = fault_latched_;
      detail = fault_reason_;
      if (!fault && !have_state && !transient_state_reason_.empty())
        detail = transient_state_reason_;
      age = have_state ?
          (ros::WallTime::now() - latest_state_wall_time_).toSec() :
          std::numeric_limits<double>::infinity();
    }
    const bool expired = age > state_timeout_s_ ||
        (ros::Time::now() - latest_state_ros_time_).toSec() >= prediction_horizon_s_;
    if (!fault && have_state && expired)
      detail = "JOINT_STATE_TIMEOUT";
    if (!fault && geometric_command_filter_ && !have_scene_snapshot_)
      detail = "WAITING_FOR_PLANNING_SCENE";
    const bool safe = have_state && !fault && !expired &&
        (!geometric_command_filter_ || have_scene_snapshot_);
    if (!safe && have_state && constrained_velocity_projection_ && !hand_safety_holding_)
      publishHandHold(*latest_state_);
    publishStatus(safe, safe ? "SAFE" :
        (detail.empty() ? "WAITING_FOR_COMPLETE_JOINT_STATE" : detail));
    // Malformed state, arm-limit and measured self-collision faults latch.
    // Opt-in simulated hand-stop deflection holds without a permanent latch.
    // A transient stale state still fails closed below, but automatically
    // recovers after the next complete fresh joint-state snapshot.
    if (fault)
    {
      std_msgs::Bool stop;
      stop.data = true;
      emergency_stop_publisher_.publish(stop);
    }

    bool command_stale = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      command_stale = have_raw_command_ &&
          (ros::WallTime::now() - last_raw_command_wall_time_).toSec() >
              command_timeout_s_;
    }
    if (!safe || command_stale)
    {
      publishZeroVelocity();
      if (!safe)
        publishCommandStatus(false, detail.empty() ?
            "WAITING_FOR_COMPLETE_JOINT_STATE" : detail);
      else if (command_stale)
        publishCommandStatus(false, "RAW_VELOCITY_COMMAND_TIMEOUT");
    }
  }

  ros::NodeHandle nh_;
  ros::NodeHandle private_nh_;
  robot_model_loader::RobotModelLoader loader_;
  moveit::core::RobotModelPtr model_;
  planning_scene::PlanningScenePtr scene_;
  std::unique_ptr<collision_detection::AllowedCollisionMatrix> strict_acm_;
  std::unique_ptr<collision_detection::AllowedCollisionMatrix> arm_distance_acm_;
  std::unique_ptr<collision_detection::AllowedCollisionMatrix> swept_margin_acm_;
  std::unique_ptr<collision_detection::AllowedCollisionMatrix> proxy_self_acm_;
  ExactContactMesh exact_palm_;
  std::vector<ExactContactMesh> exact_palm_fingers_;
  mutable std::size_t prediction_samples_total_{0};
  mutable double exact_palm_total_ms_{0.0};
  mutable double proxy_collision_total_ms_{0.0};
  mutable std::mutex exact_palm_cache_mutex_;
  mutable std::deque<std::array<double, 8>> exact_palm_safe_angles_;
  moveit::core::RobotStatePtr latest_state_;
  std::mutex mutex_;
  ros::Subscriber requested_hand_subscriber_;
  ros::Publisher checked_hand_publisher_, hand_safety_diagnostic_publisher_;
  bool hand_safety_holding_{false};
  std::map<std::string, double> frozen_hand_safety_target_;
  ros::CallbackQueue feedback_queue_;
  std::mutex feedback_mutex_;
  std::array<sensor_msgs::JointStateConstPtr, 2> pending_states_;
  std::array<ros::WallTime, 2> pending_state_received_;
  std::unique_ptr<ros::AsyncSpinner> feedback_spinner_;
  std::map<std::string, double> latest_independent_positions_;
  std::map<std::string, double> latest_independent_velocities_;
  std::map<std::string, ros::WallTime> latest_joint_wall_times_;
  std::map<std::string, ros::Time> latest_joint_ros_times_;
  std::map<std::string, double> latest_hand_reference_;
  std::map<std::string, double> latest_hand_effort_;
  std::map<std::string, double> latest_arm_reference_;
  std::map<std::string, double> latest_reference_velocity_;
  std::map<std::string, double> reference_acceleration_;
  std::map<std::string, double> reference_following_error_;
  double reference_step_s_{ 0.004 };
  ros::Subscriber arm_reference_subscriber_;
  std_msgs::Float64MultiArrayConstPtr pending_arm_reference_;
  ros::Subscriber robot_zero_subscriber_;
  ros::Subscriber target_pose_subscriber_;
  Eigen::Vector3d operator_target_position_{ Eigen::Vector3d::Zero() };
  ros::WallTime operator_target_received_;
  bool have_operator_target_{ false };
  double position_accommodation_m_{ 0.0 };
  mutable bool position_accommodation_active_{ false };
  Eigen::Matrix3d robot_zero_rotation_{ Eigen::Matrix3d::Identity() };
  bool have_robot_zero_{ false };
  bool independent_palm_rotation_axes_{ false };
  bool allow_partial_spatial_rotation_{ false };
  bool reserve_hardware_stopping_distance_{ false };
  bool verify_self_detour_constraint_{ false };
  bool direct_velocity_execution_{ false };
  double maximum_side_angle_{ M_PI/2.0 };
  ros::WallTime latest_state_wall_time_;
  ros::Time latest_state_ros_time_;
  bool have_complete_state_{ false };
  bool fault_latched_{ false };
  bool recover_simulated_hand_limit_transients_{ false };
  std::string transient_state_reason_;
  std::string fault_reason_;
  std::string joint_state_topic_;
  std::string service_name_;
  std::string raw_velocity_topic_;
  std::string safe_velocity_topic_;
  std::string hand_motion_service_;
  std::string hand_command_topic_;
  std::vector<std::string> required_joint_names_;
  std::string arm_group_;
  std::vector<std::string> digit_tips_, housing_, margin_links_;
  std::string palm_link_, thumb_tip_;
  double trajectory_period_{0.};
  double state_period_{0.};
  double projected_linear_limit_{ 0.30 };
  double linear_reference_limit_{0.}, angular_reference_limit_{0.};
  double projected_angular_limit_{ 2.0 };
  bool exact_abb_palm_;
  std::vector<std::string> grasp_contact_links_;
  std::vector<std::string> arm_joint_names_;
  std::vector<double> joint_motion_weights_;
  double redundant_joint_centering_rad_s_{ 0. };
  double simulated_arm_stop_deflection_rad_{0.};
  std::vector<std::string> hand_reference_joint_names_;
  std::vector<double> initial_hand_reference_;
  double state_timeout_s_{ 0.25 };
  double status_rate_hz_{ 50.0 };
  double command_timeout_s_{ 0.10 };
  bool enable_swept_command_gate_{ true };
  bool constrained_velocity_projection_{ false };
  double prediction_horizon_s_{ 0.40 };
  double maximum_prediction_step_rad_{ 0.01 };
  int maximum_prediction_samples_{ 256 };
  double measured_joint_limit_tolerance_rad_{ 0.0 };
  ros::WallTime last_raw_command_wall_time_;
  bool have_raw_command_{ false };
  bool hand_motion_active_{ false };
  ros::Publisher safe_publisher_;
  ros::Publisher diagnostic_publisher_;
  ros::Publisher emergency_stop_publisher_;
  ros::Subscriber emergency_stop_subscriber_;
  ros::Publisher safe_velocity_publisher_;
  ros::Publisher command_safe_publisher_;
  ros::Publisher command_diagnostic_publisher_;
  ros::Subscriber state_subscriber_;
  ros::Subscriber raw_velocity_subscriber_;
  ros::Subscriber hand_command_subscriber_;
  ros::ServiceServer service_;
  ros::ServiceServer hand_motion_service_server_;
  ros::Timer status_timer_;
  bool geometric_command_filter_{ false };
  bool have_scene_snapshot_{ false };
  bool use_servo_solver_{ false };
  handarm_moveit_demo::HandCommandConstPtr latest_servo_input_;
  bool proximity_recovery_active_{ false };
  double proximity_enter_scale_{ 0.20 };
  double proximity_release_scale_{ 0.80 };
  double collision_scale_{ 1.0 };
  double inverse_damping_{ 0.0 };
  double singularity_soft_{ 17.0 };
  double singularity_hard_{ 30.0 };
  double joint_limit_margin_{ 0.08 };
  std::vector<double> operating_lower_limits_;
  std::vector<double> operating_upper_limits_;
  ros::Publisher geometric_command_publisher_;
  ros::Publisher geometric_diagnostic_publisher_;
  ros::Subscriber geometric_command_subscriber_;
  ros::Subscriber planning_scene_subscriber_;
  ros::Subscriber proximity_scale_subscriber_;
  ros::ServiceClient planning_scene_client_;
  ros::WallTime last_scene_request_;
};

int main(int argc, char** argv)
{
  ros::init(argc, argv, "full_robot_self_collision_guard");
  try
  {
    FullRobotSelfCollisionGuard guard;
    ros::spin();
  }
  catch (const std::exception& error)
  {
    ROS_FATAL_STREAM("Full-robot self-collision guard failed: " << error.what());
    return 8;
  }
  return 0;
}
