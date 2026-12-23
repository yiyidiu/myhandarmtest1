#include <set>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <utility>
#include <vector>
#include <gazebo_ros_control/default_robot_hw_sim.h>
#include <pluginlib/class_list_macros.hpp>

namespace arm_hand_teleop {

class BoundedRevoluteHWSim : public gazebo_ros_control::DefaultRobotHWSim {
  std::vector<std::pair<std::size_t, std::size_t>> tendons_;
  // Optional bench trace. Sample at the physics rate rather than relying
  // on the 100 Hz joint publisher to capture a short impact. No feedback
  // measurement, command or limit is modified by this observer.
  std::ofstream rate_trace_;
  std::ofstream wrist_trace_;
  double peak_translation_{0.}, peak_rotation_{0.}, peak_fk_translation_{0.}, peak_fk_rotation_{0.};
  std::vector<double> prior_angles_, prior_rates_, rated_;
  std::vector<ignition::math::Quaterniond> prior_orientation_;
  ros::Time prior_stamp_;

  struct FingerDrive {
    std::size_t index;
    double cap;
    double start_impulse;
    double free_speed, last_angle, damping;
  };
  struct JointLoad {
    std::vector<std::size_t> bodies;
    double mass{0.}, command{0.};
  };
  std::vector<JointLoad> loads_;
  std::vector<gazebo::physics::LinkPtr> bodies_;
  std::vector<ignition::math::Vector3d> first_moments_;
  std::vector<FingerDrive> fingers_;
  std::vector<double> effort_limits_;
  std::vector<double> gravity_moment_, motor_rate_;
  ignition::math::Vector3d gravity_;
  double feedback_period_{0.};
  ros::Time last_time_;
  using Vec = ignition::math::Vector3d;
  gazebo::physics::LinkPtr palm_;
  std::vector<std::size_t> arm_;
  std::vector<Vec> rotation_, translation_;
  double cruise_linear_{0.}, cruise_angular_{0.};

  // While joints track a perfectly bounded reference at different rates,
  // the parts of their velocities that cancel at the wrist can reappear.
  // Brake the entire arm in its current direction, including any wrist
  // drives, using its mounted inertia. The fingers keep their own servos.
  void limitWristSpeed(double dt) {
    const auto point = palm_->WorldPose().Pos();
    const double linear = palm_->WorldLinearVel().Length();
    const double angular = palm_->WorldAngularVel().Length();
    Vec velocity, spin;
    for (auto i : arm_) {
      const auto w = sim_joints_[i]->GlobalAxis(0) * joint_velocity_[i];
      spin += w;
      velocity += w.Cross(point - sim_joints_[i]->Anchor(0));
    }
    if (wrist_trace_.is_open()) {
      peak_translation_ = std::max(peak_translation_, linear);
      peak_rotation_ = std::max(peak_rotation_, angular);
      peak_fk_translation_ = std::max(peak_fk_translation_, velocity.Length());
      peak_fk_rotation_ = std::max(peak_fk_rotation_, spin.Length());
    }
    const double ratio = std::max(std::max(linear, velocity.Length()) / cruise_linear_,
                                  std::max(angular, spin.Length()) / cruise_angular_);
    if (ratio <= 1. || dt <= 0.) return;
    // For the arm's contribution to each body's motion, compute M(q)*qdot
    // by accumulating angular momentum about each joint. This avoids using
    // a diagonal inertia on mechanically coupled axes. No velocity writes.
    std::fill(rotation_.begin(), rotation_.end(), Vec::Zero);
    std::fill(translation_.begin(), translation_.end(), Vec::Zero);
    for (auto i : arm_) {
      const auto w = sim_joints_[i]->GlobalAxis(0) * joint_velocity_[i];
      const auto v = sim_joints_[i]->Anchor(0).Cross(w);
      for (auto k : loads_[i].bodies) {
        rotation_[k] += w;
        translation_[k] += v;
      }
    }
    for (std::size_t k = 0; k < bodies_.size(); ++k) {
      const auto& b = bodies_[k];
      const auto p = b->WorldCoGPose().Pos();
      translation_[k] = (translation_[k] + rotation_[k].Cross(p)) * b->GetInertial()->Mass();
      rotation_[k] = b->WorldInertiaMatrix() * rotation_[k] + p.Cross(translation_[k]);
    }
    // Remove half of the excess per physics step in the nominal model.
    // The damping power is -gain*qdot' M(q) qdot before effort saturation.
    const double gain = (1. - 1. / ratio) * .5 / dt;
    for (auto i : arm_) {
      Vec angular_momentum, momentum;
      for (auto k : loads_[i].bodies) {
        angular_momentum += rotation_[k];
        momentum += translation_[k];
      }
      const auto& joint = sim_joints_[i];
      const auto about = angular_momentum - joint->Anchor(0).Cross(momentum);
      joint_effort_command_[i] -= gain * joint->GlobalAxis(0).Dot(about);
    }
  }

  // Locked-descendant inertia around the present hinge, including
  // the parallel-axis term. Re-evaluate after the finger changes shape.
  double hingeInertia(std::size_t i) const {
    const auto axis = sim_joints_[i]->GlobalAxis(0);
    const auto pivot = sim_joints_[i]->Anchor(0);
    double inertia = 0.;
    for (const auto k : loads_[i].bodies) {
      const auto body = bodies_[k]->GetInertial();
      const auto cog = bodies_[k]->WorldCoGPose();
      const auto local = cog.Rot().RotateVectorReverse(axis);
      const auto lever = (cog.Pos() - pivot).Cross(axis);
      inertia += local.Dot(body->MOI() * local) + body->Mass() * lever.SquaredLength();
    }
    return inertia;
  }

 public:
  bool initSim(const std::string& ns, ros::NodeHandle nh, gazebo::physics::ModelPtr robot,
               const urdf::Model* const description,
               std::vector<transmission_interface::TransmissionInfo> transmissions) override {
    if (!DefaultRobotHWSim::initSim(ns, nh, robot, description, transmissions)) return false;
    if (const char* path = std::getenv("TELEOP_SIM_RATE_TRACE")) {
      if (!description) return false;
      for (const auto& name : joint_names_) {
        auto joint = description->getJoint(name);
        if (!joint || !joint->limits) return false;
        rated_.push_back(joint->limits->velocity);
      }
      rate_trace_.open(path, std::ios::app);
      wrist_trace_.open(std::string(path) + ".wrist.csv", std::ios::app);
      if (!rate_trace_ || !wrist_trace_) return false;
      wrist_trace_ << "end_s,palm_m_s,palm_rad_s,axes_m_s,axes_rad_s\n";
      wrist_trace_.precision(10);
      prior_orientation_.resize(joint_names_.size());
      rate_trace_ << "time_s,joint,velocity_rad_s,delta_angle_rad_s,limit_rad_s,axial_step_rad_s,angle_rad,prior_velocity_rad_s,effort_nm,gravity_nm\n";
      rate_trace_.precision(10);
    }
    // For a free finger with viscous damping b, steady speed is torque/b.
    // Bound the drive before the standard measured-velocity cutoff starts
    // switching on and off. Do not apply this unloaded bound to the arm or
    // wrists that carry the hand against gravity.
    std::vector<std::string> fingers;
    if (!description || !nh.getParam("hand_controller/joints", fingers) || fingers.empty()) {
      ROS_ERROR("Cannot configure finger effort limits without the hand controller joints.");
      return false;
    }
    double state_hz = 0.;
    if (!nh.getParam("joint_state_controller/publish_rate", state_hz) ||
        !std::isfinite(state_hz) || state_hz <= 0.) return false;
    feedback_period_ = 1. / state_hz;
    fingers_.clear();
    effort_limits_.assign(joint_names_.size(), 0.);
    gravity_moment_.assign(joint_names_.size(), 0.);
    motor_rate_.assign(joint_names_.size(), 0.);
    gravity_ = robot->GetWorld()->Gravity();
    // Account for the actual mounted payload, including fused fixed links.
    // Cache the tree once, and sample each body's centre of mass only once
    // per physics step even when many upstream axes carry the same load.
    bodies_ = robot->GetLinks();
    for (const auto& link : bodies_)
      if (!link || !link->GetInertial() || !std::isfinite(link->GetInertial()->Mass()) ||
          link->GetInertial()->Mass() < 0.) return false;
    first_moments_.resize(bodies_.size());
    rotation_.resize(bodies_.size());
    translation_.resize(bodies_.size());
    loads_.resize(joint_names_.size());
    for (std::size_t i = 0; i < joint_names_.size(); ++i) {
      if (i >= sim_joints_.size() || !sim_joints_[i] ||
          sim_joints_[i]->GetName() != joint_names_[i]) return false;
      auto& load = loads_[i];
      std::vector<gazebo::physics::LinkPtr> descendants{sim_joints_[i]->GetChild()};
      for (std::size_t k = 0; k < descendants.size(); ++k) {
        const auto child = descendants[k];
        const auto found = std::find(bodies_.begin(), bodies_.end(), child);
        if (!child || found == bodies_.end() || !child->GetInertial() ||
            descendants.size() > bodies_.size()) return false;
        load.bodies.push_back(found - bodies_.begin());
        load.mass += child->GetInertial()->Mass();
        for (const auto& link : child->GetChildJointsLinks()) descendants.push_back(link);
      }
    }
    // Both supported models control tool0 at the palm origin. Fail closed
    // if a model defines a different point or omits its motion envelope.
    const auto tool = description->getLink("tool0");
    std::string palm_name;
    std::vector<std::string> axes;
    double linear_limit, angular_limit, linear_accel, angular_accel, trajectory_period;
    if (!nh.getParam("structure/palm", palm_name) ||
        !tool || !tool->parent_joint || tool->parent_joint->type != urdf::Joint::FIXED ||
        tool->parent_joint->parent_link_name != palm_name ||
        !nh.getParam("arm_controller/joints", axes) || axes.empty() ||
        !nh.getParam("/arm_trajectory_period_s", trajectory_period) ||
        !std::isfinite(trajectory_period) || trajectory_period <= 0. ||
        !nh.getParam("/full_robot_self_collision_guard/maximum_linear_speed_norm_mps", linear_limit) ||
        !nh.getParam("/full_robot_self_collision_guard/maximum_angular_speed_norm_radps", angular_limit) ||
        !nh.getParam("/moveit_servo_output_adapter/maximum_linear_acceleration_mps2", linear_accel) ||
        !nh.getParam("/moveit_servo_output_adapter/maximum_angular_acceleration_radps2", angular_accel))
      return false;
    const auto& offset = tool->parent_joint->parent_to_joint_origin_transform.position;
    palm_ = robot->GetLink(palm_name);
    if (!palm_ || offset.x != 0. || offset.y != 0. || offset.z != 0.) return false;
    for (const auto& name : axes) {
      const auto it = std::find(joint_names_.begin(), joint_names_.end(), name);
      if (it == joint_names_.end()) return false;
      arm_.push_back(it - joint_names_.begin());
    }
    cruise_linear_ = linear_limit - linear_accel * feedback_period_;
    // An issued rotational segment can keep accelerating past the next
    // encoder report. Reserve the duration of that segment when longer.
    // This affects damping near the limit, never the wrist pose target.
    cruise_angular_ = angular_limit - angular_accel * std::max(feedback_period_, trajectory_period);
    if (!(0. < cruise_linear_ && cruise_linear_ < linear_limit &&
          0. < cruise_angular_ && cruise_angular_ < angular_limit)) return false;
    for (const auto& name : fingers) {
      const auto it = std::find(joint_names_.begin(), joint_names_.end(), name);
      const auto joint = description->getJoint(name);
      if (it == joint_names_.end() || !joint || !joint->dynamics || !joint->limits) return false;
      // segment_duration permits at most 3/4 rated reference speed. Reserve
      // the remaining quarter for dynamic coupling and servo transients.
      constexpr double reference_fraction = 0.75;
      const double free_speed = reference_fraction * joint->limits->velocity;
      double cap = 0.;
      if (!nh.getParam("structure/effort_limit_nm/" + name, cap) ||
          !std::isfinite(cap) || cap <= 0. || cap > joint->limits->effort ||
          !std::isfinite(free_speed) || free_speed <= 0.) return false;
      const std::size_t i = it - joint_names_.begin();
      if (!std::isfinite(joint->dynamics->damping) || joint->dynamics->damping <= 0.) return false;
      FingerDrive drive{i, cap, 0., free_speed, 0., joint->dynamics->damping};
      // ODE's implicit damping switches off at a mechanical stop.
      // The first inward step of a light terminal link is then limited
      // by angular impulse. Reserve half the rated speed for motion
      // of the parent link and tendon coupling. Use the loaded inertia
      // about the hinge, including Gazebo's fused fixed links.
      if (loads_[i].bodies.size() == 1) {
        drive.start_impulse = 0.5 * joint->limits->velocity * hingeInertia(i);
        if (!std::isfinite(drive.start_impulse) || drive.start_impulse <= 0.) return false;
      }
      fingers_.push_back(std::move(drive));
    }
    tendons_.clear();
    int count = -1;
    if (!nh.getParam("structure/tendon_count", count) || count<0) return false;
    XmlRpc::XmlRpcValue pairs;
    if (count == 0) return true;
    if (!nh.getParam("structure/coupled", pairs) || pairs.getType()!=XmlRpc::XmlRpcValue::TypeStruct ||
        pairs.size() != count) return false;
    std::set<std::string> coupled;
    for (auto it = pairs.begin(); it != pairs.end(); ++it) {
      auto& pair = it->second;
      if (pair.getType() != XmlRpc::XmlRpcValue::TypeArray || pair.size() != 2) return false;
      const std::string left = pair[0], right = pair[1];
      if (!coupled.insert(left).second || !coupled.insert(right).second ||
          std::find(fingers.begin(),fingers.end(),left)==fingers.end() ||
          std::find(fingers.begin(),fingers.end(),right)==fingers.end()) return false;
      const auto a = std::find(joint_names_.begin(), joint_names_.end(), left);
      const auto b = std::find(joint_names_.begin(), joint_names_.end(), right);
      if (a == joint_names_.end() || b == joint_names_.end()) return false;
      tendons_.emplace_back(a - joint_names_.begin(), b - joint_names_.begin());
    }
    return true;
  }

  void writeSim(ros::Time time, ros::Duration period) override {
    const double dt = period.toSec();
    const auto stop_direction = [&](std::size_t i) {
      // ODE switches from implicit damping to a stop at q + 2*dt*dq.
      const double predicted = joint_position_[i] + 2. * dt * joint_velocity_[i];
      if (predicted <= joint_lower_limits_[i]) return -1;
      if (predicted >= joint_upper_limits_[i]) return 1;
      return 0;
    };
    // Gravity torque is the projection of sum(m*(p_com-pivot)) cross g.
    // Compute it before tendon projection; apply before all hardware limits.
    for (std::size_t k = 0; k < bodies_.size(); ++k) {
      const auto& link = bodies_[k];
      first_moments_[k] = link->WorldCoGPose().Pos() * link->GetInertial()->Mass();
    }
    for (std::size_t i = 0; i < loads_.size(); ++i) {
      auto& load = loads_[i];
      const auto& joint = sim_joints_[i];
      auto moment = joint->Anchor(0) * (-load.mass);
      for (const auto k : load.bodies) moment += first_moments_[k];
      load.command = joint_effort_command_[i];
      gravity_moment_[i] = joint->GlobalAxis(0).Dot(moment.Cross(gravity_));
    }
    for (const auto& drive : fingers_) {
      double limit = drive.cap;
      if (drive.start_impulse > 0. && dt > 0. && stop_direction(drive.index) != 0)
        limit = std::min(limit, drive.start_impulse / dt);
      effort_limits_[drive.index] = limit;
      motor_rate_[drive.index] = joint_velocity_[drive.index];
    }
    // J0 = J2 + J1. Project the two identical position servos onto the
    // common effort before applying joint limits. Contact can redistribute
    // motion between the joints. Never overwrite either encoder reading.
    for (const auto& pair : tendons_) {
      // Project *before* saturation. Opposite passive position errors
      // must cancel and must not create an unintended common drive.
      for (auto values : {&joint_effort_command_, &gravity_moment_, &motor_rate_}) {
        const double shared = .5 * ((*values)[pair.first] + (*values)[pair.second]);
        (*values)[pair.first] = (*values)[pair.second] = shared;
      }
    }
    for (const auto& drive : fingers_) {
      const auto i = drive.index;
      double& net = joint_effort_command_[i];
      // Torque in the opposite direction first brakes and can then drive
      // the joint backwards within a single sample. Keep the speed bound
      // continuous at zero. Add only the viscous effort corresponding to
      // the rate still to be stopped. Adjacent axes can keep accelerating
      // an unloaded joint even at zero motor torque. Across the reserve
      // band, taper symmetrically from free drive to equal braking
      // effort. At its midpoint no drive may accelerate the motor. The
      // old brake used just the unused quarter of the speed at the cap.
      const double rate = motor_rate_[i];
      const double reserve = drive.free_speed / 3.;  // remaining 25% of rated speed
      const auto upper = [&](double v) {
        const double used = std::max(0., std::min(1., (v - drive.free_speed) / reserve));
        return drive.damping * ((1. - 2. * used) * drive.free_speed + std::max(0., -v));
      };
      net = std::isfinite(net) ? std::max(-upper(-rate), std::min(upper(rate), net)) : 0.;
      // Near a stop, the next torque sample can cross zero velocity.
      // A member of a tendon can even be closing as the motor opens.
      // Reserve the remaining *individual* travel in the drive direction
      // plus the rate still moving away. Do not switch the full torque
      // back on at every tiny reversal. Apply the smaller cap to both
      // members below, until the mechanical stop takes the reaction.
      const double sign = std::copysign(1., net);
      const double gap = sign > 0. ? joint_upper_limits_[i] - joint_position_[i] :
                                     joint_position_[i] - joint_lower_limits_[i];
      // With passive damping b, I*dv/dt = -b*v gives a coasting
      // distance I*v/b. Reserve it before allocating the next interval.
      // This is a local estimate, not a bound against external impacts.
      const double towards = sign * joint_velocity_[i];
      const double coast = towards > 0. ? hingeInertia(i) * towards / drive.damping : 0.;
      if (gap >= 0. && gap < drive.free_speed * feedback_period_ + coast &&
          net != 0. && stop_direction(i) * net <= 0.) {
        const double retreat = std::max(0., -towards);
        const double available = std::max(0., gap - coast);
        const double effort = drive.damping * (available / feedback_period_ + retreat) +
                              std::abs(gravity_moment_[i]);
        effort_limits_[i] = std::min(effort_limits_[i], effort);
      }
    }
    limitWristSpeed(dt);
    if (wrist_trace_.is_open() && time.nsec / 50000000 != last_time_.nsec / 50000000) {
      wrist_trace_ << time.toSec() << ',' << peak_translation_ << ',' << peak_rotation_
                   << ',' << peak_fk_translation_ << ',' << peak_fk_rotation_ << '\n';
      peak_translation_ = peak_rotation_ = peak_fk_translation_ = peak_fk_rotation_ = 0.;
      if (time.sec != last_time_.sec) wrist_trace_.flush();
    }
    for (std::size_t i = 0; i < loads_.size(); ++i)
      joint_effort_command_[i] -= gravity_moment_[i];
    // Gazebo's hinge velocity and actual angle travel can differ on
    // intersecting axes. Reserve the unreported travel in the drive
    // direction only. Keep braking authority and both sensor readings.
    const double elapsed = (time - last_time_).toSec();
    for (auto& drive : fingers_) {
      const auto i = drive.index;
      if (!last_time_.isZero() && elapsed > 0.) {
        const double rate = (joint_position_[i] - drive.last_angle) / elapsed;
        const double extra = rate - joint_velocity_[i];
        const double effort = joint_effort_command_[i];
        if (rate * effort > 0. && extra * effort > 0.) {
          // A fraction of the effort cap can still sustain full speed.
          // Taper through the same final quarter of rated speed using
          // measured travel too. Only reduce torque feeding that motion.
          const double reserve = drive.free_speed / 3.;
          const double used = std::max(std::abs(extra) / drive.free_speed,
                                       (std::abs(rate) - drive.free_speed) / reserve);
          effort_limits_[i] = std::min(effort_limits_[i], drive.cap * std::max(0., 1. - used));
        }
      }
      drive.last_angle = joint_position_[i];
    }
    last_time_ = time;
    for (const auto& pair : tendons_) {
      // Both sides of a tendon must obey the more restrictive limit.
      auto& cap2 = effort_limits_[pair.first];
      auto& cap1 = effort_limits_[pair.second];
      cap2 = cap1 = std::min(cap2, cap1);
    }
    for (const auto& drive : fingers_) {
      double& effort = joint_effort_command_[drive.index];
      const double limit = effort_limits_[drive.index];
      effort = std::isfinite(effort) ? std::max(-limit, std::min(limit, effort)) : 0.;
    }
    // Block outward effort at the stop. Do not clip the encoders.
    for (std::size_t i = 0; i < joint_position_.size(); ++i) {
      if (joint_types_[i] != urdf::Joint::REVOLUTE || joint_upper_limits_[i] <= joint_lower_limits_[i])
        continue;
      auto& effort = joint_effort_command_[i];
      if (stop_direction(i) * effort > 0.)
        effort = 0.;
    }
    DefaultRobotHWSim::writeSim(time, period);
    // A physics step may reuse the same controller sample. Do not add
    // the feed-forward term to an already compensated command.
    for (std::size_t i = 0; i < loads_.size(); ++i)
      joint_effort_command_[i] = loads_[i].command;
  }

  void readSim(ros::Time time, ros::Duration period) override {
    DefaultRobotHWSim::readSim(time, period);
    constexpr double full_turn = 6.2831853071795864769;
    for (std::size_t i = 0; i < joint_position_.size(); ++i) {
      const double lower = joint_lower_limits_[i];
      const double upper = joint_upper_limits_[i];
      double& position = joint_position_[i];
      if (joint_types_[i] != urdf::Joint::REVOLUTE || upper <= lower ||
          upper - lower >= full_turn || (lower <= position && position <= upper)) {
        continue;
      }
      // A first reading or a model reset can select the adjacent turn. A bounded
      // joint has just one branch in its travel interval. Preserve small overruns
      // on that branch so the standard limit and effort controllers still see them.
      const double midpoint = lower + (upper - lower) / 2.0;
      position = midpoint + std::remainder(position - midpoint, full_turn);
    }
    if (rate_trace_.is_open()) {
      const double dt = (time - prior_stamp_).toSec();
      for (std::size_t i = 0; i < joint_position_.size(); ++i) {
        const auto child = sim_joints_[i]->GetChild()->WorldPose().Rot();
        const auto parent = sim_joints_[i]->GetParent();
        const auto relative = parent ? parent->WorldPose().Rot().Inverse() * child : child;
        if (!prior_angles_.empty() && dt > 0.) {
          double delta = (joint_position_[i] - prior_angles_[i]) / dt;
          // Project only the incremental rotation about the physical hinge.
          // This independent check can separate an ODE angle sign change
          // at zero from motion of the child link about the joint axis.
          const auto step = prior_orientation_[i].Inverse() * relative;
          const auto axis = child.RotateVectorReverse(sim_joints_[i]->GlobalAxis(0));
          const double axial = std::remainder(2. * std::atan2(
              step.X()*axis.X()+step.Y()*axis.Y()+step.Z()*axis.Z(), step.W()), full_turn) / dt;
          if (std::max({std::abs(delta), std::abs(joint_velocity_[i]), std::abs(axial)}) > rated_[i])
            rate_trace_ << time.toSec() << ',' << joint_names_[i] << ',' << joint_velocity_[i]
                        << ',' << delta << ',' << rated_[i] << ',' << axial << ',' << joint_position_[i]
                        << ',' << prior_rates_[i] << ',' << joint_effort_[i] << ',' << gravity_moment_[i] << '\n';
        }
        prior_orientation_[i] = relative;
      }
      if (time.sec != prior_stamp_.sec) rate_trace_.flush();
      prior_stamp_ = time;
      prior_angles_ = joint_position_;
      prior_rates_ = joint_velocity_;
    }
  }
};

}  // namespace arm_hand_teleop

PLUGINLIB_EXPORT_CLASS(arm_hand_teleop::BoundedRevoluteHWSim, gazebo_ros_control::RobotHWSim)
