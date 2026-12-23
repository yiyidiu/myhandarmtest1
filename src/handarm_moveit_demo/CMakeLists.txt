cmake_minimum_required(VERSION 3.0.2)
project(handarm_moveit_demo)

# Collision prediction and the QP run inside the live command deadline.
# An unspecified build type must not silently ship an unoptimized controller.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()


find_package(catkin REQUIRED COMPONENTS
  rospy
  roscpp
  moveit_core
  moveit_ros_planning
  moveit_msgs
  geometry_msgs
  sensor_msgs
  std_msgs
  std_srvs
  trajectory_msgs
  message_generation
)

catkin_python_setup()

add_message_files(
  FILES
  HamerHandPose.msg
  HandCommand.msg
)

generate_messages(
  DEPENDENCIES
  geometry_msgs
  std_msgs
)

catkin_package(
  CATKIN_DEPENDS geometry_msgs message_runtime moveit_core moveit_msgs
    moveit_ros_planning roscpp rospy sensor_msgs std_msgs std_srvs
    trajectory_msgs
)

include_directories(${catkin_INCLUDE_DIRS})

file(GLOB HANDARM_QPOASES_SOURCES third_party/qpOASES/src/*.cpp)
add_library(handarm_qpoases STATIC ${HANDARM_QPOASES_SOURCES})
target_include_directories(handarm_qpoases PUBLIC third_party/qpOASES/include)
target_compile_definitions(handarm_qpoases PRIVATE __NO_COPYRIGHT__ LINUX)

add_executable(full_robot_self_collision_guard
  src/full_robot_self_collision_guard.cpp)
add_dependencies(full_robot_self_collision_guard
  ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(full_robot_self_collision_guard ${catkin_LIBRARIES} handarm_qpoases)

catkin_install_python(PROGRAMS
  scripts/egm_position_reference_adapter.py
  scripts/hamer_input_adapter.py
  scripts/six_dof_trend_node.py
  scripts/gesture_isolation_node.py
  scripts/shared_control_node.py
  scripts/moveit_servo_output_adapter.py
  scripts/live_teleop_terminal_monitor.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

install(TARGETS full_robot_self_collision_guard
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

