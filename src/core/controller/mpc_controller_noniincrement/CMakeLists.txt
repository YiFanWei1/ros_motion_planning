cmake_minimum_required(VERSION 3.0.2)
project(mpc_controller_noniincrement)

## Compile as C++11
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

## Find catkin macros and libraries
find_package(catkin REQUIRED COMPONENTS
  roscpp
  tf2_ros
  costmap_2d
  nav_core
  nav_msgs
  geometry_msgs
  visualization_msgs
  pluginlib
)

## OSQP for QP solver
find_package(OSQP REQUIRED)

## Eigen3 for linear algebra
find_package(Eigen3 REQUIRED)

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES mpc_controller_noniincrement
  CATKIN_DEPENDS
    roscpp
    tf2_ros
    costmap_2d
    nav_core
    nav_msgs
    geometry_msgs
    visualization_msgs
    pluginlib
  DEPENDS Eigen3 OSQP
)

###########
## Build ##
###########

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
  ${OSQP_INCLUDE_DIRS}
)

add_library(${PROJECT_NAME}
  src/mpc_controller_noniincrement.cpp
)

target_link_libraries(${PROJECT_NAME}
  ${catkin_LIBRARIES}
  ${OSQP_LIBRARIES}
)

#############
## Install ##
#############

install(TARGETS ${PROJECT_NAME}
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY include/${PROJECT_NAME}/
  DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
  FILES_MATCHING PATTERN "*.h"
)

install(FILES
  plugin.xml
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
