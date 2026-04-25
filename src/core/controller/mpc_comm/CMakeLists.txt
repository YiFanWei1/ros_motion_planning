cmake_minimum_required(VERSION 3.0.2)
project(mpc_comm)

# ---------------------------------------------------------------------------
# 构建配置：获取项目根目录路径
# ---------------------------------------------------------------------------
get_filename_component(PROJECT_ROOT_DIR ${CMAKE_SOURCE_DIR} DIRECTORY)

# ---------------------------------------------------------------------------
# Conan 依赖管理（如果项目使用 Conan）
# ---------------------------------------------------------------------------
include(${PROJECT_ROOT_DIR}/3rd/conanbuildinfo.cmake)
conan_basic_setup()

# ---------------------------------------------------------------------------
# 查找 ROS 包依赖
# ---------------------------------------------------------------------------
find_package(catkin REQUIRED COMPONENTS
  angles
  costmap_2d
  geometry_msgs
  nav_core
  nav_msgs
  pluginlib
  roscpp
  tf2_geometry_msgs
  tf2_ros
  base_local_planner
  controller
  system_config
)

# Eigen3 用于矩阵运算（线性代数、稀疏矩阵等）
find_package(Eigen3 REQUIRED)

# ---------------------------------------------------------------------------
# Catkin 包声明：声明本包导出的 include 目录和依赖
# ---------------------------------------------------------------------------
catkin_package(
  INCLUDE_DIRS include
  CATKIN_DEPENDS controller system_config
)

# ---------------------------------------------------------------------------
# 添加 include 目录（供本包内部使用）
# ---------------------------------------------------------------------------
include_directories(
  include
  ${catkin_INCLUDE_DIRS}
)

# ---------------------------------------------------------------------------
# 构建共享库：mpc_comm
# 只需编译 src/mpc_comm.cpp 一个源文件
# ---------------------------------------------------------------------------
add_library(${PROJECT_NAME}
  src/mpc_comm.cpp
)

# ---------------------------------------------------------------------------
# 配置 Eigen3 头文件路径（Eigen 为纯头文件库，无需 linking）
# ---------------------------------------------------------------------------
target_include_directories(${PROJECT_NAME} PUBLIC
  ${CONAN_INCLUDE_DIRS}
)

# ---------------------------------------------------------------------------
# 链接 catkin 和 Conan 依赖库
# ---------------------------------------------------------------------------
target_link_libraries(${PROJECT_NAME}
  ${catkin_LIBRARIES}
  ${CONAN_LIBS}
)
