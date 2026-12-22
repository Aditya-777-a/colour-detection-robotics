cmake_minimum_required(VERSION 3.16)
project(smart_robot_vision CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui videoio)

add_executable(colour_detect main.cpp)
target_link_libraries(colour_detect PRIVATE ${OpenCV_LIBS})
target_compile_options(colour_detect PRIVATE -O3 -march=native -DNDEBUG -Wall)
