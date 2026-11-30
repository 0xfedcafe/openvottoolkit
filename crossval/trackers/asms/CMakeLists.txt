# ASMS (Vojir, Noskova and Matas, "Robust scale-adaptive mean-shift for tracking") with the
# TraX entry point of asms_vot.cpp. build.sh fetches the sources and gives their places:
#   ASMS_SOURCE     checkout of github.com/vojirt/asms
#   VOT_HEADER_DIR  folder with vot.h of github.com/votchallenge/integration
#   TRAX_HEADER     trax.h, TRAX_LIBRARY the static TraX library
cmake_minimum_required(VERSION 3.12)
project(asms_vot CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(ASMS_SOURCE "" CACHE PATH "checkout of github.com/vojirt/asms")
set(VOT_HEADER_DIR "" CACHE PATH "folder with vot.h")
set(TRAX_HEADER "" CACHE FILEPATH "trax.h")
set(TRAX_LIBRARY "" CACHE FILEPATH "static TraX library")

find_package(OpenCV REQUIRED core imgproc imgcodecs)
find_package(OpenMP REQUIRED)

add_library(color STATIC ${ASMS_SOURCE}/src/colotracker.cpp ${ASMS_SOURCE}/src/histogram.cpp ${ASMS_SOURCE}/src/region.cpp)
target_include_directories(color PUBLIC ${ASMS_SOURCE}/src ${OpenCV_INCLUDE_DIRS})
target_link_libraries(color ${OpenCV_LIBS} OpenMP::OpenMP_CXX)
target_compile_options(color PRIVATE -Wall -Wextra -O3)

get_filename_component(TRAX_INCLUDE ${TRAX_HEADER} DIRECTORY)
add_executable(asms_vot asms_vot.cpp)
target_include_directories(asms_vot PRIVATE ${ASMS_SOURCE} ${VOT_HEADER_DIR} ${TRAX_INCLUDE})
target_compile_definitions(asms_vot PRIVATE TRAX TRAX_STATIC_DEFINE)
target_link_libraries(asms_vot color ${OpenCV_LIBS} OpenMP::OpenMP_CXX ${TRAX_LIBRARY})
target_compile_options(asms_vot PRIVATE -Wall -Wextra -O3)
