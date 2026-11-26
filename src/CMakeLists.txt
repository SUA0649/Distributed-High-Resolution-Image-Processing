#Min required version of cmake to be 3.15
cmake_minimum_required(VERSION 3.15)


#Just the project definition its just a string stating version name and what language its using standard way
project(DistributedHigh-ResolutionImageProcessing VERSION 1.0 LANGUAGES CXX)

#the ISO c++ version 17 will be followed, it tells the compiler to use c++ 17 features 
set(CMAKE_CXX_STANDARD 17)

#safety net if a user tries to use older compiler not supporting c++17 it will stop immediately 
set(CMAKE_CXX_STANDARD_REQUIRED ON)

#in general compilers use custom functions or shortcuts, here we turn them off
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)
find_package(MPI REQUIRED)

#Static object for the common module with the name common library which includes the two common files
add_library(common_library common/image_handler.cpp common/image_handler.hpp)

#makes life easier publicly announces where header files are located, no need to use nested directories in anywhere for the common header files
target_include_directories(common_library PUBLIC common)

#just the exectuable file name and from who it is compiled by
add_executable(testing main.cpp Sequential/gaussian_blur.cpp Parallel/gaussian_blur.cpp Sequential/edge_detection_sobel.cpp Sequential/image_sharpening.cpp Parallel/image_sharpening.cpp
    Sequential/algorithms_image.hpp
    Parallel/algorithms_image.hpp Parallel/edge_detection_sobel.cpp)


#now link the library module created earlier to the executable
target_link_libraries(testing PRIVATE common_library OpenMP::OpenMP_CXX)

# Hybrid MPI + OpenMP executable (also supports --seq for sequential baseline comparison)
add_executable(hybrid
    mpi_main.cpp
    Parallel/gaussian_blur.cpp
    Parallel/image_sharpening.cpp
    Parallel/edge_detection_sobel.cpp
    Parallel/algorithms_image.hpp
    Sequential/gaussian_blur.cpp
    Sequential/image_sharpening.cpp
    Sequential/edge_detection_sobel.cpp
    Sequential/algorithms_image.hpp
)
target_include_directories(hybrid PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(hybrid PRIVATE common_library OpenMP::OpenMP_CXX MPI::MPI_CXX)
