cmake_minimum_required(VERSION 3.22)
project(PhotoOpenCV LANGUAGES CXX)

find_package(OpenCV 4.12.0 EXACT REQUIRED COMPONENTS core imgproc features2d calib3d)
add_library(PhotoOpenCV SHARED PhotoOpenCV.cpp)
target_compile_features(PhotoOpenCV PRIVATE cxx_std_17)
target_link_libraries(PhotoOpenCV PRIVATE ${OpenCV_LIBS})
set_target_properties(PhotoOpenCV PROPERTIES CXX_VISIBILITY_PRESET hidden)

if(ANDROID)
    target_link_options(PhotoOpenCV PRIVATE -Wl,--exclude-libs,ALL)
endif()
