cmake_minimum_required(VERSION 3.16)
project(edgevlm_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(EDGEVLM_BUILD_RUNTIME "Build the ONNX Runtime + OpenCV detector binary (needs both SDKs)" ON)
set(ORT_ROOT "" CACHE PATH "Folder of the unpacked ONNX Runtime C/C++ release (contains include/ and lib/)")

add_library(edgevlm_core INTERFACE)
target_include_directories(edgevlm_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---- Step 1: logic tests, depend on nothing but a C++17 compiler ---------------------------------
enable_testing()
add_executable(test_postprocess tests/test_postprocess.cpp)
target_link_libraries(test_postprocess PRIVATE edgevlm_core)
add_test(NAME postprocess COMMAND test_postprocess)

# ---- Step 2: the real detector binary ------------------------------------------------------------
if(EDGEVLM_BUILD_RUNTIME)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

  find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h
            HINTS "${ORT_ROOT}/include" "${ORT_ROOT}/include/onnxruntime" /usr/include/onnxruntime /usr/local/include/onnxruntime)
  find_library(ORT_LIBRARY onnxruntime HINTS "${ORT_ROOT}/lib" /usr/lib /usr/local/lib)
  if(NOT ORT_INCLUDE_DIR OR NOT ORT_LIBRARY)
    message(FATAL_ERROR "ONNX Runtime not found. Pass -DORT_ROOT=<folder> (see cpp/README.md) or -DEDGEVLM_BUILD_RUNTIME=OFF")
  endif()

  add_executable(edgevlm_detect src/main.cpp src/ort_yolo_detector.cpp)
  target_include_directories(edgevlm_detect PRIVATE ${ORT_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(edgevlm_detect PRIVATE edgevlm_core ${ORT_LIBRARY} ${OpenCV_LIBS})

  if(WIN32)  # the exe needs onnxruntime.dll next to it
    add_custom_command(TARGET edgevlm_detect POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_ROOT}/lib/onnxruntime.dll" $<TARGET_FILE_DIR:edgevlm_detect>)
  endif()
endif()
