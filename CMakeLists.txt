cmake_minimum_required(VERSION 3.16)
project(hnsw_merge CXX)
set(CMAKE_CXX_STANDARD 20)

add_executable(hnsw_merge
    src/hnsw.cpp
    src/merge_algorithms.cpp
    experiments/main.cpp
)

# Both src/ (for .hpp files) and experiments/ are on the include path.
# Adjust these paths if your layout differs.
target_include_directories(hnsw_merge PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/experiments
)

target_compile_options(hnsw_merge PRIVATE -O3 -march=native)

# OpenMP
find_package(OpenMP REQUIRED)
target_link_libraries(hnsw_merge OpenMP::OpenMP_CXX)

# nlohmann/json
find_package(nlohmann_json QUIET)
if(nlohmann_json_FOUND)
    target_link_libraries(hnsw_merge nlohmann_json::nlohmann_json)
else()
    target_include_directories(hnsw_merge PRIVATE /usr/include/nlohmann)
endif()
