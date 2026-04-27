cmake_minimum_required(VERSION 3.20)
project(quads LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Eigen (system-installed)
find_package(Eigen3 3.4 REQUIRED NO_MODULE)

# SuiteSparse / CHOLMOD for the stripe factorization.  Optional: if not
# found we fall back to Eigen's SimplicialLDLT in stripe_pattern.cpp.
# Homebrew layout on macOS: headers in $prefix/include/suitesparse,
# libs in $prefix/lib.  `brew install suite-sparse` provides both.
find_path(CHOLMOD_INCLUDE_DIR cholmod.h
    PATHS /opt/homebrew/include/suitesparse /usr/local/include/suitesparse
          /usr/include/suitesparse
    DOC "Path to cholmod.h")
find_library(CHOLMOD_LIBRARY NAMES cholmod
    PATHS /opt/homebrew/lib /usr/local/lib /usr/lib
    DOC "cholmod library")
if (CHOLMOD_INCLUDE_DIR AND CHOLMOD_LIBRARY)
    message(STATUS "CHOLMOD found: ${CHOLMOD_LIBRARY}")
    set(HAVE_CHOLMOD TRUE)
else()
    message(STATUS "CHOLMOD not found — stripe factorization will use Eigen SimplicialLDLT")
    set(HAVE_CHOLMOD FALSE)
endif()

# Spectra (header-only eigenvalue solver)
include(FetchContent)
FetchContent_Declare(
    spectra
    GIT_REPOSITORY https://github.com/yixuan/spectra.git
    GIT_TAG        v1.0.1
)
FetchContent_MakeAvailable(spectra)

# Polyscope (visualization)
FetchContent_Declare(
    polyscope
    GIT_REPOSITORY https://github.com/nmwsharp/polyscope.git
    GIT_TAG        v2.3.0
)
FetchContent_MakeAvailable(polyscope)

# Google Test
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
)
FetchContent_MakeAvailable(googletest)

# Core library (no Polyscope dependency)
add_library(quads_core STATIC
    src/mesh.cpp
    src/operators.cpp
    src/cross_field.cpp
    src/stripe_pattern.cpp
    src/trivial_connection.cpp
    src/streamlines.cpp
    src/layout.cpp
    src/quad_extract.cpp
)
target_include_directories(quads_core PUBLIC src)
target_link_libraries(quads_core PUBLIC
    Eigen3::Eigen
    Spectra
)
if (HAVE_CHOLMOD)
    target_include_directories(quads_core PUBLIC ${CHOLMOD_INCLUDE_DIR})
    target_link_libraries(quads_core PUBLIC ${CHOLMOD_LIBRARY})
    target_compile_definitions(quads_core PUBLIC QUADS_HAS_CHOLMOD=1
                                                  EIGEN_USE_CHOLMOD=1)
endif()

# Main executable (with Polyscope)
add_executable(quads src/main.cpp)
target_link_libraries(quads PRIVATE quads_core polyscope)

# Tests
enable_testing()
add_executable(quads_test
    tests/test_mesh.cpp
    tests/test_operators.cpp
    tests/test_stripe.cpp
    tests/test_homology.cpp
    tests/test_trivial_connection.cpp
)
target_link_libraries(quads_test PRIVATE quads_core GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(quads_test)

# Debug diagnostics
add_executable(quads_debug tests/test_debug.cpp)
target_link_libraries(quads_debug PRIVATE quads_core)

add_executable(quads_hopf_test tests/test_hopf.cpp)
target_link_libraries(quads_hopf_test PRIVATE quads_core)

add_executable(quads_viz_test tests/test_viz.cpp)
target_link_libraries(quads_viz_test PRIVATE quads_core)

add_executable(quads_rho_test tests/test_rho.cpp)
target_link_libraries(quads_rho_test PRIVATE quads_core)

add_executable(quads_index_test tests/test_index.cpp)
target_link_libraries(quads_index_test PRIVATE quads_core)

add_executable(quads_spinning_test tests/test_spinning.cpp)
target_link_libraries(quads_spinning_test PRIVATE quads_core)

add_executable(quads_hodge_test tests/test_hodge_project.cpp)
target_link_libraries(quads_hodge_test PRIVATE quads_core)

add_executable(quads_extract_test tests/test_quad_extract.cpp)
target_link_libraries(quads_extract_test PRIVATE quads_core)



