cmake_minimum_required(VERSION 3.14)
project(opengp-engine LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(OPENGP_PYTHON "Build optional Python pybind11 module (opengp_native)" OFF)
if (OPENGP_PYTHON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# -----------------------------------------------------------------------------
# 1. Self-Contained Vendor: GGML & GGUF (In-Tree)
# -----------------------------------------------------------------------------
add_subdirectory(vendor/ggml)

# -----------------------------------------------------------------------------
# 2. Modular Perception Engine Core Library
# -----------------------------------------------------------------------------
add_library(opengp_perception_core STATIC
    src/perception/tokenizer_config.cpp
    src/perception/prompt_template.cpp
    src/perception/dynamic_regex.cpp
    src/perception/bpe_engine.cpp
    src/perception/embed_table.cpp
    src/perception/perception_pipeline.cpp
)

target_include_directories(opengp_perception_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/ggml/include"
)
target_link_libraries(opengp_perception_core PUBLIC ggml)

# -----------------------------------------------------------------------------
# 3. Dedicated Perception Engine CLI Executable
# -----------------------------------------------------------------------------
add_executable(opengp_perception src/perception/main_perception.cpp)
target_link_libraries(opengp_perception PRIVATE opengp_perception_core)

# -----------------------------------------------------------------------------
# 4. Modular Reasoner Engine Core Library (Phase 2)
# -----------------------------------------------------------------------------
add_library(opengp_reasoner_core STATIC
    src/reasoner/backend_selector.cpp
    src/reasoner/model_config.cpp
    src/reasoner/weight_store.cpp
    src/reasoner/kv_cache.cpp
    src/reasoner/recurrent_cache.cpp
    src/reasoner/layer_graph.cpp
    src/reasoner/reasoner_engine.cpp
    src/reasoner/system_probe.cpp
)

target_include_directories(opengp_reasoner_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(opengp_reasoner_core PUBLIC ggml opengp_perception_core)

# -----------------------------------------------------------------------------
# 5. Dedicated Reasoner Engine CLI Executable
# -----------------------------------------------------------------------------
add_executable(opengp_reasoner src/reasoner/main_reasoner.cpp)
target_link_libraries(opengp_reasoner PRIVATE opengp_reasoner_core)

# -----------------------------------------------------------------------------
# 6. Modular Responder Engine Core Library (Phase 3)
# -----------------------------------------------------------------------------
add_library(opengp_responder_core STATIC
    src/responder/lm_head.cpp
    src/responder/sampler.cpp
    src/responder/detokenizer.cpp
    src/responder/responder_engine.cpp
)

target_include_directories(opengp_responder_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(opengp_responder_core PUBLIC ggml opengp_perception_core opengp_reasoner_core)

# -----------------------------------------------------------------------------
# 7. Unified End-to-End Inference CLI Executable (Phase 1 -> 2 -> 3)
# -----------------------------------------------------------------------------
add_executable(opengp_infer src/responder/main_infer.cpp)
target_link_libraries(opengp_infer PRIVATE opengp_responder_core)

# -----------------------------------------------------------------------------
# 8. Optional Python Bindings (pybind11 -> opengp_native)
# -----------------------------------------------------------------------------
if (OPENGP_PYTHON)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

    find_package(pybind11 CONFIG QUIET)
    if (NOT pybind11_FOUND)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
            OUTPUT_VARIABLE _PYBIND11_CMAKE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
            RESULT_VARIABLE _PYBIND11_PY_RC
        )
        if (_PYBIND11_PY_RC EQUAL 0 AND EXISTS "${_PYBIND11_CMAKE_DIR}")
            list(APPEND CMAKE_PREFIX_PATH "${_PYBIND11_CMAKE_DIR}")
            find_package(pybind11 CONFIG QUIET)
        endif()
    endif()
    if (NOT pybind11_FOUND)
        include(FetchContent)
        FetchContent_Declare(
            pybind11
            GIT_REPOSITORY https://github.com/pybind/pybind11.git
            GIT_TAG v2.13.6
        )
        FetchContent_MakeAvailable(pybind11)
    endif()

    pybind11_add_module(opengp_native MODULE python/bindings.cpp)
    target_link_libraries(opengp_native PRIVATE
        opengp_perception_core
        opengp_reasoner_core
        opengp_responder_core
    )
    set_target_properties(opengp_native PROPERTIES
        CXX_VISIBILITY_PRESET "hidden"
        VISIBILITY_INLINES_HIDDEN ON
    )
endif()
