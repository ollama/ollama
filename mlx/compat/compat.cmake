# Shared pins and patch inputs for the superbuild and standalone MLX builds.
get_filename_component(_ollama_mlx_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(_ollama_mlx_applier "${_ollama_mlx_root}/cmake/apply-git-patches.cmake")

function(ollama_mlx_patch_hash patch_dir output)
    if(NOT CMAKE_SCRIPT_MODE_FILE)
        set(_glob_options CONFIGURE_DEPENDS)
    endif()
    file(GLOB_RECURSE _patches ${_glob_options} "${patch_dir}/*.patch")
    list(SORT _patches)
    file(SHA256 "${_ollama_mlx_applier}" _inputs)
    foreach(_patch IN LISTS _patches)
        file(RELATIVE_PATH _name "${patch_dir}" "${_patch}")
        file(SHA256 "${_patch}" _hash)
        string(APPEND _inputs "\n${_name}:${_hash}")
    endforeach()
    if(NOT CMAKE_SCRIPT_MODE_FILE)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
            ${_patches} "${_ollama_mlx_applier}")
    endif()
    string(SHA256 _hash "${_inputs}")
    set(${output} "${_hash}" PARENT_SCOPE)
endfunction()

if(CMAKE_SCRIPT_MODE_FILE)
    if(NOT DEFINED PATCH_DIR OR NOT DEFINED PATCH_INPUT_HASH)
        message(FATAL_ERROR "MLX patch command requires PATCH_DIR and PATCH_INPUT_HASH")
    endif()
    ollama_mlx_patch_hash("${PATCH_DIR}" _hash)
    if(NOT _hash STREQUAL PATCH_INPUT_HASH)
        message(FATAL_ERROR "${PATCH_LABEL}: patch inputs changed; rerun CMake configuration.")
    endif()
    # Do not silently keep removed or superseded patches in a retained tree.
    set(_stamp ".ollama-compat-patches.sha256")
    if(EXISTS "${_stamp}")
        file(READ "${_stamp}" _previous)
        if(NOT _previous STREQUAL _hash)
            get_filename_component(_source "." ABSOLUTE)
            message(FATAL_ERROR
                "${PATCH_LABEL}: patch inputs changed for retained source ${_source}. "
                "Use a fresh source directory and rerun CMake; sources were not reset.")
        endif()
    endif()
    include("${_ollama_mlx_applier}")
    if(NOT EXISTS "${_stamp}")
        file(WRITE "${_stamp}" "${_hash}")
    endif()
    return()
endif()

foreach(_name IN ITEMS MLX MLX_C)
    file(READ "${_ollama_mlx_root}/${_name}_VERSION" OLLAMA_${_name}_GIT_TAG)
    string(STRIP "${OLLAMA_${_name}_GIT_TAG}" OLLAMA_${_name}_GIT_TAG)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${_ollama_mlx_root}/${_name}_VERSION")
    string(TOLOWER "${_name}" _dependency)
    string(REPLACE "_" "-" _dependency "${_dependency}")
    set(_patch_dir "${CMAKE_CURRENT_LIST_DIR}/${_dependency}")
    ollama_mlx_patch_hash("${_patch_dir}" _hash)
    set(OLLAMA_${_name}_COMPAT_PATCH_INPUT
        "${CMAKE_CURRENT_BINARY_DIR}/${_dependency}-compat-patches.sha256")
    file(CONFIGURE OUTPUT "${OLLAMA_${_name}_COMPAT_PATCH_INPUT}" CONTENT "${_hash}\n")
    set(OLLAMA_${_name}_COMPAT_PATCH_COMMAND
        ${CMAKE_COMMAND}
            "-DPATCH_DIR=${_patch_dir}"
            "-DPATCH_LABEL=mlx/compat/${_dependency}"
            "-DPATCH_INPUT_HASH=${_hash}"
            -P "${CMAKE_CURRENT_LIST_FILE}")
endforeach()
