cmake_minimum_required(VERSION 3.24)

# Assemble the notices after the native payload and the UI have been staged.
# Run the same Go collector for local packages and release builds.
if(NOT OUTPUT_DIR OR NOT APP_LICENSE)
    message(FATAL_ERROR "OUTPUT_DIR and APP_LICENSE are required")
endif()
get_filename_component(OUTPUT_DIR "${OUTPUT_DIR}" ABSOLUTE)
get_filename_component(SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(BINARY_DIR "${SOURCE_DIR}/build/go-license")
find_program(GO_EXECUTABLE go REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/generate_go_license.cmake")

file(READ "${APP_LICENSE}" ui)
if(NOT ui)
    message(FATAL_ERROR "Empty app licenses: ${APP_LICENSE}")
endif()
set(notices "Ollama third-party notices\n\nDesktop UI\n==========\n\n${ui}\n")

# Include extensions such as JSON_LICENSE.MIT and METAL_CPP_LICENSE.txt.
file(GLOB licenses LIST_DIRECTORIES FALSE RELATIVE "${OUTPUT_DIR}"
    "${OUTPUT_DIR}/*_LICENSE*" "${OUTPUT_DIR}/*_NOTICE*" "${OUTPUT_DIR}/*_COPYING*")
list(REMOVE_ITEM licenses "THIRD_PARTY_NOTICES.txt")
foreach(required IN ITEMS GO_LICENSE LLAMA_CPP_LICENSE LLAMA_CPP_VENDORS_LICENSE CPP_HTTPLIB_LICENSE)
    if(NOT required IN_LIST licenses)
        message(FATAL_ERROR "Missing ${required} in ${OUTPUT_DIR}")
    endif()
endforeach()
foreach(license IN LISTS licenses)
    file(READ "${OUTPUT_DIR}/${license}" contents)
    if(NOT contents)
        message(FATAL_ERROR "Empty license: ${license}")
    endif()
    string(APPEND notices "\n${license}\n"
        "================================================================================\n"
        "${contents}\n")
endforeach()
file(WRITE "${OUTPUT_DIR}/THIRD_PARTY_NOTICES.txt" "${notices}")
