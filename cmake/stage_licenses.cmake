cmake_minimum_required(VERSION 3.24)

# Keep native notices available for both the CLI and desktop packages, outside
# the tree copied into the final archive or installer.
if(NOT PAYLOAD_DIR OR NOT LICENSE_DIR)
    message(FATAL_ERROR "PAYLOAD_DIR and LICENSE_DIR are required")
endif()

# Include extensions such as JSON_LICENSE.MIT and METAL_CPP_LICENSE.txt.
get_filename_component(PAYLOAD_DIR "${PAYLOAD_DIR}" ABSOLUTE)
file(GLOB licenses LIST_DIRECTORIES FALSE RELATIVE "${PAYLOAD_DIR}"
    "${PAYLOAD_DIR}/*_LICENSE*" "${PAYLOAD_DIR}/*_NOTICE*" "${PAYLOAD_DIR}/*_COPYING*")
file(MAKE_DIRECTORY "${LICENSE_DIR}")
foreach(license IN LISTS licenses)
    file(RENAME "${PAYLOAD_DIR}/${license}" "${LICENSE_DIR}/${license}")
endforeach()
