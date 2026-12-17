# =============================================================================
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# =============================================================================

# Collect includes in target/dependency order. Source builds can split a namespace
# (notably scada/) across several targets, while installed packages share one root.
function(_wholegraph_scada_include_dirs target visited includes_out visited_out)
  get_target_property(aliased_target "${target}" ALIASED_TARGET)
  if(aliased_target)
    set(target "${aliased_target}")
  endif()
  if(target IN_LIST visited)
    set(${includes_out} "" PARENT_SCOPE)
    set(${visited_out} "${visited}" PARENT_SCOPE)
    return()
  endif()
  list(APPEND visited "${target}")

  set(includes)
  get_target_property(target_includes "${target}" INTERFACE_INCLUDE_DIRECTORIES)
  if(target_includes)
    foreach(dir IN LISTS target_includes)
      if(dir MATCHES "^\\$<INSTALL_INTERFACE:.*>$")
        continue()
      endif()
      string(REGEX REPLACE "^\\$<BUILD(_LOCAL)?_INTERFACE:(.*)>$" "\\2" dir "${dir}")
      if(dir MATCHES "\\$<")
        message(FATAL_ERROR "Cannot resolve SCADA NVRTC include directory '${dir}' on ${target}")
      endif()
      list(APPEND includes "${dir}")
    endforeach()
  endif()

  get_target_property(dependencies "${target}" INTERFACE_LINK_LIBRARIES)
  if(dependencies)
    foreach(dependency IN LISTS dependencies)
      string(REGEX REPLACE "^\\$<(LINK_ONLY|BUILD_INTERFACE|BUILD_LOCAL_INTERFACE|TARGET_NAME_IF_EXISTS):(.*)>$"
                           "\\2" dependency "${dependency}")
      if(TARGET "${dependency}")
        _wholegraph_scada_include_dirs("${dependency}" "${visited}" child_includes visited)
        list(APPEND includes ${child_includes})
      endif()
    endforeach()
  endif()
  list(REMOVE_DUPLICATES includes)
  set(${includes_out} "${includes}" PARENT_SCOPE)
  set(${visited_out} "${visited}" PARENT_SCOPE)
endfunction()

function(wholegraph_prepare_scada_nvrtc_headers target output_var)
  _wholegraph_scada_include_dirs("${target}" "" include_dirs visited)
  set(output_dir "${CMAKE_CURRENT_BINARY_DIR}/_scada_nvrtc_includes")
  # Recreate only this generated tree so reconfiguring with a different SCADA
  # package cannot retain headers from the previously selected package.
  file(REMOVE_RECURSE "${output_dir}")
  file(MAKE_DIRECTORY "${output_dir}")
  # Copy lower-priority roots first so duplicate headers follow compiler precedence.
  list(REVERSE include_dirs)
  foreach(dir IN LISTS include_dirs)
    foreach(namespace scada gdakis psa)
      if(IS_DIRECTORY "${dir}/${namespace}")
        file(GLOB_RECURSE headers FOLLOW_SYMLINKS LIST_DIRECTORIES FALSE CONFIGURE_DEPENDS
             RELATIVE "${dir}" "${dir}/${namespace}/*")
        foreach(header IN LISTS headers)
          cmake_path(GET header PARENT_PATH parent)
          file(MAKE_DIRECTORY "${output_dir}/${parent}")
          configure_file("${dir}/${header}" "${output_dir}/${header}" COPYONLY)
        endforeach()
      endif()
    endforeach()
  endforeach()
  foreach(namespace scada gdakis psa)
    if(NOT IS_DIRECTORY "${output_dir}/${namespace}")
      message(FATAL_ERROR "${target} does not provide the ${namespace}/ headers needed by SCADA NVRTC")
    endif()
  endforeach()
  set(${output_var} "${output_dir}" PARENT_SCOPE)
endfunction()
