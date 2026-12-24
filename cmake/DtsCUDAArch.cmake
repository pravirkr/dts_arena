# Resolve DTS_CUDA_ARCHITECTURES for validation (sm_50+ on CUDA 12, sm_75+ on CUDA 13).

if(DTS_CUDA_ARCH_INCLUDED)
  return()
endif()
set(DTS_CUDA_ARCH_INCLUDED TRUE)

set(DTS_MIN_CUDA_ARCH 50)

function(_dts_query_native_gpu_arch out_var)
  set(arch_value "")
  find_program(dts_nvsmi_exe nvidia-smi)
  if(dts_nvsmi_exe)
    execute_process(
      COMMAND ${dts_nvsmi_exe} --query-gpu=compute_cap --format=csv,noheader
      OUTPUT_VARIABLE smi_output
      RESULT_VARIABLE smi_status
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET
    )
    if(smi_status EQUAL 0 AND smi_output MATCHES "^([0-9]+)\\.([0-9]+)")
      math(EXPR arch_value "${CMAKE_MATCH_1} * 10 + ${CMAKE_MATCH_2}")
    endif()
  endif()
  set(${out_var} "${arch_value}" PARENT_SCOPE)
endfunction()

function(dts_validate_cuda_architectures)
  set(raw_archs "${DTS_CUDA_ARCHITECTURES}")
  set(resolved "")
  if(raw_archs STREQUAL "native")
    _dts_query_native_gpu_arch(native_arch)
    if(native_arch)
      list(APPEND resolved "${native_arch}")
    else()
      message(FATAL_ERROR "DTS_CUDA_ARCHITECTURES=native, but nvidia-smi reports no GPU. "
                          "Specify numeric archs (e.g. 80;89) or set DTS_CUDA=OFF.")
    endif()
  elseif(raw_archs MATCHES "^(all-major|all)$")
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
      list(APPEND resolved "75")
    else()
      list(APPEND resolved "70")
    endif()
  else()
    string(REPLACE "," ";" arch_list "${raw_archs}")
    foreach(entry IN LISTS arch_list)
      string(STRIP "${entry}" entry)
      if(entry MATCHES "^[0-9]+$")
        list(APPEND resolved "${entry}")
      endif()
    endforeach()
  endif()

  if(resolved STREQUAL "")
    message(FATAL_ERROR "Could not parse DTS_CUDA_ARCHITECTURES='${raw_archs}'.")
  endif()

  foreach(arch_int IN LISTS resolved)
    if(arch_int LESS DTS_MIN_CUDA_ARCH)
      message(FATAL_ERROR "sm_${arch_int} is below minimum sm_${DTS_MIN_CUDA_ARCH}.")
    endif()
    if(arch_int LESS 75 AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
      message(FATAL_ERROR "CUDA ${CMAKE_CUDA_COMPILER_VERSION} dropped sm_${arch_int} (requires sm_75+).")
    endif()
  endforeach()
  message(STATUS "CUDA architectures validated: ${DTS_CUDA_ARCHITECTURES} (resolved: ${resolved})")
endfunction()
