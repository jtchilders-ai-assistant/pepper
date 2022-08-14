# BEGIN OF WORKAROUND - set dummy library root to disable error.
set(CMAKE_CUDA_COMPILER_LIBRARY_ROOT_FROM_NVVMIR_LIBRARY_DIR /usr/lib64)
# END OF WORKAROUND

# BEGIN OF WORKAROUND - enable cuda dynamic linking.
# Taken from https://git.rwth-aachen.de/acs/public/simulation/dpsim/dpsim/-/blob/master/CMakeLists.txt
# Starting with Cmake 3.17 we should be able to use
# set(CMAKE_CUDA_RUNTIME_LIBRARY_DEFAULT "SHARED") instead.
# However, this does not seem to work (tested with Cmake 3.24),
# so we keep the workaround.
set(CMAKE_CUDA_FLAGS "" CACHE STRING "")
if (CMAKE_CUDA_FLAGS)
  list(REMOVE_ITEM CMAKE_CUDA_FLAGS "-cudart static")
endif()
string(APPEND CMAKE_CUDA_FLAGS "-cudart shared")
# END OF WORKAROUND

enable_language(CUDA)

# BEGIN OF WORKAROUND - enable cuda dynamic linking.
# Taken from https://git.rwth-aachen.de/acs/public/simulation/dpsim/dpsim/-/blob/master/CMakeLists.txt
if (CMAKE_CUDA_HOST_IMPLICIT_LINK_LIBRARIES)
  list(REMOVE_ITEM CMAKE_CUDA_HOST_IMPLICIT_LINK_LIBRARIES "cudart_static")
  list(REMOVE_ITEM CMAKE_CUDA_HOST_IMPLICIT_LINK_LIBRARIES "cudadevrt")
  list(APPEND CMAKE_CUDA_HOST_IMPLICIT_LINK_LIBRARIES "cudart")
endif()
if (CMAKE_CUDA_IMPLICIT_LINK_LIBRARIES)
  list(REMOVE_ITEM CMAKE_CUDA_IMPLICIT_LINK_LIBRARIES "cudart_static")
  list(REMOVE_ITEM CMAKE_CUDA_IMPLICIT_LINK_LIBRARIES "cudadevrt")
  list(APPEND CMAKE_CUDA_IMPLICIT_LINK_LIBRARIES "cudart")
endif()
if (CUDA_LIBRARIES)
  list (REMOVE_ITEM CUDA_LIBRARIES "${CUDA_cudart_static_LIBRARY}")
  list (APPEND CUDA_LIBRARIES "${CUDA_CUDART_LIBRARY}")
endif()
# END OF WORKAROUND
