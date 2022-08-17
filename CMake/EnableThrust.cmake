find_package(Thrust REQUIRED CONFIG)
thrust_create_target(Thrust)

# I had an issue where CUDA provided headers were included before C++ system
# headers, and I am not sure why. However, adding the following line, taken
# from
#   https://stackoverflow.com/questions/32017715/how-can-i-force-cmake-to-use-c-header-files-in-usr-include-in-linux
# fixes the issue, by making sure that the CUDA headers are definitely included last:
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -idirafter/usr/include/cuda")
