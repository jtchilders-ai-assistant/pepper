find_package(Kokkos)
if (NOT Kokkos_FOUND)
  message(FATAL_ERROR "Cannot find Kokkos (see above for details). The main"
    " versions of Pepper require Kokkos to compile for various CPU and GPU"
    " architectures and make use of their parallel computing power. If you"
    " can't or don't want to provide Kokkos now, you can switch to the"
    " \"native\" version of Pepper (either by switching to the \"native\" git"
    " branch, `git checkout native`, or by downloading one of the \"native\""
    " release tarballs from https://gitlab.com/spice-mc/pepper/-/releases)."
    " The \"native\" versions do not require Kokkos, but can only be compiled"
    " for running on a single CPU thread or on GPU with CUDA support.")
endif()

# Remove system library from Kokkos::LIBDL. This is a hack that was necessary
# to compile on macOS with MacPorts-provided installations of Kokkos and
# clang-17. Otherwise the injected system header search path was used before
# the header search paths for clang-17, such that the wrong C headers were
# found eventually.
get_property(libdl_dirs TARGET Kokkos::LIBDL PROPERTY INTERFACE_INCLUDE_DIRECTORIES)
foreach(dir ${libdl_dirs})
  if(dir MATCHES "/Library/Developer/CommandLineTools/SDKs/.*.sdk/usr/include")
    message(STATUS "`${dir}` is found in the Kokkos-provided header search paths."
      " Will remove to ensure that this does not take precedence over the"
      " standard compiler toolchain header search paths.")
  else()
    list(APPEND new_libdl_dirs "${dir}")
  endif()
endforeach()
set_property(TARGET Kokkos::LIBDL PROPERTY INTERFACE_INCLUDE_DIRECTORIES "${new_libdl_dirs}")
