if(pybind11_FOUND)

   set(BINDINGS_DIR ${CMAKE_SOURCE_DIR}/pyper/bindings)

   pybind11_add_module(sampex SHARED bindings/sampler_bindings.cpp ../include/pepper/sampler.h)
   target_link_libraries(sampex PRIVATE Kokkos::kokkos pepperlib)

   install(TARGETS sampex DESTINATION ${CMAKE_INSTALL_LIBDIR})

   # Find Python interpreter and get version
   find_package(PythonInterp REQUIRED)
   execute_process(
     COMMAND ${PYTHON_EXECUTABLE} -c "import sys; print('{}.{}'.format(sys.version_info[0], sys.version_info[1]))"
     OUTPUT_VARIABLE PYTHON_VERSION_SHORT
     OUTPUT_STRIP_TRAILING_WHITESPACE
   )

   # Construct the local site-packages directory under CMAKE_INSTALL_PREFIX
   set(PYTHON_LOCAL_SITE_PACKAGES "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/python${PYTHON_VERSION_SHORT}/site-packages")

   # Ensure the directory exists
   file(MAKE_DIRECTORY ${PYTHON_LOCAL_SITE_PACKAGES})

   # Install the compiled module into the package directory
   install(TARGETS sampex
           LIBRARY DESTINATION ${PYTHON_LOCAL_SITE_PACKAGES}
           )

   # Install the Python files
   install(DIRECTORY pyper/ DESTINATION ${PYTHON_LOCAL_SITE_PACKAGES}/pyper)

endif()