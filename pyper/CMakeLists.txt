if(pybind11_FOUND)

   set(BINDINGS_DIR ${CMAKE_SOURCE_DIR}/pyper/bindings)

   pybind11_add_module(sampex SHARED bindings/sampler_bindings.cpp ../include/pepper/sampler.h)
   target_link_libraries(sampex PRIVATE Kokkos::kokkos pepperlib)

   install(TARGETS sampex DESTINATION ${CMAKE_INSTALL_LIBDIR})

   set(PYTHON_VERSION_SHORT "${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}")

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
