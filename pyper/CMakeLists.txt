if(pybind11_FOUND)

   set(BINDINGS_DIR ${CMAKE_SOURCE_DIR}/pyper/bindings)

   pybind11_add_module(sampex SHARED bindings/sampler_bindings.cpp ../include/pepper/sampler.h)
   target_link_libraries(sampex PRIVATE Kokkos::kokkos pepperlib)

   install(TARGETS sampex DESTINATION ${CMAKE_INSTALL_LIBDIR})

endif()