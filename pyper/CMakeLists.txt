include_directories(${CMAKE_SOURCE_DIR})

pybind11_add_module(_core bindings.cpp)
target_link_libraries(_core PRIVATE pepperlib)
target_compile_definitions(_core PRIVATE VERSION_INFO=${PROJECT_VERSION})

# Install the compiled module into the package directory
install(TARGETS _core DESTINATION ${PYTHON_SITE}/pyper)
install(FILES 
  ${CMAKE_SOURCE_DIR}/pyper/__init__.py
  ${CMAKE_SOURCE_DIR}/pyper/bindings.cpp
  DESTINATION ${PYTHON_SITE}/pyper
  )
