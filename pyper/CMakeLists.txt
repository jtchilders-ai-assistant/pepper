cmake_minimum_required(VERSION 3.15)
project(pyper LANGUAGES CXX)
if(pybind11_FOUND)
    include_directories(${CMAKE_SOURCE_DIR})

    pybind11_add_module(_core bindings.cpp)
    target_link_libraries(_core PRIVATE pepperlib)
    target_compile_definitions(_core PRIVATE VERSION_INFO=${PROJECT_VERSION})

    # Find relative import path for the module
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "if True:
        from distutils import sysconfig as sc
        print(sc.get_python_lib(prefix='', plat_specific=True))"
        OUTPUT_VARIABLE PYTHON_SITE
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )

    # Install the compiled module into the package directory
    install(TARGETS _core DESTINATION ${PYTHON_SITE}/pyper)
    install(FILES 
        ${CMAKE_SOURCE_DIR}/pyper/__init__.py
        ${CMAKE_SOURCE_DIR}/pyper/bindings.cpp
        DESTINATION ${PYTHON_SITE}/pyper
    )

    message(STATUS "Pyper module will be installed in ${CMAKE_INSTALL_PREFIX}/${PYTHON_SITE}/pyper.")
endif()
