cmake_minimum_required(VERSION 3.15)
project(pyper LANGUAGES CXX)
if(pybind11_FOUND)
    include_directories(${CMAKE_SOURCE_DIR})

    pybind11_add_module(_core bindings.cpp)
    target_link_libraries(_core PRIVATE pepperlib)
    target_compile_definitions(_core PRIVATE VERSION_INFO=${PROJECT_VERSION})

    # Install the compiled module into the package directory
    install(TARGETS _core DESTINATION pyper)
    install(FILES 
        ${CMAKE_SOURCE_DIR}/pyper/__init__.py
        ${CMAKE_SOURCE_DIR}/pyper/bindings.cpp
        DESTINATION pyper
    )
    message(STATUS "Pyper module built successfully.")
endif()
