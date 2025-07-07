#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // For std::vector binding
#include "pepper/python_interface.h"
#include <iostream>

namespace py = pybind11;
using namespace Pepper;

struct TensorData {
    uintptr_t data_ptr;
    std::size_t size;
};

// Wrapper function to parse command line arguments from Python to C++
Python_Interface* createSettings(std::vector<std::string> args) {
    std::vector<char*> cstrs;
    cstrs.reserve(args.size());
    for (std::string& s : args) {
        // Allocate memory for each argument's char*
        char* cstr = new char[s.size() + 1]; // +1 for null terminator
        std::strcpy(cstr, s.c_str());
        cstrs.push_back(cstr);
    }

    // Create Python_Interface instance
    int size = static_cast<int>(cstrs.size());
    int& argc = size;

    Python_Interface* obj = new Python_Interface(argc, cstrs.data());

    // Free allocated memory for char*
    for (char* cstr : cstrs) {
        delete[] cstr;
    }

    return obj;
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "Python bindings for python_interface.h";

    // Bind Python_Interface class
    py::class_<Python_Interface>(m, "Python_Interface")
        .def(py::init([](std::vector<std::string> args) {
            return createSettings(args);}))
        .def("processRng", &Python_Interface::processRng)
        .def("dummyProcess", &Python_Interface::dummyProcess)
        .def("version", &Python_Interface::version)
        .def("random_numbers_per_batch", &Python_Interface::random_numbers_per_batch)
        .def("batch_size", &Python_Interface::batch_size)
        .def("finalize", &Python_Interface::finalize);

    // Register the TensorData structure
    // TODO: may be unused, consider removing if not needed
    py::class_<TensorData>(m, "TensorData")
        .def(py::init<>())  // Default constructor
        .def_readwrite("data_ptr", &TensorData::data_ptr, "Device pointer to the data")
        .def_readwrite("size", &TensorData::size, "Size of the data array");
}
