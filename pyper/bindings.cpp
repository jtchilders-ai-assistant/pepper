#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // For std::vector binding
#include "pepper/python_interface.h"
#include <iostream>

namespace py = pybind11;
using namespace Pepper;

// Wrapper function to parse command line arguments from Python to C++
PythonInterface* createSettings(std::vector<std::string> args) {
    std::vector<char*> cstrs;
    cstrs.reserve(args.size());
    for (std::string& s : args) {
        // Allocate memory for each argument's char*
        char* cstr = new char[s.size() + 1]; // +1 for null terminator
        std::strcpy(cstr, s.c_str());
        cstrs.push_back(cstr);
    }

    // Create PythonInterface instance
    int size = static_cast<int>(cstrs.size());
    int& argc = size;

    PythonInterface* obj = new PythonInterface(argc, cstrs.data());

    // Free allocated memory for char*
    for (char* cstr : cstrs) {
        delete[] cstr;
    }

    return obj;
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "Python bindings for PythonInterface.h";

    // Bind PythonInterface class
    py::class_<PythonInterface>(m, "PythonInterface")
        .def(py::init([](std::vector<std::string> args) {
            return createSettings(args);}))
        .def("processRng", &PythonInterface::processRng)
        .def("version", &PythonInterface::version)
        .def("random_numbers_per_batch", &PythonInterface::random_numbers_per_batch)
        .def("batch_size", &PythonInterface::batch_size)
        .def("finalize", &PythonInterface::finalize);
}
