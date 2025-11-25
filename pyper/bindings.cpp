// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2024 Taylor Childers
// SPDX-FileCopyrightText: © 2025 Carla Lopez
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // For std::vector binding
#include "pepper/python_interface.h"
#include <iostream>

namespace py = pybind11;
using namespace Pepper;

// Wrapper function to parse command line arguments from Python to C++
Pyper* createSettings(std::vector<std::string> args) {
    std::vector<char*> cstrs;
    cstrs.reserve(args.size());
    for (std::string& s : args) {
        // Allocate memory for each argument's char*
        char* cstr = new char[s.size() + 1]; // +1 for null terminator
        std::strcpy(cstr, s.c_str());
        cstrs.push_back(cstr);
    }

    // Create Pyper instance
    int size = static_cast<int>(cstrs.size());
    int& argc = size;

    Pyper* obj = new Pyper(argc, cstrs.data());

    // Free allocated memory for char*
    for (char* cstr : cstrs) {
        delete[] cstr;
    }

    return obj;
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "Python bindings for python_interface.h";

    // Bind Pyper class
    py::class_<Pyper>(m, "Pyper")
        .def(py::init([](std::vector<std::string> args) {
            return createSettings(args);}))
        .def("process_batch", &Pyper::process_batch)
        .def("version", &Pyper::version)
        .def("random_numbers_per_batch", &Pyper::random_numbers_per_batch)
        .def("batch_size", &Pyper::batch_size)
        .def("n_batches", &Pyper::n_batches)
        .def("n_flavor_process_groups", &Pyper::n_flavor_process_groups)
        .def("helicity_blocks", &Pyper::helicity_blocks)
        .def("n_phase_space", &Pyper::n_phase_space)
        .def("rn_size", &Pyper::rn_size)
        .def("get_random_numbers_ptr", &Pyper::get_random_numbers_ptr)
        .def("set_flavor_process_group_index", &Pyper::set_flavor_process_group_index)
        .def("flavor_process_group_index", &Pyper::flavor_process_group_index)
        .def("flavor_process_group_name", &Pyper::flavor_process_group_name)
        .def("optimize", &Pyper::optimize)
        .def("finalize", &Pyper::finalize);
}
