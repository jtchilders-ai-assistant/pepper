#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // For std::vector binding
#include "pepper/python_interface.h"
#include "Kokkos_Core.hpp"
#include <iostream>

namespace py = pybind11;
using namespace Pepper;

struct TensorData {
    uintptr_t data_ptr;
    std::size_t size;
};

void processRng(Python_Interface& self, TensorData& input, TensorData& output) {

    double* actual_input_ptr = reinterpret_cast<double*>(input.data_ptr);
    double* actual_output_ptr = reinterpret_cast<double*>(output.data_ptr);

    // access tensor data from pytorch
    Kokkos::View<double*, Kokkos::DefaultExecutionSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> input_view(actual_input_ptr, input.size);
    Kokkos::View<double*, Kokkos::DefaultExecutionSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> output_view(actual_output_ptr, output.size);

    // print input on device
    Kokkos::parallel_for("input",input_view.extent(0), KOKKOS_LAMBDA (int i) {
        // only first, last, and fourth elements will be printed
        if (i == 0 || i == input_view.extent(0) - 1 || i == 3)
            printf("i = %d, input = %f\n", i, input_view(i));
    });

    // run evaluate function
    Kokkos::View<double*, Kokkos::DefaultExecutionSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> u_result(self.evaluate(input_view));

    // print result on device
    Kokkos::parallel_for("output",u_result.extent(0), KOKKOS_LAMBDA (int i) {
        // only first, last, and fourth elements will be printed
        if (i == 0 || i == u_result.extent(0) - 1 || i == 3)
            printf("i = %d, result = %f\n", i, u_result(i));
    });

    // Pytorch tensor be the result
    Kokkos::deep_copy(output_view, u_result);

}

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
            return createSettings(args);
        }))
        .def("eval", [](Python_Interface &self, TensorData& input, TensorData& output){
            return processRng(self, input, output);
        })
        .def("version", &Python_Interface::version)
        .def("random_numbers_per_batch", &Python_Interface::random_numbers_per_batch)
        .def("batch_size", &Python_Interface::batch_size);

    // Register the TensorData structure
    py::class_<TensorData>(m, "TensorData")
        .def(py::init<>())  // Default constructor
        .def_readwrite("data_ptr", &TensorData::data_ptr, "Device pointer to the data")
        .def_readwrite("size", &TensorData::size, "Size of the data array");
}
