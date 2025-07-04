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

void processRng(Python_Interface& pyi, TensorData& input_tensor, TensorData& output_tensor) {

      // Type alias for Kokkos::View with unmanaged memory traits
      typedef Kokkos::View<double*, Kokkos::DefaultExecutionSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> ViewType;

      double* input_ptr = reinterpret_cast<double*>(input_tensor.data_ptr);
      double* output_ptr = reinterpret_cast<double*>(output_tensor.data_ptr);

      ViewType input_view(input_ptr, input_tensor.size);
      ViewType output_view(output_ptr, output_tensor.size);

      // Print input on device
      Kokkos::parallel_for("input", input_view.extent(0), KOKKOS_LAMBDA (int i) {
            // only first, last, and fourth elements will be printed
            if (i == 0 || i == input_view.extent(0) - 1 || i == 3)
                  printf("i = %d, input = %f\n", i, input_view(i));
      });

      // Run evaluate function, store in new Kokkos::View object
      ViewType u_result(pyi.evaluate(input_view));
      // Copy result data from u_result to output_view
      Kokkos::deep_copy(output_view, u_result);

      // Print result on device
      Kokkos::parallel_for("output", output_view.extent(0), KOKKOS_LAMBDA (int i) {
            // only first, last, and fourth elements will be printed
            if (i == 0 || i == output_view.extent(0) - 1 || i == 3)
                  printf("i = %d, result = %f\n", i, output_view(i));
      });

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
        .def("eval", [](Python_Interface &self, TensorData& input_tensor, TensorData& output_tensor) {
            processRng(self, input_tensor, output_tensor);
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
