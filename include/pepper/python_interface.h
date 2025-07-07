// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2024 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_PYTHONINTERFACE_H
#define PEPPER_PYTHONINTERFACE_H

#include <memory>

namespace Pepper {

class Python_Interface {
public:
  Python_Interface(int& argc, char** argv);
  ~Python_Interface();

  std::string version();
  int random_numbers_per_batch() const { return rn_per_batch; }
  int batch_size() const { return data_batch_size; }
  void finalize();
  void processRng(uintptr_t input_data_ptr, std::size_t input_data_size,
                  uintptr_t output_data_ptr, std::size_t output_data_size);

  void dummyProcess(uintptr_t input_data_ptr, std::size_t input_data_size,
                    uintptr_t output_data_ptr, std::size_t output_data_size);

private:
  struct Impl;
  std::unique_ptr<Impl> pimpl;
  int rn_per_batch = 0;
  int data_batch_size = 0;
};

} // namespace Pepper

#endif
