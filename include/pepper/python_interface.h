// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2024 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_Pyper_H
#define PEPPER_Pyper_H

#include <memory>
#include <cstdint>

namespace Pepper {

class Pyper {
public:
  Pyper(int& argc, char** argv);
  ~Pyper();

  std::string version();
  // Getters
  int random_numbers_per_batch() const { return _rn_per_batch; }
  int batch_size() const { return _batch_size; }
  int helicity_blocks() const { return _helicity_blocks; }
  int n_phase_space() const { return _n_phase_space; }
  int rn_size() const { return _rn_size; }

  // Methods
  void process_batch(uintptr_t input_data_ptr, std::size_t input_data_size,
                  uintptr_t output_data_ptr, std::size_t output_data_size);
  uintptr_t get_random_numbers_ptr();
  void finalize();

  struct Impl;

private:
  std::unique_ptr<Impl> pimpl;
  std::size_t _rn_per_batch = 0;
  std::size_t _batch_size = 0;
  std::size_t _helicity_blocks = 0;
  std::size_t _n_phase_space = 0;
  std::size_t _rn_size = 0;
};

} // namespace Pepper

#endif
