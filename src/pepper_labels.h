// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_LABELS_H
#define PEPPER_LABELS_H

#include <string>
#include <vector>

namespace Pepper {

  /// HDF5 dataset keys for the file metadata
  const std::vector<std::string>& hdf5_file_keys();

  /// HDF5 dataset keys for the datasets
  const std::vector<std::string>& hdf5_datasets();

  /// HDF5 dataset keys for the process metadata
  const std::vector<std::string>& hdf5_process_keys(const bool hasRandom);

  /// HDF5 dataset keys for the LHEF event metadata
  const std::vector<std::string>& lhef_event_keys();

  /// HDF5 dataset keys for the LHEF particle metadata
  const std::vector<std::string>& lhef_particle_keys();

  /// HDF5 dataset keys for the RNG metadata
  const std::vector<std::string>& random_number_keys();

  /// HDF5 dataset keys for the cross-section metadata
  const std::vector<std::string>& cross_section_keys();

  /// HDF5 dataset keys for the summary metadata
  const std::vector<std::string>& stats_keys();

} // namespace Pepper

#endif
