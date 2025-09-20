/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Christian Gütschow
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_LABELS_H
#define PEPPER_LABELS_H

#include <array>
#include <string>
#include <vector>

namespace LHEH5 {

  /// Short Changelog for the output file versions:
  /// - v2.2.0: Two new auxiliary weights added, making it possible to disentangle
  ///   ME and PS weight components.
  /// - v2.1.0: All attribute container keys are not called "properties". Previously
  ///   the attribute container for the dataset "events" was also called "events".
  /// - v2.0.2: Add an optional "randomNumbers" dataset. If it is present, an
  ///   additional column "numRandomNumbers" is appended to the "procInfo" dataset.
  ///   Also, the "particles" is now optional. If it is not present, the "start"
  ///   field of an event is always set to "-1".
  /// - v2.0.1: The current standard is, that the 2.0.0 version contain weights
  ///   without the pb/GeV^2 conversion factor. Since ours write out hdf5 *with*
  ///   that factor, we increment the version number.
  /// - v2.0.0: Initial version implemented in Pepper, as specified
  ///   in Phys.Rev.D 109 (2024) 014013 [arXiv:2309.13154].
  constexpr std::array<int, 3> format_version{2, 2, 0};

  /// HDF5 dataset keys for the file metadata
  const std::vector<std::string>& hdf5_file_keys();

  /// HDF5 dataset keys for the datasets
  const std::vector<std::string>& hdf5_datasets(const bool hasRandomNums);

  /// HDF5 dataset keys for the process metadata
  const std::vector<std::string>& hdf5_process_keys(const bool hasRandomNums);

  /// HDF5 dataset keys for the LHEF event metadata
  const std::vector<std::string>& lhef_event_keys();

  /// HDF5 dataset keys for the LHEF weight names
  const std::vector<std::string>& lhef_weight_keys();

  /// HDF5 dataset keys for the LHEF particle metadata
  const std::vector<std::string>& lhef_particle_keys();

  /// HDF5 dataset keys for the LHEF counter-particle metadata
  const std::vector<std::string>& lhef_ctparticle_keys();

  /// HDF5 dataset keys for the RNG metadata
  const std::vector<std::string>& random_number_keys();

  /// HDF5 dataset keys for the cross-section metadata
  const std::vector<std::string>& cross_section_keys();

  /// HDF5 dataset keys for the summary metadata
  const std::vector<std::string>& stats_keys();

} // namespace Pepper

#endif
