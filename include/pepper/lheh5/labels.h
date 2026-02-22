/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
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

  /// Version for the output file format
  ///
  /// Short Changelog:
  ///
  /// - 2.2.0: Add two new auxiliary event weights, "EXTRA__MEWeight"
  ///   and "EXTRA__PSWeight", making it possible to disentangle
  ///   the ME and PS weight components.
  ///
  /// - 2.1.0: Make attribute container keys consistent.
  ///   They all are called "properties". Previously the attribute container
  ///   for the dataset "events" was also called "events".
  ///
  /// - 2.0.2: Add an optional "randomNumbers" dataset. If it is present,
  ///   an additional column "numRandomNumbers" is appended
  ///   to the "procInfo" dataset. Also, the "particles" is now optional.
  ///   If it is not present, the "start" field of an event is set to "-1".
  ///
  /// - 2.0.1: Increment the version number, because we write out event weights
  ///   that include the pb/GeV^2 conversion factor,
  ///   while the 2.0.0 specification does not.
  ///
  /// - 2.0.0: Implement specification of
  ///   Phys.Rev.D 109 (2024) 014013 [arXiv:2309.13154].
  ///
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
