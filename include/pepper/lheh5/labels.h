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
  constexpr std::array<int, 3> format_version{2, 7, 0};

  /// First format version that stores the generator attributes
  /// (`generatorName`, `generatorVersion` and `phasespaceGenerator`)
  /// within the `init` data set. Readers must
  /// not expect those attributes in files written before this version.
  constexpr std::array<int, 3> first_version_with_generator_attributes{2, 5, 0};

  /// HDF5 dataset keys for the file metadata
  const std::vector<std::string>& hdf5_file_keys();

  /// HDF5 dataset keys for the datasets
  const std::vector<std::string>& hdf5_datasets(const bool hasRandomNums);

  /// HDF5 dataset keys for the process metadata. The `numRandomNumbers`
  /// column is optional; Pepper always writes it since format version 2.4.0,
  /// but files written before that only carry it when they also hold a
  /// `randomNumbers` data set.
  const std::vector<std::string>&
  hdf5_process_keys(const bool hasNumRandomNumbers);

  /// Standard column names of the `events` dataset, which precede the
  /// weight columns; most of them correspond to LHEF event fields
  const std::vector<std::string>& lhef_event_keys();

  /// Weight column names that Pepper writes after the standard event keys
  /// in the `events` dataset: `NOMINAL`, followed by Pepper's auxiliary
  /// weights. Other generators can write different weight columns after
  /// `NOMINAL` (since LHEH5 format version 2.7.0).
  const std::vector<std::string>& pepper_weight_keys();

  /// Column names of Pepper's `events` dataset: the standard LHEF event
  /// metadata keys followed by the weight names used by Pepper
  const std::vector<std::string>& pepper_event_keys();

  /// HDF5 dataset keys for the LHEF particle metadata
  const std::vector<std::string>& lhef_particle_keys();

  /// Column names of the `ctevents` dataset, i.e. the counterterm data of
  /// the LHEH5 NLO extension, which has no LHEF counterpart
  const std::vector<std::string>& hdf5_ctevent_keys();

  /// HDF5 dataset keys for the RNG metadata
  const std::vector<std::string>& random_number_keys();

  /// HDF5 dataset keys for the cross-section metadata
  const std::vector<std::string>& cross_section_keys();

  /// HDF5 dataset keys for the summary metadata
  const std::vector<std::string>& stats_keys();

} // namespace Pepper

#endif
