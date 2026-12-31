// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/generator.h"

#include "highfive/H5File.hpp"

#include <string>
#include <vector>

namespace {

/// Generate a fixed number of events into an HDF5 file of the given name,
/// using a cache of the given target size, and return the file name.
std::string generate_events(const std::string& filename, long event_cache_size)
{
  Settings s {settings};
  s.batch_size = 10;
  s.mc_targets.n_min_batches = 20;
  s.process_specs = {"g g -> g g"};
  s.unweighting_disabled = true;
  // Write out every event of every batch, so that the number of events does
  // not depend on how efficient the phase-space generation happens to be.
  s.zero_weight_event_output_enabled = true;
  s.random_numbers_output_enabled = true;
  // Sum over helicities, so that the random-number output does not warn
  // about helicity sampling being correlated within a batch.
  s.helicity_settings.treatment = Pepper::Helicity_treatment::summed;
  s.event_output_path = filename;
  s.event_cache_size = event_cache_size;
  Generator gen {s};
  gen.find_active_helicity_configurations();
  gen.generate_batches();
  return filename;
}

/// Read a data set as a flat list of rows.
std::vector<std::vector<double>> read_data_set(const std::string& filename,
                                               const std::string& name)
{
  HighFive::File file {filename, HighFive::File::ReadOnly};
  std::vector<std::vector<double>> data;
  file.getDataSet(name).read(data);
  return data;
}

void check_data_sets_are_equal(const std::string& filename_a,
                               const std::string& filename_b,
                               const std::string& name)
{
  const auto a = read_data_set(filename_a, name);
  const auto b = read_data_set(filename_b, name);
  DOCTEST_REQUIRE(!a.empty());
  DOCTEST_REQUIRE(a.size() == b.size());
  for (size_t i {0}; i < a.size(); ++i) {
    DOCTEST_REQUIRE(a[i].size() == b[i].size());
    for (size_t j {0}; j < a[i].size(); ++j) {
      DOCTEST_CHECK(a[i][j] == b[i][j]);
    }
  }
}

} // namespace

DOCTEST_TEST_CASE("HDF5 output does not depend on the event cache size" *
                  doctest::test_suite("medium"))
{
  // A cache large enough to hold every event of the run, one that is flushed
  // after each event, and one that is never flushed until the writer is
  // finalised, must all give the same file. The run uses a single rank here,
  // where the events are written in the order in which they are generated; the
  // order does depend on the cache size once several ranks write collectively.
  const auto large = generate_events("cache_size_large.hdf5", 64000000);
  const auto small = generate_events("cache_size_small.hdf5", 1);
  const auto unbounded = generate_events("cache_size_unbounded.hdf5", 0);

  for (const auto& name : {"events", "particles", "randomNumbers", "weights"}) {
    check_data_sets_are_equal(large, small, name);
    check_data_sets_are_equal(large, unbounded, name);
  }
}
