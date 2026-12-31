// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/mpi.h"
#include "src/settings.h"
#include "src/settings_reader.h"

#include <vector>
#include <string>

/// Helper class to build a list of command line arguments
class Cmdline_args {
public:
  Cmdline_args& add(const std::string& arg)
  {
    args_.push_back(arg);
    return *this;
  }

  Cmdline_args& clear()
  {
    args_.clear();
    return *this;
  }

  int argc() const { return static_cast<int>(args_.size()); }

  char** argv()
  {
    argv_.clear();
    for (auto& arg : args_) {
      argv_.push_back(arg.data());
    }
    argv_.push_back(nullptr);
    return argv_.data();
  }

private:
  std::vector<std::string> args_;
  std::vector<char*> argv_;
};

DOCTEST_TEST_CASE("settings")
{
  Settings s;
  Settings_reader reader;
  Cmdline_args args;

  // Test exception thrown for an unknown setting
  args.add("pepper_test").add("--settings").add("main.unknown_setting_1=value");
  DOCTEST_REQUIRE_THROWS_WITH(
      reader.read(s, args.argc(), args.argv()),
      doctest::Contains("Unknown setting \"unknown_setting_1\""));

  // Test exception thrown for an unknown settings section
  reader.clear();
  args.clear();
  args.add("pepper_test")
      .add("--settings")
      .add("unknown_section_1.unknown_setting_2=value");
  DOCTEST_REQUIRE_THROWS_WITH(
      reader.read(s, args.argc(), args.argv()),
      doctest::Contains("Unknown settings section [unknown_section_1]"));
}

namespace {

/// Read settings from a minimal set of command-line arguments, i.e. one that
/// specifies both a process and an event generation target, as the reader
/// insists on both. Any further `arguments` are appended to those.
Settings read_settings(Settings_reader& reader,
                       const std::vector<std::string>& arguments)
{
  Settings s;
  Cmdline_args args;
  args.add("pepper_test")
      .add("--process")
      .add("ppjj")
      .add("--n-events")
      .add("1");
  for (const auto& argument : arguments)
    args.add(argument);
  reader.clear();
  reader.read(s, args.argc(), args.argv());
  return s;
}

} // namespace

DOCTEST_TEST_CASE("event cache size setting")
{
  Settings_reader reader;

  // The default is 64 MB, in decimal steps of 1000 as everywhere else in
  // Pepper.
  DOCTEST_CHECK(Settings {}.event_cache_size == 64000000);
  DOCTEST_CHECK(read_settings(reader, {}).event_cache_size == 64000000);

  // Suffixes are understood, and so are plain numbers of bytes.
  DOCTEST_CHECK(read_settings(reader, {"--settings", "events.cache_size=1G"})
                    .event_cache_size == 1000000000);
  DOCTEST_CHECK(read_settings(reader, {"--settings", "events.cache_size=512M"})
                    .event_cache_size == 512000000);
  DOCTEST_CHECK(read_settings(reader, {"--settings", "events.cache_size=4096"})
                    .event_cache_size == 4096);

  // Cache sizes beyond the range of an int are supported, which is why they
  // are stored as a long.
  DOCTEST_CHECK(read_settings(reader, {"--settings", "events.cache_size=16G"})
                    .event_cache_size == 16000000000L);

  // A falsy value asks for an unbounded cache.
  DOCTEST_CHECK(read_settings(reader, {"--settings", "events.cache_size=none"})
                    .event_cache_size == 0);
  DOCTEST_CHECK(read_settings(reader, {"--settings", "events.cache_size=0"})
                    .event_cache_size == 0);

  // The setting can also be given on the command line directly.
  DOCTEST_CHECK(
      read_settings(reader, {"--event-cache-size", "128M"}).event_cache_size ==
      128000000);

  // An unknown suffix is rejected.
  DOCTEST_REQUIRE_THROWS_WITH(
      read_settings(reader, {"--settings", "events.cache_size=1X"}),
      doctest::Contains("Unknown numeric suffix"));
}

#if MPI_FOUND
DOCTEST_TEST_CASE("Settings for independent events reach all MPI ranks")
{
  // Only the main rank reads the settings, the others receive them serialized.
  Settings s;
  s.independent_events_enabled = true;
  s.n_batches_per_pool = 123;
  s.event_pool_memory = 456;
  emp::ContiguousStream stream;
  Mpi::serialize(s, stream);
  const char* data {static_cast<const char*>(stream.GetData())};
  Settings received;
  Mpi::deserialize_in_place(received,
                            std::vector<char>(data, data + stream.GetSize()));
  DOCTEST_CHECK(received.independent_events_enabled);
  DOCTEST_CHECK(received.n_batches_per_pool == 123);
  DOCTEST_CHECK(received.event_pool_memory == 456);
}
#endif
