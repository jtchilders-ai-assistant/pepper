// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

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
