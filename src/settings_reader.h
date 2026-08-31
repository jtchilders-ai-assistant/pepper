/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_SETTINGS_READER_H
#define PEPPER_SETTINGS_READER_H

#include <memory>
#include <mini/ini.h>
#include <filesystem>
#include <string>
#include <vector>

class Argument_parser;
struct Settings;

/** \brief Main settings reader class.
 *
 *  This class handles reading settings that can be changed by the user.
 *
 *  This includes the reading custom settings from the command line
 *  and/or an INI file and writing resolved settings.
 */
class Settings_reader {

public:
  /// Read settings optionally from an INI file/from standard input, and from
  /// the command line, and update the provided Settings object accordingly.
  void read(Settings&, int argc, char** argv, const std::string& argprefix = "");

  /// Write INI file with all resolved settings (i.e. with overrides from the
  /// command line applied) into the given per-process directories. The file
  /// ends up at `<cache_dir>/resolved.ini`; `<temp_dir>` is used as scratch
  /// space for the temporary copy of the original runcard.
  void write_resolved_settings(const std::string& cache_dir,
                               const std::string& temp_dir);

  /// Convenience overload that uses the namespace-scope `Paths::process_cache`
  /// / `Paths::process_temp` snapshots. Only safe to call when there is a
  /// single Process in flight (e.g. the standalone pepper binary); hosts that
  /// drive multiple Processes (Sherpa multi-jet merging) MUST pass paths
  /// explicitly via the overload above.
  void write_resolved_settings();

  /// A single `[section] key = value` entry to patch into the in-memory INI
  /// structure for the duration of one resolved-settings write.
  struct Setting_override {
    std::string section;
    std::string key;
    std::string value;
  };

  /// Same as `write_resolved_settings(cache_dir, temp_dir)`, but temporarily
  /// patches `[main].process` in the in-memory INI structure to the
  /// comma-joined `process_specs` for the duration of the write. Used by the
  /// public Process API: callers can pass the Process's own `process_specs`
  /// vector directly without having to flatten it first. An empty vector
  /// removes the entry.
  ///
  /// Any further `overrides` are patched in the same way, which lets a caller
  /// record per-process settings that the reader itself never saw, so that the
  /// file describes the Process it is written for instead of the run-wide
  /// settings. The previous state of every patched entry -- including its
  /// absence -- is restored after the file is written, so the structure is
  /// left untouched for the next Process.
  void write_resolved_settings_with_process_override(
      const std::string& cache_dir, const std::string& temp_dir,
      const std::vector<std::string>& process_specs,
      const std::vector<Setting_override>& overrides = {});

  /// Record a `[section] key = value` entry in the in-memory INI structure.
  /// Used by the public API to mirror programmatic setter calls into the
  /// resolved runcard so users can inspect what was actually applied.
  void set(const std::string& section, const std::string& key,
           const std::string& value);

  /// Overload that formats `value` for the INI structure, avoiding the
  /// six-digit fixed precision of `std::to_string` (which would expand
  /// integral values such as `13600` into `"13600.000000"`).
  void set(const std::string& section, const std::string& key, double value);

  /// Return if settings were read from standard input.
  bool did_read_from_stdin() const { return _did_read_from_stdin; }

  /// Return the path to the used INI file. If none has been used,
  /// the returned path will be empty.
  const std::filesystem::path& ini_path() const { return _ini_path; }

  /// Set whether an explicit MC target is required.
  void set_explicit_mc_target_required(bool b)
  {
    explicit_mc_target_required = b;
  }

  void clear()
  {
    _ini_path.clear();
    ini_file.reset();
    ini_structure.clear();
    _did_read_from_stdin = false;
    explicit_mc_target_required = true;
  }

private:
  void add_settings_from_args(const Argument_parser&);
  std::filesystem::path _ini_path;
  std::shared_ptr<mINI::INIFile> ini_file;
  mINI::INIStructure ini_structure;
  bool _did_read_from_stdin {false};
  bool explicit_mc_target_required {true};
};

#endif
