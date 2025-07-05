// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_SETTINGS_READER_H
#define PEPPER_SETTINGS_READER_H

#include <memory>
#include <mini/ini.h>
#include <filesystem>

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
  void read(Settings&, int argc, char** argv, const std::string& argprefix = "");
  void write_resolved_settings();
  bool did_read_from_stdin() const { return _did_read_from_stdin; }
  const std::filesystem::path& ini_path() const { return _ini_path; }

private:
  void add_settings_from_args(const Argument_parser&);
  std::filesystem::path _ini_path;
  std::shared_ptr<mINI::INIFile> ini_file;
  mINI::INIStructure ini_structure;
  bool _did_read_from_stdin {false};
};

#endif
