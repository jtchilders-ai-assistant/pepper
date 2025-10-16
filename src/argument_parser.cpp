// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "argument_parser.h"

Argument_parser::Argument_parser(std::string program_name, std::string _prefix)
    : parser {std::move(program_name), PROJECT_VERSION,
              argparse::default_arguments::none},
      prefix {std::move(_prefix)}
{
  add_argument("-h", "--help")
      .action([&](const std::string&) {
        print(parser.help().str());
        exit();
      })
      .help("display help message and exit")
      .implicit_value(true);

  add_argument("-v", "--version")
      .action([&](const std::string&) {
        println(Msg::version_string());
        exit();
      })
      .help("display version information and exit")
      .implicit_value(true);

  add_argument("--cite")
      .action([&](const std::string&) {
        std::ifstream f {fs::path {PEPPER_INSTALL_DATADIR} / "CITATION.cff"};
        if (f.is_open())
          std::cout << f.rdbuf();
        exit();
      })
      .help("display citation information and exit")
      .implicit_value(true);
}

std::string Argument_parser::prefixed_argument(std::string_view arg_name) const
{
  // build long-form arg, i.e. "--[prefix-]argname" or the positional
  // "[prefix_]argname"
  std::string arg;
  if (arg_name.substr(0, 2) == "--") {
    arg = "--";
    if (!prefix.empty()) {
      arg += prefix + "-";
    }
    arg += arg_name.substr(2);
  }
  else {
    if (!prefix.empty()) {
      arg = prefix + "_";
    }
    arg += arg_name;
  }
  return arg;
}

void Argument_parser::add_runcard_path_argument(
    const std::string& default_value)
{
  default_runcard_path = default_value;
  if (prefix.empty()) {
    add_argument("runcard_path")
        .help("set runcard path")
        .nargs(argparse::nargs_pattern::optional)
        .default_value(default_value);
  }
  else {
    add_argument("-f", "--runcard-path").help("set runcard path");
  }
}

std::string Argument_parser::runcard_path() const
{
  if (prefix.empty())
    return get<std::string>("runcard_path");
  if (auto fn = present("--runcard-path")) {
    return *fn;
  }
  return default_runcard_path;
}

bool Argument_parser::runcard_path_is_used() const
{
  if (prefix.empty())
    return is_used("runcard_path");
  return is_used("--runcard-path");
}
