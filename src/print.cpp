// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "print.h"
#include "settings.h"
#include "system.h"
#include "tui.h"

#include <iomanip>
#include <unistd.h>

using namespace Msg;

Verbosity Msg::to_verbosity(const std::string& s)
{
  auto c = std::tolower(s[0]);
  switch (c) {
  case 'e':
    return Verbosity::error;
  case 'w':
    return Verbosity::warn;
  case 'i':
    return Verbosity::info;
  case 'v':
    return Verbosity::verbose;
  case 'd':
    return Verbosity::debug;
  default:
    throw std::invalid_argument {"`" + s +
                                 "' can not be translated to a verbosity."};
  }
}
std::string Msg::to_string(Verbosity v)
{
  switch (v) {
  case Verbosity::error:
    return "error";
  case Verbosity::warn:
    return "warn";
  case Verbosity::info:
    return "info";
  case Verbosity::verbose:
    return "verbose";
  case Verbosity::debug:
    return "debug";
  }
  assert(false);
  return "unknown";
}

Colourfulness Msg::to_colourfulness(const std::string& s)
{
  auto c = std::tolower(s[1]);
  switch (c) {
  case 'e':
    return Colourfulness::never;
  case 'u':
    return Colourfulness::automatic;
  case 'l':
    return Colourfulness::always;
  default:
    throw std::invalid_argument {"`" + s +
                                 "' can not be translated to a colourfulness."};
  }
}
std::string Msg::to_string(Colourfulness c)
{
  switch (c) {
  case Colourfulness::never:
    return "never";
  case Colourfulness::automatic:
    return "automatic";
  case Colourfulness::always:
    return "always";
  }
  assert(false);
  return "unknown";
}

void Msg::configure(const Settings& s)
{
  verbosity = s.msg_verbosity;

  // The heuristics below for Colourfulness::automatic fails when the
  // executable is wrapped with mpiexec (or mpirun, equivalently), because
  // isatty() gives back false in this case, cf.
  // https://stackoverflow.com/questions/73156434/tell-if-stdout-is-a-tty-using-mpi-in-c
  // There is no portable way to figure out if stderr/out is connected to a tty
  // *via* mpiexec.  Hence, when the user wants color when running with mpirun,
  // she/he must explicitly enforce this by using --color on the command line.
  if (s.msg_colourfulness == Colourfulness::never ||
      (s.msg_colourfulness == Colourfulness::automatic &&
       (!isatty(STDERR_FILENO) ||
        (get_environment_variable("NO_COLOR", "") == "1") ||
        (get_environment_variable("TERM", "") == "dumb") ||
        (get_environment_variable("BG2_NO_COLOR", "") == "1")))) {
    disable_colours();
  }
  else {
    enable_colours();
  }
}

void Msg::enable_colours()
{
  bold = "\033[1m";
  red = "\033[31m";
  green = "\033[32m";
  yellow = "\033[33m";
  blue = "\033[34m";
  magenta = "\033[35m";
  cyan = "\033[36m";
  reset = "\033[0m";
  colourfulness = Colourfulness::always;
}

void Msg::disable_colours()
{
  bold = "";
  red = "";
  green = "";
  yellow = "";
  blue = "";
  magenta = "";
  cyan = "";
  reset = "";
  colourfulness = Colourfulness::never;
}

std::string Msg::version_string()
{
  std::string s {PROJECT_VERSION};
  if (PACKAGE_GIT_VERSION != std::string("Unknown"))
    s += " (" PACKAGE_GIT_VERSION ")";
  return s;
}

void Msg::print_banner()
{
  std::string label {PROJECT_NAME " v" + version_string()};
  VERBOSE("");
  INFO(Double_width_emoji {"🌶️"}, ' ', label);
  VERBOSE("");
}

void Msg::print_left_facing_bee_with_label(const std::string& label)
{
  println(R"(   \\//   _ _)");
  println("  (°", yellow, ")))", reset, ">- _-_-   ", label);
  println("    ```");
}

void Msg::print_right_facing_bee()
{
  println(R"(   \\//)");
  println(" -<", yellow, "(((", reset, "°)");
  println("   ´´´");
}

// adapted from https://stackoverflow.com/a/58127222
std::ostream& operator<<(std::ostream& os, std::chrono::microseconds ms)
{
  using namespace std::chrono;
  using days = duration<int, std::ratio<86400>>;
  auto d = duration_cast<days>(ms);
  ms -= d;
  auto h = duration_cast<hours>(ms);
  ms -= h;
  auto m = duration_cast<minutes>(ms);
  ms -= m;
  auto s = duration_cast<seconds>(ms);
  ms -= s;
  auto milli = duration_cast<milliseconds>(ms);
  ms -= milli;
  auto micro = duration_cast<microseconds>(ms);

  char fill = os.fill('0');
  if (d.count())
    os << d.count() << "d ";
  if (d.count() || h.count())
    os << std::setw(2) << h.count() << "h ";
  if (d.count() || h.count() || m.count())
    os << std::setw(d.count() || h.count() ? 2 : 1) << m.count() << "min ";
  if (d.count() || h.count() || m.count() || s.count()) {
    os << std::setw(d.count() || h.count() || m.count() ? 2 : 1) << s.count() << "s";
  }
  else {
    if (milli.count()) {
      os << milli.count() << "ms";
    }
    else if (micro.count()) {
      os << micro.count() << "µs";
    }
    else {
      os << "0s";
    }
  }
  os.fill(fill);

  return os;
}
