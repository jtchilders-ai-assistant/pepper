#include "print.h"
#include "settings.h"
#include "system.h"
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
  else {
    colourfulness = Colourfulness::always;
  }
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
  println();
  std::string label {PROJECT_NAME " v" + version_string()};
  print_left_facing_bee_with_label(label);
}

void Msg::print_left_facing_bee_with_label(const std::string& label)
{
  println(R"(   \\//)");
  println("  (°", yellow, ")))", reset, ">-  )))   ", label);
  println("    ```");
}

void Msg::print_right_facing_bee()
{
  println(R"(   \\//)");
  println(" -<", yellow, "(((", reset, "°)");
  println("   ´´´");
}
