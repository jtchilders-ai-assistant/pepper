#include "print.h"
#include "settings.h"
#include "system.h"
#include <unistd.h>

using namespace Msg;

void Msg::configure(const Settings& s)
{
  verbosity = s.msg_verbosity;

  if (!s.msg_coloured || !isatty(STDERR_FILENO) ||
      (get_environment_variable("NO_COLOR", "") == "1") ||
      (get_environment_variable("TERM", "") == "dumb") ||
      (get_environment_variable("BG2_NO_COLOR", "") == "1")) {
    red = "";
    yellow = "";
    blue = "";
    magenta = "";
    coloured = false;
  }
}

void print_banner()
{
  println();
  println("   \\\\//");
  println("  (°", Msg::yellow, ")))", Msg::reset, ">-  )))  ", PROJECT_NAME, " v", PROJECT_VERSION);
  println("    ```");
  println();
}

