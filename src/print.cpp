#include "print.h"
#include "settings.h"
#include "system.h"
#include <unistd.h>

using namespace Msg;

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
    red = "";
    yellow = "";
    blue = "";
    magenta = "";
    colourfulness = Colourfulness::never;
  }
  else {
    colourfulness = Colourfulness::always;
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

