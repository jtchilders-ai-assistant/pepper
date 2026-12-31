// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "system.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

std::string get_environment_variable(const std::string& key,
                                     const std::string& def)
{
  char* val = std::getenv(key.c_str());
  return (val == NULL) ? def : std::string(val);
}

void set_environment_variable(const std::string& key, const std::string& val)
{
  setenv(key.c_str(), val.c_str(), 1);
}

bool stdin_has_data()
{
  // First check if stdin is connected at all
  if (fcntl(STDIN_FILENO, F_GETFD, 0) == -1) {
    return false;
  }

  // For command substitution contexts and macOS
  fd_set readfds;
  FD_ZERO(&readfds);
  FD_SET(STDIN_FILENO, &readfds);

  // Zero timeout for non-blocking check
  struct timeval timeout {};
  timeout.tv_sec = 0;
  timeout.tv_usec = 0;

  int select_result = select(STDIN_FILENO + 1, &readfds, NULL, NULL, &timeout);

  if (select_result > 0) {
    // Additional check for actual data (helps with macOS peculiarities)
    char peek_byte {0};
    ssize_t peek_result = read(STDIN_FILENO, &peek_byte, 1);

    if (peek_result > 0) {
      // We read a byte, push it back to stdin
      ungetc(peek_byte, stdin);
      return true;
    }

    return false;
  }

  return false;
}

bool should_enable_terminal_colours(FILE* f)
{
  // This heuristics fails when the executable is wrapped with mpiexec
  // (or mpirun, equivalently), because isatty() gives back false in this case,
  // cf. https://stackoverflow.com/questions/73156434/tell-if-stdout-is-a-tty-using-mpi-in-c
  // There is no portable way to figure out if stderr/out is connected to a tty
  // *via* mpiexec. Hence, if the user wants color when running with mpirun,
  // they must explicitly enforce it (by using --color on the command line).
  return !((isatty(fileno(f)) == 0) ||
           (get_environment_variable("NO_COLOR", "") == "1") ||
           (get_environment_variable("TERM", "") == "dumb") ||
           (get_environment_variable("PEPPER_NO_COLOR", "") == "1"));
}

bool shared_stdout_and_stderr_output()
{
  struct stat stat1 {}, stat2 {};

  if (fstat(fileno(stdout), &stat1) != 0)
    return false;
  if (fstat(fileno(stderr), &stat2) != 0)
    return false;

  // Compare device and inode
  return (stat1.st_dev == stat2.st_dev) && (stat1.st_ino == stat2.st_ino);
}

bool should_catch_all_exceptions()
{
  // Normally, the default should be to catch all exceptions,
  // mainly to present a consistent and friendly error message to the user.
  bool result {true};
#if !defined(NDEBUG)
  // Debug builds should not per default attempt to catch all exceptions,
  // it's better to let the debugger handle the exception.
  result = false;
#endif
  const std::string env {
      get_environment_variable("PEPPER_CATCH_ALL_EXCEPTIONS", "")};
  if (env == "1")
    result = true;
  else if (env == "0")
    result = false;
  return result;
}
