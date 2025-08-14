// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "system.h"

#include <fcntl.h>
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
