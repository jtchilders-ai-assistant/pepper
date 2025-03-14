// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "system.h"

#include <stdlib.h>
#include <unistd.h>
#include <poll.h>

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
  struct pollfd fds {};
  fds.fd = STDIN_FILENO; // standard input
  fds.events = POLLIN;   // check for data to read

  // Poll with zero timeout (non-blocking)
  const int poll_result {poll(&fds, 1, 0)};

  return (poll_result > 0 && ((fds.revents & POLLIN) != 0));
}
