/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_SIGNAL_H
#define PEPPER_SIGNAL_H

#include "pepper/config.h"

#include <csignal>
#include <exception>

extern volatile sig_atomic_t interrupted;

void signal_handler(int);

struct Interrupted : public std::exception {
  const char* what() const noexcept override
  {
    return "Interrupted by user (SIGINT)";
  }
};

#endif
