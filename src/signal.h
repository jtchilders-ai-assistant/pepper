/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_SIGNAL_H
#define PEPPER_SIGNAL_H

#include "print.h"

#include "pepper/config.h"

#if pybind11_FOUND

#include <pybind11/pybind11.h>
namespace py = pybind11;

#endif

/** \brief A class to check for signals periodically
 *
 *  Currently, this is only relevant when being called from Python.
 *  In this case, sending a signal (e.g. by CTRL-C) would be ignored
 *  until the execution returns to the Python layer.
 *  To remedy this, this class can be used to explicitly and periodically
 *  check for signals, and in case there is one, stopping the execution
 *  of a long-running calculation in order to return more quickly
 *  to the Python layer.
 *
 */
#if pybind11_FOUND
class Signal_checker {
public:
  explicit Signal_checker(size_t interval = 100) : check_interval {interval} {}
  // Call this in your inner loop
  void check()
  {
    if (++counter % check_interval == 0) {
      if (Py_IsInitialized() == 1) {
        // Ensure Global Interpreter Lock (GIL) is acquired to check signals
        py::gil_scoped_acquire acquire;
        if (PyErr_CheckSignals() != 0) {
          // A signal is set, throw to propagate it
          throw py::error_already_set();
        }
      }
    }
  }

private:
  size_t check_interval;
  size_t counter {0};
};
#else
class Signal_checker {
public:
  // Dummy implementation if python bindings are disabled
  explicit Signal_checker(size_t) {}
  void check() {}
};
#endif

#endif
