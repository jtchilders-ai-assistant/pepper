/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_SIGNAL_CHECKER_H
#define PEPPER_SIGNAL_CHECKER_H

#include "print.h"
#include "signal.h"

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
class Signal_checker {
public:
  explicit Signal_checker(size_t interval = 100) : check_interval {interval} {}
  // Call this in your inner loop
  bool check()
  {
    if (signal_found)
      return true;
    if (++counter % check_interval == 0) {
#if pybind11_FOUND
      if (Py_IsInitialized() == 1) {
        // Ensure Global Interpreter Lock (GIL) is acquired to check signals
        py::gil_scoped_acquire acquire;
        if (PyErr_CheckSignals() != 0) {
          println();
          signal_found = true;
          return true;
        }
      }
#endif
      if (interrupted) {
        println();
        signal_found = true;
        return true;
      }
    }
    return false;
  }

  void throw_if_interrupted()
  {
    if (!check())
      return;
#if pybind11_FOUND
    if (Py_IsInitialized() == 1) {
      py::gil_scoped_acquire acquire;
      throw py::error_already_set();
    }
#endif
    throw Interrupted {};
  }

private:
  size_t check_interval;
  size_t counter {0};
  bool signal_found {false};
};

#endif
