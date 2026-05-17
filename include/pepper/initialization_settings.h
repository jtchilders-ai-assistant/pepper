/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_INITIALIZATION_SETTINGS_H
#define PEPPER_INITIALIZATION_SETTINGS_H

#include <pepper/policies.h>

#include <experimental/propagate_const>
#include <memory>
#include <string>

namespace Pepper {

/** \brief Pepper library initialization settings.
 *
 *  This class can be used to finetune Pepper's initialization,
 *  e.g. to disable Pepper's internal MPI handling.
 */
class Initialization_settings {
public:
  friend void initialize(Initialization_settings&);

  Initialization_settings(int& argc, char** argv);

  // dtor, move operations and deleted copy operations, following the pimpl
  // idiom example in
  // https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#i27-for-stable-library-abi-consider-the-pimpl-idiom
  ~Initialization_settings();
  Initialization_settings(Initialization_settings&&) noexcept;
  Initialization_settings(const Initialization_settings&) = delete;
  Initialization_settings& operator=(Initialization_settings&&) noexcept;
  Initialization_settings& operator=(const Initialization_settings&) = delete;

  void disable_mpi_initialization();
  void disable_kokkos_initialization();

  void set_me2_only(bool);
  void set_pt_min(double);
  void set_e_cms(double);
  void set_y_max(double);
  void set_ll_m2_min(double);
  void set_ll_m2_max(double);
  void set_pdf(const std::string& set, int member = 0);

  void set_verbosity(Verbosity);

private:
  int& argc();
  char** argv();
  struct Impl;
  std::experimental::propagate_const<std::unique_ptr<Impl>> pimpl;
};

} // namespace Pepper

#endif
