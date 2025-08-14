/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_PROCESS_H
#define PEPPER_PROCESS_H

#include <pepper/helicity_treatment.h>
#include <pepper/policies.h>
#include <pepper/vec4.h>

#include <memory>
#include <string>
#include <vector>

namespace Pepper {

/** \brief Collider process class.
 *
 *  This class represents a single channel, such as "g g -> g g",
 *  or a physics process, such as "p p -> j j".
 */
class Process {
public:
  /** \brief Construct a process given a specification.
   *
   *  Examples for process specifications are "g g -> g g",
   *  "p p -> j j" or "ppjj".
   */
  Process(const std::string& process_spec);

  // dtor, move operations and deleted copy operations, following the pimpl
  // idiom example in
  // https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#i27-for-stable-library-abi-consider-the-pimpl-idiom
  ~Process();
  Process(Process&&) noexcept;
  Process(const Process&) = delete;
  Process& operator=(Process&&) noexcept;
  Process& operator=(const Process&) = delete;

  /// return helicity treatment (i.e. whether we use sampling, summing, ...)
  Helicity_treatment helicity_treatment();

  /** \brief Generate a phase-space point and return the external momenta.
   *
   * The first two momenta are considered to be incoming, while all other
   * momenta are considered to be outgoing. The ordering corresponds to the
   * process specification passed to the constructor.
   */
  std::vector<Pepper::Vec4> generate_momenta();

  /** \brief Return the external momenta.
   *
   * The first two momenta are considered to be incoming, while all other
   * momenta are considered to be outgoing. The ordering corresponds to the
   * process specification passed to the constructor.
   */
  std::vector<Pepper::Vec4> momenta();

  /** \brief Calculate the matrix element squared for a set of external momenta.
   *
   * The result is usually summed over colors and helicities, but this behaviour
   * might be customized by user settings. The first two momenta are considered
   * to be incoming, while all other momenta are considered to be outgoing. The
   * ordering corresponds to the process specification passed to the
   * constructor.
   */
  double me2(const std::vector<Vec4>& momenta);

  /// Same, but with a fixed external current for one external leg.
  double me2(const std::vector<Vec4>& momenta, int fixed_external_current_idx,
             const CVec4& fixed_external_current);

  /// Same, but with random numbers.
  double me2(const std::vector<Random_number_sets>& included_random_number_sets,
             const std::vector<double>& random_numbers);

  void precalculate_all_external_states(const std::vector<Pepper::Vec4>&);

  CVec4 external_state(int ptcl_idx, char hel);

  void set_fixed_current(int ptcl_idx, Pepper::CVec4);

private:
  struct Impl;
  std::unique_ptr<Impl> pimpl;
};

} // namespace Pepper

#endif
