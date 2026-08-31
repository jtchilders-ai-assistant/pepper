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

#include <pepper/policies.h>
#include <pepper/vec4.h>

#include <memory>
#include <string>
#include <vector>

// Forward declaration: the LHEH5 buffer-fill API exchanges a HighFive::File
// reference with the caller without exposing HighFive headers through this
// public interface.
namespace HighFive {
class File;
}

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

  /** \brief Construct a process, limiting the number of quark pairs.
   *
   *  Like the single-argument constructor, but drops every flavour channel
   *  of @p process_spec that contains more than @p n_max_quark_pairs quark
   *  pairs, counting quarks in the initial and the final state alike. This
   *  mirrors the run-wide `[main] n_max_quark_pairs` runcard setting, but
   *  applies to this process only, so a host application driving several
   *  multiplicities can impose a different limit on each of them.
   *
   *  Both limits are upper bounds, so the stricter of the two applies: the
   *  runcard cannot loosen the limit requested here, and this argument
   *  cannot loosen the one set in the runcard.
   *
   *  The effective limit is recorded as `[main] n_max_quark_pairs` in the
   *  resolved runcard this process writes to its cache directory.
   *
   *  @throws std::invalid_argument if @p n_max_quark_pairs is negative.
   */
  Process(const std::string& process_spec, int n_max_quark_pairs);

  // dtor, move operations and deleted copy operations, following the pimpl
  // idiom example in
  // https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#i27-for-stable-library-abi-consider-the-pimpl-idiom
  ~Process();
  Process(Process&&) noexcept;
  Process(const Process&) = delete;
  Process& operator=(Process&&) noexcept;
  Process& operator=(const Process&) = delete;

  /** \brief Return the internal process identifier.
   *
   *  This is the unique ID Pepper derives from the process specification
   *  (e.g. used to key per-process cache directories). Useful for host
   *  applications that need to correlate Pepper processes with their own
   *  bookkeeping.
   */
  std::string id() const;

  /** \brief Return whether `main.init_only` was set for this process.
   *
   *  When set, the user asked Pepper to complete process setup (matrix
   *  elements, helicity configurations, resolved-runcard writeout), but to not
   *  perform any optimization or event generation. Host applications should
   *  check this flag after constructing all desired Processes and bail out
   *  themselves before driving any event-producing calls.
   */
  bool init_only() const;

  /// return helicity treatment (i.e. whether we use sampling, summing, ...)
  Helicity_treatment helicity_treatment();

  /** \brief Generate a phase-space point and return the external momenta.
   *
   *  The first two momenta are considered to be incoming, while all other
   *  momenta are considered to be outgoing. The ordering corresponds to the
   *  process specification passed to the constructor.
   */
  std::vector<Pepper::Vec4> generate_momenta();

  /** \brief Return the external momenta.
   *
   *  The first two momenta are considered to be incoming, while all other
   *  momenta are considered to be outgoing. The ordering corresponds to the
   *  process specification passed to the constructor.
   */
  std::vector<Pepper::Vec4> momenta();

  /** \brief Calculate the matrix element squared for a set of external momenta.
   *
   *  The result is usually summed over colors and helicities,
   *  but this behavior might be customized by user settings.
   *  The first two momenta are considered to be incoming,
   *  while all other momenta are considered to be outgoing.
   *  The ordering corresponds to the process specification passed
   *  to the constructor.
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

  /** \brief Generate events into a caller-owned HDF5 file.
   *
   *  Fills @p file with up to @p n_events events in the LHEH5 format. The
   *  caller retains ownership of @p file (typically an in-memory file opened
   *  through HDF5's core virtual file driver) and must keep it alive for the
   *  duration of the call. Successive calls produce fresh events: the
   *  underlying RNG state is preserved between invocations.
   *
   *  Optimization phases (event-generation and unweighting) are performed
   *  lazily on first use. Requires Pepper to be built with HDF5 support;
   *  otherwise throws std::runtime_error.
   *
   *  @return the number of unweighted events actually written.
   */
  std::size_t fill_lheh5_buffer(HighFive::File& file, std::size_t n_events);

private:
  struct Impl;
  std::unique_ptr<Impl> pimpl;
};

} // namespace Pepper

#endif
