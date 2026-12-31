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

#include <complex>
#include <cstddef>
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
   *  The first two momenta are considered to be incoming,
   *  while all other momenta are considered to be outgoing.
   *  The ordering corresponds to the process specification passed
   *  to the constructor.
   *
   *  This is me2_batch() for a single point, with the same conventions and
   *  requirements: the result is summed over colors and helicities, and is
   *  zero if the point fails the cuts.
   *
   *  @throws std::logic_error if the process has more than one flavor
   *          channel, if helicities are not summed, or if me2_only is not
   *          enabled (cf. Initialization_settings::set_me2_only).
   *  @throws std::invalid_argument if the number of momenta does not match
   *          the process.
   */
  double me2(const std::vector<Vec4>& momenta);

  /** \brief Same, but with the external states of one or two legs replaced by
   *  caller-provided currents.
   *
   *  This is the fixed-current overload of me2_batch() for a single point,
   *  with the same conventions and requirements.
   *
   *  @param fixed_leg_indices the indices of the legs whose external states
   *                  are replaced, in the ordering of the process
   *                  specification.
   *  @param fixed_currents the currents, one for each fixed leg.
   *
   *  @throws std::logic_error additionally if cached or parity-symmetric
   *          helicity summing is enabled (`main.helicity_summing_options`),
   *          since these rely on symmetries that fixed currents break.
   *  @throws std::invalid_argument additionally if no or more than two leg
   *          indices are given, if one is out of range or repeated, or if
   *          the number of currents does not match the number of legs.
   */
  double me2(const std::vector<Vec4>& momenta,
             const std::vector<int>& fixed_leg_indices,
             const std::vector<CVec4>& fixed_currents);

  /** \brief Same, but with the helicities of some or all legs fixed.
   *
   *  This is the fixed-helicity overload of me2_batch() for a single point,
   *  with the same conventions and requirements.
   *
   *  @param helicities one character for each leg, in the ordering of the
   *                    process specification: `'+'` or `'-'` fixes the
   *                    physical helicity of the leg, and `'*'` sums over it,
   *                    e.g. `"+*-*+"`.
   *
   *  @throws std::logic_error additionally if helicities are fixed and cached
   *          or parity-symmetric helicity summing is enabled
   *          (`main.helicity_summing_options`), since these rely on
   *          symmetries that fixed helicities break.
   *  @throws std::invalid_argument additionally if the number of helicities
   *          does not match the process, or if one is neither `'+'`, `'-'`
   *          nor `'*'`.
   */
  double me2(const std::vector<Vec4>& momenta, const std::string& helicities);

  /** \brief Calculate the event weight for a set of random numbers.
   *
   *  Unlike me2(), this generates the phase-space point itself, by mapping
   *  the random numbers to momenta, which can afterwards be retrieved using
   *  momenta(). The result is the phase-space weight times the squared
   *  matrix element, which also includes the PDF and flux factors unless
   *  me2_only is enabled (cf. Initialization_settings::set_me2_only). It is
   *  zero if the point fails the cuts.
   *
   *  @param included_random_number_sets the sets of random numbers that are
   *         provided, in the order in which they appear in @p random_numbers;
   *         the random numbers for all other sets, e.g. to sample the flavor
   *         channel or the helicities, are drawn by Pepper.
   *  @param random_numbers the random numbers.
   */
  double weight_from_random_numbers(
      const std::vector<Random_number_sets>& included_random_number_sets,
      const std::vector<double>& random_numbers);

  /** \brief Calculate the matrix elements squared for many phase-space
   *  points at once.
   *
   *  This is the batched version of me2(), meant for host applications,
   *  such as fixed-order calculations, that need tree-level matrix elements
   *  for many points: the points are processed in batches of Pepper's event
   *  batch size (cf. Initialization_settings::set_batch_size), so that the
   *  evaluation can make use of hardware acceleration.
   *
   *  @param n_points the number of phase-space points.
   *  @param momenta  host buffer with `n_points * n_ptcl * 4` entries, laid
   *                  out as `momenta[(point * n_ptcl + leg) * 4 + mu]`, with
   *                  `mu = 0, 1, 2, 3` for `(E, px, py, pz)`. The conventions
   *                  are those of me2(): the first two momenta are the
   *                  (physical) incoming ones, and the legs are ordered as in
   *                  the process specification.
   *  @param me2_out  caller-owned host buffer with `n_points` entries, into
   *                  which the results are written.
   *
   *  The results are summed over colors and helicities, include averaging
   *  and symmetry factors, and use the couplings as configured for Pepper.
   *  The cuts are applied as configured, and points that fail them get a
   *  zero result.
   *  Host applications that apply their own cuts, or need points close to
   *  unresolved limits, can use Initialization_settings::disable_cuts().
   *
   *  Each MPI rank evaluates its own points; no communication takes place.
   *
   *  @throws std::logic_error if the process has more than one flavor
   *          channel, if helicities are not summed, or if me2_only is not
   *          enabled (cf. Initialization_settings::set_me2_only).
   *  @throws std::invalid_argument if a buffer is null while n_points > 0.
   */
  void me2_batch(std::size_t n_points, const double* momenta, double* me2_out);

  /** \brief Same, but with the external states of one or two legs replaced by
   *  caller-provided currents, which can differ from point to point.
   *
   *  This is the batched version of the me2() overload with fixed
   *  external currents, and can e.g. be used to calculate spin-correlated
   *  matrix elements, by contracting with arbitrary complex vectors.
   *
   *  @param fixed_leg_indices one or two distinct leg indices, the external
   *                           states of which are replaced.
   *  @param fixed_currents    host buffer with
   *                           `n_points * fixed_leg_indices.size() * 4`
   *                           entries, laid out as
   *                           `fixed_currents[(point * n_fixed + f) * 4 + mu]`,
   *                           where `f` indexes `fixed_leg_indices`.
   *
   *  The result is the sum over the helicities of all other legs. Averaging
   *  factors are those of the unpolarized case, such that summing the result
   *  over a complete set of polarization states for each fixed leg
   *  reproduces me2_batch() without fixed currents.
   *
   *  @throws std::logic_error additionally if cached or parity-symmetric
   *          helicity summing is enabled (`main.helicity_summing_options`),
   *          since these rely on symmetries that fixed currents break.
   *  @throws std::invalid_argument additionally if no or more than two leg
   *          indices are given, if one is out of range or repeated, or if
   *          @p fixed_currents is null while n_points > 0.
   */
  void me2_batch(std::size_t n_points, const double* momenta,
                 const std::vector<int>& fixed_leg_indices,
                 const std::complex<double>* fixed_currents, double* me2_out);

  /** \brief Same, but with the helicities of some or all legs fixed, where
   *  both the fixed legs and their helicities can differ from point to point.
   *
   *  The external states of the fixed legs are constructed by Pepper as
   *  usual, such that the results do not depend on any phase or gauge
   *  conventions.
   *
   *  @param helicities host buffer with `n_points * n_ptcl` entries, laid out
   *                    as `helicities[point * n_ptcl + leg]`. An entry `'+'`
   *                    or `'-'` fixes the physical helicity of the leg, also
   *                    for incoming legs, and `'*'` sums over it. For
   *                    example, the entries `"+*-*+"` for a point with five
   *                    legs fix the helicities of legs 0, 2 and 4.
   *
   *  The result is the sum over the helicities of all legs that are not
   *  fixed. Averaging factors are those of the unpolarized case, such that
   *  summing the result over both helicities of each fixed leg reproduces
   *  me2_batch() without fixed helicities. Fixing the helicities of more legs
   *  makes the evaluation cheaper, since fewer helicity configurations are
   *  summed. Internally, the points are grouped by their fixed legs and
   *  helicities, and each group is processed in its own batches.
   *
   *  @throws std::logic_error additionally if helicities are fixed and cached
   *          or parity-symmetric helicity summing is enabled
   *          (`main.helicity_summing_options`), since these rely on
   *          symmetries that fixed helicities break.
   *  @throws std::invalid_argument additionally if an entry is neither
   *          `'+'`, `'-'` nor `'*'`, or if @p helicities is null while
   *          n_points > 0.
   */
  void me2_batch(std::size_t n_points, const double* momenta,
                 const char* helicities, double* me2_out);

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
   *  If independent events are enabled (`main.independent_events`), the events
   *  are taken from a pool that is shared by successive calls. Exactly
   *  @p n_events events are written then (rounded up to a multiple of the number
   *  of MPI ranks), and events that are left over are kept in host memory for
   *  the next call. A call that needs to generate a new pool takes much longer
   *  than others, cf. `main.n_batches_per_pool`.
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
