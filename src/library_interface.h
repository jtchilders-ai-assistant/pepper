/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_LIBRARY_INTERFACE_H
#define PEPPER_LIBRARY_INTERFACE_H

#include "pepper/process.h"
#include "pepper/vec4.h"

#include "helicity.h"
#include <complex>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

class Event_handle;
class Generator;
class Helicity_configurations;
class Process;

/** \brief Point-wise evaluations for using Pepper as a library.
 *
 *  Implements the evaluations offered by Pepper::Process for single
 *  phase-space points and for batches of them given by the host application:
 *  |ME|^2 for given momenta (optionally with fixed external currents or
 *  helicities), the event weight for given random numbers, and the external
 *  states for given momenta. It handles the conversion between the
 *  conventions of the public API and the internal ones, e.g. that the public
 *  API uses physical incoming momenta, while Pepper uses all-outgoing momenta
 *  internally, and uses the Generator for the actual evaluation.
 */
class Library_interface {
public:
  explicit Library_interface(Generator&);

  /// generate a phase-space point and return external momenta
  std::vector<Pepper::Vec4> generate_momenta();

  /// return the external momenta of the last generated phase-space point
  std::vector<Pepper::Vec4> momenta();

  /// return |ME|^2 for the given set of external momenta; this is me2_batch
  /// for a single point, and hence has the same conventions and requirements
  double me2(const std::vector<Pepper::Vec4>&);

  /// return |ME|^2 for the given set of external momenta, with the external
  /// states of the given legs replaced by the given currents; again, this is
  /// me2_batch for a single point
  double me2(const std::vector<Pepper::Vec4>&,
             const std::vector<int>& fixed_leg_indices,
             const std::vector<Pepper::CVec4>& fixed_currents);

  /// return |ME|^2 for the given set of external momenta, with the helicity
  /// of each leg given as '+', '-' or '*' (summed); again, this is me2_batch
  /// for a single point
  double me2(const std::vector<Pepper::Vec4>&, const std::string& helicities);

  /** \brief Evaluate |ME|^2 for many phase-space points, batch by batch.
   *
   *  See Pepper::Process::me2_batch for the conventions. The points are
   *  processed in chunks of the event batch size; points that fail the cuts
   *  get a zero result.
   *  @p fixed_leg_indices may be empty, in which case @p fixed_currents is
   *  not read.
   */
  void me2_batch(std::size_t n_points, const double* momenta,
                 const std::vector<int>& fixed_leg_indices,
                 const std::complex<double>* fixed_currents, double* me2_out);

  /// Same, but with the helicities of each point given as '+', '-' or '*'
  /// (summed) for each leg, cf. Pepper::Process::me2_batch.
  void me2_batch(std::size_t n_points, const double* momenta,
                 const char* helicities, double* me2_out);

  /// return the event weight (phase-space weight times |ME|^2) for the given
  /// random numbers, to be used as specified in the random number sets
  double
  weight_from_random_numbers(const std::vector<Pepper::Random_number_sets>&
                                 included_random_number_sets,
                             const std::vector<double>& random_numbers);

  /// precalculates all external currents (for a physical process group,
  /// the resulting currents will correspond to the last flavour process group
  /// only, if process summing is enabled, and to a random flavour process group
  /// otherwise, hence this function probably makes sense only when a single
  /// partonic channel is used)
  void precalculate_all_external_states(const std::vector<Pepper::Vec4>&);

  /// return the external state of the given particle and helicity, as
  /// precalculated by precalculate_all_external_states
  Pepper::CVec4 external_state(int ptcl_idx, Helicity hel);

private:
  /// Evaluate |ME|^2 for the given points, with the conventions of
  /// me2_batch; @p caller is used to prefix error messages. At most one of
  /// @p fixed_currents and @p helicities must be non-null, and
  /// @p fixed_leg_indices must be empty unless @p fixed_currents is given.
  void evaluate_me2(std::string_view caller, std::size_t n_points,
                    const double* momenta,
                    const std::vector<int>& fixed_leg_indices,
                    const std::complex<double>* fixed_currents,
                    const char* helicities, double* me2_out);
  /// Evaluate |ME|^2 for the points with the given indices, batch by batch,
  /// using the fixed currents and helicities set in @p _hel_conf.
  void evaluate_me2_for_points(const std::vector<std::size_t>& points,
                               const double* momenta,
                               const std::complex<double>* fixed_currents,
                               Helicity_configurations& _hel_conf,
                               double* me2_out);
  double single_point_me2(const std::vector<Pepper::Vec4>&,
                          const std::vector<int>& fixed_leg_indices,
                          const std::complex<double>* fixed_currents,
                          const char* helicities);
  void validate_me2_arguments(std::string_view caller, std::size_t n_points,
                              const double* momenta,
                              const std::vector<int>& fixed_leg_indices,
                              const std::complex<double>* fixed_currents,
                              const char* helicities,
                              const double* me2_out) const;

  /// Set the momenta of the event with index @p i from the public-convention
  /// momenta @p p, with the layout p[ptcl * 4 + mu].
  void set_event_momenta(int i, const double* p);
  /// Return the momenta of the event with index @p i in the public convention.
  std::vector<Pepper::Vec4> event_momenta(int i) const;

  Generator& gen;
  Event_handle& evt;
  Process& proc;
  Helicity_configurations& hel_conf;
};

#endif
