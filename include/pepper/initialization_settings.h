/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2026 Max Knobbe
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
  void set_dR_min(double);
  void set_ll_m2_min(double);
  void set_ll_m2_max(double);

  /** \brief Disable all cuts.
   *
   *  Sets the cut values such that no phase-space point is rejected: no
   *  minimum jet transverse momentum or jet separation, no maximum jet
   *  rapidity, and no constraints on lepton pairs. This is equivalent to
   *  calling the individual setters above accordingly, so later calls to
   *  them can re-enable individual cuts. Like for the other setters, cut
   *  values set in a runcard still win.
   *
   *  Since the default phase-space generator requires a minimum jet
   *  transverse momentum, this also selects the Rambo generator, unless a
   *  generator is set in a runcard (`phase_space.integrator`). This is used
   *  to generate phase-space points internally, e.g. for the helicity survey
   *  when a Process is constructed, and by
   *  Process::weight_from_random_numbers(). A warning is printed during
   *  initialization in that case.
   *
   *  Useful for host applications that apply their own cuts, e.g. fixed-order
   *  calculations that need matrix elements close to unresolved limits.
   */
  void disable_cuts();

  void set_pdf(const std::string& set, int member = 0);

  /** \brief Select the electroweak input scheme.
   *
   *  Accepted values mirror the `sm.ew_scheme` setting in Pepper's run
   *  card: `"none"`, `"G_mu"`, or `"alpha_QED-m_Z-sin_theta_W"`. Throws if the
   *  string is unknown.
   */
  void set_ew_scheme(const std::string& scheme);

  /** \brief Select the alpha_QED convention used in the G_mu CMS scheme.
   *
   *  Accepted values: `"abs"` (Sherpa 3 default) or `"sherpa2"`. Only
   *  relevant when the EW scheme is `gmu`.
   */
  void set_gmu_cms_alpha_qed_convention(const std::string& convention);

  /** \brief Set alpha_QED, used directly by the `alpha_mz_sinthetaw`
   *  scheme and by `none`. In `gmu`, Pepper derives alpha_QED from G_F.
   */
  void set_alpha_em(double);

  /** \brief Use a fixed strong coupling alpha_s.
   *
   *  Mirrors the run-card `model.fixed_alpha_s` key, which still wins if set.
   *  By default, alpha_s is taken from the PDF set if Pepper has been built
   *  with LHAPDF support, and set to 0.118 otherwise.
   */
  void set_alpha_s(double);

  /** \brief Set sin^2(theta_W), used by the `alpha_mz_sinthetaw` and
   *  `none` schemes. In `gmu`, sin^2(theta_W) is derived from the
   *  W/Z masses and widths.
   */
  void set_sin2_theta_w(double);

  /// Set the Fermi constant G_F (only used by the `gmu` scheme).
  void set_GF(double);

  /** \brief Override the pole mass of a particle.
   *
   *  Takes a Monte-Carlo PDG identifier (e.g. 6 for the top quark, 23 for
   *  the Z) and the new mass in GeV. The override is forwarded into
   *  Pepper's Standard Model settings before other settings are read in,
   *  so an explicit value in the Pepper run card still wins. Used by host
   *  applications (e.g. Sherpa) to keep both sides on the same parameter
   *  point.
   */
  void set_particle_mass(int pdg_id, double mass);

  /** \brief Override the decay width of a particle.
   *
   *  Same conventions as `set_particle_mass`; the width is given in GeV.
   */
  void set_particle_width(int pdg_id, double width);

  /** \brief Select Pepper's μ² scale setter.
   *
   *  Accepted specs mirror Pepper's run-card `main.mu2` key:
   *  `m_Z^2`, `m_W^2`, `m_t^2`, `H_Tp^2`, `H_TMp^2`, `hadronic_H_T^2`,
   *  `inclusive_H_T^2`, `H_TM^2`, `Sherpa_default_hh`, `Sherpa_ttbar`,
   *  each optionally followed by a divisor as in `H_TM^2/4`.
   *  Throws if the spec is unknown.
   *  Used by host applications (e.g. Sherpa) to align Pepper's scale
   *  with the host's so unweighting stays efficient. Pepper's scale choice
   *  does not change physics, if the host reweights events to its own scale
   *  on the fly (like Sherpa does), but a large mismatch
   *  would still reduce rejection-sampling performance.
   */
  void set_scale_setter(const std::string& spec);

  /** \brief Select the helicity treatment Pepper should use.
   *
   *  Mirrors the run-card `main.helicity_summing` key.
   *  `Helicity_treatment::summed` sums all helicity configurations
   *  in each matrix-element evaluation; `sampled` picks one Monte-Carlo
   *  configuration per call. `fixed` is currently not supported.
   */
  void set_helicity_treatment(Helicity_treatment);

  /** \brief Set the event batch size.
   *
   *  Mirrors the run-card `main.batch_size` key, which (like the
   *  device-specific `main.cpu`/`main.gpu` variants) still wins if set. The
   *  API default is 1, which suits single-point calls such as
   *  Process::me2(). For batched calls such as Process::me2_batch(), larger
   *  values are needed to make efficient use of the hardware, in particular
   *  on GPUs. Throws std::invalid_argument if @p n is not positive.
   */
  void set_batch_size(long n);

  void set_verbosity(Verbosity);

private:
  int& argc();
  char** argv();
  struct Impl;
  std::experimental::propagate_const<std::unique_ptr<Impl>> pimpl;
};

} // namespace Pepper

#endif
