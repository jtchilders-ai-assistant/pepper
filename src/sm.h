/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_SM_H
#define PEPPER_SM_H

#include <cmath>
#include <string>
#include <vector>

#include "pepper/config.h"

#include "Kokkos_Core.hpp"
#include "math.h"
#include "print.h"

struct Settings;

constexpr inline int QCD_NC {3};

enum class Electroweak_scheme {
  none, gmu, alpha_mz_sinthetaw
};
Electroweak_scheme to_electroweak_scheme(const std::string&);
std::string to_string(Electroweak_scheme);

enum class Gmu_cms_alpha_qed_convention {
  abs, sherpa2
};
Gmu_cms_alpha_qed_convention
to_gmu_cms_alpha_qed_convention(const std::string&);
std::string to_string(Gmu_cms_alpha_qed_convention);

// Calculate a coupling constant g (e, g_s, ...)
// given alpha (finestructure constant, alpha_s, ...)
// in natural units.
inline double alpha_to_g(double alpha)
{
  return std::sqrt(4.0 * PEPPER_PI * alpha);
}

// For now, we will use the Sherpa 3.0.x defaults, for easy comparisons.
// Later, we might want to pull the latest PDG numbers.
/*
  ```
  Particle data:
  ┌────────────────────────────────────────────────────────────────────────────┐
  │      Name  Kf-code          Mass         Width   Stable  Massive    Yukawa │
  ├────────────────────────────────────────────────────────────────────────────┤
  │         d        1          0.01             0        1        0         0 │
  │         u        2         0.005             0        1        0         0 │
  │         s        3           0.2             0        1        0         0 │
  │         c        4          1.42             0        1        0         0 │
  │         b        5          4.92             0        1        0         0 │
  │         t        6         172.5          1.32        0        1     172.5 │
  │        e-       11      0.000511             0        1        0         0 │
  │        ve       12             0             0        1        0         0 │
  │       mu-       13         0.105             0        1        0         0 │
  │       vmu       14             0             0        1        0         0 │
  │      tau-       15         1.777   2.26735e-12        0        0         0 │
  │      vtau       16             0             0        1        0         0 │
  │         G       21             0             0        1        0         0 │
  │         P       22             0             0        1        0         0 │
  │         Z       23       91.1876        2.4952        0        1   91.1876 │
  │        W+       24        80.379         2.085        0        1    80.379 │
  │        h0       25        125.09        0.0041        0        1    125.09 │
  └────────────────────────────────────────────────────────────────────────────┘
  ```
*/

// Particle numbers are assigned according to the Monte-Carlo numbering scheme,
// doi:10.1007/BF02683426
using Ptcl_num = int;

// Translate between particle numbers and string representations
Ptcl_num particle_from_string(const std::string&);
std::string string_from_particle(Ptcl_num);
std::string particles_to_process_spec_n(const std::vector<Ptcl_num>&, int n);
std::vector<Ptcl_num> process_spec_to_particles(std::string spec);

// Technical (pseudo-)particle codes
// Only non-zero numbers are used by the Monte-Carlo numbering scheme,
// so we can use zero to denote "no particle".
constexpr inline Ptcl_num NO_PTCL           {0};
// The numbers 81-100 are reserved for MC-internal use, so we can use them for
// Pepper-internal technical purposes.
// Pseudoparticle used for the computation of combined Z/photon currents:
constexpr inline Ptcl_num PHOTON_AND_Z      {81};

// Quarks
constexpr inline Ptcl_num DOWN_QUARK        {1};
constexpr inline Ptcl_num UP_QUARK          {2};
constexpr inline Ptcl_num STRANGE_QUARK     {3};
constexpr inline Ptcl_num CHARM_QUARK       {4};
constexpr inline Ptcl_num BOTTOM_QUARK      {5};
constexpr inline Ptcl_num TOP_QUARK         {6};

// Leptons
constexpr inline Ptcl_num ELECTRON          {11};
constexpr inline Ptcl_num ELECTRON_NEUTRINO {12};
constexpr inline Ptcl_num MUON              {13};
constexpr inline Ptcl_num MUON_NEUTRINO     {14};
constexpr inline Ptcl_num TAUON             {15};
constexpr inline Ptcl_num TAU_NEUTRINO      {16};

// Gauge and Higgs bosons
constexpr inline Ptcl_num GLUON             {21};
constexpr inline Ptcl_num PHOTON            {22};
constexpr inline Ptcl_num Z                 {23};
constexpr inline Ptcl_num W                 {24};

// NOTE: remember to update LAST_PTCL below after adding a new particle above

// Mark largest particle identifier (not counting pseudoparticles), such that it
// can be used to size arrays/vectors.
constexpr inline Ptcl_num LAST_PTCL {W};


// EW couplings are stored in an array.
// Here, we define the indizes for accessing them.
enum class Ew_cpl_num : std::uint8_t {
  alpha_em = 0,
  g_em,
  sin2_theta_w,
  cos2_theta_w,
  g_zff_right,
  g_zff_left_1,
  g_zff_left_2,
  g_wff,
  stripped_g_zff_right,
  stripped_g_zff_left_1,
  stripped_g_zff_left_2,
  stripped_g_wff,
  // NOTE: Remember to update LAST_EW_CPL below after adding a new coupling.
};

// Mark last EW coupling index, such that it can be used to size arrays/vectors.
constexpr inline std::uint8_t LAST_EW_CPL {
    static_cast<std::uint8_t>(Ew_cpl_num::stripped_g_wff)};

// Translate to integral underlying type for easier use in array accesses.
constexpr auto to_index(Ew_cpl_num e)
{
  return static_cast<std::underlying_type_t<Ew_cpl_num>>(e);
}

struct sm_properties {
  using array_type = Kokkos::DefaultExecutionSpace::array_layout;
  using device_space = Kokkos::DefaultExecutionSpace::memory_space;
  using host_space = Kokkos::HostSpace;
  Kokkos::View<bool*,array_type,device_space> ACTIVE_PARTICLES;
  Kokkos::View<double*,array_type,device_space> MASSES;
  Kokkos::View<double*,array_type,device_space> WIDTHS;
  Kokkos::View<double*,array_type,device_space> CHARGES;
  // The QCD coupling is not kept here, but is handled by `Pdf_and_alpha_s`.
  // Hence, we only need to keep the EW couplings here.
  Kokkos::View<C*,array_type,device_space> EW_COUPLINGS;
  Kokkos::View<bool*,array_type,host_space> H_ACTIVE_PARTICLES;
  Kokkos::View<double*,array_type,host_space> H_MASSES;
  Kokkos::View<double*,array_type,host_space> H_WIDTHS;
  Kokkos::View<double*,array_type,host_space> H_CHARGES;
  Kokkos::View<C*,array_type,host_space> H_EW_COUPLINGS;
  static bool instanceFlag;
  static sm_properties *single;
  static sm_properties& getInstance()
  {
    if (!instanceFlag) {
      single = new sm_properties();
      instanceFlag = true;
      return *single;
    }
    else {
      return *single;
    }
  }
  sm_properties()
      : ACTIVE_PARTICLES(make_active_particles()),
        MASSES(make_masses()),
        WIDTHS(make_widths()),
        CHARGES(make_charges()),
        EW_COUPLINGS(make_ew_couplings()),
        H_ACTIVE_PARTICLES(Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), ACTIVE_PARTICLES)),
        H_MASSES(
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), MASSES)),
        H_WIDTHS(
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), WIDTHS)),
        H_CHARGES(
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), CHARGES)),
        H_EW_COUPLINGS(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                           EW_COUPLINGS)) {};

  Kokkos::View<bool*> make_active_particles();
  Kokkos::View<double*> make_masses();
  Kokkos::View<double*> make_widths();
  Kokkos::View<double*> make_charges();
  Kokkos::View<C*> make_ew_couplings();

  bool hactive_particle(Ptcl_num p) const;
  double hmass(Ptcl_num p) const;
  double hwidth(Ptcl_num p) const;
  double hcharge(Ptcl_num p) const;
  double halpha_em() const;
  double hg_em() const;
  C hsin2_theta_w() const;
  C hcos2_theta_w() const;
  C hg_zff_right() const;
  C hg_zff_left_1() const;
  C hg_zff_left_2() const;

  KOKKOS_INLINE_FUNCTION bool active_particle(Ptcl_num p) const
  {
    return ACTIVE_PARTICLES[std::abs(p)];
  }

  KOKKOS_INLINE_FUNCTION double mass(Ptcl_num p) const
  {
    return MASSES[std::abs(p)];
  }

  KOKKOS_INLINE_FUNCTION double width(Ptcl_num p) const
  {
    return WIDTHS[std::abs(p)];
  }

  KOKKOS_INLINE_FUNCTION double charge(Ptcl_num p) const
  {
    if (p < 0)
      return -CHARGES[-p];
    else
      return CHARGES[p];
  }

  KOKKOS_INLINE_FUNCTION double alpha_em() const
  {
    return EW_COUPLINGS[to_index(Ew_cpl_num::alpha_em)].real();
  }
  KOKKOS_INLINE_FUNCTION double g_em() const
  {
    return EW_COUPLINGS[to_index(Ew_cpl_num::g_em)].real();
  }
  KOKKOS_INLINE_FUNCTION C sin2_theta_w() const
  {
    return EW_COUPLINGS[to_index(Ew_cpl_num::sin2_theta_w)];
  }
  KOKKOS_INLINE_FUNCTION C cos2_theta_w() const
  {
    return EW_COUPLINGS[to_index(Ew_cpl_num::cos2_theta_w)];
  }
  KOKKOS_INLINE_FUNCTION C g_zff_right() const
  {
    return EW_COUPLINGS[to_index(Ew_cpl_num::g_zff_right)];
  }
  KOKKOS_INLINE_FUNCTION C g_zff_left_1() const
  {
    return EW_COUPLINGS[to_index(Ew_cpl_num::g_zff_left_1)];
  }
  KOKKOS_INLINE_FUNCTION C g_zff_left_2() const
  {
    return EW_COUPLINGS[to_index(Ew_cpl_num::g_zff_left_2)];
  }
  KOKKOS_INLINE_FUNCTION C g_wff() const
  {
    return EW_COUPLINGS[to_index(Ew_cpl_num::g_wff)];
  }
  KOKKOS_INLINE_FUNCTION C stripped_g_zff_right() const
  {
    return EW_COUPLINGS[to_index(Ew_cpl_num::stripped_g_zff_right)];
  }
  KOKKOS_INLINE_FUNCTION C stripped_g_zff_left_1() const
  {
    return EW_COUPLINGS[to_index(Ew_cpl_num::stripped_g_zff_left_1)];
  }
  KOKKOS_INLINE_FUNCTION C stripped_g_zff_left_2() const
  {
    return EW_COUPLINGS[to_index(Ew_cpl_num::stripped_g_zff_left_2)];
  }
  KOKKOS_INLINE_FUNCTION C stripped_g_wff() const
  {
    return EW_COUPLINGS[to_index(Ew_cpl_num::stripped_g_wff)];
  }

  inline void set_active(Ptcl_num p, bool a)
  {
    INFO(" -> ", string_from_particle(p), " active = ", a);
    H_ACTIVE_PARTICLES[std::abs(p)] = a;
    Kokkos::deep_copy(ACTIVE_PARTICLES, H_ACTIVE_PARTICLES);
  }

  inline void set_mass(Ptcl_num p, double m)
  {
    INFO(" -> ", string_from_particle(p), " mass = ", m);
    H_MASSES[std::abs(p)] = m;
    Kokkos::deep_copy(MASSES, H_MASSES);
  }

  inline void set_width(Ptcl_num p, double w)
  {
    INFO(" -> ", string_from_particle(p), " width = ", w);
    H_WIDTHS[std::abs(p)] = w;
    Kokkos::deep_copy(WIDTHS, H_WIDTHS);
  }

  inline void set_charge(Ptcl_num p, double c)
  {
    INFO(" -> ", string_from_particle(p), " charge = ", c);
    H_CHARGES[std::abs(p)] = c;
    Kokkos::deep_copy(CHARGES, H_CHARGES);
  }

  inline void set_alpha_em(const double val)
  {
    H_EW_COUPLINGS[to_index(Ew_cpl_num::alpha_em)] = val;
    Kokkos::deep_copy(EW_COUPLINGS, H_EW_COUPLINGS);
  }

 inline void set_g_em(const double val)
  {
    H_EW_COUPLINGS[to_index(Ew_cpl_num::g_em)] = val;
    Kokkos::deep_copy(EW_COUPLINGS, H_EW_COUPLINGS);
  }

  inline void set_sin2_theta_w(const C val)
  {
    H_EW_COUPLINGS[to_index(Ew_cpl_num::sin2_theta_w)] = val;
    Kokkos::deep_copy(EW_COUPLINGS, H_EW_COUPLINGS);
  }

  inline void set_cos2_theta_w(const C val)
  {
    H_EW_COUPLINGS[to_index(Ew_cpl_num::cos2_theta_w)] = val;
    Kokkos::deep_copy(EW_COUPLINGS, H_EW_COUPLINGS);
  }

  inline void set_g_zff_right(const C val)
  {
    H_EW_COUPLINGS[to_index(Ew_cpl_num::g_zff_right)] = val;
    Kokkos::deep_copy(EW_COUPLINGS, H_EW_COUPLINGS);
  }

  inline void set_g_zff_left_1(const C val)
  {
    H_EW_COUPLINGS[to_index(Ew_cpl_num::g_zff_left_1)] = val;
    Kokkos::deep_copy(EW_COUPLINGS, H_EW_COUPLINGS);
  }

  inline void set_g_zff_left_2(const C val)
  {
    H_EW_COUPLINGS[to_index(Ew_cpl_num::g_zff_left_2)] = val;
    Kokkos::deep_copy(EW_COUPLINGS, H_EW_COUPLINGS);
  }

  inline void set_g_wff(const C val)
  {
    H_EW_COUPLINGS[to_index(Ew_cpl_num::g_wff)] = val;
    Kokkos::deep_copy(EW_COUPLINGS, H_EW_COUPLINGS);
  }

  inline void set_stripped_g_zff_right(const C val)
  {
    H_EW_COUPLINGS[to_index(Ew_cpl_num::stripped_g_zff_right)] = val;
    Kokkos::deep_copy(EW_COUPLINGS, H_EW_COUPLINGS);
  }

  inline void set_stripped_g_zff_left_1(const C val)
  {
    H_EW_COUPLINGS[to_index(Ew_cpl_num::stripped_g_zff_left_1)] = val;
    Kokkos::deep_copy(EW_COUPLINGS, H_EW_COUPLINGS);
  }

  inline void set_stripped_g_zff_left_2(const C val)
  {
    H_EW_COUPLINGS[to_index(Ew_cpl_num::stripped_g_zff_left_2)] = val;
    Kokkos::deep_copy(EW_COUPLINGS, H_EW_COUPLINGS);
  }

  inline void set_stripped_g_wff(const C val)
  {
    H_EW_COUPLINGS[to_index(Ew_cpl_num::stripped_g_wff)] = val;
    Kokkos::deep_copy(EW_COUPLINGS, H_EW_COUPLINGS);
  }

  void configure(const Settings&);
};

// Query particle properties
KOKKOS_INLINE_FUNCTION bool is_quark(Ptcl_num p) noexcept
{
  const Ptcl_num abs_p {std::abs(p)};
  return (abs_p >= DOWN_QUARK && abs_p <= TOP_QUARK);
}
KOKKOS_INLINE_FUNCTION bool is_massless_quark(Ptcl_num p) noexcept
{
  const Ptcl_num abs_p {std::abs(p)};
  return (abs_p >= DOWN_QUARK && abs_p <= BOTTOM_QUARK);
}
KOKKOS_INLINE_FUNCTION bool is_jet(Ptcl_num p) noexcept
{
  return (is_massless_quark(p) || p == GLUON);
}
KOKKOS_INLINE_FUNCTION bool is_lepton(Ptcl_num p) noexcept
{
  const Ptcl_num abs_p {std::abs(p)};
  return (abs_p >= ELECTRON && abs_p <= TAU_NEUTRINO);
}
KOKKOS_INLINE_FUNCTION bool is_charged_lepton(Ptcl_num p) noexcept
{
  const Ptcl_num abs_p {std::abs(p)};
  return (abs_p == ELECTRON) || (abs_p == MUON) || (abs_p == TAUON);
}
KOKKOS_INLINE_FUNCTION bool is_neutrino(Ptcl_num p)
{
  const Ptcl_num abs_p {std::abs(p)};
  return (abs_p == ELECTRON_NEUTRINO) || (abs_p == MUON_NEUTRINO) ||
         (abs_p == TAU_NEUTRINO);
}
KOKKOS_INLINE_FUNCTION bool are_same_generation_leptons(Ptcl_num a,
                                                        Ptcl_num b) noexcept
{
  if (!is_lepton(a) || !is_lepton(b))
    return false;
  return (std::abs(a) + 1) / 2 == (std::abs(b) + 1) / 2;
}
KOKKOS_INLINE_FUNCTION bool is_fermion(Ptcl_num p) noexcept
{
  return (is_lepton(p) || is_quark(p));
}
KOKKOS_INLINE_FUNCTION bool is_boson(Ptcl_num p) noexcept
{
  return (p == GLUON || p == PHOTON || p == Z || p == PHOTON_AND_Z ||
          std::abs(p) == W);
}
KOKKOS_INLINE_FUNCTION bool is_ew_gauge_boson(Ptcl_num p) noexcept
{
  return (p == PHOTON || p == Z || p == PHOTON_AND_Z || std::abs(p) == W);
}
KOKKOS_INLINE_FUNCTION bool is_neutral_ew_gauge_boson(Ptcl_num p) noexcept
{
  return (p == PHOTON || p == Z || p == PHOTON_AND_Z);
}
KOKKOS_INLINE_FUNCTION bool is_charged_ew_gauge_boson(Ptcl_num p) noexcept
{
  return (std::abs(p) == W);
}
KOKKOS_INLINE_FUNCTION bool is_antiparticle(Ptcl_num p) noexcept
{
  if (p == W)
    return false;
  if (is_boson(p))
    return true;
  return (p < 0);
}

bool is_colour_charged(Ptcl_num) noexcept;
double n_colour_states(Ptcl_num) noexcept;
double spin(Ptcl_num) noexcept;

// Transform particles
KOKKOS_INLINE_FUNCTION Ptcl_num antiparticle(Ptcl_num p) noexcept
{
  if (std::abs(p) == W)
    return -p;
  if (is_boson(p))
    return p;
  return -p;
}
KOKKOS_INLINE_FUNCTION Ptcl_num su2_partner(Ptcl_num ptcl) noexcept
{
  int sign = ptcl < 0 ? -1 : 1;
  switch (std::abs(ptcl)) {
    case 1:
    case 3:
    case 5:
    case 11:
    case 13:
    case 15:
      return ptcl + sign;
    case 2:
    case 4:
    case 6:
    case 12:
    case 14:
    case 16:
      return ptcl - sign;
    default:
      return ptcl;
  }
}
KOKKOS_INLINE_FUNCTION int pdf_id(Ptcl_num p) noexcept
{
  if (is_quark(p))
    return p + 6;
  if (p == GLUON)
    return 6;
  return -1;
}

#endif
