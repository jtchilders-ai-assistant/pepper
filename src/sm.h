// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_SM_H
#define PEPPER_SM_H

#include <cmath>
#include <string>
#include <vector>

#include "config.h"
#include "cuda_utilities.h"
#include "math.h"
#include "print.h"

constexpr inline int QCD_NC {3};

inline double alpha_to_g(double alpha) { return std::sqrt(4.0 * M_PI * alpha); }

class EW_parameters {
public:
  EW_parameters() { update_g(); }
  double alpha() const noexcept { return _alpha; }
  double g() const noexcept { return _g; }
  const C& g_right() const noexcept { return _g_right; }
  const C& g_left_1() const noexcept { return _g_left_1; }
  const C& g_left_2() const noexcept { return _g_left_2; }
  void set_alpha(double a) noexcept
  {
    _alpha = a;
    update_g();
  }
  bool z_enabled {true};

private:
  void update_g() noexcept
  {
    _g = alpha_to_g(_alpha);
    _g_right = 1.0 / std::sqrt(cos2_theta_w) * std::sqrt(sin2_theta_w) * _g;
    _g_left_1 = -1.0 / std::sqrt(cos2_theta_w) * std::sqrt(sin2_theta_w) * _g;
    _g_left_2 = 1.0 / (std::sqrt(cos2_theta_w) * std::sqrt(sin2_theta_w)) * _g;
  }
  double _alpha {1.0 / 128.802223295};
  double sin2_theta_w {0.23155};
  double cos2_theta_w {1.0 - 0.23155};
  double _g {0.0};
  C _g_right;
  C _g_left_1;
  C _g_left_2;
};

struct SM_parameters {
  EW_parameters ew;
};

// For now, we will use the Sherpa 2.x defaults, for easy comparisons.
// Later, we might want to pull the latest PDG numbers.
/*
 List of Particle Data 
  IDName     kfc  MASS[<kfc>]   WIDTH[<kfc>]  STABLE[<kfc>] MASSIVE[<kfc>]  ACTIVE[<kfc>]  YUKAWA[<kfc>]
       d       1         0.01              0              1              0              1              0
       u       2        0.005              0              1              0              1              0
       s       3          0.2              0              1              0              1              0
       c       4         1.42              0              1              0              1              0
       b       5          4.8              0              1              0              1              0
       t       6       173.21              2              0              1              1         173.21
      e-      11     0.000511              0              1              0              1              0
      ve      12            0              0              1              0              1              0
     mu-      13        0.105              0              1              0              1              0
     vmu      14            0              0              1              0              1              0
    tau-      15        1.777    2.26735e-12              0              0              1              0
    vtau      16            0              0              1              0              1              0
       G      21            0              0              1              0              1              0
       P      22            0              0              1              0              1              0
       Z      23      91.1876         2.4952              0              1              1        91.1876
      W+      24       80.385          2.085              0              1              1         80.385
      h0      25          125        0.00407              0              1              1            125
 */

// Particle numbers are assigned according to the Monte-Carlo numbering scheme,
// doi:10.1007/BF02683426

using Ptcl_num = int;

// Translate between particle numbers and string representations
Ptcl_num particle_from_string(const std::string&);
std::string string_from_particle(Ptcl_num);
std::string particles_to_process_spec_n(const std::vector<Ptcl_num>&, int n);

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

// NOTE: remember to update LAST_PTCL below after adding a new particle above

// Mark largest particle identifier (not counting pseudoparticles), such that it
// can be used to size arrays/vectors.
constexpr inline Ptcl_num LAST_PTCL {Z};

namespace detail {
std::vector<double> make_masses();
std::vector<double> make_widths();
std::vector<double> make_charges();
}

inline std::vector<double> MASSES  {detail::make_masses()};
inline std::vector<double> WIDTHS  {detail::make_widths()};
inline std::vector<double> CHARGES {detail::make_charges()};

#if CUDA_FOUND
extern __constant__ double D_MASSES[LAST_PTCL + 1];
extern __constant__ double D_WIDTHS[LAST_PTCL + 1];
extern __constant__ double D_CHARGES[LAST_PTCL + 1];
#endif

// Query vertices
CUDA_CALLABLE std::vector<Ptcl_num> possible_mothers(Ptcl_num j,
                                                     Ptcl_num k) noexcept;
struct Particle_combiner {
  CUDA_CALLABLE std::vector<Ptcl_num> operator()(Ptcl_num j, Ptcl_num k) const
  {
    return possible_mothers(j, k);
  }
};

// Query particle properties
bool is_antiparticle(Ptcl_num) noexcept;
CUDA_CALLABLE inline bool is_quark(Ptcl_num p) noexcept
{
  const Ptcl_num abs_p {std::abs(p)};
  return (abs_p >= DOWN_QUARK && abs_p <= TOP_QUARK);
}
CUDA_CALLABLE inline bool is_massless_quark(Ptcl_num p) noexcept
{
  const Ptcl_num abs_p {std::abs(p)};
  return (abs_p >= DOWN_QUARK && abs_p <= BOTTOM_QUARK);
}
CUDA_CALLABLE inline bool is_jet(Ptcl_num p) noexcept
{
  return (is_massless_quark(p) || p == GLUON);
}
CUDA_CALLABLE inline bool is_lepton(Ptcl_num p) noexcept
{
  const Ptcl_num abs_p {std::abs(p)};
  return (abs_p >= ELECTRON && abs_p <= TAU_NEUTRINO);
}
CUDA_CALLABLE inline bool is_fermion(Ptcl_num p) noexcept
{
  return (is_lepton(p) || is_quark(p));
}
CUDA_CALLABLE inline bool is_boson(Ptcl_num p) noexcept
{
  return (p == GLUON || p == PHOTON || p == Z || p == PHOTON_AND_Z);
}
CUDA_CALLABLE inline bool is_neutral_gauge_boson(Ptcl_num p) noexcept
{
  return (p == PHOTON || p == Z || p == PHOTON_AND_Z);
}

bool is_colour_charged(Ptcl_num) noexcept;
double n_colour_states(Ptcl_num) noexcept;
double spin(Ptcl_num) noexcept;

CUDA_CALLABLE
inline double mass(Ptcl_num p) noexcept
{
#ifdef __CUDA_ARCH__
  return D_MASSES[std::abs(p)];
#else
  return MASSES[std::abs(p)];
#endif
}

inline void set_mass(Ptcl_num p, double m) noexcept
{
  INFO(" -> ", string_from_particle(p), " mass = ", m);
  MASSES[std::abs(p)] = m;
}

CUDA_CALLABLE
inline double width(Ptcl_num p) noexcept
{
#ifdef __CUDA_ARCH__
  return D_WIDTHS[std::abs(p)];
#else
  return WIDTHS[std::abs(p)];
#endif
}

CUDA_CALLABLE
inline double charge(Ptcl_num p) noexcept
{
#ifdef __CUDA_ARCH__
  if (p < 0)
    return -D_CHARGES[-p];
  else
    return D_CHARGES[p];
#else
  if (p < 0)
    return -CHARGES[-p];
  else
    return CHARGES[p];
#endif
}

// Transform particles
Ptcl_num antiparticle(Ptcl_num) noexcept;
int pdf_id(Ptcl_num) noexcept;

void push_particle_properties_to_device();

#endif
