#ifndef PEPPER_SM_H
#define PEPPER_SM_H

#include <cmath>
#include <string>
#include <vector>

#include "Kokkos_Core.hpp"
#include "config.h"
#include "cuda_utilities.h"
#include "math.h"

constexpr inline int QCD_NC {3};

inline double alpha_to_g(double alpha) { return std::sqrt(4.0 * M_PI * alpha); }

class QCD_parameters {
public:
  double alpha_s_mz() const noexcept { return _alpha_s_mz; }
  double g() const noexcept { return _g; }

private:
  void update_g() noexcept { _g = alpha_to_g(_alpha_s_mz); }
  double _alpha_s_mz {0.118};
  double _g {alpha_to_g(_alpha_s_mz)};
};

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
  QCD_parameters qcd;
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

constexpr inline Ptcl_num NO_PTCL           {0};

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
// NOTE: Remember to update LAST_PTCL below after adding a new particle here.

// Mark largest particle identifier, such that it can be used to size
// arrays/vectors.
constexpr inline Ptcl_num LAST_PTCL {Z};

struct sm_properties {

  Kokkos::View<double const*,Kokkos::DefaultExecutionSpace::array_layout,Kokkos::DefaultExecutionSpace::memory_space> MASSES;
  Kokkos::View<double const*,Kokkos::DefaultExecutionSpace::array_layout,Kokkos::DefaultExecutionSpace::memory_space> WIDTHS;
  Kokkos::View<double const*,Kokkos::DefaultExecutionSpace::array_layout,Kokkos::DefaultExecutionSpace::memory_space> CHARGES;
  Kokkos::View<double const*,Kokkos::DefaultExecutionSpace::array_layout,Kokkos::HostSpace> H_MASSES;
  Kokkos::View<double const*,Kokkos::DefaultExecutionSpace::array_layout,Kokkos::HostSpace> H_WIDTHS;
  Kokkos::View<double const*,Kokkos::DefaultExecutionSpace::array_layout,Kokkos::HostSpace> H_CHARGES;
  static bool instanceFlag;
  static sm_properties *single;
  static sm_properties& getInstance()
  {
      if(! instanceFlag)
      {
          single = new sm_properties();
          instanceFlag = true;
          return *single;
      }
      else
      {
          return *single;
      }
  }
  ~sm_properties(){instanceFlag=false;};
  sm_properties():
    MASSES(make_masses()),
    WIDTHS(make_widths()),
    CHARGES(make_charges()),
    H_MASSES(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),MASSES)),
    H_WIDTHS(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),WIDTHS)),
    H_CHARGES(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),CHARGES)) {};

  Kokkos::View<double*> make_masses()
  {
    Kokkos::View<double*> masses(Kokkos::ViewAllocateWithoutInitializing("masses"),LAST_PTCL + 1);
    Kokkos::View<double*,Kokkos::HostSpace> h_masses("h_masses",LAST_PTCL + 1);
    // std::vector<double> masses(LAST_PTCL + 1, 0.0);
    h_masses[TOP_QUARK] = 173.21;
    h_masses[Z] = 91.1876;
    Kokkos::deep_copy(masses,h_masses);
    return masses;
  }

  Kokkos::View<double*> make_widths()
  {
    // std::vector<double> widths(LAST_PTCL + 1, 0.0);
    Kokkos::View<double*> widths(Kokkos::ViewAllocateWithoutInitializing("widths"),LAST_PTCL + 1);
    Kokkos::View<double*,Kokkos::HostSpace> h_widths("h_widths",LAST_PTCL + 1);
    // NOTE: This choice for the top quark has been made for testing purposes,
    // where top quarks appear as external states. Reconsider if this makes sense
    // as a default.
    h_widths[TOP_QUARK] = 0.0;
    h_widths[Z] = 2.4952;
    Kokkos::deep_copy(widths,h_widths);
    return widths;
  }

  Kokkos::View<double*> make_charges()
  {
    // std::vector<double> charges(LAST_PTCL + 1, 0.0);
    Kokkos::View<double*> charges(Kokkos::ViewAllocateWithoutInitializing("charges"),LAST_PTCL + 1);
    Kokkos::View<double*,Kokkos::HostSpace> h_charges("h_charges",LAST_PTCL + 1);
    h_charges[DOWN_QUARK]    = -1.0 / 3.0;
    h_charges[UP_QUARK]      =  2.0 / 3.0;
    h_charges[STRANGE_QUARK] = -1.0 / 3.0;
    h_charges[CHARM_QUARK]   =  2.0 / 3.0;
    h_charges[BOTTOM_QUARK]  = -1.0 / 3.0;
    h_charges[TOP_QUARK]     =  2.0 / 3.0;
    h_charges[ELECTRON]      = -1.0;
    h_charges[MUON]          = -1.0;
    h_charges[TAUON]         = -1.0;
    Kokkos::deep_copy(charges,h_charges);
    return charges;
  }

KOKKOS_INLINE_FUNCTION double mass(Ptcl_num p) const 
{
#if __CUDA_ARCH__ && PEPPER_CUDA_FOUND
  return D_MASSES[std::abs(p)];
#else
  return MASSES[std::abs(p)];
#endif
}

double hmass(Ptcl_num p) const 
{
#if __CUDA_ARCH__ && PEPPER_CUDA_FOUND
  return D_MASSES[std::abs(p)];
#else
  return H_MASSES[std::abs(p)];
#endif
}

KOKKOS_INLINE_FUNCTION double width(Ptcl_num p) const 
{
#if __CUDA_ARCH__ && PEPPER_CUDA_FOUND
  return D_WIDTHS[std::abs(p)];
#else
  return WIDTHS[std::abs(p)];
#endif
}

double hwidth(Ptcl_num p) const 
{
#if __CUDA_ARCH__ && PEPPER_CUDA_FOUND
  return D_WIDTHS[std::abs(p)];
#else
  return H_WIDTHS[std::abs(p)];
#endif
}

KOKKOS_INLINE_FUNCTION double charge(Ptcl_num p) const
{
#if __CUDA_ARCH__ && PEPPER_CUDA_FOUND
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

double hcharge(Ptcl_num p) const
{
#if __CUDA_ARCH__ && PEPPER_CUDA_FOUND
  if (p < 0)
    return -D_CHARGES[-p];
  else
    return D_CHARGES[p];
#else
  if (p < 0)
    return -H_CHARGES[-p];
  else
    return H_CHARGES[p];
#endif
}

};



#if PEPPER_CUDA_FOUND
extern __constant__ double D_MASSES[LAST_PTCL + 1];
extern __constant__ double D_WIDTHS[LAST_PTCL + 1];
extern __constant__ double D_CHARGES[LAST_PTCL + 1];
#endif

// Query particle properties
bool is_antiparticle(Ptcl_num) noexcept;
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
KOKKOS_INLINE_FUNCTION bool is_fermion(Ptcl_num p) noexcept
{
  return (is_lepton(p) || is_quark(p));
}
KOKKOS_INLINE_FUNCTION bool is_boson(Ptcl_num p) noexcept
{
  return (p == GLUON || p == PHOTON || p == Z);
}
KOKKOS_INLINE_FUNCTION bool is_neutral_gauge_boson(Ptcl_num p) noexcept
{
  return (p == PHOTON || p == Z);
}
bool is_colour_charged(Ptcl_num) noexcept;
double n_colour_states(Ptcl_num) noexcept;
double spin(Ptcl_num) noexcept;


// Transform particles
Ptcl_num antiparticle(Ptcl_num) noexcept;
int pdf_id(Ptcl_num) noexcept;

// Translate between particle numbers and string representations
Ptcl_num particle_from_string(const std::string&);
std::string string_from_particle(Ptcl_num);

void push_particle_properties_to_device();

#endif
