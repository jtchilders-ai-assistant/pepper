#ifndef src_sm_H
#define src_sm_H

#include <string>
#include <vector>

// General QCD parameters
constexpr inline int QCD_NC {3};
constexpr inline double QCD_ALPHA_MZ {0.118};

// General QED parameters
constexpr inline double QED_ALPHA_MZ {1.0 / 128.802};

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

// Mark largest particle identifier, such that it can be used to size
// arrays/vectors.
constexpr inline Ptcl_num LAST_PTCL {PHOTON};

namespace detail {
std::vector<double> make_masses();
std::vector<double> make_widths();
std::vector<double> make_charges();
}

const inline std::vector<double> MASSES  {detail::make_masses()};
const inline std::vector<double> WIDTHS  {detail::make_widths()};
const inline std::vector<double> CHARGES {detail::make_charges()};

// Query particle properties
bool is_antiparticle(Ptcl_num) noexcept;
bool is_quark(Ptcl_num) noexcept;
bool is_lepton(Ptcl_num) noexcept;
bool is_boson(Ptcl_num) noexcept;
bool is_charged(Ptcl_num) noexcept;
double charge(Ptcl_num) noexcept;
bool is_colour_charged(Ptcl_num) noexcept;
double n_colour_states(Ptcl_num) noexcept;

// Transform particles
Ptcl_num antiparticle(Ptcl_num) noexcept;

// Translate between particle numbers and string representations
Ptcl_num particle_from_string(const std::string&);
std::string string_from_particle(Ptcl_num);

#endif
