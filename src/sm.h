#ifndef src_sm_H
#define src_sm_H

#include <vector>

// General QCD parameters
constexpr inline int QCD_NC {3};
constexpr inline double QCD_ALPHAS_MZ {0.118};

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

// Quarks
constexpr inline int DOWN_QUARK    {1};
constexpr inline int UP_QUARK      {2};
constexpr inline int STRANGE_QUARK {3};
constexpr inline int CHARM_QUARK   {4};
constexpr inline int BOTTOM_QUARK  {5};
constexpr inline int TOP_QUARK     {6};

// Leptons
constexpr inline int ELECTRON      {11};

// Gauge and Higgs bosons
constexpr inline int GLUON         {21};
constexpr inline int PHOTON        {22};

// Mark largest particle identifier, such that it can be used to size
// arrays/vectors.
constexpr inline int LAST_PTCL {PHOTON};

namespace detail {
std::vector<double> make_masses();
std::vector<double> make_widths();
}

const inline std::vector<double> MASSES {detail::make_masses()};
const inline std::vector<double> WIDTHS {detail::make_widths()};

#endif
