#ifndef BG2_RECURSION_H
#define BG2_RECURSION_H

#include "math.h"
#include "print.h"
#include "sm.h"
#include <chrono>
#include <memory>

class Event_data;
class Permutations;
class Helicity_configurations;
struct SM_parameters;

namespace detail {
  struct BG_recursion_data {
    int n;
    C stripped_g_ew_right;
    C stripped_g_ew_left_1;
    C stripped_g_ew_left_2;
  };
}

class BG_recursion {
public:
  BG_recursion(int n_ptcl, const SM_parameters&);
  ~BG_recursion();
  void prepare(Event_data&, const Helicity_configurations&,
               const Permutations&, int perm_idx) const;
  // Reset all currents to zero and mark them for re-calculation.
  void reset_internal_currents(Event_data&);
  // Reset and mark only those currents that are affected by changing the
  // QED/EW propagator that attached the leptons to the QCD amplitude.
  void reset_internal_currents_for_qed_dependants(Event_data&);
  void reset_internal_particle_information(Event_data&);
  void perform(Event_data&) const;
  void reset_matrix_elements(Event_data&, const Helicity_configurations&,
                             int qcd_perm_idx) const;
  void update_matrix_elements(Event_data&, const Helicity_configurations&,
                              const Permutations&, int qcd_perm_idx) const;
  void set_active_neutral_gauge_boson(Ptcl_num p)
  {
    active_neutral_gauge_boson = p;
  }

private:

  void evaluate_propagator(Event_data& evt, int i) const;
  void evaluate_massless_boson_propagator(Event_data& evt, int i) const;
  void evaluate_massive_boson_propagator(Event_data& evt, int i, const C& complex_mass2) const;
  void evaluate_massless_quark_propagator(Event_data& evt, int i, Ptcl_num p) const;
  void evaluate_massive_quark_propagator(Event_data& evt, int i, Ptcl_num p, const C& complex_mass2) const;

  void evaluate_3_vertex(Event_data& evt, int i1, int i2, int i3) const;

  void evaluate_ggg_vertex(Event_data& evt, int i1, int i2, int i3) const;

  void evaluate_fvf_vertex(Event_data& evt, int i1, int i2, int i3, Ptcl_num p1, Ptcl_num p2) const;
  void evaluate_massless_qgq_vertex(Event_data& evt, int i1, int i2, int i3, Ptcl_num p, const C& cpl) const;
  void evaluate_massive_qgq_vertex(Event_data& evt, int i1, int i2, int i3, Ptcl_num p, const C& cpl) const;
  void evaluate_fzf_vertex(Event_data& evt, int i1, int i2, int i3, Ptcl_num p) const;

  void evaluate_ffv_vertex(Event_data& evt, int i1, int i2, int i3, Ptcl_num p) const;
  void evaluate_massless_ffv_vertex(Event_data& evt, int i1, int i2, int i3, Ptcl_num p3) const;
  void evaluate_massive_ffv_vertex(Event_data& evt, int i1, int i2, int i3, Ptcl_num p3) const;
  void evaluate_ffz_vertex(Event_data& evt, int i1, int i2, int i3) const;

  void evaluate_4_vertex(Event_data& evt, int i1, int i2, int i3, int i4) const;

  detail::BG_recursion_data h;
  detail::BG_recursion_data* d;

  // The neutral gauge boson used to combine lepton-antilepton pairs.
  Ptcl_num active_neutral_gauge_boson {PHOTON};

  // These are used to restrict the currents that have to be re-calculated in
  // the recursion. Everything else is read-only.
  int min_row {0};
  int min_column {0};

  mutable std::chrono::microseconds prepare_duration {0};
  mutable std::chrono::microseconds reset_internal_currents_duration {0};
  mutable std::chrono::microseconds reset_internal_particle_information_duration {0};
  mutable std::chrono::microseconds perform_duration {0};
  mutable std::chrono::microseconds reset_me_duration {0};
  mutable std::chrono::microseconds update_me_duration {0};
};

CUDA_CALLABLE inline int index(int k, int l, int n)
{
  const int m = l - k + 1;
  return n * (m - 1) + k - (m * (m - 1)) / 2;
  // Alternate form (with double--int-conversions and double division, and
  // therefore not very efficient):
  // return (m-1)*(h.n-m/2.) + k;
}

CUDA_CALLABLE inline int row(int k, int n)
{
  return (n - 1) - k - 1;
}

CUDA_CALLABLE inline int column(int m, int k)
{
  return k + m;
}

CUDA_CALLABLE inline bool is_readonly(int m, int k, int n, int min_row,
                                      int min_column)
{
  return ((min_row != 0 && row(k, n) < min_row) ||
          (min_column != 0 && column(m, k) < min_column));
}

#endif
