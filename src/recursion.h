#ifndef RECURSION_H
#define RECURSION_H

#include "math.h"
#include "print.h"
#include "sm.h"
#include <chrono>

class Event_data;
class Permutations;
class Helicity_configurations;

class BG_recursion {
public:
  BG_recursion(int n_ptcl, const SM_parameters& sm)
      : n {n_ptcl}, stripped_g_ew_right {sm.ew.g_right() / sm.ew.g()},
        stripped_g_ew_left_1 {sm.ew.g_left_1() / sm.ew.g()},
        stripped_g_ew_left_2 {sm.ew.g_left_2() / sm.ew.g()}
  {
  }
  ~BG_recursion()
  {
    VERBOSE("Prepare duration: ", prepare_duration.count() * 1e-6, " s");
    VERBOSE("Reset internal currents duration: ", reset_internal_currents_duration.count() * 1e-6, " s");
    VERBOSE("Reset internal particle information duration: ", reset_internal_particle_information_duration.count() * 1e-6, " s");
    VERBOSE("Perform duration: ", perform_duration.count() * 1e-6, " s");
    VERBOSE("Reset ME duration: ", reset_me_duration.count() * 1e-6, " s");
    VERBOSE("Update ME duration: ", update_me_duration.count() * 1e-6, " s");
  }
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
  int index(int k, int l) const
  {
    const int m = l - k + 1;
    return n * (m - 1) + k - (m * (m - 1)) / 2;
    // Alternate form (with double--int-conversions and double division, and
    // therefore not very efficient):
    // return (m-1)*(n-m/2.) + k;
  }
  int row(int k) const
  {
    return (n - 1) - k - 1;
  }
  int column(int m, int k) const
  {
    return k + m;
  }
  bool is_readonly(int m, int k) const
  {
    return ((min_row != 0 && row(k) < min_row) ||
            (min_column != 0 && column(m, k) < min_column));
  }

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

  int n;

  // The neutral gauge boson used to combine lepton-antilepton pairs.
  Ptcl_num active_neutral_gauge_boson {PHOTON};

  C stripped_g_ew_right;
  C stripped_g_ew_left_1;
  C stripped_g_ew_left_2;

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

#endif
