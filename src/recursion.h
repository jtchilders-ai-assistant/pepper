#ifndef RECURSION_H
#define RECURSION_H

#include "math.h"
#include "sm.h"

class Event_data;
class Permutations;
class Helicity_configurations;

class BG_recursion {
public:
  BG_recursion(int n_ptcl) : n {n_ptcl} {}
  void prepare(Event_data&, const Helicity_configurations&,
               const Permutations&, int perm_idx) const;
  void perform(Event_data&) const;
  void reset_matrix_elements(Event_data&, const Helicity_configurations&,
                             int qcd_perm_idx) const;
  void update_matrix_elements(Event_data&, const Helicity_configurations&,
                              const Permutations&, int qcd_perm_idx) const;

private:
  int index(int k, int l) const
  {
    const int m = l - k + 1;
    return n * (m - 1) + k - (m * (m - 1)) / 2;
    // Alternate form (with double--int-conversions and double division, and
    // therefore not very efficient):
    // return (m-1)*(n-m/2.) + k;
  }

  void evaluate_propagator(Event_data& evt, int i) const;
  void evaluate_boson_propagator(Event_data& evt, int i) const;
  void evaluate_massless_quark_propagator(Event_data& evt, int i, Ptcl_num p) const;
  void evaluate_massive_quark_propagator(Event_data& evt, int i, Ptcl_num p, double m) const;

  void evaluate_3_vertex(Event_data& evt, int i1, int i2, int i3) const;

  void evaluate_ggg_vertex(Event_data& evt, int i1, int i2, int i3) const;

  void evaluate_qgq_vertex(Event_data& evt, int i1, int i2, int i3, Ptcl_num p1, Ptcl_num p2) const;
  void evaluate_massless_qgq_vertex(Event_data& evt, int i1, int i2, int i3, Ptcl_num p, const C& sign) const;
  void evaluate_massive_qgq_vertex(Event_data& evt, int i1, int i2, int i3, Ptcl_num p, const C& sign) const;

  void evaluate_qqg_vertex(Event_data& evt, int i1, int i2, int i3, Ptcl_num p) const;
  void evaluate_massless_qqg_vertex(Event_data& evt, int i1, int i2, int i3, Ptcl_num p3) const;
  void evaluate_massive_qqg_vertex(Event_data& evt, int i1, int i2, int i3, Ptcl_num p3) const;

  void evaluate_4_vertex(Event_data& evt, int i1, int i2, int i3, int i4) const;

  int n;
};


#endif
