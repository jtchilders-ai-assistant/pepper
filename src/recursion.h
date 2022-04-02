#ifndef RECURSION_H
#define RECURSION_H

class Event_data;
class Melia_permutations;
class Helicity_configurations;

class BG_recursion {
public:
  BG_recursion(int n_ptcl) : n {n_ptcl} {}
  void prepare(Event_data&, const Helicity_configurations&,
               const Melia_permutations&, int perm_idx) const;
  void perform(Event_data&) const;
  void fill_matrix_elements(Event_data&, const Helicity_configurations&,
                            const Melia_permutations&, int perm_idx) const;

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
  void evaluate_3_vertex(Event_data& evt, int i1, int i2, int i3) const;
  void evaluate_4_vertex(Event_data& evt, int i1, int i2, int i3, int i4) const;
  int n;
};


#endif
