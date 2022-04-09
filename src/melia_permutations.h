#ifndef PERMUTATION_H
#define PERMUTATION_H

#include <vector>

class Process;

class Melia_permutations {

public:
  Melia_permutations(const Process&);
  int get(int perm_idx, int inner_idx) const
  {
    return permutations[perm_size * perm_idx + inner_idx];
  }
  int get_final() const
  {
    // With our conventions, the index of the "final" current is not affected
    // by permutations.
    return get(0, 0);
  }
  double sign(int perm_idx) const { return signs[perm_idx]; }
  const std::vector<int>& get() const { return permutations; }
  int n() const { return n_perm; }

private:
  int n_perm {0};
  int perm_size {0};
  std::vector<int> permutations;
  std::vector<double> signs;
};

std::vector<int> flavour_base_dyck(const Process&,
                                   const std::vector<int>& perm_from_base_dyck);

#endif
