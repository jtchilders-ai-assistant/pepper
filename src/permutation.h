#ifndef PERMUTATION_H
#define PERMUTATION_H

#include <vector>

class Process;

class Permutations {

public:
  Permutations(const Process&);
  int get(int perm_idx, int inner_idx) const
  {
    return permutations[perm_size * perm_idx + inner_idx];
  }
  const std::vector<int>& get() const { return permutations; }

private:
  int perm_size {0};
  std::vector<int> permutations;
  std::vector<double> signs;
};

std::vector<int> base_dyck(const Process&,
                           const std::vector<int>& perm_from_base_dyck);
std::vector<int> flavour_base_dyck(const Process&,
                                   const std::vector<int>& perm_from_base_dyck);
std::vector<int> permutation_from_base_dyck(const Process&);

std::vector<std::vector<int>> generate_dyck_arrays(int n_gluons,
                                                   int n_quark_pairs);
int next_dyck_word(int word);
std::vector<int> fill_bits(int n, int word);

std::vector<int> get_permutation(const std::vector<int>& from,
                                 const std::vector<int>& to);

std::vector<int> revert_permutation(const std::vector<int>&);

std::vector<int> concatenate_permutations(const std::vector<int>&,
                                          const std::vector<int>&,
                                          const std::vector<int>&);

#endif
