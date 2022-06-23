#include "melia_permutations.h"
#include "math.h"
#include "melia_dyck_generator.h"
#include "melia_dyck_permutator.h"
#include "print.h"
#include "process.h"
#include "sm.h"
#include <numeric>
#include <stack>

Melia_permutations::Melia_permutations(const Process& proc)
    : perm_size {proc.n_qcd()}
{
  Melia_dyck_generator dyck_gen {proc};
  std::vector<std::vector<int>> dyck_arrays = dyck_gen.generate();

  int symm_fac = 1;
  for (auto kv : proc.quark_pair_counts())
    symm_fac *= factorial(kv.second);
  n_perm =
      factorial(perm_size - 2) / factorial(proc.n_quark_pairs()) * symm_fac;

  permutations.resize(n_perm * dyck_arrays[0].size());
  signs.resize(n_perm);

  auto base_dyck = dyck_gen.base();
  auto flavoured_base_dyck = dyck_gen.flavoured_base();
  auto proc_to_base_perm = dyck_gen.proc_to_base_perm();

  int j {0}, k {0};
  for (const auto& dyck_array : dyck_arrays) {
    auto base_to_current_dyck_perm = dyck_gen.from_base_perm(dyck_array);
    // Permute flavoured dyck word accordingly
    std::vector<Ptcl_num> flavour_dyck_array(perm_size, -1);
    for (int i {0}; i < perm_size; ++i) {
      flavour_dyck_array[base_to_current_dyck_perm[i]] = flavoured_base_dyck[i];
    }
    // Iterate over permutations within each dyck word.
    Melia_dyck_permutator dyck_permutator {perm_size, proc.n_quark_pairs(),
                                           dyck_array, flavour_dyck_array};
    do {
      auto quark_pair_and_gluon_perm = dyck_permutator.current();
      auto permuted_indizes =
          concat_perms(proc_to_base_perm, base_to_current_dyck_perm,
                       quark_pair_and_gluon_perm);
      for (int i {0}; i < perm_size; ++i, ++j) {
        permutations[j] = permuted_indizes[i];
      }

      // Calculate sign for permutation beginning at base dyck word
      std::vector<int> combined(perm_size, -1);
      for (int i(0); i < perm_size; ++i) {
        combined[quark_pair_and_gluon_perm[base_to_current_dyck_perm[i]]] = i;
      }
      int nswaps = 0;
      while (true) {
        int rswaps = 0;
        int tswaps = 0;
        for (int id(0); id < perm_size - 1; ++id) {
          if (combined[id] > combined[id + 1]) {
            std::swap(combined[id], combined[id + 1]);
            tswaps++;
            if (base_dyck[combined[id]] != GLUON &&
                base_dyck[combined[id + 1]] != GLUON)
              rswaps++; // only add sign for spinor swap
          }
        }
        if (tswaps == 0)
          break;
        else
          nswaps += rswaps;
      }
      signs[k++] = (1 - 2 * (nswaps % 2));
    } while (dyck_permutator.advance());
  } // end permutation loop
}
