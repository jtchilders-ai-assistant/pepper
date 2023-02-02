#ifndef PEPPER_DYCK_GENERATOR_H
#define PEPPER_DYCK_GENERATOR_H

#include "math.h"
#include "flavour_process.h"
#include <vector>

class Melia_dyck_generator {

public:
  Melia_dyck_generator(const Flavour_process&);
  // Generate all dyck words given the number of quarks and quark pairs in the
  // process.
  std::vector<std::vector<int>> generate();

  // Generate the canonical base dyck word and its corresponding flavoured version.
  std::vector<int> base() const;
  std::vector<Ptcl_num> flavoured_base() const;

  // Calculate the permutation to get from the process to the base dyck word.
  // Since the latter is only concerned with QCD particle content, it might be
  // shorter. Therefore, -1 is used to denote (non-QCD) particles that are
  // permuted nowhere (i.e. do not occur in the base dyck word).
  std::vector<int> proc_to_base_perm() const;

  // Calculate the permutation to get from the base dyck word to the given "to"
  // dyck word.
  std::vector<int> from_base_perm(std::vector<int> to);

private:
  void fill_base_to_proc_perm();
  Flavour_process proc;
  std::vector<int> base_to_proc_perm;
};

#endif
