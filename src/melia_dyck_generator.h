#ifndef DYCK_GENERATOR_H
#define DYCK_GENERATOR_H

#include "math.h"
#include "process.h"
#include <vector>

class Melia_dyck_generator {

public:
  Melia_dyck_generator(const Process&);
  // Generate all dyck words given the number of quarks and quark pairs in the
  // process.
  std::vector<std::vector<int>> generate();

  // Generate the canonical base dyck word and its corresponding flavoured version.
  std::vector<int> base() const;
  std::vector<Ptcl_num> flavoured_base() const;

  std::vector<int> proc_to_base_perm() const
  {
    return revert_perm(base_to_proc_perm);
  }

  // Calculate the permutation to get from the base dyck word to the given "to"
  // dyck word.
  std::vector<int> from_base_perm(std::vector<int> to);

private:
  void fill_base_to_proc_perm();
  Process proc;
  std::vector<int> base_to_proc_perm;
};

#endif
