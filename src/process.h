#ifndef PROCESS_H
#define PROCESS_H

#include <map>
#include <string>
#include <vector>

// Translate between particle string and integer representations.
int ptcl_atoi(const std::string&);
std::string ptcl_itoa(int);

class Process {

public:
  Process(const std::string& proc_str);
  int n_ptcl() const { return n; };
  int n_perm() const; // the number of *all* Melia permutations
  std::string uid() const;

private:
  std::map<int, int> n_flavour_pairs() const;
  int particle_all_outgoing(int i) const;
  std::string particle_name(int i) const { return ptcl_itoa(particles[i]); }
  int n {0};
  int n_gluons {0};
  int n_quarkpairs {0};
  std::vector<int> particles;
};

#endif
