#ifndef PROCESS_H
#define PROCESS_H

#include <map>
#include <string>
#include <vector>

struct Helicity_settings;

// Translate between particle string and integer representations.
int ptcl_atoi(const std::string&);
std::string ptcl_itoa(int);

class Process {

public:
  Process(const std::string& proc_str);
  int operator[](int i) const { return particles[i]; }
  int particle_all_outgoing(int i) const;
  int n_ptcl() const { return n; };
  int n_gluons() const { return _n_gluons; };
  int n_quark_pairs() const { return _n_quark_pairs; };
  std::map<int, int> n_flavour_pairs() const;
  std::vector<double> masses() const;
  std::string uid() const;
  double averaging_factor(const Helicity_settings&) const;
  double coupling_factor() const;
  double final_state_symmetry_factor() const;

private:
  std::string particle_name(int i) const { return ptcl_itoa(particles[i]); }
  int n {0};
  int _n_gluons {0};
  int _n_quark_pairs {0};
  std::vector<int> particles;
};

#endif
