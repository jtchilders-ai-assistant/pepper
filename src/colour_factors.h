#ifndef COLOUR_FACTORS_H
#define COLOUR_FACTORS_H

#include <string>
#include <vector>

struct Settings;

class Colour_factors {

public:
  Colour_factors(const std::string& qcd_only_proc_uid, int n_perm,
                 const Settings&);
  double operator[](int i) const { return factors[i]; }
  double& operator[](int i) { return factors[i]; }

private:
  std::vector<double> factors;
};

#endif
