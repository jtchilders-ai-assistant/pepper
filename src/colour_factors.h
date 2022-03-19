#ifndef COLOUR_FACTORS_H
#define COLOUR_FACTORS_H

#include <vector>

struct Settings;
class Process;

class Colour_factors {

public:
  Colour_factors(const Process& proc, const Settings& settings);
  double operator[](int i) const { return factors[i]; }
  double& operator[](int i) { return factors[i]; }

private:
  std::vector<double> factors;
};

#endif
