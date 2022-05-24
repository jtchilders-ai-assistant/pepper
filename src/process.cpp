#include "process.h"
#include "helicity_configurations.h"
#include "math.h"
#include "print.h"
#include "sm.h"
#include "utilities.h"
#include <iostream>
#include <sstream>
#include <vector>

Process::Process(const std::string& _proc_str)
{
  auto proc_str = _proc_str;

  // The user can use double underscores instead of an arrow.
  replace_all(proc_str, "__", " -> ");

  // The user can use underscores or whitespace between tokens.
  replace_all(proc_str, "_", " ");

  // Extract tokens from the process string.
  std::istringstream process_iss {proc_str};
  std::vector<std::string> proc_tokens {
      std::istream_iterator<std::string> {process_iss},
      std::istream_iterator<std::string> {}};
  proc_tokens.erase(std::find(proc_tokens.begin(), proc_tokens.end(), "->"));

  // Translate into particle IDs.
  std::transform(proc_tokens.begin(), proc_tokens.end(),
                 std::back_inserter(particles),
                 [](const std::string& s) -> int { return ptcl_atoi(s); });
  n = particles.size();
  for (int i {0}; i < n; ++i) {
    if (particles[i] == 0) {
      _n_gluons++;
    }
    else if (particle_all_outgoing(i) > 0) {
      _n_quark_pairs++;
    }
  }
}

int Process::particle_all_outgoing(int i) const
{
  return ((i < 2) ? -1 : 1) * particles[i];
}

std::map<int, int> Process::n_flavour_pairs() const
{
  std::map<int, int> flav_pairs;
  for (int i {0}; i < n; ++i) {
    const int ptcl {particle_all_outgoing(i)};
    if (ptcl > 0) {
      flav_pairs[ptcl]++;
    }
  }
  return flav_pairs;
}

std::vector<double> Process::masses() const
{
  std::vector<double> masses(n, 0.0);
  for (int i {0}; i < n; ++i) {
    masses[i] = MASSES[std::abs(particles[i])];
  }
  return masses;
}

std::string Process::uid() const
{
  std::string id = "2_" + std::to_string(n - 2) + "__";
  for (int i {0}; i < n - 1; ++i) {
    id += particle_name(i) + "__";
  }
  id += particle_name(n - 1);
  return id;
}

double Process::averaging_factor(const Helicity_settings& hel_settings) const
{
  double n_colours {1.0};
  for (int i {0}; i < 2; ++i) {
    switch (particles[i]) {
    case 0:
      n_colours *= QCD_NC * QCD_NC - 1.;
      break;
    default:
      n_colours *= QCD_NC;
    }
  }
  const double colour_factor {1.0 / n_colours};

  double helicity_factor {1.0};
  if (hel_settings.treatment != Helicity_treatment::sampled) {
    double n_helicities {1.0};
    for (int i {0}; i < 2; ++i) {
      n_helicities *= 2.0;
    }
    helicity_factor = 1.0 / n_helicities;
  }
  else {
    for (int i {0}; i < n - 2; ++i)
      helicity_factor *= 2.0;
  }

  return colour_factor * helicity_factor;
}

double Process::coupling_factor() const
{
  return std::pow(sqrt(4.0 * M_PI * QCD_ALPHAS_MZ), 2 * n - 4);
}

double Process::final_state_symmetry_factor() const
{
  std::map<int, int> multiplicities;
  for (int i {2}; i < n; ++i) {
    int p = particles[i];
    if (!multiplicities.insert(std::make_pair(p, 1)).second)
      ++multiplicities[p];
  }
  double fac = {1.0};
  for (auto pair : multiplicities) {
    assert(pair.second > 0);
    fac *= factorial(pair.second);
  }
  return 1.0 / fac;
}

int ptcl_atoi(const std::string& s)
{
  int p;
  switch (s[0]) {
  case 'g':
    p = 0;
    break;
  case 'd':
    p = 1;
    break;
  case 'u':
    p = 2;
    break;
  case 's':
    p = 3;
    break;
  case 'c':
    p = 4;
    break;
  case 'b':
    p = 5;
    break;
  case 't':
    p = 6;
    break;
  default:
    std::cout << "Error parsing particle '" << s[0] << "'\n";
    abort();
  }
  if (s.size() > 1) {
    switch (s[1]) {
    case '*':
    case 'b':
      p = -p;
      break;
    default:
      std::cout << "Error parsing modifier '" << s[1] << "'\n";
      abort();
    }
  }
  return p;
}

std::string ptcl_itoa(int i)
{
  std::string s;
  switch (std::abs(i)) {
  case 0:
    s = "g";
    break;
  case 1:
    s = "d";
    break;
  case 2:
    s = "u";
    break;
  case 3:
    s = "s";
    break;
  case 4:
    s = "c";
    break;
  case 5:
    s = "b";
    break;
  case 6:
    s = "t";
    break;
  default:
    std::cout << "Error parsing particle integer '" << i << "'\n";
    abort();
  }
  if (i < 0) {
    s += "b";
  }
  return s;
}
