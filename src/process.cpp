#include "process.h"
#include "helicity_configurations.h"
#include "math.h"
#include "print.h"
#include "utilities.h"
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
  std::transform(
      proc_tokens.begin(), proc_tokens.end(), std::back_inserter(particles),
      [](const std::string& s) -> Ptcl_num { return particle_from_string(s); });

  // Count bosons and fermion pairs.
  n = particles.size();
  for (int i {0}; i < n; ++i) {
    Ptcl_num ptcl = particle_all_outgoing(i);
    if (ptcl == GLUON) {
      _n_gluons++;
    }
    else if (ptcl == PHOTON) {
      _n_photons++;
    }
    else if (ptcl > 0) {
      if (is_quark(ptcl)) {
        _n_quark_pairs++;
      }
      else if (is_lepton(ptcl)) {
        _n_lepton_pairs++;
      }
    }
  }
}

Ptcl_num Process::particle_all_outgoing(int i) const
{
  if (i < 2)
    return antiparticle(particles[i]);
  else
    return particles[i];
}

std::map<Ptcl_num, int> Process::quark_pair_counts() const
{
  std::map<int, int> counts;
  for (int i {0}; i < n; ++i) {
    const int ptcl {particle_all_outgoing(i)};
    if (is_quark(ptcl) && !is_antiparticle(ptcl)) {
      counts[ptcl]++;
    }
  }
  return counts;
}

std::vector<double> Process::masses() const
{
  std::vector<double> masses(n, 0.0);
  for (int i {0}; i < n; ++i) {
    masses[i] = MASSES[std::abs(particles[i])];
  }
  return masses;
}

std::string Process::qcd_only_uid() const
{
  std::string id = "2_" + std::to_string(n_qcd() - 2);
  for (int i {0}; i < n; ++i) {
    if (is_colour_charged(particles[i]))
      id += "__" + particle_name(i);
  }
  return id;
}

double Process::averaging_factor(const Helicity_settings& hel_settings) const
{
  double n_colours {1.0};
  for (int i {0}; i < 2; ++i) {
    n_colours *= n_colour_states(particles[i]);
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
  double fac {std::pow(sqrt(4.0 * M_PI * QCD_ALPHA_MZ),
                       2 * (n - 2 * _n_lepton_pairs) - 4)};
  fac *= std::pow(sqrt(4.0 * M_PI * QED_ALPHA_MZ), 4 * _n_lepton_pairs);
  return fac;
}

double Process::final_state_symmetry_factor() const
{
  std::map<Ptcl_num, int> multiplicities;
  for (int i {2}; i < n; ++i) {
    Ptcl_num p = particles[i];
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
