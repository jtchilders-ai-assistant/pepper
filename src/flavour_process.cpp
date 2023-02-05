#include "flavour_process.h"
#include "helicity_configurations.h"
#include "math.h"
#include "print.h"
#include "settings.h"
#include "utilities.h"
#include <iterator>
#include <sstream>
#include <vector>

// TODO: remove or re-integrate this dead code
#if 0
Flavour_process::Flavour_process(const Settings& s, const SM_parameters& sm)
    : g_s {sm.qcd.g()}, g_em {sm.ew.g()}
{
  parse_proc_string(s.process);

  // Validate settings for the constructed process, potentially modifying them
  // to make sense. This is the reason we pass s as an in-out parameter.
  if (_n_lepton_pairs > 0 && sm.ew.z_enabled &&
      (s.helicity_settings.summing_options &
       Helicity_summing_option::parity_symmetric)) {
    ERROR("Parity symmetric helicity summation (`-Sp` or "
          "`--helicity-summing parity_symmetric`) can not be used for "
          "processes that involve EW interactions such as \"",
          s.process, "\".");
  }
}
#endif

Flavour_process::Flavour_process(const std::string& proc_str,
                                 const SM_parameters& sm)
    : g_s {sm.qcd.g()},
      g_em {sm.ew.g()}
{
  parse_proc_string(proc_str);
}

void Flavour_process::add_flavor_channel(std::string proc_str)
{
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
  _n_channels += 1;
}

void Flavour_process::parse_proc_string(std::string proc_str)
{
  _n_channels = 0;
  add_flavor_channel(proc_str);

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

  // // TODO: generalise this hard-coded process mapping
  // if (particles == std::vector<Ptcl_num>{DOWN_QUARK, UP_QUARK, DOWN_QUARK, UP_QUARK}) {
  //   particles = std::vector<Ptcl_num>{
  //     DOWN_QUARK,    UP_QUARK,      DOWN_QUARK,    UP_QUARK,
  //     DOWN_QUARK,    STRANGE_QUARK, DOWN_QUARK,    STRANGE_QUARK,
  //     DOWN_QUARK,    CHARM_QUARK,   DOWN_QUARK,    CHARM_QUARK,
  //     DOWN_QUARK,    BOTTOM_QUARK,  DOWN_QUARK,    BOTTOM_QUARK,
  //     UP_QUARK,      STRANGE_QUARK, UP_QUARK,      STRANGE_QUARK,
  //     UP_QUARK,      CHARM_QUARK,   UP_QUARK,      CHARM_QUARK,
  //     UP_QUARK,      BOTTOM_QUARK,  UP_QUARK,      BOTTOM_QUARK,
  //     STRANGE_QUARK, CHARM_QUARK,   STRANGE_QUARK, CHARM_QUARK,
  //     STRANGE_QUARK, BOTTOM_QUARK,  STRANGE_QUARK, BOTTOM_QUARK,
  //     CHARM_QUARK,   BOTTOM_QUARK,  CHARM_QUARK,   BOTTOM_QUARK
  //   };
  // }

  // _n_channels = particles.size() / n;
}

Ptcl_num Flavour_process::particle_all_outgoing(int i) const
{
  if (i < 2)
    return antiparticle(particles[i]);
  else
    return particles[i];
}

std::map<Ptcl_num, int> Flavour_process::quark_pair_counts() const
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

std::string Flavour_process::qcd_only_uid() const
{
  std::string id = "2_" + std::to_string(n_qcd() - 2);
  for (int i {0}; i < n; ++i) {
    if (is_colour_charged(particles[i]))
      id += "__" + particle_name(i);
  }
  return id;
}

std::string Flavour_process::uid() const
{
  std::string id = "2_" + std::to_string(n - 2);
  for (int i {0}; i < n; ++i) {
    id += "__" + particle_name(i);
  }
  return id;
}

double Flavour_process::averaging_factor(const Helicity_settings& hel_settings) const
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

double Flavour_process::coupling_factor() const
{
  double fac {std::pow(g_s, 2 * (n - 2 * _n_lepton_pairs) - 4)};
  fac *= std::pow(g_em, 4 * _n_lepton_pairs);
  return fac;
}

double Flavour_process::final_state_symmetry_factor() const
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

  // TODO: Hack incomig; need to clear up how to do this properly
  // addint the initial state symm-factor
  if(particles[0] != particles[1])
    fac /= 2;
  return 1.0 / fac;
}
