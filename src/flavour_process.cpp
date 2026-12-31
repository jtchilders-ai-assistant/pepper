// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "flavour_process.h"

#include "pepper/config.h"

#include "flavour_process_spec.h"
#include "helicity_configurations.h"
#include "math.h"
#include "print.h"
#include <cassert>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <vector>

using Pepper::Helicity_treatment;

Flavour_process::Flavour_process(const Flavour_process_spec& spec)
    : main_spec {spec}
{
  add_flavour_channel(main_spec);
  init_default_selection_weights();
}

void Flavour_process::add_flavour_channel(const Flavour_process_spec& spec)
{
  const bool same_multiplicity {spec.n() == main_spec.n()};
  particles.insert(particles.end(), spec.particles().cbegin(),
                   spec.particles().cend());
  _n_channels += 1;
  if (!same_multiplicity ||
      !is_relabelling_or_conjugation_of_base(_n_channels - 1)) {
    // remove the rejected channel again
    particles.resize(particles.size() - spec.particles().size());
    _n_channels -= 1;
    throw std::invalid_argument {
        "the flavour channel " + spec.uid() + " is not a consistent " +
        "relabelling of the quark flavours (and lepton generations) of its " +
        "base process " + main_spec.uid() + ", optionally with all quarks " +
        "conjugated (pure QCD only)"};
  }
}

bool Flavour_process::is_charge_conjugated(int channel) const
{
  // the first quark suffices, add_flavour_channel ensures that all agree
  for (int p {0}; p < n_ptcl(); ++p)
    if (is_quark(unmapped_ptcl(0, p)))
      return unmapped_ptcl(0, p) * unmapped_ptcl(channel, p) < 0;
  return false;
}

namespace {

int lepton_generation(Ptcl_num lepton) { return (std::abs(lepton) - 11) / 2; }

// Adds base -> image to the map; false if base already has another image, or
// if image already belongs to another base (the relabelling must be one-to-one).
bool add_consistent_image(std::map<int, int>& images, int base, int image)
{
  const auto existing {images.find(base)};
  if (existing != images.end())
    return existing->second == image;
  for (const auto& [other_base, other_image] : images)
    if (other_image == image)
      return false;
  images[base] = image;
  return true;
}

} // namespace

bool Flavour_process::is_relabelling_or_conjugation_of_base(int channel) const
{
  // Allowed: a consistent relabelling of quark flavours and lepton generations,
  // optionally with all quarks conjugated (pure QCD only).
  const bool conjugated {is_charge_conjugated(channel)};
  const bool is_pure_qcd {n_qcd() == n_ptcl()};
  if (conjugated && !is_pure_qcd)
    return false;
  std::map<int, int> quark_images;
  std::map<int, int> lepton_generation_images;
  for (int p {0}; p < n_ptcl(); ++p) {
    const Ptcl_num base_ptcl {unmapped_ptcl(0, p)};
    const Ptcl_num ptcl {unmapped_ptcl(channel, p)};
    if (is_quark(base_ptcl)) {
      if (!is_quark(ptcl) || (base_ptcl * ptcl < 0) != conjugated)
        return false;
      if (!add_consistent_image(quark_images, std::abs(base_ptcl), std::abs(ptcl)))
        return false;
    }
    else if (is_lepton(base_ptcl)) {
      const bool same_kind {is_lepton(ptcl) && base_ptcl * ptcl > 0 &&
                            is_neutrino(base_ptcl) == is_neutrino(ptcl)};
      if (!same_kind || !add_consistent_image(lepton_generation_images,
                                              lepton_generation(base_ptcl),
                                              lepton_generation(ptcl)))
        return false;
    }
    else if (ptcl != base_ptcl) {
      return false;
    }
  }
  return true;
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
    for (int i {0}; i < n_ptcl() - 2; ++i)
      helicity_factor *= 2.0;
  }

  return colour_factor * helicity_factor;
}

double Flavour_process::coupling_factor(double g_s, double g_em) const
{
  double fac {std::pow(g_s, (2 * (n_ptcl() - 2 * n_lepton_pairs())) - 4)};
  fac *= std::pow(g_em, 4 * (n_lepton_pairs()));
  return fac;
}

double Flavour_process::initial_state_symmetry_factor() const
{
  if (particles[0] == particles[1])
    return 1.0;
  else
    return 2.0;
}

double Flavour_process::final_state_symmetry_factor() const
{
  std::map<Ptcl_num, int> multiplicities;
  for (int i {2}; i < n_ptcl(); ++i) {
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

void Flavour_process::init_default_selection_weights()
{
  int n_hels {1};
  for (int i {0}; i < n_ptcl(); i++) {
    n_hels *= 2;
  }
  init_default_selection_weights(n_hels);
}

void Flavour_process::init_default_selection_weights(int n_hels)
{
  _hel_selection_weights.resize(n_hels);
  std::fill(_hel_selection_weights.begin(),
            _hel_selection_weights.end(), 1.0 / n_hels);
}

void Flavour_process::set_selection_weights_from_variances()
{
  const size_t n_active_hels {per_helicity_results.size()};
  assert(_hel_selection_weights.size() == n_active_hels);

#if MPI_FOUND
  auto unsummed_per_helicity_results = per_helicity_results;
  for (size_t i {0}; i < n_active_hels; ++i) {
    per_helicity_results[i].all_mpi_sum();
  }
#endif

  // Check if every helicity weight has been reached; if not, skip the
  // optimisation and wait for more points.
  for (size_t i {0}; i < n_active_hels; ++i) {
    if (per_helicity_results[i].n_nonzero == 0) {
#if MPI_FOUND
      // reset results to the ones obtained on this rank only,
      // such that subsequent calls to all_mpi_sum() do not introduce
      // double-counting
      per_helicity_results = unsummed_per_helicity_results;
#endif
      return;
    }
  }

  // compute the updates
  double sum {0};
  for (size_t i {0}; i < n_active_hels; ++i) {
    const auto& res {per_helicity_results[i]};
    const double new_weight {std::pow(res.integrand_stddev(), 2.0 / 3.0)};
    assert(std::isfinite(new_weight));
    _hel_selection_weights[i] = new_weight;
    per_helicity_results[i].clear();
    sum += new_weight;
  }

  // make another pass to stabilise the optimisation
  double sum_v2 {0};
  for (size_t i {0}; i < n_active_hels; ++i) {
    const double new_weight {_hel_selection_weights[i] / sum};

    // Proposed method to stabilise weight updates even further; if we find
    // significant spikes in the integration, we might want to reinsert the
    // following:
    //
    //   new_weight = pow((1-new_weight) / std::log(1./new_weight), beta);
    //
    // Here, beta is a tunable parameter, e.g. beta = 1. Otherwise, we can use
    // the simple method below.

    _hel_selection_weights[i] = new_weight;
    sum_v2 += _hel_selection_weights[i];
  }

  // normalise again
  for (size_t i {0}; i < n_active_hels; ++i)
    _hel_selection_weights[i] /= sum_v2;
}
