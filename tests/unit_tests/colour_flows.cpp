// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/fill_leading_colour_information.h"
#include "src/generator.h"
#include "src/flavour_process.h"
#include "src/flavour_process_spec.h"
#include "src/permutations.h"
#include "src/sm.h"

#include "phase_space_points.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Flavour_groups = std::vector<std::vector<std::string>>;

// Read a process file from the data path into its groups, the first entry of
// each group being the base process.
Flavour_groups read_process_file(const std::string& filename)
{
  std::ifstream file {settings.data_path / filename};
  DOCTEST_REQUIRE_MESSAGE(file.is_open(), "cannot open " << filename);
  Flavour_groups groups;
  int current_index {-1};
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    const size_t delim_pos {line.find(',')};
    const int index {std::stoi(line.substr(0, delim_pos))};
    if (index != current_index) {
      groups.emplace_back();
      current_index = index;
    }
    groups.back().push_back(line.substr(delim_pos + 1));
  }
  return groups;
}

std::vector<Ptcl_num> channel_flavours(const Flavour_process& proc,
                                       int channel)
{
  std::vector<Ptcl_num> flavours;
  for (int p {0}; p < proc.n_ptcl(); ++p)
    flavours.push_back(proc.unmapped_ptcl(channel, p));
  return flavours;
}

std::string process_string(const std::vector<Ptcl_num>& flavours)
{
  return particles_to_process_spec_n(flavours,
                                     static_cast<int>(flavours.size()));
}

// Leading-colour mask (one entry per QCD permutation) from the leading-colour
// factor file in the data path; empty if no such file exists.
std::vector<int> leading_colour_mask(const Flavour_process& proc,
                                     int n_qcd_perm)
{
  for (const auto& uid : proc.equivalent_qcd_only_uids()) {
    std::ifstream file {settings.data_path / ("colorfactor_lc_" + uid + ".dat")};
    if (!file.is_open())
      continue;
    std::vector<int> mask;
    std::string line;
    while (static_cast<int>(mask.size()) < n_qcd_perm &&
           std::getline(file, line)) {
      line.erase(std::remove(line.begin(), line.end(), ' '), line.end());
      mask.push_back(std::stod(line.substr(0, line.find('/'))) != 0.0);
    }
    return mask;
  }
  return {};
}

struct Colour_flow {
  std::vector<int> colours;
  std::vector<int> anticolours;
  bool operator==(const Colour_flow& other) const
  {
    return colours == other.colours && anticolours == other.anticolours;
  }
};

// The flow as the event writers output it: incoming legs get colour and
// anticolour crossed (LHEF convention).
Colour_flow written_colour_flow(const Flavour_process& proc,
                                const Permutations& perms, int channel,
                                int qcd_perm_idx)
{
  Colour_flow flow {std::vector<int>(proc.n_ptcl(), 0),
                    std::vector<int>(proc.n_ptcl(), 0)};
  fill_leading_colour_flow(proc, perms, channel, qcd_perm_idx, flow.colours,
                           flow.anticolours);
  for (int p {0}; p < 2; ++p)
    std::swap(flow.colours[p], flow.anticolours[p]);
  return flow;
}

// Relabel the colour tags in order of their first appearance, such that two
// flows with the same colour connections between the legs become equal.
Colour_flow with_canonical_tags(const Colour_flow& flow)
{
  std::map<int, int> new_tag {{0, 0}};
  auto relabel = [&new_tag](int tag) {
    if (new_tag.count(tag) == 0) {
      const int next {static_cast<int>(new_tag.size())};
      new_tag[tag] = next;
    }
    return new_tag[tag];
  };
  Colour_flow canonical {flow};
  for (size_t p {0}; p < flow.colours.size(); ++p) {
    canonical.colours[p] = relabel(flow.colours[p]);
    canonical.anticolours[p] = relabel(flow.anticolours[p]);
  }
  return canonical;
}

// Check that quarks carry only a colour, antiquarks only an anticolour, gluons
// both, and that each tag connects one colour with one anticolour, where an
// incoming colour (anticolour) continues as an outgoing colour (anticolour).
bool is_valid_colour_flow(const Colour_flow& flow,
                          const std::vector<Ptcl_num>& flavours)
{
  std::map<int, int> n_colour_ends, n_anticolour_ends;
  for (size_t p {0}; p < flavours.size(); ++p) {
    const Ptcl_num flavour {flavours[p]};
    const int colour {flow.colours[p]};
    const int anticolour {flow.anticolours[p]};
    if (flavour == GLUON) {
      if (colour <= 0 || anticolour <= 0 || colour == anticolour)
        return false;
    }
    else if (is_quark(flavour)) {
      const bool is_valid_quark {flavour > 0 && colour > 0 && anticolour == 0};
      const bool is_valid_antiquark {flavour < 0 && colour == 0 && anticolour > 0};
      if (!is_valid_quark && !is_valid_antiquark)
        return false;
    }
    else if (colour != 0 || anticolour != 0) {
      return false;
    }
    const bool is_incoming {p < 2};
    if (colour != 0)
      ++(is_incoming ? n_anticolour_ends : n_colour_ends)[colour];
    if (anticolour != 0)
      ++(is_incoming ? n_colour_ends : n_anticolour_ends)[anticolour];
  }
  for (const auto& [tag, n] : n_colour_ends)
    if (n != 1 || n_anticolour_ends[tag] != 1)
      return false;
  for (const auto& [tag, n] : n_anticolour_ends)
    if (n != 1 || n_colour_ends[tag] != 1)
      return false;
  return true;
}

// Coloured legs of a QCD permutation, in their colour ordering.
std::vector<int> colour_ordering(const Flavour_process& proc,
                                 const Permutations& perms, int qcd_perm_idx)
{
  std::vector<int> ordering;
  for (int i {0}; i < perms.perm_size(); ++i) {
    const int p {perms.get_qcd(qcd_perm_idx, i)};
    if (is_colour_charged(proc[p]))
      ordering.push_back(p);
  }
  return ordering;
}

bool are_cyclically_equal(const std::vector<int>& a, std::vector<int> b)
{
  if (a.size() != b.size())
    return false;
  const auto first = std::find(b.begin(), b.end(), a.front());
  if (first == b.end())
    return false;
  std::rotate(b.begin(), first, b.end());
  return a == b;
}

enum class Mapping { relabelling, charge_conjugation, invalid };

// Classify how a channel relates to its base, leg by leg.
Mapping mapping_type(const std::vector<Ptcl_num>& base,
                     const std::vector<Ptcl_num>& channel)
{
  bool is_relabelling {true};
  bool is_conjugation {true};
  for (size_t p {0}; p < base.size(); ++p) {
    if (is_quark(base[p]) != is_quark(channel[p]) ||
        (base[p] == GLUON) != (channel[p] == GLUON))
      return Mapping::invalid;
    if (!is_quark(base[p]))
      continue;
    if ((base[p] > 0) == (channel[p] > 0))
      is_conjugation = false;
    else
      is_relabelling = false;
  }
  if (is_relabelling)
    return Mapping::relabelling;
  if (is_conjugation)
    return Mapping::charge_conjugation;
  return Mapping::invalid;
}

// The flow a channel must get by the mapping rule: the base flow by leg position,
// with colour and anticolour exchanged on every leg for a charge conjugation.
Colour_flow colour_flow_by_mapping_rule(const Flavour_process& base,
                                        const Permutations& base_perms,
                                        int qcd_perm_idx, Mapping mapping)
{
  Colour_flow flow {written_colour_flow(base, base_perms, 0, qcd_perm_idx)};
  if (mapping == Mapping::charge_conjugation)
    std::swap(flow.colours, flow.anticolours);
  return flow;
}

// Standalone permutation with the colour ordering of the base permutation,
// reversed for a charge conjugation (A(q, ...) = +-A_reversed(qbar, ...)).
int matching_standalone_permutation(const Flavour_process& base,
                                    const Permutations& base_perms,
                                    int qcd_perm_idx, Mapping mapping,
                                    const Flavour_process& standalone,
                                    const Permutations& standalone_perms)
{
  std::vector<int> ordering {colour_ordering(base, base_perms, qcd_perm_idx)};
  if (mapping == Mapping::charge_conjugation)
    std::reverse(ordering.begin(), ordering.end());
  for (int j {0}; j < standalone_perms.n_qcd(); ++j)
    if (are_cyclically_equal(ordering,
                             colour_ordering(standalone, standalone_perms, j)))
      return j;
  return -1;
}

// Checks every flow written for a channel: valid for its flavours, as given by
// the mapping rule, and equal to its flow as a standalone process.
int n_mismatched_flows_of_channel(const Flavour_process& base,
                                  const Permutations& base_perms,
                                  const std::vector<int>& base_mask, int channel)
{
  const std::vector<Ptcl_num> flavours {channel_flavours(base, channel)};
  DOCTEST_INFO("base: ", base, ", channel: ", process_string(flavours));
  const Mapping mapping {mapping_type(channel_flavours(base, 0), flavours)};
  DOCTEST_REQUIRE(mapping != Mapping::invalid);

  const Flavour_process standalone {Flavour_process_spec {process_string(flavours)}};
  const Permutations standalone_perms {standalone};
  const std::vector<int> standalone_mask {
      leading_colour_mask(standalone, standalone_perms.n_qcd())};
  DOCTEST_REQUIRE_MESSAGE(
      static_cast<int>(standalone_mask.size()) == standalone_perms.n_qcd(),
      "no leading-colour factor file for " << standalone);

  int n_failures {0};
  int n_leading_colour_configurations {0};
  for (int k {0}; k < base_perms.n_qcd(); ++k) {
    if (!base_mask[k])
      continue;
    ++n_leading_colour_configurations;
    const Colour_flow flow {written_colour_flow(base, base_perms, channel, k)};

    const bool is_valid {is_valid_colour_flow(flow, flavours)};
    const bool follows_rule {
        flow == colour_flow_by_mapping_rule(base, base_perms, k, mapping)};
    const int j {matching_standalone_permutation(base, base_perms, k, mapping,
                                                 standalone, standalone_perms)};
    DOCTEST_REQUIRE(j >= 0);
    const bool is_leading_colour_for_channel {standalone_mask[j] != 0};
    const bool equals_standalone_flow {
        with_canonical_tags(flow) ==
        with_canonical_tags(written_colour_flow(standalone, standalone_perms, 0, j))};

    DOCTEST_CHECK(is_valid);
    DOCTEST_CHECK(follows_rule);
    DOCTEST_CHECK(is_leading_colour_for_channel);
    DOCTEST_CHECK(equals_standalone_flow);
    if (!is_valid || !follows_rule || !is_leading_colour_for_channel ||
        !equals_standalone_flow)
      ++n_failures;
  }
  DOCTEST_CHECK(n_leading_colour_configurations ==
                std::count(standalone_mask.begin(), standalone_mask.end(), 1));
  return n_failures;
}

int n_mismatched_colour_flows(const std::vector<std::string>& group)
{
  Flavour_process base {Flavour_process_spec {group.front()}};
  for (size_t c {1}; c < group.size(); ++c)
    base.add_flavour_channel(Flavour_process_spec {group[c]});
  const Permutations base_perms {base};
  const std::vector<int> base_mask {leading_colour_mask(base, base_perms.n_qcd())};
  DOCTEST_REQUIRE_MESSAGE(static_cast<int>(base_mask.size()) == base_perms.n_qcd(),
                          "no leading-colour factor file for " << base);

  int n_failures {0};
  for (int channel {0}; channel < base.n_channels(); ++channel)
    n_failures += n_mismatched_flows_of_channel(base, base_perms, base_mask, channel);
  return n_failures;
}

void check_colour_flows_of_all_channels(const std::string& filename)
{
  DOCTEST_CAPTURE(filename);
  int n_channels {0};
  for (const auto& group : read_process_file(filename)) {
    DOCTEST_CHECK(n_mismatched_colour_flows(group) == 0);
    n_channels += static_cast<int>(group.size());
  }
  DOCTEST_CHECK(n_channels > 0);
}

// Leading-colour weights |A_k|^2 (summed over helicities) of all QCD
// permutations k of a process at a fixed phase-space point.
std::vector<double> leading_colour_weights(const std::string& proc_str,
                                           const std::vector<Vec4>& momenta)
{
  Settings s {settings};
  s.process_specs = {proc_str};
  s.helicity_settings.treatment = Pepper::Helicity_treatment::summed;
  s.batch_size = 1;
  s.mc_targets.n_min_batches = 1;
  s.me2_only = true;
  s.unweighting_disabled = true;
  s.phase_space.generator = "Rambo";
  s.phase_space.use_cached_results_if_possible = false;
  s.event_output_path = "colour_flows.debug";
  Generator gen {s};
  gen.process_group().set_fixed_momenta(momenta);
  gen.generate_batches();
  const auto lc_w = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), gen.event_data().device.lc_w);
  std::vector<double> weights;
  for (int k {0}; k < gen.process_group().permutations().n_qcd(); ++k)
    weights.push_back(lc_w(0, k));
  return weights;
}

// The flow written for the channel must carry the leading-colour weight that
// the channel itself assigns to this flow when evaluated as a standalone process.
void check_leading_colour_weights_of_channel(const std::string& base_str,
                                             const std::string& channel_str,
                                             const std::vector<Vec4>& momenta)
{
  DOCTEST_CAPTURE(base_str);
  DOCTEST_CAPTURE(channel_str);
  Flavour_process base {Flavour_process_spec {base_str}};
  base.add_flavour_channel(Flavour_process_spec {channel_str});
  const Permutations base_perms {base};
  const Flavour_process standalone {Flavour_process_spec {channel_str}};
  const Permutations standalone_perms {standalone};
  const std::vector<double> base_weights {leading_colour_weights(base_str, momenta)};
  const std::vector<double> standalone_weights {
      leading_colour_weights(channel_str, momenta)};
  const std::vector<int> base_mask {leading_colour_mask(base, base_perms.n_qcd())};
  DOCTEST_REQUIRE(static_cast<int>(base_mask.size()) == base_perms.n_qcd());

  for (int k {0}; k < base_perms.n_qcd(); ++k) {
    if (!base_mask[k])
      continue;
    DOCTEST_REQUIRE(base_weights[k] > 0.0);
    const Colour_flow flow {
        with_canonical_tags(written_colour_flow(base, base_perms, 1, k))};
    int j {0};
    while (j < standalone_perms.n_qcd() &&
           !(with_canonical_tags(written_colour_flow(
                 standalone, standalone_perms, 0, j)) == flow))
      ++j;
    DOCTEST_REQUIRE(j < standalone_perms.n_qcd());
    DOCTEST_CHECK(standalone_weights[j] ==
                  doctest::Approx(base_weights[k]).epsilon(1e-10));
  }
}

bool is_accepted_as_channel(const std::string& base, const std::string& channel)
{
  Flavour_process proc {Flavour_process_spec {base}};
  try {
    proc.add_flavour_channel(Flavour_process_spec {channel});
  }
  catch (const std::invalid_argument&) {
    return false;
  }
  return true;
}

} // namespace

DOCTEST_TEST_CASE("leading-colour flows of mapped channels (jets)")
{
  for (const auto& filename : {"2j.csv", "3j.csv", "4j.csv"})
    check_colour_flows_of_all_channels(filename);
}

DOCTEST_TEST_CASE("leading-colour flows of mapped channels (top pairs)")
{
  for (const auto& filename : {"tt0j.csv", "tt1j.csv", "tt2j.csv"})
    check_colour_flows_of_all_channels(filename);
}

DOCTEST_TEST_CASE("leading-colour flows of mapped channels (vector bosons)")
{
  for (const auto& filename : {"z2j.csv", "zbb2j.csv", "w2j.csv", "wp2j.csv",
                               "wm2j.csv", "eemumu2j.csv", "eeee1j.csv"})
    check_colour_flows_of_all_channels(filename);
}

DOCTEST_TEST_CASE("only consistent relabellings or full conjugations are valid mappings")
{
  struct Mapping_case {
    const char* base;
    const char* channel;
    bool is_valid;
  };
  const std::vector<Mapping_case> cases {
      // relabellings, also changing the PDG order or the up/down type
      {"d u -> g d u", "u d -> g u d", true},
      {"g d -> e- e+ g c cb d", "g b -> e- e+ g c cb b", true},
      {"d db -> u ub", "s sb -> c cb", true},
      {"d d -> d d", "b b -> b b", true},
      // relabelling of lepton generations, together with their neutrinos
      {"d ub -> e- veb g", "d ub -> mu- vmub g", true},
      {"d db -> e- e+ mu- mu+", "d db -> mu- mu+ e- e+", true},
      // conjugation of all quarks, pure QCD
      {"d u -> g d u", "db ub -> g db ub", true},
      {"d u -> g d u", "ub sb -> g ub sb", true},
      // conjugating only some quark lines
      {"d u -> g d u", "d ub -> g d ub", false},
      {"g d -> d u ub", "g db -> db u ub", false},
      // inconsistent relabellings: one flavour onto two, or two onto one
      {"d d -> d d", "d s -> d s", false},
      {"d s -> d s", "d d -> d d", false},
      // legs not written in the order of the base
      {"g d -> d u ub", "g u -> d u db", false},
      // a quark onto a gluon
      {"d db -> g g", "d db -> d db", false},
      // conjugation is no symmetry with electroweak particles
      {"d db -> e- e+ g", "db d -> e- e+ g", false},
      // leptons: conjugated, inconsistent generations, charged onto neutrino
      {"d ub -> e- veb g", "d ub -> e+ veb g", false},
      {"d ub -> e- veb g", "d ub -> mu- veb g", false},
      {"d db -> e- e+ g", "d db -> ve veb g", false},
  };
  for (const auto& c : cases) {
    DOCTEST_INFO(c.base, "  <=  ", c.channel);
    DOCTEST_CHECK(is_accepted_as_channel(c.base, c.channel) == c.is_valid);
  }
}

DOCTEST_TEST_CASE("leading-colour weights of mapped channels" *
                  doctest::test_suite("medium"))
{
  // charge conjugations, where the flow is the base flow with colour and
  // anticolour exchanged, and a relabelling that changes the PDG order
  check_leading_colour_weights_of_channel("d u -> g d u", "db ub -> g db ub",
                                          phase_space_points_n5[0]);
  check_leading_colour_weights_of_channel("g d -> g g d", "g db -> g g db",
                                          phase_space_points_n5[0]);
  check_leading_colour_weights_of_channel("g d -> g g g d", "g db -> g g g db",
                                          phase_space_points_n6[0]);
  check_leading_colour_weights_of_channel("d u -> g d u", "u s -> g u s",
                                          phase_space_points_n5[1]);
}
