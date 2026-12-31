// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "library_interface.h"
#include "event_handle.h"
#include "generator.h"
#include "helicity_configurations.h"
#include "process.h"
#include <algorithm>
#include <cassert>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>

using Pepper::Helicity_treatment;

namespace {

// The public API functions, used to prefix error messages.
constexpr std::string_view me2_caller {"Pepper::Process::me2"};
constexpr std::string_view me2_batch_caller {"Pepper::Process::me2_batch"};

/// Return the momenta as a flat buffer, with the layout p[ptcl * 4 + mu].
std::vector<double> flatten(const std::vector<Pepper::Vec4>& p)
{
  std::vector<double> flat;
  flat.reserve(4 * p.size());
  for (const auto& q : p)
    flat.insert(flat.end(), q.begin(), q.end());
  return flat;
}

} // namespace

Library_interface::Library_interface(Generator& g)
    : gen {g},
      evt {g.event_data()},
      proc {g.process_group()},
      hel_conf {g.helicity_configurations()}
{
}

void Library_interface::precalculate_all_external_states(
    const std::vector<Pepper::Vec4>& p)
{
  if (static_cast<int>(p.size()) != evt.n_ptcl())
    throw std::invalid_argument {
        "Pepper::Process::precalculate_all_external_states: expected " +
        std::to_string(evt.n_ptcl()) + " momenta, got " +
        std::to_string(p.size()) + "."};
  detail::configure_momentum_storage(evt.h);
  set_event_momenta(0, flatten(p).data());
  evt.push_momenta_to_device();
  gen.precalculate_all_external_states();
}

Pepper::CVec4 Library_interface::external_state(int ptcl_idx, Helicity hel)
{
  Pepper::CVec4 c;
  c[0] = evt.h.c0(0, ptcl_idx, hel);
  c[1] = evt.h.c1(0, ptcl_idx, hel);
  c[2] = evt.h.c2(0, ptcl_idx, hel);
  c[3] = evt.h.c3(0, ptcl_idx, hel);
  return c;
}

std::vector<Pepper::Vec4> Library_interface::generate_momenta()
{
  gen.fill_random_numbers(evt);
  proc.ps_generator().fill_p_and_do_first_ps_w_update(evt);
  return momenta();
}

std::vector<Pepper::Vec4> Library_interface::momenta()
{
  if (!proc.ps_generator().is_host_only()) {
    evt.pull_momenta_from_device();
  }
  return event_momenta(0);
}

double Library_interface::me2(const std::vector<Pepper::Vec4>& p)
{
  return single_point_me2(p, {}, nullptr, nullptr);
}

double Library_interface::me2(const std::vector<Pepper::Vec4>& p,
                              const std::vector<int>& fixed_leg_indices,
                              const std::vector<Pepper::CVec4>& fixed_currents)
{
  if (fixed_leg_indices.empty())
    throw std::invalid_argument {
        std::string {me2_caller} +
        ": no fixed leg indices given; use the overload without fixed "
        "currents instead."};
  if (fixed_currents.size() != fixed_leg_indices.size())
    throw std::invalid_argument {
        std::string {me2_caller} +
        ": expected one fixed current per fixed leg, got " +
        std::to_string(fixed_currents.size()) + " currents for " +
        std::to_string(fixed_leg_indices.size()) + " legs."};
  std::vector<std::complex<double>> currents;
  currents.reserve(4 * fixed_currents.size());
  for (const auto& c : fixed_currents)
    currents.insert(currents.end(), c.begin(), c.end());
  return single_point_me2(p, fixed_leg_indices, currents.data(), nullptr);
}

double Library_interface::me2(const std::vector<Pepper::Vec4>& p,
                              const std::string& helicities)
{
  if (static_cast<int>(helicities.size()) != evt.n_ptcl())
    throw std::invalid_argument {std::string {me2_caller} + ": expected " +
                                 std::to_string(evt.n_ptcl()) +
                                 " helicities, got " +
                                 std::to_string(helicities.size()) + "."};
  return single_point_me2(p, {}, nullptr, helicities.data());
}

double
Library_interface::single_point_me2(const std::vector<Pepper::Vec4>& p,
                                    const std::vector<int>& fixed_leg_indices,
                                    const std::complex<double>* fixed_currents,
                                    const char* helicities)
{
  if (static_cast<int>(p.size()) != evt.n_ptcl())
    throw std::invalid_argument {std::string {me2_caller} + ": expected " +
                                 std::to_string(evt.n_ptcl()) +
                                 " momenta, got " + std::to_string(p.size()) +
                                 "."};
  const std::vector<double> momenta {flatten(p)};
  double result {0.0};
  evaluate_me2(me2_caller, 1, momenta.data(), fixed_leg_indices, fixed_currents,
               helicities, &result);
  return result;
}

void Library_interface::validate_me2_arguments(
    std::string_view caller, std::size_t n_points, const double* momenta,
    const std::vector<int>& fixed_leg_indices,
    const std::complex<double>* fixed_currents, const char* helicities,
    const double* me2_out) const
{
  const std::string prefix {std::string {caller} + ": "};
  assert(fixed_currents == nullptr || helicities == nullptr);
  assert(helicities == nullptr || fixed_leg_indices.empty());
  const int n_ptcl {evt.n_ptcl()};

  // Each helicity must be '+', '-' or '*', and is fixed unless it is '*'.
  bool fixes_helicities {false};
  if (helicities != nullptr) {
    for (size_t i {0}; i < n_points * n_ptcl; ++i) {
      const char h {helicities[i]};
      if (h != '+' && h != '-' && h != '*')
        throw std::invalid_argument {
            prefix + "helicities must be '+', '-' or '*', got '" +
            std::string(1, h) + "' for leg " + std::to_string(i % n_ptcl) +
            " of point " + std::to_string(i / n_ptcl) + "."};
      if (h != '*')
        fixes_helicities = true;
    }
  }

  // Requirements on the process and settings
  if (hel_conf.settings().treatment != Helicity_treatment::summed)
    throw std::logic_error {
        prefix + "requires summed helicities, but the helicity treatment is " +
        to_string(hel_conf.settings().treatment) + "."};
  if (!gen.me2_only_enabled())
    throw std::logic_error {
        prefix + "requires me2_only to be enabled, otherwise the results would "
                 "include PDF and flux factors."};
  if (proc.n_procs() != 1)
    throw std::logic_error {
        prefix +
        "requires a process with a single flavor channel, but the "
        "process has " +
        std::to_string(proc.n_procs()) + "."};
  if ((!fixed_leg_indices.empty() || fixes_helicities) &&
      (hel_conf.settings().cached_summing() ||
       hel_conf.settings().parity_symmetric_summing())) {
    const std::string what {fixes_helicities ? "fixed helicities"
                                             : "fixed currents"};
    throw std::logic_error {
        prefix + what +
        " can not be combined with cached or parity-symmetric helicity "
        "summing, since these rely on symmetries that " +
        what + " break; please disable `helicity_summing_options`."};
  }

  // Requirements on the arguments
  if (fixed_leg_indices.size() > 2)
    throw std::invalid_argument {
        prefix + "at most two legs can be fixed by currents, got " +
        std::to_string(fixed_leg_indices.size()) + "."};
  for (size_t i {0}; i < fixed_leg_indices.size(); ++i) {
    const int idx {fixed_leg_indices[i]};
    if (idx < 0 || idx >= n_ptcl)
      throw std::invalid_argument {
          prefix + "fixed leg index " + std::to_string(idx) +
          " is out of range [0, " + std::to_string(n_ptcl) + ")."};
    for (size_t j {0}; j < i; ++j) {
      if (fixed_leg_indices[j] == idx)
        throw std::invalid_argument {prefix + "fixed leg index " +
                                     std::to_string(idx) +
                                     " is given more than once."};
    }
  }
  if (n_points > 0) {
    if (momenta == nullptr)
      throw std::invalid_argument {prefix + "momenta must not be null."};
    if (me2_out == nullptr)
      throw std::invalid_argument {prefix + "me2_out must not be null."};
    if (!fixed_leg_indices.empty() && fixed_currents == nullptr)
      throw std::invalid_argument {prefix + "fixed_currents must not be null."};
  }
}

void Library_interface::me2_batch(std::size_t n_points, const double* momenta,
                                  const std::vector<int>& fixed_leg_indices,
                                  const std::complex<double>* fixed_currents,
                                  double* me2_out)
{
  evaluate_me2(me2_batch_caller, n_points, momenta, fixed_leg_indices,
               fixed_currents, nullptr, me2_out);
}

void Library_interface::me2_batch(std::size_t n_points, const double* momenta,
                                  const char* helicities, double* me2_out)
{
  if (helicities == nullptr && n_points > 0)
    throw std::invalid_argument {std::string {me2_batch_caller} +
                                 ": helicities must not be null."};
  evaluate_me2(me2_batch_caller, n_points, momenta, {}, nullptr, helicities,
               me2_out);
}

void Library_interface::evaluate_me2(std::string_view caller,
                                     std::size_t n_points,
                                     const double* momenta,
                                     const std::vector<int>& fixed_leg_indices,
                                     const std::complex<double>* fixed_currents,
                                     const char* helicities, double* me2_out)
{
  validate_me2_arguments(caller, n_points, momenta, fixed_leg_indices,
                         fixed_currents, helicities, me2_out);
  if (n_points == 0)
    return;

  Kokkos::Profiling::pushRegion(__func__);

  // Use a copy of the helicity configurations to carry the fixed currents and
  // helicities, such that they can not leak into other calls, even if we
  // throw.
  Helicity_configurations _hel_conf {hel_conf};
  _hel_conf.reset_diagnostics(); // do not register hel_conf's timings twice
  _hel_conf.clear_fixed_currents();
  _hel_conf.clear_fixed_helicities();

  detail::configure_momentum_storage(evt.h);

  if (helicities == nullptr) {
    if (fixed_currents != nullptr) {
      std::vector<Fixed_external_current> currents;
      for (int idx : fixed_leg_indices)
        currents.push_back({idx, std::vector<CVec4>(evt.h.batch_size)});
      _hel_conf.set_fixed_currents(std::move(currents));
    }
    std::vector<size_t> points(n_points);
    std::iota(points.begin(), points.end(), size_t {0});
    evaluate_me2_for_points(points, momenta, fixed_currents, _hel_conf,
                            me2_out);
  }
  else {
    // Group the points by their fixed legs and helicities, and evaluate each
    // group with the helicity sum restricted accordingly.
    const int n_ptcl {evt.n_ptcl()};
    std::map<Fixed_helicities, std::vector<size_t>> groups;
    for (size_t point {0}; point < n_points; ++point)
      groups[Fixed_helicities::from_string(helicities + point * n_ptcl, n_ptcl)]
          .push_back(point);
    for (const auto& [fixed, points] : groups) {
      _hel_conf.set_fixed_helicities(fixed);
      evaluate_me2_for_points(points, momenta, nullptr, _hel_conf, me2_out);
    }
  }

  Kokkos::Profiling::popRegion();
}

void Library_interface::evaluate_me2_for_points(
    const std::vector<size_t>& points, const double* momenta,
    const std::complex<double>* fixed_currents,
    Helicity_configurations& _hel_conf, double* me2_out)
{
  const int n_ptcl {evt.n_ptcl()};
  const int batch_size {evt.h.batch_size};
  auto& currents {_hel_conf.fixed_external_currents()};
  const size_t n_fixed {currents.size()};

  for (size_t first {0}; first < points.size(); first += batch_size) {
    const size_t n {
        std::min(static_cast<size_t>(batch_size), points.size() - first)};

    // Fill the batch. A partial (last) batch is padded by repeating its last
    // point, such that all events are well-defined. The results for the
    // padding are discarded.
    for (int i {0}; i < batch_size; ++i) {
      const size_t point {
          points[first + std::min(static_cast<size_t>(i), n - 1)]};
      set_event_momenta(i, momenta + point * n_ptcl * 4);
      for (size_t f {0}; f < n_fixed; ++f) {
        const std::complex<double>* c {fixed_currents +
                                       (point * n_fixed + f) * 4};
        Pepper::CVec4 current;
        for (int mu {0}; mu < 4; ++mu)
          current[mu] = c[mu];
        currents[f].currents[i] = current;
      }
      evt.h.w(i) = 1.0;
    }
    evt.push_momenta_to_device();
    evt.push_weights_to_device();

    // Points that fail the cuts get a zero result.
    gen.evaluate_batch(_hel_conf, Generator::Batch_weight::me2);

    evt.pull_weights_from_device();
    for (size_t i {0}; i < n; ++i)
      me2_out[points[first + i]] = evt.h.w(static_cast<int>(i));
  }
}

double Library_interface::weight_from_random_numbers(
    const std::vector<Pepper::Random_number_sets>& sets,
    const std::vector<double>& r)
{
  // fill all random numbers using our RNG,
  // then overwrite the ones provided by the user
  gen.fill_random_numbers(evt);
  evt.pull_random_numbers_from_device();
  int offset {0};
  for (auto set : sets) {
    switch (set) {
    case Pepper::Random_number_sets::phase_space:
      for (int i {0}; i < evt.h.n_phase_space_random_numbers; ++i)
        evt.h.r(0, i) = r[offset + i];
      offset += evt.h.n_phase_space_random_numbers;
      break;
    case Pepper::Random_number_sets::flavour_process_selection:
      evt.h.r_flav_proc(0) = r[offset++];
      break;
    case Pepper::Random_number_sets::leading_colour_configuration_selection:
      evt.h.r_lc_perm(0) = r[offset++];
      break;
    case Pepper::Random_number_sets::helicity_configuration_selection:
      if (evt.h.helicity_treatment == Helicity_treatment::sampled)
        evt.h.r_hel(0) = r[offset++];
      break;
    }
  }
  evt.push_random_numbers_to_device();

  evt.reset_weights();

  // map the random numbers to momenta and take
  // the corresponding phase-space weight into account
  evt.reset_phase_space_weights();
  proc.ps_generator().fill_p_and_do_first_ps_w_update(evt);

  // calculate the squared matrix element
  gen.evaluate_batch(hel_conf,
                     Generator::Batch_weight::phase_space_weight_times_me2);
  evt.pull_weights_from_device();
  return evt.h.w(0);
}

void Library_interface::set_event_momenta(int i, const double* p)
{
  // Pepper uses all-outgoing momenta internally, i.e. the incoming momenta
  // are negated.
  for (int ptcl {0}; ptcl < evt.n_ptcl(); ++ptcl) {
    const double sign {(ptcl < 2) ? -1.0 : 1.0};
    const double* q {p + 4 * ptcl};
    evt.h.set_p(
        i, ptcl,
        Pepper::Vec4 {sign * q[0], sign * q[1], sign * q[2], sign * q[3]});
  }
}

std::vector<Pepper::Vec4> Library_interface::event_momenta(int i) const
{
  std::vector<Pepper::Vec4> p(evt.n_ptcl());
  for (int ptcl {0}; ptcl < evt.n_ptcl(); ++ptcl) {
    const double sign {(ptcl < 2) ? -1.0 : 1.0};
    p[ptcl] = {sign * evt.h.e(i, ptcl), sign * evt.h.px(i, ptcl),
               sign * evt.h.py(i, ptcl), sign * evt.h.pz(i, ptcl)};
  }
  return p;
}
