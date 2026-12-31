// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/event_pool.h"
#include "src/event_store.h"
#include "src/event_writer.h"
#include "src/generator.h"
#include "src/library_interface.h"
#include "src/rng.h"

#include "pepper/vec4.h"

#include "highfive/H5File.hpp"

#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

using Table = std::vector<std::vector<double>>;

constexpr int n_ptcl {4};
constexpr int trials_column {3}, weight_column {9}, me2_column {10};

Settings independent_events_settings()
{
  Settings s {settings};
  // the last helicity block of each batch is smaller than the others
  s.batch_size = 40;
  // two processes with cross sections of the same order of magnitude
  s.process_specs = {"d u -> d u", "d g -> d g"};
  s.unweighting_disabled = true;
  s.event_output_disabled = true;
  s.pdf_disabled = true;
  s.fixed_alpha_s = 0.118;
  s.independent_events_enabled = true;
  s.phase_space.write_cached_results = false;
  s.phase_space.use_cached_results_if_possible = false;
  s.phase_space.optimisation.n_iter = 1;
  s.phase_space.optimisation.n_nonzero_min = 1000;
  s.phase_space.integration.n_iter = 1;
  s.phase_space.integration.n_nonzero_min = 1000;
  return s;
}

Table read_table(HighFive::File& file, const std::string& name)
{
  Table data;
  file.getDataSet(name).read(data);
  return data;
}

double sum_of_column(const Table& table, int column)
{
  double sum {0.0};
  for (const auto& row : table)
    sum += row[column];
  return sum;
}

/// Check that particles, momenta and weights belong together, by recalculating
/// the matrix element of each event. Its ratio to the one in the file must only
/// depend on the process. Also check that the process changes about as often
/// from one event to the next as it should for a random order.
void check_events(const Table& events, const Table& particles)
{
  DOCTEST_REQUIRE(particles.size() == n_ptcl * events.size());
  Settings s {independent_events_settings()};
  s.me2_only = true;
  s.independent_events_enabled = false;
  s.helicity_settings.treatment = Pepper::Helicity_treatment::summed;
  // evaluate all events at once, since single events are very slow on GPUs
  s.batch_size = 1000;
  // identify the processes by their second particle
  s.process_specs = {"d u -> d u"};
  Generator gen_du {s};
  s.process_specs = {"d g -> d g"};
  Generator gen_dg {s};
  Library_interface lib_du {gen_du}, lib_dg {gen_dg};
  std::map<int, Library_interface*> procs {{2, &lib_du}, {21, &lib_dg}};
  // the momenta and matrix elements of the non-zero events of each process
  std::map<int, std::vector<double>> momenta, me2;
  int n_changes {0}, last_id {0}, n_first {0};
  for (size_t i {0}; i < events.size(); ++i) {
    const int id {static_cast<int>(particles[i * n_ptcl + 1][0])};
    DOCTEST_REQUIRE(procs.count(id) == 1);
    if (events[i][weight_column] != 0.0) {
      for (int p {0}; p < n_ptcl; ++p)
        for (const int column : {9, 6, 7, 8})
          momenta[id].push_back(particles[i * n_ptcl + p][column]);
      me2[id].push_back(events[i][me2_column]);
    }
    n_changes += (last_id != 0 && id != last_id);
    last_id = id;
    n_first += (id == 2);
  }
  DOCTEST_CHECK(me2.size() == 2);
  for (const auto& [id, values] : me2) {
    std::vector<double> expected(values.size());
    procs.at(id)->me2_batch(values.size(), momenta.at(id).data(), {}, nullptr,
                            expected.data());
    for (size_t i {0}; i < values.size(); ++i)
      DOCTEST_CHECK(values[i] / expected[i] ==
                    doctest::Approx(values[0] / expected[0]).epsilon(1e-6));
  }
  const double fraction {static_cast<double>(n_first) / events.size()};
  DOCTEST_CHECK(n_changes > events.size() * fraction * (1.0 - fraction));
}

/// Give access to the trials that a writer assigns to the events.
struct Trials_writer : public Event_writer {
  explicit Trials_writer(Rng& _rng) : Event_writer {_rng} {}
  Event_output_format format() const override
  {
    return Event_output_format::none;
  }
  void write_n(const Event_handle&, int, const MC_result&, long, long,
               const Process&) override {}
  using Event_writer::distribute_trials;
};

} // namespace

DOCTEST_TEST_CASE("Independent events are shuffled and written consistently" *
                  doctest::test_suite("medium"))
{
  for (const bool with_zero_events : {false, true}) {
    for (const auto treatment : {Pepper::Helicity_treatment::summed,
                                 Pepper::Helicity_treatment::sampled}) {
      Settings s {independent_events_settings()};
      // as above, the last helicity block is smaller than the others
      s.batch_size = 200;
      s.mc_targets.n_min_batches = 25;
      s.n_batches_per_pool = 10;
      s.zero_weight_event_output_enabled = with_zero_events;
      s.random_numbers_output_enabled = true;
      s.helicity_settings.treatment = treatment;
      s.event_output_disabled = false;
      s.event_output_path = "independent_events.hdf5";
      MC_result result;
      {
        Generator gen {s};
        gen.optimise_event_generation();
        result = gen.generate_batches();
      }
      HighFive::File file {s.event_output_path, HighFive::File::ReadOnly};
      const Table events {read_table(file, "events")};

      DOCTEST_CAPTURE(with_zero_events);
      DOCTEST_CAPTURE(static_cast<int>(treatment));
      DOCTEST_CHECK(result.n_trials == 25 * 200);
      DOCTEST_CHECK(sum_of_column(events, trials_column) == result.n_trials);
      DOCTEST_CHECK(static_cast<long>(events.size()) ==
                    (with_zero_events ? result.n_trials : result.n_nonzero));
      DOCTEST_CHECK(sum_of_column(events, weight_column) ==
                    doctest::Approx(result.sum));

      if (treatment == Pepper::Helicity_treatment::summed)
        check_events(events, read_table(file, "particles"));
    }
  }
}

DOCTEST_TEST_CASE("Independent events have a consistent color flow" *
                  doctest::test_suite("medium"))
{
  // The processes have different numbers of color orderings.
  Settings s {independent_events_settings()};
  s.process_specs = {"d u -> d u g", "d db -> g g g", "g g -> d db g"};
  s.leading_colour_flow_output_enabled = true;
  s.batch_size = 1000;
  s.mc_targets.n_min_batches = 20;
  s.zero_weight_event_output_enabled = false;
  s.event_output_disabled = false;
  s.event_output_path = "independent_events_colors.hdf5";
  {
    Generator gen {s};
    gen.optimise_event_generation();
    gen.generate_batches();
  }
  HighFive::File file {s.event_output_path, HighFive::File::ReadOnly};
  const Table particles {read_table(file, "particles")};
  constexpr size_t n_ptcl {5};
  DOCTEST_REQUIRE(particles.size() >= 100 * n_ptcl);

  int n_inconsistent {0};
  for (size_t i {0}; i < particles.size(); i += n_ptcl) {
    // Each color line begins at one particle and ends at another one.
    std::map<int, int> balance;
    bool consistent {true};
    for (size_t p {0}; p < n_ptcl; ++p) {
      const std::vector<double>& ptcl {particles[i + p]};
      const int id {static_cast<int>(ptcl[0])};
      const int color {static_cast<int>(ptcl[4])};
      const int anticolor {static_cast<int>(ptcl[5])};
      consistent = consistent && (color != 0) == (id > 0) &&
                   (anticolor != 0) == (id < 0 || id == 21);
      const int sign {p < 2 ? -1 : 1};
      if (color != 0)
        balance[color] += sign;
      if (anticolor != 0)
        balance[anticolor] -= sign;
    }
    for (const auto& [line, sum] : balance)
      consistent = consistent && sum == 0;
    n_inconsistent += !consistent;
  }
  DOCTEST_CHECK(n_inconsistent == 0);
}

DOCTEST_TEST_CASE("Trials do not depend on the position within a pool")
{
  Settings s {independent_events_settings()};
  s.batch_size = 50;
  Generator gen {s};
  Event_handle& evt {gen.event_data()};

  // Each event represents 1.5 trials on average, i.e. either one or two.
  Event_pool pool {50, 32, 1};
  pool.fill(1500, {1.0}, {});
  Event_store store;
  store.start_pool(evt, false, 1000);
  for (int i {0}; i < 20; ++i)
    store.add(evt, 50);
  store.finish_pool(pool);
  DOCTEST_REQUIRE(store.n_available() == 1000);

  long first {0}, second {0};
  for (int i {0}; i < 10; ++i)
    first += store.load_next(evt, 50);
  for (int i {0}; i < 10; ++i)
    second += store.load_next(evt, 50);
  DOCTEST_CHECK(first + second == 1500);
  DOCTEST_CHECK(first == doctest::Approx(750).epsilon(0.1));

  // the trials of a pool without events are passed on to the next one
  store.start_pool(evt, false, 0);
  pool.fill(100, {1.0}, {});
  store.finish_pool(pool);
  DOCTEST_CHECK(store.n_unassigned_trials() == 100);
  store.start_pool(evt, false, 2);
  store.add(evt, 2);
  pool.fill(50, {1.0}, {});
  store.finish_pool(pool);
  DOCTEST_CHECK(store.n_unassigned_trials() == 0);
  DOCTEST_CHECK(store.load_next(evt, 2) == 150);

  // an unfinished pool can be dropped
  store.start_pool(evt, false, 50);
  store.add(evt, 50);
  store.discard_unfinished_pool();
  DOCTEST_CHECK(store.n_available() == 0);
}

DOCTEST_TEST_CASE("Writers use the trials assigned by the event store")
{
  Settings s {independent_events_settings()};
  s.batch_size = 4;
  Generator gen {s};
  Event_handle& evt {gen.event_data()};
  Rng rng {s};
  Rng unused_rng {s};
  Trials_writer writer {rng};
  using Trials = std::vector<std::size_t>;

  for (int i {0}; i < 4; ++i)
    evt.h.w(i) = 1.0;
  evt.event_trials = {5, 1, 2, 7};
  DOCTEST_CHECK(writer.distribute_trials(evt, 4, 15, 4) == Trials {5, 1, 2, 7});
  // this must not use any random numbers
  DOCTEST_CHECK(rng.trials_generator() == unused_rng.trials_generator());

  // additional trials are spread over the events
  DOCTEST_CHECK(writer.distribute_trials(evt, 4, 23, 4) == Trials {7, 3, 4, 9});

  // the trials of zero-weight events must not get lost
  evt.h.w(1) = 0.0;
  const Trials trials {writer.distribute_trials(evt, 4, 15, 3)};
  DOCTEST_REQUIRE(trials.size() == 3);
  DOCTEST_CHECK(trials[0] + trials[1] + trials[2] == 15);
  DOCTEST_CHECK(trials[0] >= 5);
  DOCTEST_CHECK(trials[1] >= 2);
  DOCTEST_CHECK(trials[2] >= 7);

  // without an event store, all trials are spread over the events
  evt.event_trials.clear();
  DOCTEST_CHECK(writer.distribute_trials(evt, 4, 6, 3) == Trials {2, 2, 2});
}

DOCTEST_TEST_CASE("Independent events reach a Monte-Carlo error target" *
                  doctest::test_suite("medium"))
{
  Settings s {independent_events_settings()};
  s.batch_size = 1000;
  s.mc_targets.max_rel_stddev = 0.01;
  Generator gen {s};
  gen.optimise_event_generation();
  const MC_result result {gen.generate_batches()};
  DOCTEST_CHECK(result.stddev() / result.mean() <= 0.01);
  // without a needlessly large sample
  DOCTEST_CHECK(result.stddev() / result.mean() > 0.007);
}

DOCTEST_TEST_CASE("Event buffers share pools of independent events" *
                  doctest::test_suite("medium"))
{
  Settings s {independent_events_settings()};
  s.n_batches_per_pool = 10;
  s.helicity_settings.treatment = Pepper::Helicity_treatment::summed;
  Generator gen {s};

  // The buffers are larger than, equal to and smaller than a batch, and there
  // is no relation to the pool size.
  std::set<double> weights;
  size_t n_events {0};
  double n_trials {0.0}, sum {0.0}, sum2 {0.0};
  for (const size_t n : {90, 40, 7, 1, 333, 7, 1000, 90}) {
    HighFive::File file {"event_buffer.hdf5", HighFive::File::Overwrite};
    DOCTEST_CHECK(gen.fill_lheh5_buffer(file, n) == n);
    const Table events {read_table(file, "events")};
    DOCTEST_REQUIRE(events.size() == n);
    if (n > 300)
      check_events(events, read_table(file, "particles"));
    std::vector<double> xs;
    file.getDataSet("generatedResult").read(xs);
    const double buffer_trials {sum_of_column(events, trials_column)};
    const double buffer_sum {sum_of_column(events, weight_column)};
    DOCTEST_CHECK(xs[0] == doctest::Approx(buffer_sum / buffer_trials));
    for (const auto& row : events) {
      weights.insert(row[weight_column]);
      sum2 += row[weight_column] * row[weight_column];
    }
    n_events += n;
    n_trials += buffer_trials;
    sum += buffer_sum;
  }
  // every event is only used once
  DOCTEST_CHECK(weights.size() == n_events);

  s.batch_size = 4000;
  s.mc_targets.n_min_batches = 20;
  Generator reference {s};
  reference.optimise_event_generation();
  const MC_result result {reference.generate_batches()};
  const double mean {sum / n_trials};
  const double variance {(sum2 / n_trials - mean * mean) / n_trials};
  DOCTEST_CHECK(std::abs(mean - result.mean()) <
                5.0 * std::sqrt(variance + result.variance()));
}
