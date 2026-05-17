/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_PROGRESS_H
#define PEPPER_PROGRESS_H

#include "monte_carlo.h"
#include "print.h"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>

namespace Progress {

/// Step information formatter, prints ` XX/YYY: `, with a fixed width.
class Steps_formatter {
public:
  void print(long n_steps_done, long n_steps_total)
  {
    std::ostringstream done_oss, total_oss;
    done_oss << n_steps_done;
    if (std::isnan(n_steps_total))
      total_oss << "Unknown";
    else
      total_oss << n_steps_total;
    std::string done_s {done_oss.str()};
    std::string total_s {total_oss.str()};
    max_width = std::max(
        max_width,
        (2 * static_cast<int>(std::max(done_s.size(), total_s.size()))) + 1);
    std::cerr << Msg::label_prefix << std::setw(max_width)
              << done_s + "/" + total_s << ": ";
  }

private:
  int max_width {0};
};

/// Fixed scientific formatter, prints `  x.yyye-z`, with a fixed width.
class Fixed_scientific_formatter {
public:
  Fixed_scientific_formatter(int precision = 3) : _precision {precision} {}

  void print(double value)
  {
    if (_exponent == std::numeric_limits<int>::max()) {
      _exponent = static_cast<int>(std::floor(std::log10(std::abs(value))));
    }
    double mantissa = value / std::pow(10.0, _exponent);
    std::cerr << std::fixed << std::setprecision(_precision)
              << std::setw(_precision + 4) << mantissa << "e" << std::showpos
              << _exponent << std::noshowpos;
  }

private:
  int _exponent {std::numeric_limits<int>::max()};
  int _precision {0};
};

// The assumption here is that an event batch at least takes a microsecond
// to generate, such that this unit is sufficient to track
// the event generation progress. If at some point we see
// that it can go below a microsecond, we can amend this choice.
using Time_unit = std::chrono::microseconds;

constexpr inline auto Unknown_duration = Time_unit {-1};

// Time monitor formatter, prints ` xxx elapsed, yyy remaining`, with fixed widths.
class Time_monitor_formatter {
public:
  void println(Time_unit elapsed, Time_unit left)
  {
    using namespace std::chrono_literals;

    std::string elapsed_str, left_str;

    if (elapsed < 1s) {
      elapsed_str = "<1s";
    }
    else {
      std::ostringstream elapsed_oss;
      elapsed_oss << elapsed;
      elapsed_str = elapsed_oss.str();
    }

    if (left == Unknown_duration) {
      left_str = "unknown";
    }
    else if (left == Time_unit {0}) {
      left_str = "";
    }
    else if (left < 1s) {
      left_str = "<1s";
    }
    else {
      std::ostringstream left_oss;
      left_oss << left;
      left_str = left_oss.str();
    }

    max_width = std::max(max_width, static_cast<int>(elapsed_str.size()));
    max_width = std::max(max_width, static_cast<int>(left_str.size()));
    std::cerr << std::setw(max_width) << elapsed_str << " elapsed";
    if (left != Time_unit {0}) {
      std::cerr << ", " << std::setw(max_width) << left_str << " remaining";
    }
    std::cerr << '\n';
  }

private:
  int max_width {0};
};

struct Estimator {
private:
  using Clock = std::chrono::steady_clock;

public:
  Estimator(int _n_steps_total, double _growth_factor)
      : n_steps_total {_n_steps_total},
        growth_factor {_growth_factor}
  {
  }

  std::tuple<Time_unit, Time_unit> elapsed_and_left(int n_steps_done) const;

  Time_unit elapsed() const
  {
    return std::chrono::duration_cast<Time_unit>(Clock::now() - m_beg);
  }

  void reset() { m_beg = Clock::now(); }

  std::chrono::time_point<Clock> m_beg {Clock::now()};
  long n_steps_total {0};
  double growth_factor {1.0};
};

class Singleline_formatter {
public:
  void print_info(const MC_result& result, int n_steps_done, int n_steps_total,
                  Time_unit elapsed, Time_unit left)
  {
    // display current MC result
    step_aligner.print(n_steps_done, n_steps_total);
    print(Msg::green);
    xs_aligner.print(result.mean());
    print(" pb   +- ");
    stddev_aligner.print(result.stddev());
    print(" pb", Msg::reset);
    print(", ", std::fixed, std::setprecision(3), std::setw(7),
          result.stddev() / result.mean() * 100.0, " %,");
    print(" ");
    elapsed_left_aligner.println(elapsed, left);
  }

private:
  Fixed_scientific_formatter xs_aligner, stddev_aligner;
  Time_monitor_formatter elapsed_left_aligner;
  Steps_formatter step_aligner;
};

class Multiline_formatter {
public:
  void print_info(const MC_result& result, int n_steps_done, int n_steps_total,
                  Time_unit elapsed, Time_unit left)
  {
    // Currently, we do not print steps for multi-line output.
    (void)n_steps_done;
    (void)n_steps_total;
    // Remove last output (if we did not print something different,
    // e.g. a warning, since that last output).
    bool overwrite_last_print {last_print_id == Msg::print_counter};
    if (overwrite_last_print &&
        Msg::colourfulness != Msg::Colourfulness::never) {
      print("\033[1A");
      print("\033[2K");
      print("\033[1A");
      print("\033[2K");
      print("\033[1A");
      print("\033[2K");
      print("\r");
    }
    // display current MC result
    println(result);
    print(elapsed, " elapsed");
    if (left == Unknown_duration) {
      print(", unknown remaining");
    }
    else if (left != Time_unit {0}) {
      print(", ", left, " remaining");
    }
    println();
    last_print_id = Msg::print_counter;
  }

private:
  unsigned long long last_print_id {
      std::numeric_limits<unsigned long long>::max()};
};

template <bool increases_print_interval, typename Formatter_type>
class Observer {
public:
  Observer(int n_steps_total, double growth_factor)
      : estimator {n_steps_total, growth_factor}
  {
  }

  void print_info(const MC_result& result, long n_steps_done,
                  long n_steps_total)
  {
    estimator.n_steps_total = n_steps_total;
    print_info(result, n_steps_done);
  }

  void print_info(const MC_result& result, int n_steps_done)
  {
    if (Msg::verbosity < Msg::Verbosity::info)
      return;
    if ((n_steps_done % print_interval) != 0)
      return;
    assert(formatter);
    const auto [elapsed, left] = estimator.elapsed_and_left(n_steps_done);
    formatter->print_info(result, n_steps_done, estimator.n_steps_total,
                          elapsed, left);
    // increase print interval
    if (increases_print_interval && n_steps_done == 10 * print_interval)
      print_interval *= 10;
  }

  void print_final_info(const MC_batch_generation_data& batch_gen_data)
  {
    if (Msg::verbosity < Msg::Verbosity::info)
      return;
    assert(formatter);
    formatter->print_info(batch_gen_data.result, batch_gen_data.batch, -1,
                          estimator.elapsed(), Time_unit {0});
  }

  Time_unit elapsed() const { return estimator.elapsed(); }

  double elapsed_s() const
  {
    return std::chrono::duration<double>(elapsed()).count();
  }

  void reset() { estimator.reset(); }

  void set_formatter(std::shared_ptr<Formatter_type> f) { formatter = f; }

private:
  Estimator estimator;
  // The formatter for printing results - potentially shared
  // to enable consistent output across different observed phases.
  std::shared_ptr<Formatter_type> formatter {
      std::make_shared<Formatter_type>()};
  int print_interval {1};
};

using Event_generation_observer = Observer<true, Multiline_formatter>;
using Optimisation_observer = Observer<false, Singleline_formatter>;

} // namespace Progress

#endif
