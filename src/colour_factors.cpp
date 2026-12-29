// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "colour_factors.h"
#include "colour_factor_form_file_generator.h"
#include "flavour_process.h"
#include "mpi.h"
#include "paths.h"
#include "print.h"
#include "settings.h"
#include "sycl_engine/sycl_context.h"

#include <algorithm>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

Colour_factors::Colour_factors(const Flavour_process& flav_proc, int n_perm,
                               const Settings& s)
{
  const std::array<std::string, 2> basenames {
      "colorfactor_" + flav_proc.qcd_only_uid(),
      "colorfactor_lc_" + flav_proc.qcd_only_uid()};
  const std::array<fs::path, 2> paths {s.data_path / (basenames[0] + ".dat"),
                                       s.data_path / (basenames[1] + ".dat")};
  int status {0};
  std::array<std::ifstream, 2> ifstreams;
  if (Mpi::is_main_rank())
  {
    VERBOSE("Will read or generate color factors ...");
    for (int i {0}; i < 2; i++) {
      VERBOSE(" -> Try reading color factors for ", flav_proc.qcd_only_uid(), " ...");
      ifstreams[i].open(paths[i]);
      if (ifstreams[i].is_open()) {
        VERBOSE(" -> Successfully read ", paths[i]);
        continue;
      }
      if (i == 0 && s.dummy_colour_factors_allowed) {
        status = 1;
        VERBOSE(" -> Not found. Falling back to using dummy color factors");
        break;
      }
      static const std::array<std::string, 2> label {"colour", "leading colour"};
      VERBOSE(" -> Not found. Generating " + label[i] + " matrix file for " +
              flav_proc.uid() + " using FORM ...");
      const auto cwd {fs::current_path()};
      fs::current_path(Paths::process_temp);
      if (i == 0)
        Full_colour_factor_form_file_generator gen {flav_proc};
      else
        Leading_colour_factor_form_file_generator gen_lc {flav_proc};
      const int stat {std::system(("form -F " + basenames[i] + ".frm").c_str())};
      if (WIFEXITED(stat) && WEXITSTATUS(stat) != 0) {
        ERROR("A call to FORM exited with status \"", WEXITSTATUS(stat), "\".");
        status = 2;
        break;
      }
      fs::current_path(cwd);
      static const fs::path temp_dir {Paths::process_temp};
      static const fs::path logs_dir {Paths::process_logs};
      fs::copy(temp_dir / (basenames[i] + ".dat"), paths[i]);
      fs::copy(temp_dir / (basenames[i] + ".log"),
               logs_dir / (basenames[i] + ".log"),
               fs::copy_options::update_existing);
      ifstreams[i].open(paths[i]);
      assert(ifstreams[i].is_open());
      VERBOSE(" -> Successfully generated ", paths[i]);
    }
  }
  Mpi::cast_i(status);
  assert(status >= 0 || status < 3);
  if (status == 2) {
    std::exit(1);
  }
  std::array<int, 2> n {(n_perm * (n_perm + 1)) / 2, n_perm};
  if (status == 0) {
    factors.resize(n[0]);
    leading_factors_mask.resize(n[1]);
    if (Mpi::is_main_rank()) {
      for (int i {0}; i < 2; i++) {
        std::string line;
        for (int j = 0; j < n[i]; j++) {
          getline(ifstreams[i], line);
          line.erase(std::remove(line.begin(), line.end(), ' '), line.end());
          const size_t pos {line.find('/')};
          double fac {0.0};
          if (pos != std::string::npos) {
            fac = std::stod(line.substr(0, pos)) /
              std::stod(line.substr(pos + 1, line.length()));
          }
          else {
            fac = std::stod(line);
          }
          if (i == 0)
            factors[j] = fac;
          else
            leading_factors_mask[j] = (fac == 0.0) ? 0 : 1;
        }
      }
    }
    Mpi::cast_d(factors);
    Mpi::cast_i(leading_factors_mask);
  }
  else {
    factors.resize(n[0], 1.0);
    leading_factors_mask.resize(n[1], 1);
  }
  n_factors = static_cast<std::size_t>(n[0]);
  n_leading = static_cast<std::size_t>(n[1]);
#if PEPPER_HAS_NATIVE_SYCL
  auto &q = pepper::sycl_engine::queue();
  if (n_factors > 0) {
    d_factors = sycl::malloc_device<double>(n_factors, q);
    q.memcpy(d_factors, factors.data(), n_factors * sizeof(double)).wait();
  }
  if (n_leading > 0) {
    d_leading_factors_mask = sycl::malloc_device<int>(n_leading, q);
    q.memcpy(d_leading_factors_mask, leading_factors_mask.data(), n_leading * sizeof(int)).wait();
  }
#else
  if (n_factors > 0) {
    d_factors = new double[n_factors];
    std::copy(factors.begin(), factors.end(), d_factors);
  }
  if (n_leading > 0) {
    d_leading_factors_mask = new int[n_leading];
    std::copy(leading_factors_mask.begin(), leading_factors_mask.end(), d_leading_factors_mask);
  }
#endif
  factors.clear();
  factors.shrink_to_fit();
  leading_factors_mask.clear();
  leading_factors_mask.shrink_to_fit();
}

Colour_factors::~Colour_factors()
{
#if PEPPER_HAS_NATIVE_SYCL
  if (d_factors) sycl::free(d_factors, pepper::sycl_engine::queue());
  if (d_leading_factors_mask) sycl::free(d_leading_factors_mask, pepper::sycl_engine::queue());
#else
  delete[] d_factors;
  delete[] d_leading_factors_mask;
#endif
}

Colour_factors::Colour_factors(Colour_factors&& o) noexcept
    : factors(std::move(o.factors)),
      d_factors(o.d_factors), n_factors(o.n_factors),
      leading_factors_mask(std::move(o.leading_factors_mask)),
      d_leading_factors_mask(o.d_leading_factors_mask), n_leading(o.n_leading)
{
  o.d_factors = nullptr; o.n_factors = 0;
  o.d_leading_factors_mask = nullptr; o.n_leading = 0;
}

Colour_factors& Colour_factors::operator=(Colour_factors&& o) noexcept
{
  if (this != &o) {
#if PEPPER_HAS_NATIVE_SYCL
    if (d_factors) sycl::free(d_factors, pepper::sycl_engine::queue());
    if (d_leading_factors_mask) sycl::free(d_leading_factors_mask, pepper::sycl_engine::queue());
#else
    delete[] d_factors;
    delete[] d_leading_factors_mask;
#endif
    factors = std::move(o.factors);
    leading_factors_mask = std::move(o.leading_factors_mask);
    d_factors = o.d_factors; n_factors = o.n_factors;
    d_leading_factors_mask = o.d_leading_factors_mask; n_leading = o.n_leading;
    o.d_factors = nullptr; o.n_factors = 0;
    o.d_leading_factors_mask = nullptr; o.n_leading = 0;
  }
  return *this;
}
