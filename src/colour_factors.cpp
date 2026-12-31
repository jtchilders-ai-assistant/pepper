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
#include "print.h"
#include "settings.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

  // Open the first existing colour factor file among the given process IDs.
  // We accept any flavour relabeling that leaves the colour structure
  // invariant, not only the normalized one. This way, we can also use files
  // that have been generated before the normalized process ID was introduced,
  // or by a process with different quark flavours.
  void open_colour_factor_file(std::ifstream& ifstream, const fs::path& dir,
                               const std::string& prefix,
                               const std::vector<std::string>& uids)
  {
    for (const std::string& uid : uids) {
      // note that the path might be relative, given that the data path can be
      // a relative path
      const fs::path path {dir / (prefix + uid + ".dat")};
      ifstream.open(path);
      if (ifstream.is_open()) {
        VERBOSE(" -> Successfully read ", path);
        return;
      }
    }
  }

} // namespace

Colour_factors::Colour_factors(const Flavour_process& flav_proc, int n_perm,
                               const Settings& s,
                               const std::string& process_temp,
                               const std::string& process_logs):
                               d_factors(Kokkos::ViewAllocateWithoutInitializing("colour_factors"),0),
                               d_leading_factors_mask(Kokkos::ViewAllocateWithoutInitializing("leading_colour_factors"),0)
{
  // NOTE: In the following, many variables are 2-element array, where the value
  // at index 0 is used for the "full colour" information, and the value at
  // index 1 is used for "leading colour" information.

  // Color factor file basenames used when generating missing files. Note that
  // we use the normalized process ID, since processes that only differ by an
  // order-preserving relabeling of quark flavors (see
  // Flavour_process_spec::normalized_qcd_only_uid()) share the same color
  // factor file.
  const std::array<std::string, 2> basenames {
      "colorfactor_" + flav_proc.normalized_qcd_only_uid(),
      "colorfactor_lc_" + flav_proc.normalized_qcd_only_uid()};

  // full paths to colour factor files (note that these paths might be relative,
  // given that s.data_path can be a relative path)
  const std::array<fs::path, 2> paths {s.data_path / (basenames[0] + ".dat"),
                                       s.data_path / (basenames[1] + ".dat")};

  // all process IDs that share the colour structure of this process, used when
  // looking for an existing colour factor file
  const std::vector<std::string> equivalent_uids {
      flav_proc.equivalent_qcd_only_uids()};
  const std::array<std::string, 2> prefixes {"colorfactor_",
                                             "colorfactor_lc_"};

  // - 0: colour factors read in successfully
  // - 1: colour factors not read successfully, fall back to using dummy colour factors
  // - 2: colour factors not read successfully, exit with error
  int status {0};

  std::array<std::ifstream, 2> ifstreams;
  if (Mpi::is_main_rank())
  {
    VERBOSE("Will read or generate color factors ...");
    for (int i {0}; i < 2; i++) {

      VERBOSE(" -> Try reading color factors for ", flav_proc.uid(),
              " (normalized: ", flav_proc.normalized_qcd_only_uid(), ") ...");

      // try to read the colour file for any equivalent process ID; if we find
      // one we are done and continue with the next
      open_colour_factor_file(ifstreams[i], s.data_path, prefixes[i],
                              equivalent_uids);
      if (ifstreams[i].is_open())
        continue;

      if (i == 0 && s.dummy_colour_factors_allowed) {
        // There is no (full) colour factor file, but we are allowed to fall
        // back on using dummy factors.
        status = 1;
        VERBOSE(" -> Not found. Falling back to using dummy color factors");
        break;
      }

      // There is not colour factor file yet, and dummy factors are not allowed,
      // thus we will need to generate the file in the following.

      static const std::array<std::string, 2> label {"color", "leading color"};
      VERBOSE(" -> Not found. Generating " + label[i] + " matrix file for " +
              flav_proc.uid() + " using FORM ...");

      // remember where we are, then change to our temporary directory
      const auto cwd {fs::current_path()};
      fs::current_path(process_temp);

      // generate respective FORM scripts
      if (i == 0)
        Full_colour_factor_form_file_generator gen {flav_proc};
      else
        Leading_colour_factor_form_file_generator gen_lc {flav_proc};

      // run FORM; using "-F" ensures that all output is piped to a log file
      const int stat {std::system(("form -F " + basenames[i] + ".frm").c_str())};
      if (WIFEXITED(stat) && WEXITSTATUS(stat) != 0) {
        ERROR("A call to FORM exited with status \"", WEXITSTATUS(stat), "\".");
        status = 2;
        break;
      }

      // cd to the previous directory
      fs::current_path(cwd);

      // move generated colour factor files and FORM log files into respective
      // target directories
      const fs::path temp_dir {process_temp};
      const fs::path logs_dir {process_logs};
      fs::copy(temp_dir / (basenames[i] + ".dat"), paths[i]);
      fs::copy(temp_dir / (basenames[i] + ".log"),
               logs_dir / (basenames[i] + ".log"),
               fs::copy_options::update_existing);

      // now try to read colour factor file again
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

  // set colour factors and leading colour mask
  if (status == 0) {
    factors.resize(n[0]);
    leading_factors_mask.resize(n[1]);
    // read in factors from the input streams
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
    // If no file is found, but dummy colour factors are allowed (an option
    // only useful for development), set all factors to 1.0.
    factors.resize(n[0], 1.0);
    leading_factors_mask.resize(n[1], 1);
  }

  // copy colour factors to device
  Kokkos::resize(d_factors, n[0]);
  Kokkos::View<double*, Kokkos::HostSpace> h_factors(factors.data(),
                                                     factors.size());
  Kokkos::deep_copy(d_factors, h_factors);

  // copy leading_factors_mask to device
  Kokkos::resize(d_leading_factors_mask, n[1]);
  Kokkos::View<int*, Kokkos::HostSpace> h_leading_factors_mask(
      leading_factors_mask.data(), leading_factors_mask.size());
  Kokkos::deep_copy(d_leading_factors_mask, h_leading_factors_mask);

  // clear host memory
  factors.clear();
  leading_factors_mask.clear();
}

const Kokkos::View<double*>& Colour_factors::data() const {
  return d_factors;
}

const Kokkos::View<int*>& Colour_factors::leading_factors_mask_data() const {
  return d_leading_factors_mask;
}
