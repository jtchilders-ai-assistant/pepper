#include "colour_factors.h"
#include "colour_factor_form_file_generator.h"
#include "device_colour_factors_data.cuh"
#include "flavour_process.h"
#include "paths.h"
#include "print.h"
#include "settings.h"

#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;

Colour_factors::Colour_factors(const Flavour_process& flav_proc, int n_perm,
                               const Settings& s)
{
  // construct colour factor file path
  const std::string stem {"colorfactor_" + flav_proc.qcd_only_uid()};
  const fs::path data_path {s.data_path};
  const fs::path file_name {stem + ".dat"};
  const fs::path file_path {data_path / file_name};

  // try to read colour factor file
  std::ifstream ifstream {file_path};
  if (!ifstream.is_open()) {

    // the colour factor file does not exist; perhaps it is okay to fall back on
    // dummy factors ...
    if (!s.dummy_colour_factors_allowed) {

      // ... it is not, so let's generate the colour factor file using FORM
      VERBOSE("");
      STATUS("Generate colour matrix file for " + flav_proc.uid() +
             " using FORM ...");

      // cd to our temporary directory, remember where we were
      const auto cwd {fs::current_path()};
      fs::current_path(Paths::temp);

      // generate the FORM script
      Colour_factor_form_file_generator gen {flav_proc};

      // run FORM; using "-F" ensures that all output is piped to a log file
      std::system(("form -F " + stem + ".frm").c_str());

      // cd to the previous directory
      fs::current_path(cwd);

      // move generated colour factor file and FORM log files into respective
      // target directories
      const fs::path temp_dir {Paths::temp};
      const fs::path logs_dir {Paths::logs};
      const fs::path log_file_name {stem + ".log"};
      fs::rename(temp_dir / file_name, file_path);
      fs::rename(temp_dir / log_file_name, logs_dir / log_file_name);

      // not try to read colour factor file again
      ifstream.open(file_path);
      assert(ifstream.is_open());

      VERBOSE("Done");
    }
  }

  // Prepare memory
  const int n_entries = (n_perm * (n_perm + 1)) / 2;
// #if CUDA_FOUND
//   d.reset(new Device_colour_factors_data{});
// #endif
  if (!ifstream.is_open() && s.dummy_colour_factors_allowed) {
    // If no file is found, but dummy colour factors are allowed (an option
    // only useful for development), set all factors to 1.0.
// #if CUDA_FOUND
//     d->factors.resize(n_entries, 1.0);
// #else
    factors.resize(n_entries, 1.0);
// #endif
  }
  else{
    // Read in
    factors.resize(n_entries);
    std::string line;
    for (int i = 0; i < n_entries; i++) {
      getline(ifstream, line);
      line.erase(std::remove(line.begin(), line.end(), ' '), line.end());
      const size_t pos {line.find('/')};
      if (pos != std::string::npos) {
        factors[i] = std::stod(line.substr(0, pos)) /
                    std::stod(line.substr(pos + 1, line.length()));
      }
      else {
        factors[i] = std::stod(line);
      }
    }

// #if CUDA_FOUND
//     d->factors = factors;
//     factors.clear();
// #endif
  }

  Kokkos::resize(d_factors,n_entries);
  Kokkos::View<double*,Kokkos::HostSpace> h_factors(&factors[0],factors.size());
  Kokkos::deep_copy(d_factors,h_factors);

}

const Kokkos::View<double*>& Colour_factors::data() const {
// #if CUDA_FOUND
//   return thrust::raw_pointer_cast(&d->factors[0]);
// #else
  return d_factors;
// #endif
}
