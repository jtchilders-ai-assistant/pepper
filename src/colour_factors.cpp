#include "colour_factors.h"
#include "device_colour_factors_data.cuh"
#include "print.h"
#include "settings.h"

#include <fstream>
#include <iostream>

Colour_factors::Colour_factors(const std::string& qcd_only_proc_uid, int n_perm,
                               const Settings& s)
{
  std::string filename {s.data_path + "/colorfactor_" + qcd_only_proc_uid +
                        ".dat"};
  std::ifstream ifstream {filename};
  if (!ifstream.is_open()) {
    if (!s.dummy_colour_factors_allowed) {
      ERROR("Could not open \"" + filename + "\". Abort.");
      abort();
    }
  }

  // Prepare memory
  const int n_entries = (n_perm * (n_perm + 1)) / 2;
#if CUDA_FOUND
  d.reset(new Device_colour_factors_data{});
#endif
  if (!ifstream.is_open() && s.dummy_colour_factors_allowed) {
    // If no file is found, but dummy colour factors are allowed (an option
    // only useful for development), set all factors to 1.0.
#if CUDA_FOUND
    d->factors.resize(n_entries, 1.0);
#else
    factors.resize(n_entries, 1.0);
#endif
    return;
  }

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

#if CUDA_FOUND
  d->factors = factors;
  factors.clear();
#endif
}

const double* Colour_factors::data() const {
#if CUDA_FOUND
  return thrust::raw_pointer_cast(&d->factors[0]);
#else
  return &factors[0];
#endif
}
