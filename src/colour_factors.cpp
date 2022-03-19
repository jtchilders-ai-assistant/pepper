#include "colour_factors.h"
#include "process.h"
#include "settings.h"

#include <fstream>
#include <iostream>
#include <string>

Colour_factors::Colour_factors(const Process& proc, const Settings& s)
{
  std::string filename {s.data_path + "/colorfactor_" + proc.uid() + ".dat"};
  std::ifstream ifstream {filename};
  if (!ifstream.is_open()) {
    std::cerr << "ERROR: Could not open \"" + filename + "\". Abort.\n";
    abort();
  }

  // Allocate space
  const int n_perms = proc.n_perm();
  const int n_entries = (n_perms * (n_perms + 1)) / 2;
  factors.resize(n_entries);

  // Read in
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
}
