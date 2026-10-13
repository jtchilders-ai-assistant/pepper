// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pepper/lheh5/labels.h"

const std::vector<std::string>& LHEH5::hdf5_file_keys() {
  static const std::vector<std::string> labels = {
    "beamA",     "beamB",
    "energyA",   "energyB",
    "PDFgroupA", "PDFgroupB",
    "PDFsetA",   "PDFsetB",
    "weightingStrategy",
    "numProcesses"
  };
  return labels;
}

const std::vector<std::string>& LHEH5::hdf5_datasets(const bool hasRandomNums) {
  static const std::vector<std::string> core_labels = {
    "version", // no attributes
    "init",
    "procInfo",
    "events",
    "particles",
  };
  if (hasRandomNums) {
    static const std::vector<std::string> labels_with_randoms = [] {
      auto tmp = core_labels;
      tmp.push_back("randomNumbers"); //  no attributes
      tmp.push_back("randomNumbersInfo");
      tmp.push_back("weights");
      tmp.push_back("generatedResult");
      tmp.push_back("runStatistics");
      return tmp;
    }();
    return labels_with_randoms;
  }
  static const std::vector<std::string> labels = [] {
    auto tmp = core_labels;
    tmp.push_back("generatedResult");
    tmp.push_back("runStatistics");
    return tmp;
  }();
  return labels;
}

const std::vector<std::string>&
LHEH5::hdf5_process_keys(const bool hasNumRandomNumbers) {
  static const std::vector<std::string> labels = {
    "procId",   "npLO",  "npNLO", "xSection", "error", "unitWeight"
  };
  if (!hasNumRandomNumbers)  return labels;
  static const std::vector<std::string> extended_labels = [] {
    auto tmp = labels;
    tmp.push_back("numRandomNumbers");
    return tmp;
  }();
  return extended_labels;
}

const std::vector<std::string>& LHEH5::lhef_event_keys() {
  static const std::vector<std::string> labels = {
      "pid",    "nparticles", "start", "trials", "scale",
      "fscale", "rscale",     "aqed",  "aqcd"
  };
  return labels;
}

const std::vector<std::string>& LHEH5::pepper_weight_keys() {
  static const std::vector<std::string> labels = {
    "NOMINAL", "EXTRA__MEWeight", "EXTRA__PSWeight"
  };
  return labels;
}

const std::vector<std::string>& LHEH5::pepper_event_keys() {
  static const std::vector<std::string> labels = [] {
    std::vector<std::string> tmp {lhef_event_keys()};
    const std::vector<std::string>& weight_keys {pepper_weight_keys()};
    tmp.insert(tmp.end(), weight_keys.cbegin(), weight_keys.cend());
    return tmp;
  }();
  return labels;
}

const std::vector<std::string>& LHEH5::lhef_particle_keys() {
  static const std::vector<std::string> labels {
    "id", "status",
    "mother1", "mother2",
    "color1", "color2",
    "px", "py", "pz", "e", "m",
    "lifetime", "spin"
  };
  return labels;
}

const std::vector<std::string>& LHEH5::lhef_ctparticle_keys() {
  static const std::vector<std::string> labels {
    "ijt", "kt", "i", "j", "k",
    "z1", "z2", "bbpsw", "tlpsw"
  };
  return labels;
}

const std::vector<std::string>& LHEH5::random_number_keys() {
  static const std::vector<std::string> labels = {
    "proc_id", "n_random_numbers", "n_nonzero_helicities"
  };
  return labels;
}

const std::vector<std::string>& LHEH5::cross_section_keys() {
  static const std::vector<std::string> labels = {
    "xSection", "error"
  };
  return labels;
}

const std::vector<std::string>& LHEH5::stats_keys() {
  static const std::vector<std::string> labels = {
    "trials", "nonzeroAfterCuts", "nonzero"
  };
  return labels;
}
