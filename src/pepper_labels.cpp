// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "pepper_labels.h"

const std::vector<std::string>& Pepper::hdf5_file_keys() {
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

const std::vector<std::string>& Pepper::hdf5_datasets() {
  static const std::vector<std::string> labels = {
    "version",           // no attributes
    "init",
    "procInfo",
    "events",
    "particles",
    "randomNumbers",     // no attributes
    "randomNumbersInfo",
    "generatedResult",
    "runStatistics",
  };
  return labels;
}

const std::vector<std::string>& Pepper::hdf5_process_keys(const bool hasRandom) {
  static const std::vector<std::string> labels = {
    "procId",   "npLO",  "npNLO", "xSection", "error", "unitWeight"
  };
  if (!hasRandom)  return labels;
  static const std::vector<std::string> extended_labels = [] {
    auto tmp = labels;
    tmp.push_back("numRandomNumbers");
    return tmp;
  }();
  return extended_labels;
}

const std::vector<std::string>& Pepper::lhef_event_keys() {
  static const std::vector<std::string> labels = {
      "pid",    "nparticles", "start", "trials", "scale",
      "fscale", "rscale",     "aqed",  "aqcd",   "NOMINAL"
  };
  return labels;
}

const std::vector<std::string>& Pepper::lhef_particle_keys() {
  static const std::vector<std::string> labels {
    "id", "status",
    "mother1", "mother2",
    "color1", "color2",
    "px", "py", "pz", "e", "m",
    "lifetime", "spin"
  };
  return labels;
}

const std::vector<std::string>& Pepper::random_number_keys() {
  static const std::vector<std::string> labels = {
    "proc_id", "n_random_numbers", "n_nonzero_helicities"
  };
  return labels;
}

const std::vector<std::string>& Pepper::cross_section_keys() {
  static const std::vector<std::string> labels = {
    "xSection", "error"
  };
  return labels;
}

const std::vector<std::string>& Pepper::stats_keys() {
  static const std::vector<std::string> labels = {
    "trials", "nonzeroAfterCuts", "nonzero"
  };
  return labels;
}
