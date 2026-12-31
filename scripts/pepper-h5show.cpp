// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pepper/lheh5/labels.h"

#include "src/compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <highfive/H5File.hpp>
#include <highfive/H5DataSet.hpp>
#include <highfive/H5PropertyList.hpp>
PEPPER_SUPPRESS_WARNINGS_POP

#include <H5Ppublic.h>
#include <H5Zpublic.h>

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace std;

// Print usage/help message
void print_help(const string& progname) {
  cout << "Usage: " << progname << " [OPTIONS] file.hdf5 [...]\n"
       << "\n"
       << "Options:\n"
       << "  -h, --help        Show this help message\n"
       << "  -v, --verbose     Enable verbose output\n"
       << "  -l, --long        Print a unix-friendly long row\n"
       << endl;
}


bool checkCompressionHighFive(const HighFive::DataSet& dataset) {
  // Get the low-level HDF5 id
  hid_t dset_id = dataset.getId();
  hid_t dcpl = H5Dget_create_plist(dset_id);

  int n_filters = H5Pget_nfilters(dcpl);
  for (int i = 0; i < n_filters; ++i) {
    unsigned int flags;
    size_t cd_nelmts = 20;
    unsigned int cd_values[20];
    char name[120];
    H5Z_filter_t filter_type = H5Pget_filter(dcpl, i, &flags, &cd_nelmts, cd_values,
                                             sizeof(name), name, nullptr);

    if (filter_type == H5Z_FILTER_DEFLATE)  return true;
  }
  return false; // no compression
}


int main(int argc, char** argv) {

  // Parse command-line arguments
  bool verbose = false, unixFriendly = false;
  size_t maxlen = 0;
  string progname = argv[0];
  const vector<string> args(argv + 1, argv + argc);
  vector<string> fnames; fnames.reserve(args.size());

  for (const string& arg : args) {
    if (arg == "-h" || arg == "--help") {
      print_help(progname);
      return 0;
    }
    else if (arg == "-v" || arg == "--verbose") {
      verbose = true;
    }
    else if (arg == "-l" || arg == "--long") {
      unixFriendly = true;
    }
    else if (arg.size() > 0 && arg.substr(0,1) != "-"s) {
      if (arg.size() > maxlen)  maxlen = arg.size();
      fnames.push_back(arg);
    }
    else {
      cerr << "Unknown option: " << arg << "\n";
      print_help(progname);
      return 1;
    }
  }

  if (fnames.empty()) {
    cerr << "ERROR! Please supply at least one data file for listing\n";
    return 1;
  }

  HighFive::FileAccessProps fprops;
  HighFive::DataTransferProps dprops;
  const string evtlabel = "Number of events";
  const string ziplabel = "Uses compression";
  const string wgtlabel = "Number of weights";
  const string rndlabel = "Has random numbers";
  if (unixFriendly) {
    cout << left << setw(maxlen) << "File name" << "\t";
    cout << left << setw(evtlabel.size()) << evtlabel << "\t";
    cout << left << setw(ziplabel.size()) << ziplabel << "\t";
    cout << left << setw(rndlabel.size()) << rndlabel << "\t";
    cout << left << setw(wgtlabel.size()) << wgtlabel << endl;
  }
  for (size_t i=0; i < fnames.size(); ++i) {
    if (unixFriendly)  cout << left << setw(maxlen) << fnames[i] << "\t";
    else {
      if (i > 0)  cout << endl;
      cout << "Data objects in " << fnames[i] << endl;
    }
    // Open file
    HighFive::File file(fnames[i], HighFive::File::ReadOnly, fprops);
    // Load events dataset
    HighFive::DataSet events(file.getDataSet("events"));

    /// Extract and print format version
    if (verbose && !unixFriendly) {
      vector<int> version;
      file.getDataSet("version").read(version, dprops);
      cout << "\tFormat version: ";
      for (size_t j=0; j<version.size(); ++j) {
        if (j)  cout << ".";
        cout << version[j];
      }
      cout << endl;
      version.clear();
    }

    /// Extract and print generator info
    HighFive::DataSet filedata = file.getDataSet("init");
    if (!unixFriendly && filedata.hasAttribute("generatorName")) {
      std::string attr{""};
      filedata.getAttribute("generatorName").read(attr);
      cout << "\t" << "Generator name: " << attr << endl;
      filedata.getAttribute("generatorVersion").read(attr);
      cout << "\t" << "Generator version: " << attr << endl;
      filedata.getAttribute("phasespaceGenerator").read(attr);
      cout << "\t" << "Phasespace generator: " << attr << endl;
    }

    /// Extract and print total number of events
    long int nevts = events.getSpace().getDimensions().front();
    if (unixFriendly)  cout << left << setw(evtlabel.size()) << to_string(nevts) << "\t";
    else               cout << "\t" << evtlabel << ": " << nevts << endl;

    /// Extract and print whether file uses compression
    const bool isCompressed = checkCompressionHighFive(events);
    if (unixFriendly)  cout << left << setw(ziplabel.size()) << to_string(isCompressed) << "\t";
    else               cout << "\t" << ziplabel << ": " << isCompressed << endl;

    /// Extract and print whether file contains random numbers
    const bool hasRandomNumbers = file.exist("randomNumbers");
    if (unixFriendly)  cout << left << setw(rndlabel.size()) << to_string(hasRandomNumbers) << "\t";
    else               cout << "\t" << rndlabel << ": " << hasRandomNumbers << endl;

    if (nevts) {
      /// Extract and print process type
      vector<vector<double>> procInfo;
      file.getDataSet("procInfo").read(procInfo, dprops);
      size_t nps(static_cast<size_t>(procInfo[0][1]));
      if (!unixFriendly)  cout << "\t" << "Process type: 2 -> " << (nps-2) << endl;
      /// Extract and print beam properties
      vector<double> init;
      filedata.read(init, dprops);
      if (!unixFriendly) {
        cout << "\t" << "Beam type: {" << init[0] << "," << init[1] << "}" << endl;
        cout << "\t" << "Beam energy: {" << init[2] << "," << init[3] << "}" << endl;
      }
    }

    /// Extract and print number of weights
    std::vector<std::string> wnames;
    auto attr_keys(events.listAttributeNames());
    HighFive::Attribute a(events.getAttribute(attr_keys[0]));
    a.read(wnames);
    const std::vector<std::string>& lhef_keys = LHEH5::lhef_event_keys();
    if (wnames.size() <= lhef_keys.size()) { // sanity check
      if (unixFriendly)  cout << endl;
      cerr << "Unexpected number of dataset labels: " << wnames.size();
      cerr << " (expected > " << lhef_keys.size() << ")\n";
      return 1;
    }
    int nweights = wnames.size() - lhef_keys.size();
    if (unixFriendly)  cout << left << setw(wgtlabel.size()) << to_string(nweights) << "\t";
    else               cout << "\t" << wgtlabel << ": " << nweights << endl;

    /// Print the weight names
    if (verbose && !unixFriendly) {
      cout << "\tWeight names: " << nweights << endl;
      for (size_t j=lhef_keys.size(); j < wnames.size(); ++j) {
        cout << "\t\t" << wnames[j] << endl;
      }
      wnames.clear();
    }

    if (unixFriendly)  cout << endl;

    // next file please
  }

  return 0;
}
