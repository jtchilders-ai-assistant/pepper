// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "src/pepper_labels.h"

#include <highfive/H5File.hpp>
#include <highfive/H5FileDriver.hpp>
#include <highfive/H5DataSet.hpp>
#include <highfive/H5PropertyList.hpp>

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
  const string wgtlabel = "Number of weights";
  if (unixFriendly) {
    cout << left << setw(maxlen) << "File name" << "\t";
    cout << left << setw(evtlabel.size()) << evtlabel << "\t";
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

    /// Extract and print total number of events
    long int nevts = events.getSpace().getDimensions().front();
    if (unixFriendly)  cout << left << setw(evtlabel.size()) << to_string(nevts) << "\t";
    else               cout << "\t" << evtlabel << ": " << nevts << endl;

    /// Extract and print number of weights
    std::vector<std::string> wnames;
    auto attr_keys(events.listAttributeNames());
    HighFive::Attribute a(events.getAttribute(attr_keys[0]));
    a.read(wnames);
    const std::vector<std::string>& lhef_keys = Pepper::lhef_event_keys();
    if (wnames.size() < lhef_keys.size()) { // sanity check
      if (unixFriendly)  cout << endl;
      cerr << "Unexpected number of dataset labels: " << wnames.size();
      cerr << " (expected >= " << lhef_keys.size() << ")\n";
      return 1;
    }
    int nweights = wnames.size() - lhef_keys.size() + 1; //< nominal included in lhef_keys
    if (unixFriendly)  cout << left << setw(wgtlabel.size()) << to_string(nweights) << "\t";
    else               cout << "\t" << wgtlabel << ": " << nweights << endl;

    /// Print the weight names
    if (verbose && !unixFriendly) {
      cout << "\tWeight names: " << nweights << endl;
      for (size_t j=lhef_keys.size()-1; j < wnames.size(); ++j) {
        cout << "\t\t" << wnames[j] << endl;
      }
      wnames.clear();
    }

    if (unixFriendly)  cout << endl;

    // next file please
  }

  return 0;
}
