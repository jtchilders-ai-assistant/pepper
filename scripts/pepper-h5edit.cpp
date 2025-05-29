// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "pepper/lheh5/reader.h"
#include "pepper/lheh5/writer.h"

#include <iostream>
#include <random>

using namespace std;

// Print usage/help message
void print_help(const string& progname) {
  cout << "Usage: " << progname << " [OPTIONS] infile.hdf5 outfile.hdf5\n"
       << "\n"
       << "Options:\n"
       << "  -h, --help        Show this help message\n"
       << "  -v, --verbose     Enable verbose output\n"
       << "  -n, --nevents     Restrict the maximum number of events\n"
       << "      --nskip       Skip leading NUM events\n"
       << "  -c, --compress    Compress the HDF5 dataset structures\n"
       << "  -s, --shuffle     Shuffle events in the file\n"
       << "      --seed        Set random seed for shuffling (default: 12345)\n"
       << endl;
}


int main(int argc, char** argv) {

  // Parse command-line arguments
  size_t seed = 12345;
  bool verbose = false, shuffle = false, compress = false;
  ssize_t nmax = -1, nskip = -1;
  string progname = argv[0];
  const vector<string> args(argv + 1, argv + argc);
  vector<string> fnames; fnames.reserve(args.size());

  for (size_t i=0; i < args.size(); ++i) {
    const string& arg = args[i];
    if (arg == "-h" || arg == "--help") {
      print_help(progname);
      return 0;
    }
    else if (arg == "-v" || arg == "--verbose") {
      verbose = true;
    }
    else if (arg == "-n" || arg == "--nevents") {
      nmax = stoul(args[i+1]); ++i;
    }
    else if (arg == "--nskip") {
      nskip = stoul(args[i+1]); ++i;
    }
    else if (arg == "-s" || arg == "--shuffle") {
      shuffle = true;
    }
    else if (arg == "-c" || arg == "--compress") {
      compress = true;
    }
    else if (arg == "--seed") {
      nskip = stoul(args[i+1]); ++i;
    }
    else if (arg.size() > 0 && arg.substr(0,1) != "-"s) {
      fnames.push_back(arg);
    }
    else {
      cerr << "Unknown option: " << arg << "\n";
      print_help(progname);
      return 1;
    }
  }

  if (fnames.size() != 2) {
    cerr << "ERROR! Please supply an input and an output file name.\n";
    return 1;
  }

  // Open file
  HighFive::FileAccessProps fprops;
  HighFive::DataTransferProps dprops;
  if (verbose) cout << "Opening file " << fnames[0] << endl;
  HighFive::File file(fnames[0], HighFive::File::ReadOnly, fprops);

  // Retrieve number of events in this file
  const size_t nevts = file.getDataSet("events").getSpace().getDimensions().front();
  if (verbose) cout << "File has " << nevts << " events" << endl;

  // Read input file header
  if (verbose) cout << "Reading input file" << endl;
  unique_ptr<LHEH5::Reader> lhe_reader = std::make_unique<LHEH5::Reader>();
  lhe_reader->readHeader(file);

  /// Extract and print format version
  const array<int,3>& version = lhe_reader->version();
  const int fmt = 100*version[0] + 10*version[1] + version[2];
  if (verbose) {
    cout << "Format version of input file: ";
    for (size_t j=0; j<version.size(); ++j) {
      if (j)  cout << ".";
      cout << version[j];
    }
    cout << endl;
  }

  /// Read file content
  size_t read_start = std::max(nskip, 0l);
  size_t read_end = nmax>=0? std::min(read_start+nmax, (size_t)nevts) : nevts;
  lhe_reader->readContent(file, read_start, read_end);

  /// Set up output file
  if (verbose) cout << "Creating output file" << endl;
  unique_ptr<LHEH5::Writer> lhe_writer = std::make_unique<LHEH5::Writer>(fnames[1],
                                                          lhe_reader->isNLO(),
                                                          lhe_reader->hasRandomNumbers(),
                                                          compress);
  lhe_writer->setHeader(lhe_reader->initData(), lhe_reader->processInfo());
  lhe_writer->initialize(lhe_reader->maxParticles(), read_end - read_start);

  /// Shuffle events if need be, then load them into the writer
  if (shuffle) {
    if (verbose) cout << "Loading shuffled events" << endl;
    vector<LHEH5::Event> events;
    events.reserve(read_end - read_start);
    for (size_t i=read_start; i<read_end; ++i) {
      events.push_back(lhe_reader->event(i));
    }
    std::shuffle(events.begin(), events.end(), std::mt19937(seed));
    for (const LHEH5::Event& e : events) { lhe_writer->load(e); }
  }
  else{
    if (verbose) cout << "Loading unshuffled events" << endl;
    for (size_t i=read_start; i<read_end; ++i) {
      lhe_writer->load(lhe_reader->event(i));
    }
  }

  // Finish up
  if (verbose) cout << "Writing events" << endl;
  lhe_writer->write();
  if (fmt > 200) {
    lhe_writer->setSummaryStatistics(lhe_reader->generatedResult(),
                                     lhe_reader->runStatistics());
  }
  if (lhe_reader->hasRandomNumbers()) {
    lhe_writer->setRandomNumbers(lhe_reader->randomNumbers(),
                                 lhe_reader->randomNumbersInfo());
  }

  return 0;
}
