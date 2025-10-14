// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Christian Gütschow
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pepper/config.h"
#include "pepper/lheh5/reader.h"
#include "pepper/lheh5/writer.h"

#include "src/system.h"

#if HepMC3_FOUND
#include "HepMC3/HepMC3.h"
#include "HepMC3/GenEvent.h"
#include "HepMC3/GenRunInfo.h"
#include "HepMC3/WriterAscii.h"
#include "zstr.hpp"
#endif

#include <iomanip>
#include <iostream>
#include <random>

using namespace std;

static bool colours_enabled = should_enable_terminal_colours(stdout);

// Print usage/help message
void print_help(const string& progname) {
  cout << "Usage: " << progname << " [OPTIONS] infile.hdf5 outfile.hdf5\n"
       << "\n"
       << "Options:\n"
       << "  -h, --help      Show this help message\n"
       << "  -v, --verbose   Enable verbose output\n"
       << "  -q, --quiet     Disable all output, unless critical\n"
       << "  -n, --nevents   Restrict the maximum number of events\n"
       << "  --nskip         Skip leading NUM events\n"
       << "  -c, --compress  Compress the HDF5 dataset structures\n"
       << "  -s, --shuffle   Shuffle events in the file\n"
       << "  --seed          Set random seed for shuffling (default: 12345)\n"
       << "  --color=value   Log color treatment, use (auto|always|never) as value\n"
       << "  --force-color   Always enable colors in the logging\n"
       << "  --no-color      Always disable colors in the logging\n"
       << endl;
}

// Parse --color=auto|always|never argument
inline bool parse_color_arg(const std::string& s, bool& mode) {
  if (s == "auto")   { return false; }
  if (s == "always") { mode = true;  return false; }
  if (s == "never")  { mode = false; return false; }
  std::cerr << "ERROR: Invalid --color value: " << s << " (use auto|always|never)\n";
  return true;
}

// Print progress bar to visualise length of the procedure
void print_progress(size_t current, size_t total) {
  size_t width = 50;
  double frac = double(current) / total;
  size_t filled = size_t(frac * width + 0.5);

  std::cout << (colours_enabled ? "\r\033[K\U0001F336\uFE0F " : "\r[");
  for (size_t i = 0; i < width; ++i) {
    double t = (double)i / (width - 1);
    if (colours_enabled) {
      if (i < filled) {
        std::cout << "\033[48;2;255;" << int((1.0-t)*154.5) << ";0;m \033[0m";
      }
      else {
        std::cout << " ";
      }
    }
    else {
      cout << (i < filled ? "#" : "-");
    }
  }
  std::cout << (colours_enabled ? "\033[0m " : "] ");
  std::cout << setw(5) << fixed << setprecision(1) << (frac * 100) << "%";
  std::cout << std::flush;
}


// Utility method analogous to Python's string::endswith(str)
bool ends_with(string_view str, string_view suffix) {
  return str.size() >= suffix.size() && str.substr(str.size() - suffix.size()) == suffix;
}


// Virtual Writer base class providing a common interface for LHE- and HepMC-style writers
class Writer {
public:
  virtual void setHeader(const vector<double>&, const vector<vector<double>>&) { }
  virtual void initialize(const size_t, const size_t) { }
  virtual void load(LHEH5::Event&&, double = 0., double = 0.) = 0;
  virtual void write() { }
  virtual void setSummaryStatistics(const std::array<double,2>&, const std::array<long,3>&) { }
  virtual void setRandomNumbers(const std::vector<std::vector<double>>&,
                                const std::vector<std::vector<int>>&) { }
  virtual ~Writer() = default;
};


// Derived class specialised for LHEH5-style writing
class LHEwriter : public Writer {
public:

  LHEwriter() { }

  LHEwriter(const string& outfile, const bool hasnlo,
            const bool hasrandoms, const bool compress) {
    _writer = make_unique<LHEH5::Writer>(outfile, hasnlo, hasrandoms, compress);
  }

  void setHeader(const vector<double>& idata,
                 const vector<vector<double>>& pdata) override {
    _writer->setHeader(idata, pdata);
  }

  void initialize(const size_t max_particles, const size_t nevts) override {
    _writer->initialize(max_particles, nevts);
  }

  void load(LHEH5::Event&& e, double = 0., double = 0.) override {
    _writer->load(std::forward<LHEH5::Event>(e));
  }

  void write() override { _writer->write(); }

  void setSummaryStatistics(const std::array<double,2>& xs,
                            const std::array<long,3>& stats) override {
    _writer->setSummaryStatistics(xs, stats);
  }

  void setRandomNumbers(const std::vector<std::vector<double>>& rnd_nums,
                        const std::vector<std::vector<int>>& rnd_nums_info) override {
    _writer->setRandomNumbers(rnd_nums, rnd_nums_info);
  }

private:

  unique_ptr<LHEH5::Writer> _writer;

};


#if HepMC3_FOUND

// Derived class specialised for HepMC-style writing
template <typename T>
class HEPMCwriter : public Writer {
public:

  HEPMCwriter() : _nwritten(0) { }

  HEPMCwriter(const string& _filename, const vector<string>& wnames,
              double beam_id1, double beam_id2, double beam_en1, double beam_en2)
       : _nwritten(0), _beaminfo({beam_id1, beam_id2, beam_en1, beam_en2}) {
    // make run info
    shared_ptr<HepMC3::GenRunInfo> run_info = make_shared<HepMC3::GenRunInfo>();
    HepMC3::GenRunInfo::ToolInfo tool_info {PROJECT_NAME, PROJECT_VERSION, ""};
    run_info->tools().push_back(tool_info);
    run_info->set_weight_names(wnames);
    // make output file
    if (ends_with(_filename, ".hepmc.gz")) { // use compression
      zstream = unique_ptr<ostream>(new zstr::ofstream(_filename));
      _file = make_unique<T>(*zstream, run_info);
    }
    else { // use raw ASCII
      _file = make_unique<T>(_filename, run_info);
    }
  }

  ~HEPMCwriter() { _file->close(); }

  void load(LHEH5::Event&& e, double xs = 0., double xserr = 0.) override {

    HepMC3::GenEvent evt(HepMC3::Units::GEV, HepMC3::Units::MM);

    evt.set_event_number(++_nwritten);
    evt.weights() = e.weights();

    array<HepMC3::GenVertexPtr, 2> beams;
    beams[0] = make_shared<HepMC3::GenVertex>();
    beams[1] = make_shared<HepMC3::GenVertex>();
    beams[0]->add_particle_in(
      make_shared<HepMC3::GenParticle>(HepMC3::FourVector(0., 0., -_beaminfo[2], _beaminfo[2]), _beaminfo[0], 4)
    );
    beams[1]->add_particle_in(
      make_shared<HepMC3::GenParticle>(HepMC3::FourVector(0., 0.,  _beaminfo[3], _beaminfo[3]), _beaminfo[1], 4)
    );
    evt.add_vertex(beams[0]);
    evt.add_vertex(beams[1]);

    HepMC3::GenVertexPtr vtx = make_shared<HepMC3::GenVertex>();
    evt.add_vertex(vtx);
    for (size_t p = 0; p < e.size(); ++p) {
      const bool is_incoming(p < 2);

      // Create particle four-momentum
      HepMC3::FourVector mom{e[p].px(), e[p].py(), e[p].pz(), e[p].e()};
      if (is_incoming)  mom *= -1.0;

      // Create particle
      HepMC3::GenParticlePtr ptcl = make_shared<HepMC3::GenParticle>(mom, e[p].id(), is_incoming? 3 : 1);

      // Add to the vertex or vertices
      if (is_incoming) {
        vtx->add_particle_in(ptcl);
        beams[p]->add_particle_out(ptcl);
      }
      else {
        vtx->add_particle_out(ptcl);
      }
    }

    // Set generator cross-section
    HepMC3::GenCrossSectionPtr cross_section = make_shared<HepMC3::GenCrossSection>();
    cross_section->set_cross_section({xs}, {xserr});
    evt.add_attribute("GenCrossSection", cross_section);

    _file->write_event(std::move(evt));
  }

private:

  long unsigned int _nwritten;

  array<double, 4> _beaminfo;

  shared_ptr<HepMC3::Writer> _file{nullptr};

  unique_ptr<ostream> zstream;

};

#endif


int main(int argc, char** argv) {

  // Parse command-line arguments
  size_t seed = 12345, verbosity = 1;
  bool quiet = false, shuffle = false, compress = false;
  ssize_t nmax = -1, nskip = -1;
  string progname = argv[0];
  const vector<string> args(argv + 1, argv + argc);
  vector<string> fnames; fnames.reserve(args.size());

  int n_colour_flags {0};
  for (size_t i=0; i < args.size(); ++i) {
    const string& arg = args[i];
    if (arg == "-h" || arg == "--help") {
      print_help(progname);
      return 0;
    }
    else if (arg == "-v" || arg == "--verbose") {
      ++verbosity;
    }
    else if (arg == "-q" || arg == "--quiet") {
      quiet = true;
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
    else if (arg.rfind("--color=", 0) == 0) {
      if (parse_color_arg(arg.substr(8), colours_enabled))  return 1;
      ++n_colour_flags;
    }
    else if (arg == "--force-color") {
      colours_enabled = true;
      ++n_colour_flags;
    }
    else if (arg == "--no-color") {
      colours_enabled = false;
      ++n_colour_flags;
    }
    else if (arg == "--seed") {
      seed = stoul(args[i+1]); ++i;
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
  if (quiet)  verbosity = 0;

  if (fnames.size() != 2) {
    cerr << "ERROR! Please supply an input and an output file name.\n";
    return 1;
  }
  if (n_colour_flags > 1) {
    cerr << "ERROR! Please supply only one of --color=value, --force-color or --no-color.\n";
    return 1;
  }

  // Open file
  HighFive::FileAccessProps fprops;
  HighFive::DataTransferProps dprops;
  if (verbosity>1) cout << "Opening file " << fnames[0] << endl;
  HighFive::File file(fnames[0], HighFive::File::ReadOnly, fprops);

  // Retrieve number of events in this file
  const size_t nevts = file.getDataSet("events").getSpace().getDimensions().front();
  if (verbosity>1) cout << "File has " << nevts << " events" << endl;

  // Read input file header
  if (verbosity>1) cout << "Reading input file" << endl;
  unique_ptr<LHEH5::Reader> lhe_reader = make_unique<LHEH5::Reader>();
  lhe_reader->readHeader(file);

  /// Extract and print format version
  const array<int,3>& version = lhe_reader->version();
  const int fmt = 100*version[0] + 10*version[1] + version[2];
  if (verbosity>1) {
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

  /// Set up output file
  if (verbosity>1) cout << "Creating output file" << endl;
  unique_ptr<Writer> writer{nullptr};
  if (ends_with(fnames[1], ".hepmc.gz") || ends_with(fnames[1], ".hepmc")) {
    #if HepMC3_FOUND
    const vector<double>& init = lhe_reader->initData();
    writer = make_unique<HEPMCwriter<HepMC3::WriterAscii>>(fnames[1],
                                                           lhe_reader->weightNames(),
                                                           init[0], init[1],
                                                           init[2], init[3]);
    #else
    cerr << "ERROR! Pepper was not linked against HepMC3.\n";
    return 1;
    #endif
  }
  else {
    writer = make_unique<LHEwriter>(fnames[1], lhe_reader->isNLO(),
                                    lhe_reader->hasRandomNumbers(),
                                    compress);
  }
  writer->setHeader(lhe_reader->initData(), lhe_reader->processInfo());
  if (shuffle && verbosity>1) cout << "Shuffling enabled!" << endl;

  /// Process events in batches of 1M
  size_t batch_start = read_start;
  if (verbosity)  print_progress(batch_start, read_end);
  while (batch_start < read_end) {
    size_t batch_end = std::min(batch_start+1000000, read_end);
    size_t batch_len = batch_end - batch_start;

    lhe_reader->readContent(file, batch_start, batch_len);
    if (batch_start == read_start) {
      // assumes maxParticles is identifiable in first batch
      writer->initialize(lhe_reader->maxParticles(), read_end - read_start);
    }
    if (verbosity)  print_progress(batch_start+size_t(batch_len/2), read_end);

    /// Shuffle events if need be, then load them into the writer
    if (shuffle) {
      vector<LHEH5::Event> events;
      events.reserve(batch_len);
      for (size_t i=0; i<batch_len; ++i) {
        events.push_back(lhe_reader->event(i));
      }
      std::shuffle(events.begin(), events.end(), std::mt19937(seed));
      for (LHEH5::Event& ev : events) {
        writer->load(std::move(ev),
                     lhe_reader->crossSection(),
                     lhe_reader->crossSectionError());
      }
    }
    else{
      for (size_t i=0; i<batch_len; ++i) {
        writer->load(lhe_reader->event(i),
                     lhe_reader->crossSection(),
                     lhe_reader->crossSectionError());
      }
    }
    writer->write();

    if (verbosity)  print_progress(batch_end, read_end);
    batch_start += batch_len;
  }
  cout << endl;

  // Finish up
  if (fmt > 200) {
    if (verbosity>1) cout << "Writing summary statistics" << endl;
    writer->setSummaryStatistics(lhe_reader->generatedResult(),
                                 lhe_reader->runStatistics());
  }
  if (lhe_reader->hasRandomNumbers()) {
    if (verbosity>1) cout << "Writing random numbers" << endl;
    writer->setRandomNumbers(lhe_reader->randomNumbers(),
                             lhe_reader->randomNumbersInfo());
  }

  return 0;
}
