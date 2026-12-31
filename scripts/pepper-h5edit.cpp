// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2026 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pepper/config.h"
#include "pepper/lheh5/reader.h"
#include "pepper/lheh5/writer.h"

#if HepMC3_FOUND
#include "HepMC3/HepMC3.h"
#include "HepMC3/GenEvent.h"
#include "HepMC3/GenRunInfo.h"
#include "HepMC3/WriterAscii.h"
#include "zstr.hpp"
#endif

#include <cmath>
#include <H5Epublic.h>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <unistd.h>
#include <vector>

using namespace std;

// Print usage/help message
void print_help(const string& progname) {
  cout << "Usage: " << progname << " [OPTIONS] file1.hdf5 [file2.hdf5 ...]\n"
       << "\n"
       << "Options:\n"
       << "  -h, --help      Show this help message\n"
       << "  -v, --verbose   Enable verbose output\n"
       << "  -q, --quiet     Disable all output, unless critical\n"
       << "  -o, --output    Name of the output file\n"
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

// Forward declaration for recursive vector comparison
template <typename T>
bool allApproxEqual(const vector<T>& v1, const vector<T>& v2, double tol = 1e-9);

// Utility method for comparing doubles within floating point fuzziness
inline bool approxEqual(double x, double y, double tol = 1e-9) {
  return std::abs(x - y) <= tol * std::max(1.0, std::max(std::abs(x), std::abs(y)));
}

// Utility method to recurively compare all vector elements within FP fuzziness
template <typename T>
bool allApproxEqual(const vector<T>& v1, const vector<T>& v2, double tol) {
  if (v1.size() != v2.size()) return false;
  for (size_t i = 0; i < v1.size(); ++i) {
    if constexpr (is_floating_point_v<T>) {
      if (!approxEqual(v1[i], v2[i], tol)) return false;
    }
    else if constexpr (is_same_v<T, vector<typename T::value_type>>) {
      // recursive call for nested vectors
      if (!allApproxEqual(v1[i], v2[i], tol)) return false;
    }
    else {
      static_assert(!sizeof(T*), "Unsupported element type!");
    }
  }
  return true;
}

string get_environment_variable(const string& key, const string& def)
{
  char* val = getenv(key.c_str());
  return (val == NULL) ? def : string(val);
}

bool should_enable_terminal_colours(FILE* f)
{
  return !((isatty(fileno(f)) == 0) ||
           (get_environment_variable("NO_COLOR", "") == "1") ||
           (get_environment_variable("TERM", "") == "dumb") ||
           (get_environment_variable("PEPPER_NO_COLOR", "") == "1"));
}

static bool colours_enabled = should_enable_terminal_colours(stdout);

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

// Column names of the events data set, including the weight names
vector<string> eventColumnNames(const HighFive::File& file) {
  HighFive::DataSet events(file.getDataSet("events"));
  vector<string> names;
  events.getAttribute(events.listAttributeNames().front()).read(names);
  return names;
}

// Switch HDF5 file
size_t switchFile(vector<unique_ptr<HighFive::File>>& files, unique_ptr<LHEH5::Reader>& reader) {
  files.pop_back();
  if (files.empty())  return 0;
  reader->readHeader(*files.back());
  return files.back()->getDataSet("events").getSpace().getDimensions().front();
}

// Virtual Writer base class providing a common interface for LHE- and HepMC-style writers
class Writer {
public:
  virtual void setHeader(const vector<double>&, const vector<vector<double>>&,
                         const vector<vector<int>>&, const vector<string>&) { }
  virtual void initialize(const size_t, const size_t) { }
  virtual void load(LHEH5::Event&&, double = 0., double = 0.) = 0;
  virtual void write() { }
  virtual void setSummaryStatistics(const std::array<double,2>&, const std::array<long,3>&) { }
  virtual ~Writer() = default;
};


// Derived class specialised for LHEH5-style writing
class LHEwriter : public Writer {
public:

  LHEwriter() { }

  LHEwriter(const string& outfile, const vector<string>& wnames,
            const bool hasnlo, const bool hasrandoms, const bool compress)
      : _wnames(wnames) {
    _writer = make_unique<LHEH5::Writer>(outfile, hasnlo, hasrandoms, compress);
  }

  void setHeader(const vector<double>& idata,
                 const vector<vector<double>>& pdata,
                 const vector<vector<int>>& rnd_info,
                 const vector<string>& metadata) override {
    _writer->setHeader(idata, pdata, rnd_info, metadata);
  }

  void initialize(const size_t max_particles, const size_t nevts) override {
    _writer->initialize(max_particles, nevts, _wnames);
  }

  void load(LHEH5::Event&& e, double = 0., double = 0.) override {
    _writer->load(std::forward<LHEH5::Event>(e));
  }

  void write() override { _writer->write(); }

  void setSummaryStatistics(const std::array<double,2>& xs,
                            const std::array<long,3>& stats) override {
    _writer->setSummaryStatistics(xs, stats);
  }

private:

  unique_ptr<LHEH5::Writer> _writer;

  // the weight names of the input, which are passed on unchanged
  vector<string> _wnames;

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

  /// Parse command-line arguments
  size_t seed = 12345, verbosity = 1;
  bool quiet = false, shuffle = false, compress = false;
  ssize_t nmax = -1, nskip = -1;
  string progname = argv[0], outname;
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
    else if (arg == "-o" || arg == "--output") {
      outname = args[i+1]; ++i;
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

  if (verbosity < 2)  H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);

  if (fnames.empty()) {
    cerr << "ERROR! Please supply at least one input file name.\n";
    return 1;
  }
  if (outname.empty()) {
    cerr << "ERROR! Please supply an output file name.\n";
    return 1;
  }
  if (n_colour_flags > 1) {
    cerr << "ERROR! Please supply only one of --color=value, --force-color or --no-color.\n";
    return 1;
  }

  /// Open file and work out total number of events
  size_t nevts = 0, file_end = 0, nfiles = fnames.size();
  HighFive::FileAccessProps fprops;
  HighFive::DataTransferProps dprops;
  vector<unique_ptr<HighFive::File>> files;
  files.reserve(nfiles);
  vector<double> ref_init;
  vector<vector<double>> ref_procs;
  vector<string> ref_enames;
  for (size_t i=nfiles; i>0; --i) {
    const bool useAsRef = files.empty();
    if (verbosity>1) cout << "Opening file " << fnames[i-1] << endl;
    try {
      files.push_back(make_unique<HighFive::File>(fnames[i-1], HighFive::File::ReadOnly, fprops));
    }
    catch (const HighFive::FileException& e) {
      cerr << "ERROR! " << e.what() << " - skipping." << endl;
      --nfiles;
      continue;
    }
    if (useAsRef) {
      // Retrieve reference metadata to establish compatibility between multiple files
      files[0]->getDataSet("init").read(ref_init, dprops);
      files[0]->getDataSet("procInfo").read(ref_procs, dprops);
      ref_enames = eventColumnNames(*files[0]);
    }
    else {
      // Check file is compatible with the first file
      vector<double> tmp_init;
      vector<vector<double>> tmp_procs;
      files[files.size()-1]->getDataSet("init").read(tmp_init, dprops);
      files[files.size()-1]->getDataSet("procInfo").read(tmp_procs, dprops);
      // the events of all files are written with the weight names of the
      // first one, hence they must have the same weights, in the same order
      if (!allApproxEqual(ref_init, tmp_init) || !allApproxEqual(ref_procs, tmp_procs) ||
          eventColumnNames(*files.back()) != ref_enames) {
        throw runtime_error("File \'"+fnames[i-1]+"\' incompatible with previous file(s)!");
      }
    }
    file_end = files[files.size()-1]->getDataSet("events").getSpace().getDimensions().front();
    // Increment nEvents counter
    nevts += file_end;
  }
  if (nfiles == 0) {
    cerr << "ERROR! Unable to access files.\n";
    return 1;
  }
  else if (verbosity>1) {
    cout << "Successfully opened " << nfiles << " file(s)." << endl;
  }
  if (verbosity>1) cout << "Found " << nevts << " events" << endl;
  if (nskip >= (ssize_t)nevts) {
    cerr << "ERROR! Not enough events to skip.\n";
    return 1;
  }

  /// Read input file header
  if (verbosity>1) cout << "Reading input file" << endl;
  unique_ptr<LHEH5::Reader> lhe_reader = make_unique<LHEH5::Reader>();
  lhe_reader->readHeader(*files.back());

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

  /// Work out event range to be processed
  size_t read_start = std::max(nskip, 0l);
  size_t read_end = nmax>=0? std::min(read_start+nmax, (size_t)nevts) : nevts;

  /// Set up output file
  if (verbosity>1) cout << "Creating output file" << endl;
  unique_ptr<Writer> writer{nullptr};
  if (ends_with(outname, ".hepmc.gz") || ends_with(outname, ".hepmc")) {
    #if HepMC3_FOUND
    const vector<double>& init = lhe_reader->initData();
    writer = make_unique<HEPMCwriter<HepMC3::WriterAscii>>(outname, lhe_reader->weightNames(),
                                                           init[0], init[1], init[2], init[3]);
    #else
    cerr << "ERROR! Pepper was not linked against HepMC3.\n";
    return 1;
    #endif
  }
  else {
    writer = make_unique<LHEwriter>(outname, lhe_reader->weightNames(),
                                    lhe_reader->isNLO(),
                                    lhe_reader->hasRandomNumbers(),
                                    compress);
  }
  /// Write file metadata
  writer->setHeader(lhe_reader->initData(),
                    lhe_reader->processInfo(),
                    lhe_reader->randomNumbersInfo(),
                    lhe_reader->metadata());
  if (shuffle && verbosity>1) cout << "Shuffling enabled!" << endl;

  /// Set up starting point for first batch of events, accounting
  /// for the case that more events are skipped than are present
  /// in the initial file(s)
  std::mt19937 rng(seed);
  /// Batch length: scale with the number of processes, but cap it
  /// to bound the memory used for the events held in a batch
  constexpr size_t max_batch_len = 1000000;
  constexpr size_t batch_len_per_process = 10000;
  size_t shuffle_len = min<size_t>(max_batch_len,
      batch_len_per_process*lhe_reader->numProcesses());

  if (verbosity>1) cout << "Start processing events ..." << endl;
  size_t batch_start = read_start, file_start = read_start;
  while (file_start >= file_end) {
    file_start -= file_end;
    file_end = switchFile(files, lhe_reader);
  }
  /// Process events in batches of shuffle_len
  if (verbosity)  print_progress(batch_start, read_end);
  while (batch_start < read_end) {
    size_t batch_end = std::min(batch_start+shuffle_len, read_end);
    size_t batch_len = batch_end - batch_start;
    size_t quota = batch_len; //< batch_len may span multiple files

    vector<LHEH5::Event> events;
    if (shuffle)  events.reserve(batch_len);
    while (quota > 0) {
      if (file_start == file_end) {
        file_start -= file_end;
        file_end = switchFile(files, lhe_reader);
      }
      size_t file_len = std::min(quota, file_end - file_start);

      lhe_reader->readContent(*files.back(), file_start, file_len);
      if (batch_start == read_start && quota == batch_len) {
        /// assumes maxParticles is identifiable in first batch
        writer->initialize(lhe_reader->maxParticles(), read_end - read_start);
      }

      /// if the events are meant to be shuffled, cache
      /// them in a temp container first, otherwise
      /// have the writer cache them directly
      if (shuffle) {
        for (size_t i=0; i<file_len; ++i) {
          events.push_back(lhe_reader->event(i));
        }
      }
      else {
        for (size_t i=0; i<file_len; ++i) {
          writer->load(lhe_reader->event(i),
                       lhe_reader->queriedCrossSection(),
                       lhe_reader->queriedCrossSectionError());
        }
      }
      file_start += file_len;
      quota -= file_len;
      if (verbosity) {
        // staging events is only "half" of the job, hence the factor 0.5
        print_progress(batch_start+0.5*(batch_len-quota), read_end);
      }
    } // end of batch reached?
    if (shuffle) {
      // shuffle events
      std::shuffle(events.begin(), events.end(), rng);
      // have writer cache them
      for (LHEH5::Event& ev : events) {
        writer->load(std::move(ev),
                     lhe_reader->queriedCrossSection(),
                     lhe_reader->queriedCrossSectionError());
      }
    }
    // empty cached events (i.e. the "other half" of the job)
    writer->write();

    if (verbosity)  print_progress(batch_end, read_end);
    batch_start += batch_len;
  }
  cout << endl;
  if (verbosity>1) cout << "... finished processing events!" << endl;

  if (fmt > 200) {
    if (verbosity>1) cout << "Writing summary statistics" << endl;
    writer->setSummaryStatistics({lhe_reader->queriedCrossSection(),
                                  lhe_reader->queriedCrossSectionError()},
                                 {lhe_reader->queriedNumTrials(),
                                  std::numeric_limits<long>::quiet_NaN(),
                                  lhe_reader->queriedNumEvents()});
  }

  return 0;
}
