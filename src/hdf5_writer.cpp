#include "hdf5_writer.h"
#include "event_data.h"
#include "process.h"
#include "settings.h"

using namespace HighFive;

Hdf5_writer::Hdf5_writer(const std::string& filename, const Settings& s,
                         const Process& proc)
    : file {std::make_unique<File>(filename, File::Truncate)},
      n_cache {static_cast<size_t>(std::min(s.batch_size * s.n_batches, 100))},
      n_written {0}
{
  evt_cache.reserve(n_cache);
  ptcl_cache.reserve(n_cache);
  write_header(s, proc);
}

Hdf5_writer::~Hdf5_writer()
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  write_cache();
  const auto t1 = std::chrono::high_resolution_clock::now();
  write_events_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);

  VERBOSE("HDF5 Event writing duration: ", write_events_duration.count() * 1e-6, " s");
}

void Hdf5_writer::write_header(const Settings& s, const Process& proc)
{
  // write version
  file->createDataSet("version", std::array<int, 3>{2, 0, 0});

  // write init data
  constexpr int n_procs {
      1}; // For now, BlockGen only supports a single process.
  std::vector<std::string> init_data_keys {
      "beamA",     "beamB",   "energyA", "energyB",           "PDFgroupA",
      "PDFgroupB", "PDFsetA", "PDFsetB", "weightingStrategy", "numProcesses"};
  std::vector<double> init_data {static_cast<double>(proc[0]),
                                 static_cast<double>(proc[1]),
                                 s.e_cms / 2.0,
                                 s.e_cms / 2.0,
                                 0,
                                 0,
                                 -1,
                                 -1,
                                 s.unweighting_disabled ? 1.0 : 3.0,
                                 n_procs};
  file->createDataSet("init", init_data)
      .createAttribute("properties", init_data_keys);

  // write process data and find n_ptcl_max
  std::vector<std::string> proc_data_keys {"procId",   "npLO",  "npNLO",
                                           "xSection", "error", "unitWeight"};
  std::vector<std::vector<double>> proc_data(n_procs,
                                             std::vector<double>(6, 0));
  for (int i {0}; i < n_procs; i++) {
    proc_data[i][0] = i + 1;
    proc_data[i][1] = proc.n_ptcl();
    // We do not support NLO processes yet.
    proc_data[i][2] = -1;
    // We do not know the MC XS mean/error/max before event generation.
    // TODO:  Fill XS, Error and w_max here. This however needs some
    // restructuring, i.e. this function can only be called after the Generator
    // instance has run its optimisation.
    proc_data[i][3] = -1;
    proc_data[i][4] = -1;
    proc_data[i][5] = -1;
    n_ptcl_max = std::max(n_ptcl_max, proc.n_ptcl());
  }
  file->createDataSet("procInfo", proc_data)
      .createAttribute("properties", proc_data_keys);

  // LHEF event information
  std::vector<std::string> evt_data_keys {
      "pid",    "nparticles", "start", "trials", "scale",
      "fscale", "rscale",     "aqed",  "aqcd",   "NOMINAL"};
  DataSetCreateProps evt_props {};
  evt_props.add(Chunking({100, evt_data_keys.size()}));
  std::vector<size_t> evt_data_dimensions_min {0, evt_data_keys.size()};
  std::vector<size_t> evt_data_dimensions_max {
      static_cast<size_t>(s.n_batches * s.batch_size), evt_data_keys.size()};
  auto evt_data_space {
      DataSpace(evt_data_dimensions_min, evt_data_dimensions_max)};
  file->createDataSet<double>("events", evt_data_space, evt_props)
      .createAttribute("events", evt_data_keys);

  // LHEF particle information
  std::vector<std::string> ptcl_data_keys {
      "id", "status", "mother1", "mother2", "color1",   "color2", "px",
      "py", "pz",     "e",       "m",       "lifetime", "spin"};
  DataSetCreateProps ptcl_props {};
  ptcl_props.add(Chunking({static_cast<size_t>(100*n_ptcl_max), evt_data_keys.size()}));
  std::vector<size_t> ptcl_data_dimensions_min {0, ptcl_data_keys.size()};
  std::vector<size_t> ptcl_data_dimensions_max {
      static_cast<size_t>(s.n_batches * s.batch_size * n_ptcl_max), ptcl_data_keys.size()};
  auto ptcl_data_space {
      DataSpace(ptcl_data_dimensions_min, ptcl_data_dimensions_max)};
  file->createDataSet<double>("particles", ptcl_data_space, ptcl_props)
      .createAttribute("properties", ptcl_data_keys);
}

void Hdf5_writer::write_n(const Event_data& evt, int n,
                          const MC_result& mc_result, int n_nonzero,
                          int n_trials)
{
  const auto t0 = std::chrono::high_resolution_clock::now();

  for (int i {0}, i_nonzero {mc_result.n_nonzero - n_nonzero}; i < n; ++i) {

    if (evt.w(i) == 0.0)
        continue;

    // The first (non-zero) event absorbs reports via its "trials" the number
    // of events that have been zero, all other will just set "trials" to 1.
    const auto n_evt_trials {(i_nonzero == mc_result.n_nonzero - n_nonzero)
                                 ? 1 + n_trials - n_nonzero
                                 : 1};

    // fill event information
    evt_cache.push_back({
         1, // pid
         static_cast<double>(evt.n_ptcl()),
         0,  // start
         static_cast<double>(n_evt_trials),
         0,  // muq2
         0,  // muf2
         0,  // mur2
         -1, // aqed
         -1, // aqcd
         evt.w(i) * evt.me2(i)
         });

    for (int p {0}; p < evt.n_ptcl(); ++p) {
      Ptcl_num ptcl_num {evt.ptcl(p)};
      int mother_p1 {0};
      int mother_p2 {0};
      Vec4 mom {evt.p(i, p)};
      if (mom[0] < 0.0) {
        ptcl_num = antiparticle(ptcl_num);
        mom *= -1;
      }
      else {
        // outgoing particles have the incoming ones as mothers
        mother_p1 = 1;
        mother_p2 = 2;
      }
      ptcl_cache.push_back({
         static_cast<double>(ptcl_num),
         1,
         static_cast<double>(mother_p1),
         static_cast<double>(mother_p2),
         -1,
         -1,
         mom[1],
         mom[2],
         mom[3],
         mom[0],
         mass(ptcl_num),
         0,
         2 * spin(ptcl_num)
      });
    }
    i_nonzero++;

    if (evt_cache.size() == n_cache)
        flush_cache();
  }

  const auto t1 = std::chrono::high_resolution_clock::now();
  write_events_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

void Hdf5_writer::flush_cache()
{
    write_cache();
    clear_cache();
}

void Hdf5_writer::write_cache()
{
  const size_t n {evt_cache.size()};
  if (n == 0)
    return;

  auto evt_data_set {file->getDataSet("events")};
  auto ptcl_data_set {file->getDataSet("particles")};

  evt_data_set.resize({n_written + n, 10});
  ptcl_data_set.resize({(n_written + n) * n_ptcl_max, 13});

  auto write_props = DataTransferProps {};
#if H5_HAVE_PARALLEL
  write_props.add(UseCollectiveIO {});
#endif

  evt_data_set
    .select({n_written, 0}, {n, 10})
    .write(evt_cache, write_props);

  ptcl_data_set
    .select({n_written * n_ptcl_max, 0}, {n * n_ptcl_max, 13})
    .write(ptcl_cache, write_props);

  n_written += n;
}

void Hdf5_writer::clear_cache()
{
  evt_cache.clear();
  ptcl_cache.clear();
}

