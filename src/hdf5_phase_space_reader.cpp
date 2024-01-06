// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2024 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "hdf5_phase_space_reader.h"
#include "event_data.h"
#include "mpi.h"
#include "flavour_process.h"
#include "paths.h"
#include "settings.h"
#include "timing.h"

using namespace Paths;
using namespace HighFive;

Hdf5_phase_space_reader::Hdf5_phase_space_reader(const Flavour_process& proc,
                                                 const Settings& s)
    : Phase_space_generator {s.e_cms}
{
  // For now, we check for the implicit assumptions of Rene's sample.
  // Later, we can generalise things and/or store more metadata in the
  // samples such that we can make more informed checks.
  if (s.helicity_settings.treatment != Helicity_treatment::fixed ||
      s.helicity_settings.fixed_helicities != "+-+-+-+") {
    ERROR("Helicity settings do not match the sample's ones. Abort.");
    abort();
  }

  const std::string& filename {s.phase_space_settings.generator};

  Timer timer;
#if MPI_FOUND && H5_HAVE_PARALLEL
  INFO("Events will be read collectively from \"", filename, "\"");
  HighFive::FileAccessProps props;
  props.add(MPIOFileAccess {MPI_COMM_WORLD, MPI_INFO_NULL});
  props.add(MPIOCollectiveMetadata {});
  file = std::make_unique<File>(filename, File::ReadOnly, props);
  transfer_props.add(UseCollectiveIO {});
#else
  INFO("Events will be read from \"", filename, "\"");
  file = std::make_unique<File>(path_with_rank_info(filename), File::ReadOnly);
#endif
  timer.register_elapsed({Timing::Task::Hdf5_open});

  // calculate first and last event read by each MPI worker
  unsigned long int nevts=file->getDataSet("events").
    getSpace().getDimensions().front();
  int n_ranks {Mpi::n_ranks()};
  int rank {Mpi::rank()};
  size_t iStart=0+rank*nevts/n_ranks;
  size_t iStop=0+(rank+1)*nevts/n_ranks-1;
  if (rank==n_ranks-1) iStop=0+nevts-1;

  // now read all events (later we might only read a chunk every now and then,
  // and move the logic to fill_momenta_and_weights accordingly)
  //e->ReadEvents(file,iStart,iStop-iStart+1);
  size_t first{iStart};
  size_t n_events{iStop-iStart+1};

  // first, read event
  HighFive::DataSet events(file->getDataSet("events"));
  std::vector<size_t> eoffsets{first,0};
  std::vector<size_t> ecounts{n_events,10};
  events.select(eoffsets,ecounts).read(evts,transfer_props);

  // next, read particles
  HighFive::DataSet particles(file->getDataSet("particles"));
  std::vector<size_t> poffsets{(size_t)evts.front()[2],0};
  size_t nps(proc.n_ptcl());
  std::vector<size_t> pcounts{n_events*nps,13};
  particles.select(poffsets,pcounts).read(parts,transfer_props);
}

void Hdf5_phase_space_reader::fill_momenta_and_weights(Event_data& evt) const
{
  // TODO: read batch_size points from the file and fill data
  const int batch_size {evt.batch_size()};
  for (int i {0}; i < batch_size; ++i) {
    const int cache_idx {i + n_events_read};
    evt.w(i) = evts[cache_idx][9];
    for (int p {0}; p < evt.n_ptcl(); ++p) {
      int pidx {static_cast<int>(evts[cache_idx][2]-evts[0][2]+p)};
      const bool is_incoming {p < 2};
      evt.px(i, p) = parts[pidx][6];
      evt.py(i, p) = parts[pidx][7];
      evt.pz(i, p) = parts[pidx][8];
      evt.e(i, p) = parts[pidx][9];
      if (is_incoming) {
        evt.px(i, p) *= -1.0;
        evt.py(i, p) *= -1.0;
        evt.pz(i, p) *= -1.0;
        evt.e(i, p) *= -1.0;
      }
    }
  }
  n_events_read += batch_size;
}
