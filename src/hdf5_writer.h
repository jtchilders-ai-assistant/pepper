#ifndef BG2_HDF5_WRITER_H
#define BG2_HDF5_WRITER_H

#include "config.h"
#include "event_writer.h"
#include "highfive/H5File.hpp"
#include <chrono>
#include <string>
#include <unordered_map>

class Hdf5_writer : public Event_writer {

public:
  Hdf5_writer(const std::string& filename, const Settings&, const Process&);
  ~Hdf5_writer();

  void write_n(const Event_data&, int n, const MC_result&,
               int n_nonzero, int n_trials) override;

  bool prints_zero_events() override { return false; }

private:
  void flush_cache();
  void write_cache();
  void clear_cache();

  std::unique_ptr<HighFive::File> file;
  std::unordered_map<std::string, HighFive::DataSet> datasets;
  void write_header(const Settings&, const Process&);
  int n_ptcl_max {0};

  // Caching as implemented in the Sherpa HDF5 add-on
  size_t n_cache;
  size_t n_written;
  std::vector<std::array<double, 10>> evt_cache;
  std::vector<std::array<double, 13>> ptcl_cache;

  mutable std::chrono::microseconds write_events_duration {0};
};

#endif
