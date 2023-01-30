#ifndef EVENT_WRITER_H
#define EVENT_WRITER_H

#include <memory>
#include <string>

class Event_data;
class Process;
struct MC_result;
struct Settings;

enum class Event_output_format { none, debug, hepmc3, hdf5 };

class Event_writer {

public:
  virtual ~Event_writer() = default;

  // Write the first n events from Event_data, taking into account the full
  // event generation's MC_result, the number of non-zero events in the batch,
  // and the number of trials of this batch (potentially including previous
  // all-zero batches).
  // TODO: Pass a Flavour_process reference, such that we can use
  // evt.flav_channel(evt) to get the actual flavour content of the event.
  virtual void write_n(const Event_data&, int n, const MC_result&,
                       int n_nonzero, int n_trials) = 0;

  virtual bool prints_zero_events() = 0;

  virtual void set_expected_n_nonzero_per_batch(double) {};
};

std::unique_ptr<Event_writer> create_event_writer(const Settings&,
                                                  const Process&);

std::string path_with_rank_info(const std::string&);

#endif
