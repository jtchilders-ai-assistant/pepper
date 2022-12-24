#include "event_writer.h"
#include "debug_writer.h"
#include "process.h"
#include "settings.h"
#include "utilities.h"

#if HDF5_FOUND
#include "hdf5_writer.h"
#endif

#if HepMC3_FOUND
#include "hepmc3_writer.h"
#endif


Event_output_format detect_event_output_format(const std::string& filepath)
{
  if (ends_with(filepath, ".debug"))
    return Event_output_format::debug;
  if (ends_with(filepath, ".hepmc3"))
    return Event_output_format::hepmc3;
  if (ends_with(filepath, ".hdf5"))
    return Event_output_format::hdf5;
  throw std::invalid_argument {
      "`" + filepath +
      "' has no known event output extension."
      " Use `.hepmc3` or `.hdf5` (or `.debug` for debugging purposes)."};
}

std::unique_ptr<Event_writer> create_event_writer(const Settings& s,
                                                  const Process& proc)
{
  (void)proc;
  if (s.event_output_disabled)
    return nullptr;
  if (s.event_output_path != "") {
    Event_output_format format =
        detect_event_output_format(s.event_output_path);
    if (format == Event_output_format::debug) {
      return std::make_unique<Debug_writer>(s.event_output_path, s);
    }
    if (format == Event_output_format::hdf5) {
#if HDF5_FOUND
      return std::make_unique<Hdf5_writer>(s.event_output_path, s, proc);
#else
      throw std::invalid_argument {
        "Can not write to `" + s.event_output_path +
          "' because HDF5 has not been found at configuration."};
#endif
    }
    if (format == Event_output_format::hepmc3) {
#if HepMC3_FOUND
      return std::make_unique<Hepmc3_writer>(s.event_output_path);
#else
      throw std::invalid_argument {
        "Can not write to `" + s.event_output_path +
          "' because HepMC3 has not been found at configuration."};
#endif
    }
    return nullptr;
  }
  // For now, writing events to cout is only supported by HepMC3
#if HepMC3_FOUND
  return std::make_unique<Hepmc3_writer>(std::cout);
#else
  return nullptr;
#endif
}
