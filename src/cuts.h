#ifndef CUTS_H
#define CUTS_H

#include "config.h"
#include <chrono>
#include <vector>

class Event_data;

namespace detail {
  struct Cuts_data {
    double pT_min;
    double nu_max;
    double dR_min;
  };
}

struct Cuts {
  Cuts(double pT_min, double nu_max, double dR_min) : h {pT_min, nu_max, dR_min}
  {
    initialise_device_data();
  }
  ~Cuts();

  void fill(Event_data&) const;

private:
  void initialise_device_data();

  detail::Cuts_data h;
  mutable std::chrono::microseconds kernel_duration {0};

#if CUDA_FOUND
  detail::Cuts_data* d;
#endif
};

#endif
