#ifndef BG2_CUTS_H
#define BG2_CUTS_H

#include "config.h"
#include <chrono>
#include <memory>

class Event_data;

namespace detail {
  struct Cuts_data {
    double pT_min;
    double nu_max;
    double dR_min;
  };
}

struct Cuts {
  Cuts(double pT_min, double nu_max, double dR_min);
  ~Cuts();

  void fill(Event_data&) const;

private:

#if CUDA_FOUND
  detail::Cuts_data* data;
#else
  std::unique_ptr<detail::Cuts_data> data;
#endif

  mutable std::chrono::microseconds kernel_duration {0};
};

#endif
