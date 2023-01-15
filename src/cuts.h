#ifndef BG2_CUTS_H
#define BG2_CUTS_H

#include "config.h"
#include <memory>

class Event_data;

namespace detail {
struct Cuts_data {
  double pT_min;
  double nu_max;
  double dR_min;
  double e_cms;
  double z_s_min;
  double z_s_max;
};
} // namespace detail

struct Cuts {
  Cuts(double pT_min, double nu_max, double dR_min, double e_cms,
       double z_s_min = 66., double z_s_max = 116.);
  Cuts(detail::Cuts_data);
  ~Cuts();

  void fill(Event_data&) const;

private:
#if CUDA_FOUND
  detail::Cuts_data* data;
#else
  std::unique_ptr<detail::Cuts_data> data;
#endif

  mutable double kernel_duration {0};
};

#endif
