#ifndef COLOUR_SUMMER_H
#define COLOUR_SUMMER_H

#include "colour_factors.h"
#include "event_data.h"
#include "print.h"

class Event_data;

class Colour_summer {
public:
  Colour_summer(const std::string& proc_uid, int _n_perm, const Settings& s)
      : n_perm {_n_perm}, cf {proc_uid, n_perm, s}
  {
  }

  void reset_me2(Event_data& evt) const
  {
    const int batch_size = evt.batch_size();
    for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
      evt.me2(evt_idx) = 0.0;
    }
  }

  void update_me2(Event_data& evt, Helicity_mode hel_mode) const
  {
    const int batch_size = evt.batch_size();
    int coulor_counter {0};
    for (int i {0}; i < n_perm; ++i) {
      for (int j {i}; j < n_perm; ++j) {

        const auto c {cf[coulor_counter]};

        for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
          double me2 {0.0};
          if (i == j) {
            me2 += evt.me_real(evt_idx, i) * evt.me_real(evt_idx, i) * c;
            me2 += evt.me_imag(evt_idx, i) * evt.me_imag(evt_idx, i) * c;
          }
          else {
            me2 += 2.0 * evt.me_real(evt_idx, i) * evt.me_real(evt_idx, j) * c;
            me2 += 2.0 * evt.me_imag(evt_idx, i) * evt.me_imag(evt_idx, j) * c;
          }
          if (hel_mode == Helicity_mode::cached_summing) {
            if (i == j) {
              me2 += evt.alt_me_real(evt_idx, i) * evt.alt_me_real(evt_idx, i) * c;
              me2 += evt.alt_me_imag(evt_idx, i) * evt.alt_me_imag(evt_idx, i) * c;
            }
            else {
              me2 +=
                  2.0 * evt.alt_me_real(evt_idx, i) * evt.alt_me_real(evt_idx, j) * c;
              me2 +=
                  2.0 * evt.alt_me_imag(evt_idx, i) * evt.alt_me_imag(evt_idx, j) * c;
            }
          }
          evt.me2(evt_idx) += me2;
        }

        coulor_counter++;
      }
    }
  }

private:
  int n_perm;
  Colour_factors cf;
};

#endif
