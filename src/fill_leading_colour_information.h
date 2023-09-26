#ifndef PEPPER_FILL_LEADING_COLOUR_INFORMATION_H
#define PEPPER_FILL_LEADING_COLOUR_INFORMATION_H

#include "event_handle.h"
#include "process.h"
#include "rng.h"

#include <vector>

inline void fill_leading_colour_information(const Event_handle& evt, int i,
                                            const Process& proc, Rng& rng,
                                            std::vector<int>& colours,
                                            std::vector<int>& anticolours)
{
  if (evt.host.w(i) == 0)
    return;

  // calculate ME2_j for the j'th permutation, if it has a non-vanishing
  // leading-colour contribution
  std::vector<double> me2_diag(proc.permutations().n_qcd(), 0.0);
  double sum {0.0};
  for (int j {0}; j < proc.permutations().n_qcd(); ++j) {
    if (!proc.colour_summer().has_nonzero_leading_colour(j))
      continue;
    me2_diag[j] = square(evt.host.me_real(i, j)) + square(evt.host.me_imag(i, j));
    sum += me2_diag[j];
    // TODO: add alt_me_[real|imag] terms if cached summing is enabled
  }

  // randomly pick one permutation with weights according to the relative ME2
  // size
  const double r {sum * rng.d()};
  sum = 0.0;
  int active_perm {-1};
  for (int j {0}; j < proc.permutations().n_qcd(); ++j) {
    sum += me2_diag[j];
    if (r < sum) {
      active_perm = j;
      break;
    }
  }

  // get the actual permutation for the given flavour process channel
  std::vector<int> perm =
      proc.permutations().mapped_qcd_permutation_for_flavour_process(
          proc.current_flavour_process(), evt.host.flav_channels(i), active_perm);

  // cycle through particles and assign leading colour information
  // "To avoid confusion it is recommended that integer tags larger than
  // MAXNUP (i.e. 500) are used. The actual value of the tag has no meaning
  // beyond distinguishing the lines in a given process." [hep-ph/0109068v1]
  int last_colour {-1};
  for (int p {0}, current_colour {500}; p < evt.host.n_ptcl; ++p) {
    const int permuted_p {perm[p]};
    Ptcl_num ptcl {proc.current_flavour_process().unmapped_ptcl(
        evt.host.flav_channels(i), permuted_p)};
    if (permuted_p < 2)
      ptcl = antiparticle(ptcl);
    if (is_quark(ptcl)) {
      if (is_antiparticle(ptcl)) {
        colours[permuted_p] = 0;
        ++current_colour;
        anticolours[permuted_p] = current_colour;
        last_colour = current_colour;
      }
      else {
        anticolours[permuted_p] = 0;
        if (last_colour > 0) {
          colours[permuted_p] = last_colour;
        }
      }
    } else if (ptcl == GLUON) {
      ++current_colour;
      anticolours[permuted_p] = current_colour;
      colours[permuted_p] = last_colour;
      last_colour = current_colour;
    }
    else {
      colours[permuted_p] = 0;
      anticolours[permuted_p] = 0;
    }
  }
  colours[perm[0]] = last_colour;
}

#endif
