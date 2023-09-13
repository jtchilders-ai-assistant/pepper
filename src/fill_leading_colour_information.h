#ifndef PEPPER_FILL_LEADING_COLOUR_INFORMATION_H
#define PEPPER_FILL_LEADING_COLOUR_INFORMATION_H

#include "event_data.h"
#include "process.h"
#include "rng.h"

inline void fill_leading_colour_information_n(Event_data& evt, Process& proc,
                                              Rng& rng, int n)
{
  for (int i {0}; i < n; ++i) {
    if (evt.w(i) == 0)
      continue;

    // calculate ME2_j for the j'th permutation, if it has a non-vanishing
    // leading-colour contribution
    std::vector<double> me2_diag(evt.h.n_perm, 0.0);
    double sum {0.0};
    for (int j {0}; j < evt.h.n_perm; ++j) {
      if (!proc.colour_summer().has_nonzero_leading_colour(j))
        continue;
      me2_diag[j] = square(evt.me_real(i, j)) + square(evt.me_imag(i, j));
      sum += me2_diag[j];
      // TODO: add alt_me_[real|imag] terms if cached summing is enabled
      println(j, ": ", me2_diag[j]);
    }

    // randomly pick one permutation with weights according to the relative ME2
    // size
    const double r {sum * rng.d()};
    sum = 0.0;
    int active_perm {-1};
    for (int j {0}; j < evt.h.n_perm; ++j) {
      sum += me2_diag[j];
      if (r < sum) {
        active_perm = j;
        break;
      }
    }

    // cycle through particles and assign leading colour information
    // "To avoid confusion it is recommended that integer tags larger than
    // MAXNUP (i.e. 500) are used. The actual value of the tag has no meaning
    // beyond distinguishing the lines in a given process." [hep-ph/0109068v1]
    int open_chain_start {-1};
    int last_colour {-1};
    for (int p {0}, current_colour {500}; p < evt.n_ptcl(); ++p) {
      const int permuted_p {proc.permutations().get_qcd(active_perm, p)};
      const Ptcl_num ptcl {
        proc.current_flavour_process().particle_all_outgoing(permuted_p)};
      if (is_quark(ptcl)) {
        if (is_antiparticle(ptcl)) {
          evt.colour(permuted_p) = 0;
          evt.anticolour(permuted_p) = last_colour;
          last_colour = 0;
        }
        else {
          last_colour = ++current_colour;
          evt.colour(permuted_p) = last_colour;
          evt.anticolour(permuted_p) = 0;
        }
      } else if (ptcl == GLUON) {
        ++current_colour;
        evt.colour(permuted_p) = current_colour;
        evt.anticolour(permuted_p) = last_colour;
        if (last_colour == 0)
          open_chain_start = permuted_p;
        last_colour = current_colour;
      }
      else {
        evt.colour(permuted_p) = 0;
        evt.anticolour(permuted_p) = 0;
      }
    }
    if (open_chain_start != -1) {
      evt.anticolour(open_chain_start) = last_colour;
    }
  }
}

#endif
