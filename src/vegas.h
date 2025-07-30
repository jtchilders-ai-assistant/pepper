// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef VEGAS_H
#define VEGAS_H

#include "importance_sampler.h"
#include "settings.h"

#include "Kokkos_Core.hpp"

#include <string>
#include <vector>

class Vegas : public Pepper::Phase_space_optimiser {
public:
  Vegas(int dim, const Phase_space_settings::Vegas_settings&);

  void add_training_data(Event_handle&) override;
  void optimise() override;

  void map_random_numbers(Event_handle& evt) override;
  void fill_weights(Event_handle& evt) const override;

  void write(const std::string& pid) override;
  void read(const std::string& pid) override;

private:
  void Push_grid_to_device();
  void Reset();

  void DeSerialize(std::vector<double>& x);
  std::vector<double> Serialize() const;

  void Sync_grids();

  void Pull_everything_from_device();
  void Push_everything_to_device();

  template <typename xi_type>
  void Rebin(const double rc, const xi_type& xi, const std::vector<double>& p_r)
  {
    int i, k = -1;
    double dr = 0., xn = 0., xo = 0.;
    std::vector<double> xin(m_nd, 1.);
    for (i = 0; i < m_nd - 1; ++i) {
      while (rc > dr) {
        dr += p_r[++k];
        xo = xn;
        xn = xi[k];
      }
      dr -= rc;
      xin[i] = xn - (xn - xo) * dr / p_r[k];
    }
    for (i = 0; i < m_nd; i++)
      xi[i] = xin[i];
  }

  int m_nd, m_dim;
  double m_alpha, m_nc;

  Kokkos::View<double**, Kokkos::DefaultExecutionSpace::array_layout,
               Kokkos::DefaultExecutionSpace>
      d_p_xi, d_d, d_hit;
  Kokkos::View<double**, Kokkos::DefaultExecutionSpace::array_layout,
               Kokkos::HostSpace>
      h_p_xi, h_d, h_hit;
};

#endif
