/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 * SPDX-FileCopyrightText: © 2024 Joshua Isaacson
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef VEGAS_H
#define VEGAS_H

#include "phase_space_optimiser.h"
#include "settings.h"

#include <string>
#include <vector>
#include <cstddef>

// Vegas grids live in plain host std::vector storage (LayoutLeft-compatible:
// element (j, i) at j + i*m_dim) mirrored to raw SYCL USM device buffers
// allocated on the shared pepper::sycl_engine::queue(). No Kokkos types are
// used anywhere in this class.
class Vegas : public Pepper::Phase_space_optimiser {
public:
  Vegas(int dim, const Phase_space_settings::Vegas_settings&);
  ~Vegas() override;

  void add_training_data(Event_handle&) override;
  void optimise() override;

  void map_random_numbers(Event_handle& evt) override;
  void fill_weights(Event_handle& evt) const override;

  void write(const std::string& path_stem) override;
  void read(const std::string& path_stem) override;

private:
  void Pull_everything_from_device();
  void Push_everything_to_device();
  void Reset();
  void Sync_grids();
  void Push_grid_to_device();
  std::vector<double> Serialize() const;
  void DeSerialize(std::vector<double>& x);

  // LayoutLeft-compatible host index: (j, i) -> j + i*m_dim
  static inline std::size_t L(int j, int i, int ld)
  {
    return static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * static_cast<std::size_t>(ld);
  }

  template <typename xi_type>
  void Rebin(const double rc, xi_type& xi, const std::vector<double>& p_r)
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

  // Scratch: per-(dim,event) Vegas bin index cached by map_random_numbers so
  // fill_weights/add_training_data can skip their O(log m_nd) binary search.
  // Raw USM device buffer (nullptr until first map_random_numbers call).
  mutable int* d_bin_idx {nullptr};
  mutable std::size_t d_bin_idx_size {0};

  double* d_p_xi {nullptr};
  double* d_d {nullptr};
  double* d_hit {nullptr};
  std::vector<double> h_p_xi, h_d, h_hit;
};

#endif
