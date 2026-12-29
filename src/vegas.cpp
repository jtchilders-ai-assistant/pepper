// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "vegas.h"

#include "event_handle.h"
#include "print.h"
#include "sycl_engine/sycl_context.h"
#include "sycl_engine/sycl_vegas.h"

#include <algorithm>
#include <iostream>
#include <fstream>
#include <cmath>

Vegas::Vegas(int dim, const Phase_space_settings::Vegas_settings& s)
    : m_nd {s.n_bins_start},
      m_dim {dim},
      m_alpha {s.alpha}
{
  const std::size_t n = static_cast<std::size_t>(m_dim) * static_cast<std::size_t>(m_nd);
  h_p_xi.assign(n, 1.0);
  h_d.assign(n, 0.0);
  h_hit.assign(n, 0.0);
  auto& q = pepper::sycl_engine::queue();
  d_p_xi = static_cast<double*>(sycl::malloc_device(n * sizeof(double), q));
  d_d    = static_cast<double*>(sycl::malloc_device(n * sizeof(double), q));
  d_hit  = static_cast<double*>(sycl::malloc_device(n * sizeof(double), q));
  if (m_nd == 1)
    return;
  if (s.n_bins_start != s.n_bins_max) {
    WARN_ONCE(
        "The settings phase_space.vegas.n_bins_start (= ", s.n_bins_start,
        ") and phase_space.vegas.n_bins_max (= ", s.n_bins_max,
        ") are not set equal. However, the VEGAS implementation of the "
        "internal \"Basic Chili\" phase-space generator "
        "does not support a variable number of bins. The value of "
        "phase_space.vegas.n_bins_max will be ignored.");
  }
  std::vector<double> r(m_nd, 1.0);
  for (int i = 0; i < m_dim; i++) {
    std::vector<double> row(m_nd);
    for (int k = 0; k < m_nd; ++k) row[k] = h_p_xi[L(i, k, m_dim)];
    Rebin(1. / double(m_nd), row, r);
    for (int k = 0; k < m_nd; ++k) h_p_xi[L(i, k, m_dim)] = row[k];
  }
  m_nc = pow(double(m_nd), double(m_dim));

  Reset();
}


Vegas::~Vegas()
{
  auto& q = pepper::sycl_engine::queue();
  if (d_p_xi) sycl::free(d_p_xi, q);
  if (d_d) sycl::free(d_d, q);
  if (d_hit) sycl::free(d_hit, q);
  if (d_bin_idx) sycl::free(d_bin_idx, q);
  d_p_xi = d_d = d_hit = nullptr;
  d_bin_idx = nullptr;
}

void Vegas::map_random_numbers(Event_handle& evt)
{
  if (m_nd == 1)
    return;
  const double* p_xi = d_p_xi;
  const auto& nd = m_nd;
  const auto& dim = m_dim;
  const int bs {evt.h.batch_size};
  if (d_bin_idx_size != static_cast<size_t>(dim) * static_cast<size_t>(bs)) {
    auto& q = pepper::sycl_engine::queue();
    if (d_bin_idx) sycl::free(d_bin_idx, q);
    d_bin_idx = static_cast<int*>(
        sycl::malloc_device(static_cast<size_t>(dim) * bs * sizeof(int), q));
    d_bin_idx_size = static_cast<size_t>(dim) * static_cast<size_t>(bs);
  }
  int* bin_idx = d_bin_idx;
  pepper::sycl_engine::fence();  // no-op on the shared in-order queue
  pepper::sycl_engine::map_random_numbers_native(
      evt.device._r.data(), p_xi, evt.h.batch_size, nd, dim, bin_idx);
  pepper::sycl_engine::fence();  // order native kernel vs subsequent kernels
}

void Vegas::fill_weights(Event_handle& evt) const
{
  if (m_nd == 1)
    return;
  const double* p_xi = d_p_xi;
  const auto& nd = m_nd;
  const int& dim = m_dim;
  const auto& nc = m_nc;
  const int* bin_idx =
      (d_bin_idx_size == static_cast<size_t>(dim) * static_cast<size_t>(evt.h.batch_size))
          ? d_bin_idx
          : nullptr;
  pepper::sycl_engine::fence();  // no-op on the shared in-order queue
  pepper::sycl_engine::fill_weights_native(
      evt.device.ps_w.data(), evt.device._r.data(), p_xi,
      evt.h.batch_size, nd, dim, nc, bin_idx);
  pepper::sycl_engine::fence();  // order native kernel vs subsequent kernels
}

void Vegas::add_training_data(Event_handle& evt)
{
  if (m_nd == 1)
    return;
  const double* p_xi = d_p_xi;
  const auto& nd = m_nd;
  const auto& dim = m_dim;
  const int* bin_idx =
      (d_bin_idx_size == static_cast<size_t>(dim) * static_cast<size_t>(evt.h.batch_size))
          ? d_bin_idx
          : nullptr;
  pepper::sycl_engine::fence();  // no-op on in-order queue; host sync otherwise
  pepper::sycl_engine::add_training_data_native(
      evt.device.w.data(), evt.device.ps_bias.data(), evt.device._r.data(),
      d_d, d_hit, p_xi, evt.h.batch_size, nd, dim,
      bin_idx);
  pepper::sycl_engine::fence();  // order native kernel vs subsequent kernels
}

void Vegas::Push_everything_to_device()
{
  auto& q = pepper::sycl_engine::queue();
  const std::size_t bytes = h_p_xi.size() * sizeof(double);
  q.memcpy(d_p_xi, h_p_xi.data(), bytes);
  q.memcpy(d_d, h_d.data(), bytes);
  q.memcpy(d_hit, h_hit.data(), bytes);
  q.wait();
}


void Vegas::Pull_everything_from_device()
{
  auto& q = pepper::sycl_engine::queue();
  const std::size_t bytes = h_p_xi.size() * sizeof(double);
  q.memcpy(h_p_xi.data(), d_p_xi, bytes);
  q.memcpy(h_d.data(), d_d, bytes);
  q.memcpy(h_hit.data(), d_hit, bytes);
  q.wait();
}


void Vegas::Reset()
{
  std::fill(h_d.begin(), h_d.end(), 0.0);
  std::fill(h_hit.begin(), h_hit.end(), 0.0);

  Push_everything_to_device();
}

void Vegas::optimise()
{
  if (m_nd == 1)
    return;

  // pull everything required from device
  Pull_everything_from_device();

  auto serialized_vegas_bins {Serialize()};
  Mpi::sum_d(serialized_vegas_bins);

  int total_hits {0};
  if(Mpi::is_main_rank()){

    DeSerialize(serialized_vegas_bins);

    // Check if the vegas has been filled properly
    for (int j=0;j<m_dim;++j) {
      for (int i=0;i<m_nd;++i) {
        total_hits += static_cast<int>(h_hit[L(j,i,m_dim)]);
      }
    }
    // If there are not enough points in the grids, we
    // wait with the training for another round
    if(total_hits < 200) {
      WARN("Skipping Vegas optimisation: too few points");
    }
    else {
      for (int j=0;j<m_dim;++j) {
        for (int i=0;i<m_nd;++i) {
          if (h_hit[L(j,i,m_dim)]) h_d[L(j,i,m_dim)]/=h_hit[L(j,i,m_dim)];
          if (h_hit[L(j,i,m_dim)]<2) h_hit[L(j,i,m_dim)]=2;
        }
      }
      double xo,xn,rc;
      std::vector<double> p_dt(m_dim,0.);
      for (int j=0;j<m_dim;j++) {
        xo=h_d[L(j,0,m_dim)];
        xn=h_d[L(j,1,m_dim)];
        h_d[L(j,0,m_dim)]=(xo+xn)/2.0;
        p_dt[j]=h_d[L(j,0,m_dim)];
        for (int i=1;i<m_nd-1;i++) {
          rc=xo+xn;
          xo=xn;
          xn=h_d[L(j,i+1,m_dim)];
          h_d[L(j,i,m_dim)] = (rc+xn)/3.0;
          p_dt[j] += h_d[L(j,i,m_dim)];
        }
        h_d[L(j,m_nd-1,m_dim)]=(xo+xn)/2.0;
        p_dt[j] += h_d[L(j,m_nd-1,m_dim)];
      }
      std::vector<double> p_r(m_nd);
      for (int j=0;j<m_dim;j++) {
        rc=0.0;
        for (int i=0;i<m_nd;i++) {
          if (h_d[L(j,i,m_dim)] < p_dt[j]*1.e-10) h_d[L(j,i,m_dim)]=p_dt[j]*1.e-10;
          p_r[i]=pow((1.0-h_d[L(j,i,m_dim)]/p_dt[j])/
            (log(p_dt[j])-log(h_d[L(j,i,m_dim)])),m_alpha);
          rc += p_r[i];
        }
        {
          std::vector<double> row(m_nd);
          for (int k = 0; k < m_nd; ++k) row[k] = h_p_xi[L(j,k,m_dim)];
          Rebin(rc/double(m_nd), row, p_r);
          for (int k = 0; k < m_nd; ++k) h_p_xi[L(j,k,m_dim)] = row[k];
        }
      }
    }
  }
  Mpi::cast_i(total_hits);
  if(total_hits > 200) {
    Reset();
  }

  Sync_grids();
}

void Vegas::Sync_grids() {
  // After performing the training, the vegas grids should
  // synchronised with all mpi ranks
#if MPI_FOUND
  std::vector<double> x(m_dim*m_nd);
  if(Mpi::is_main_rank()){
    for (int j=0;j<m_dim;++j)
      for (int i=0;i<m_nd;++i)
        x[j*m_nd+i]=h_p_xi[L(j,i,m_dim)];
  }

  Mpi::cast_d(x);

  for (int j=0;j<m_dim;++j)
    for (int i=0;i<m_nd;++i)
      h_p_xi[L(j,i,m_dim)]=x[j*m_nd+i];
  Push_grid_to_device();
#endif
}

void Vegas::write(const std::string& path_stem)
{
  if (m_nd == 1)
    return;
  std::ofstream ofile(path_stem + ".vegas");
  ofile<<m_dim<<" "<<m_nd<<std::endl;
  ofile.precision(12);
  for (int i=0;i<m_dim;i++) {
    ofile<<"(";
    for (int j=0;j<m_nd;j++) {
      if (j!=0) ofile<<",";
      ofile<<h_p_xi[L(i,j,m_dim)];
    }
    ofile<<")"<<std::endl;
  }
}

void Vegas::read(const std::string& path_stem)
{
  if (m_nd == 1)
    return;
  std::ifstream ifile(path_stem + ".vegas");
  int dim, nd;
  ifile>>dim>>nd;
  if (dim!=m_dim || nd!=m_nd) return;
  std::string buffer;
  getline(ifile,buffer);
  for (int i=0;i<m_dim;++i) {
    getline(ifile,buffer);
    size_t  a=buffer.find("(")+1;
    size_t  b=buffer.find(")");
    char * err;
    buffer=buffer.substr(a,b-a);
    for (int j=0;j<m_nd;++j) {
      size_t c=buffer.find(",");
      h_p_xi[L(i,j,m_dim)]=strtod(buffer.substr(0,c).c_str(),&err);
      buffer=buffer.substr(c+1);
    }
  }
  Reset();
  Push_grid_to_device();
}

void Vegas::Push_grid_to_device() {
  auto& q = pepper::sycl_engine::queue();
  q.memcpy(d_p_xi, h_p_xi.data(), h_p_xi.size() * sizeof(double));
  q.wait();
}

std::vector<double> Vegas::Serialize() const
{
  std::vector<double> x(2*m_dim*m_nd);
#if MPI_FOUND
  for (int j=0;j<m_dim;++j)
    for (int i=0;i<m_nd;++i) {
      x[(0*m_dim+j)*m_nd+i]=h_d[L(j,i,m_dim)];
      x[(1*m_dim+j)*m_nd+i]=h_hit[L(j,i,m_dim)];
    }
#endif
  return x;
}

void Vegas::DeSerialize(std::vector<double> &x)
{
#if MPI_FOUND
  for (int j=0;j<m_dim;++j)
    for (int i=0;i<m_nd;++i) {
      h_d[L(j,i,m_dim)]  =x[(0*m_dim+j)*m_nd+i];
      h_hit[L(j,i,m_dim)]=x[(1*m_dim+j)*m_nd+i];
    }
#else
  (void)x;
#endif
}

