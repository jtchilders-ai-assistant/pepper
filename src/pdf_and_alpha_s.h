/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_PDF_AND_ALPHA_S_INTERFACE_H
#define PEPPER_PDF_AND_ALPHA_S_INTERFACE_H

#include "event_handle.h"
#include "print.h"
#include "settings.h"
#include "sycl_engine/sycl_buffer.h"
#include "sycl_engine/sycl_context.h"
#include "timing.h"

// LHAPDF
#if LHAPDF_FOUND
#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include "LHAPDF/LHAPDF.h"
#include "LHAPDF/GridPDF.h"
#if KOKKKOS_LHAPDF_FOUND
#include <thrust/device_vector.h>
#include <thrust/zip_function.h>
#endif
PEPPER_SUPPRESS_WARNINGS_POP
#endif

class Process;
class KKPDF;

namespace pepper::sycl_engine {
class Pdf_grid;
}

void validate_and_sync_particle_properties_with_pdf_info(const Settings&);

class Pdf_and_alpha_s {
public:
  Pdf_and_alpha_s(const Settings&);
  ~Pdf_and_alpha_s();
  bool pdf_enabled() const { return _pdf_enabled; }
  void set_fixed_mu2(double mu2);
  void update_couplings(Event_handle&, Process&) const;
  void update_pdf(Event_handle&, Process&) const;
  void update_me2(Event_handle&, Process&) const;

  int lhapdf_id() const
  {
#if LHAPDF_FOUND
    if (gridpdf && !dummy_pdf_enabled)
      return gridpdf->lhapdfID();
#endif
    return -1;
  }
  void reset_diagnostics() const {
    fill_pdf_duration = 0.0;
    update_couplings_duration = 0.0;
  }

  // Declare whether the PDF/AlphaS weight updates will happen on the device.
  // We expose this because Generator::evaluate_points is responsible for making
  // sure that the weights are on the host or on the device, as needed.
  bool updates_me2_on_device() const;

private:

  static constexpr bool device_pdf_enabled() noexcept
  {
    return PEPPER_LHAPDF_DEVICE_ENABLED != 0;
  }

  void enable_dummy_pdf();
  void set_fixed_alpha_s(Event_handle& , Process& ) const;
  void update_pdf_weights(Event_handle&, Process&) const;
  void update_xfx(Ptcl_num, double, double, std::vector<double>&) const;

  /// (always) constant coupling factors
  double g_em;
  /// if fixed_mu2 is zero, event-specific mu2 will be read from event data
  double fixed_mu2 {-1.0};
  /// if fixed_alpha_s is zero, it is evaluated dynamically using LHAPDF
  double fixed_alpha_s {-1.0};
  /// are PDFs enabled? (as determined from user settings and LHAPDF_FOUND)
  bool _pdf_enabled;
  /// when using a dummy PDF, we will use x_i f(x_i, mu2) = x_i
  bool dummy_pdf_enabled {false};

  /// should we count the number of events with a negative PDF product?
  bool should_count_number_of_negative_pdf_products {false};
  mutable int n_negative {0};

#if PEPPER_LHAPDF_DEVICE_ENABLED
#if PEPPER_HAS_NATIVE_SYCL
  // Native SYCL log-cubic PDF grid (replaces KKPDF on SYCL builds).
  std::unique_ptr<pepper::sycl_engine::Pdf_grid> sycl_pdf;
#else
  // TODO: KKPDF should be in LHAPDF namespace
  KKPDF* kk_pdf {nullptr};
#endif
  std::unique_ptr<LHAPDF::GridPDF> gridpdf;
#elif LHAPDF_FOUND
  std::unique_ptr<LHAPDF::GridPDF> gridpdf;
#endif

#if PEPPER_LHAPDF_DEVICE_ENABLED
#if PEPPER_HAS_NATIVE_SYCL
  // USM-backed per-event/product/cache buffers on the standalone engine queue.
  mutable pepper::sycl_engine::DeviceBuffer1D<double>
      xfx_products, abs_xfx_products;
  mutable pepper::sycl_engine::DeviceBuffer1D<double> abs_xfx_per_channel;
  mutable pepper::sycl_engine::DeviceBuffer1D<double> xfx_cache1, xfx_cache2;
#else
  mutable Kokkos::View<double*>  xfx_products, abs_xfx_products;
  /// per-channel |xfx1*xfx2| values cached during the first PDF pass, reused
  /// by the flavour-channel selection pass to avoid a second xfxQ2 evaluation
  mutable Kokkos::View<double*>  abs_xfx_per_channel;
  /// per-flavour xfx slices (slot layout: [pid+6], gluon at slot 6), filled
  /// once per batch and shared across all flavour channels. Same view type as
  /// the device xfx1/xfx2 views consumed by KKPDF::xfxQ2.
  mutable Kokkos::View<double*, Kokkos::DefaultExecutionSpace::array_layout,
                       Kokkos::DefaultExecutionSpace::memory_space>
      xfx_cache1, xfx_cache2;
#endif
#else
  mutable std::vector<double> xfx1, xfx2, xfx_products;
#endif

  mutable double fill_pdf_duration {0};
  mutable double update_couplings_duration {0.0};
};

#endif
