/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 * SPDX-FileCopyrightText: © 2026 Beltran Fernandez Barbadillo
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_PDF_AND_ALPHA_S_INTERFACE_H
#define PEPPER_PDF_AND_ALPHA_S_INTERFACE_H

#include "event_handle.h"
#include "print.h"
#include "settings.h"

#if KOKKKOS_LHAPDF_FOUND
#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <thrust/device_vector.h>
#include <thrust/zip_function.h>
PEPPER_SUPPRESS_WARNINGS_POP
#endif

class Process;
class KKPDF;

namespace LHAPDF {
class PDF;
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
  int lhapdf_id() const;

  void reset_diagnostics() const {
    fill_pdf_duration = 0.0;
    update_couplings_duration = 0.0;
  }

  // Declare whether the PDF/AlphaS weight updates will happen on the device.
  // We expose this because Generator::evaluate_points is responsible for making
  // sure that the weights are on the host or on the device, as needed.
  bool updates_me2_on_device() const;

private:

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
  /// NLO scale multipliers (applied to sqrt(mu2)); 1.0 unless [nlo] is enabled
  double nlo_mu_r_factor {1.0};
  double nlo_mu_f_factor {1.0};
  /// are PDFs enabled? (as determined from user settings and LHAPDF_FOUND)
  bool _pdf_enabled;
  /// when using a dummy PDF, we will use x_i f(x_i, mu2) = x_i
  bool dummy_pdf_enabled {false};

  /// should we count the number of events with a negative PDF product?
  bool should_count_number_of_negative_pdf_products {false};
  mutable int n_negative {0};

#if LHAPDF_FOUND
  std::unique_ptr<LHAPDF::PDF> gridpdf;
#endif
#if KOKKOS_LHAPDF_FOUND
  std::unique_ptr<KKPDF> kk_pdf;
#endif

#if KOKKOS_LHAPDF_FOUND
  mutable Kokkos::View<double*>  xfx_products, abs_xfx_products;
  /// x1, x2 passed to LHAPDF-Kokkos, see fill_pdf_x12
  mutable Kokkos::View<double*>  pdf_x1, pdf_x2;
  /// mu2 values scaled by the NLO renormalization/factorization factors
  mutable Kokkos::View<double*>  pdf_mu2_r, pdf_mu2_f;
#else
  mutable std::vector<double> xfx1, xfx2, xfx_products;
#endif

  mutable double fill_pdf_duration {0};
  mutable double update_couplings_duration {0.0};
};

#endif
