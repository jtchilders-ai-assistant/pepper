// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_PDF_AND_ALPHA_S_INTERFACE_H
#define PEPPER_PDF_AND_ALPHA_S_INTERFACE_H

#include "event_data.h"
#include "print.h"
#include "settings.h"
#include "timing.h"

// LHAPDF
#if LHAPDF_FOUND
#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include "LHAPDF/LHAPDF.h"
#include "LHAPDF/GridPDF.h"
#if CUDA_LHAPDF_FOUND
#include <thrust/device_vector.h>
#include <thrust/zip_function.h>
#endif
PEPPER_SUPPRESS_COMMON_WARNINGS_POP
#endif

class Process;
class CuPDF;

void validate_and_sync_particle_properties_with_pdf_info(const Settings&);

class Pdf_and_alpha_s {
public:
  Pdf_and_alpha_s(const Settings&, const SM_parameters&);
  ~Pdf_and_alpha_s();
  bool pdf_enabled() const { return _pdf_enabled; }
  void set_fixed_mu2(double mu2);
  void update_coupling(Event_data&, Process&) const;
  void update_pdf(Event_data&, Process&) const;
  void update_weights(Event_data&, Process&) const;

  int lhapdf_id() const
  {
#if LHAPDF_FOUND
    if (!dummy_pdf_enabled)
      return gridpdf->lhapdfID();
#endif
    return -1;
  }
  void reset_timing() const {
    fill_pdf_duration = 0.0;
    update_couplings_duration = 0.0;
  }

  // Declare whether the PDF/AlphaS weight updates will happen on the device.
  // We expose this because Generator::evaluate_points is responsible for making
  // sure that the weights are on the host or on the device, as needed.
  bool updates_weights_on_device() const;

private:

  void update_pdf_weights(Event_data&, Process&) const;
  void update_couplings(Event_data&, Process&) const;
  void set_fixed_alpha_s(Event_data& , Process& ) const;

  /// (always) constant coupling factors
  double g_em;
  /// if fixed_mu2 is zero, event-specific mu2 will be read from event data
  double fixed_mu2 {-1.0};
  /// if fixed_alpha_s is zero, it is evaluated dynamically using LHAPDF
  double fixed_alpha_s {-1.0};
  bool _pdf_enabled;

#if CUDA_LHAPDF_FOUND

  void update_xfx(Ptcl_num, double, double, std::vector<double>&) const;

  // TODO: CuPDF should be in LHAPDF namespace
  CuPDF *cuda_pdf;
  std::unique_ptr<LHAPDF::GridPDF> gridpdf;
  mutable thrust::device_vector<double> xfx_products, abs_xfx_products;

  bool dummy_pdf_enabled {false};

#elif LHAPDF_FOUND

  void update_xfx(Ptcl_num, double, double, std::vector<double>&) const;

  std::unique_ptr<LHAPDF::GridPDF> gridpdf;
  mutable std::vector<double> xfx1, xfx2, xfx_products;
  mutable bool should_update_weights_on_host {false};

  bool dummy_pdf_enabled {false};

#endif

  mutable double fill_pdf_duration {0};
  mutable double update_couplings_duration {0.0};
};

#endif
