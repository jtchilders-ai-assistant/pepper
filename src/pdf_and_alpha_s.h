#ifndef PEPPER_PDF_AND_ALPHA_S_INTERFACE_H
#define PEPPER_PDF_AND_ALPHA_S_INTERFACE_H

#include "event_handle.h"
#include "print.h"
#include "settings.h"

// LHAPDF
#if LHAPDF_FOUND
#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include "LHAPDF/GridPDF.h"
#include "LHAPDF/LHAPDF.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_POP
#endif

class Process;

class Pdf_and_alpha_s {
public:
  Pdf_and_alpha_s(const Settings&, const SM_parameters&);
  ~Pdf_and_alpha_s();
  bool pdf_enabled() const { return _pdf_enabled; }
  void set_fixed_mu2(double mu2);
  void update_weights(Event_handle&, Process&) const;
  int lhapdf_id() const
  {
#if LHAPDF_FOUND
    if (!dummy_pdf_enabled)
      return gridpdf->lhapdfID();
#endif
    return -1;
  }
  void reset_timing() const { update_weights_duration = 0.0; }

private:
  /// (always) constant coupling factors
  double g_em;
  /// if fixed_mu2 is zero, event-specific mu2 will be read from event data
  double fixed_mu2 {-1.0};
  /// if fixed_alpha_s is zero, it is evaluated dynamically using LHAPDF
  double fixed_alpha_s {-1.0};
  bool _pdf_enabled;
#if LHAPDF_FOUND
  void update_xfx(Ptcl_num, double x, double mu2,
                  std::vector<double>& xfx) const;
  std::unique_ptr<LHAPDF::GridPDF> gridpdf;
  mutable std::vector<double> xfx1, xfx2, xfx_products;
  bool dummy_pdf_enabled {false};
#endif
  mutable double update_weights_duration {0.0};
};

#endif
