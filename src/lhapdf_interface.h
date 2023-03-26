#ifndef PEPPER_LHAPDF_INTERFACE_H
#define PEPPER_LHAPDF_INTERFACE_H

#include "event_data.h"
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

class Flavour_process;

class PDF {
public:
  PDF(const Settings&, const SM_parameters&);
  bool pdf_enabled() const { return _pdf_enabled; }
  void set_fixed_scale(double scale) { fixed_scale = scale; }
  void update_weights(Event_data&, Flavour_process&) const;

private:
  /// (always) constant coupling factors
  double g_em;
  /// if fixed_scale is zero, scales are read from event data
  double fixed_scale {-1.0};
  /// if fixed_alpha_s is zero, it is evaluated dynamically using LHAPDF
  double fixed_alpha_s {-1.0};
  bool _pdf_enabled;
#if LHAPDF_FOUND
  void update_xfx(Ptcl_num, double x, double scale,
                  std::vector<double>& xfx) const;
  std::unique_ptr<LHAPDF::GridPDF> gridpdf;
  mutable std::vector<double> xfx1, xfx2, xfx_products;
#endif
};

#endif
