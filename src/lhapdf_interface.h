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
  PDF(const Settings&, double scale);
  bool enabled() const { return _enabled; }
  void set_fixed_scale(double);
  void update_weights(Event_data&, Flavour_process&) const;

private:
  bool _enabled;
#if LHAPDF_FOUND
  void update_xfx(Ptcl_num, double x, std::vector<double>& xfx) const;
  std::unique_ptr<LHAPDF::GridPDF> gridpdf;
  double fixed_scale;
  mutable std::vector<double> xfx1, xfx2, xfx_products;
#endif
};

#endif
