#ifndef BG2_LHAPDF_INTERFACE_H
#define BG2_LHAPDF_INTERFACE_H

#include "event_data.h"
#include "process.h"
#include "settings.h"

#if LHAPDF_FOUND && !CUDA_FOUND

// LHAPDF
#include "compiler_warning_macros.h"
BG2_SUPPRESS_COMMON_WARNINGS_PUSH
#include "LHAPDF/LHAPDF.h"
#include "LHAPDF/GridPDF.h"
BG2_SUPPRESS_COMMON_WARNINGS_POP

class PDF {
public:
  PDF(const Process &, const Settings &, double scale = 91.8*91.8);
  void set_fixed_scale(double);

  void add_pdf_to_weights(Event_data &) const;

private:
  LHAPDF::GridPDF* gridpdf;
  int id1, id2;
  double fixed_scale;
};

#else
// Do no break everything on cuda or if no LHAPDF has been found
class PDF {
public:
  PDF(const Process &, const Settings &, double scale = 91.8*91.8) { (void)scale; }
  void set_fixed_scale(double s) { (void) s; }

  void add_pdf_to_weights(Event_data & evt) const { (void) evt; };
};
#endif

#endif
