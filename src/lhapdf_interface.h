#ifndef BG2_LHAPDF_INTERFACE_H
#define BG2_LHAPDF_INTERFACE_H

#include "event_data.h"
#include "print.h"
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
  bool disabled;
  LHAPDF::GridPDF* gridpdf;
  int id1, id2;
  double fixed_scale;
};

#else
// Do no break everything on cuda or if no LHAPDF has been found
class PDF {
public:
  PDF(const Process&, const Settings& s, double scale = 91.8 * 91.8)
  {
    (void)scale;
    disabled = (s.pdf_disabled || s.me2_only);
    if (disabled)
      // No need to emit warnings below if PDFs are anyway explicitly disabled.
      return;
#if !LHAPDF_FOUND
    WARN("Disabling PDFs, because LHAPDF is not available.");
#elif CUDA_FOUND
    WARN("Disabling PDFs, because CUDA is enabled and we can not use LHAPDF's"
         " GPU support yet.");
#endif
  }
  void set_fixed_scale(double) {}

  void add_pdf_to_weights(Event_data&) const {};

private:
  bool disabled;
};
#endif

#endif
