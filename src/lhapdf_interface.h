#pragma once

#include "event_data.h"
#include "process.h"
#include "settings.h"

#if LHAPDF_FOUND

// LHAPDF
#include "LHAPDF/LHAPDF.h"
#include "LHAPDF/GridPDF.h"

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
class PDF;
// Do this gracefully if no PDF is found
#endif
