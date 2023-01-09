#pragma once

#include "event_data.h"
#include "process.h"
#include "settings.h"

#if LHAPDF_FOUND

// LHAPDF
#include "LHAPDF/LHAPDF.h"
#include "LHAPDF/GridPDF.h"

class PDF {
  PDF(const Process &, const Settings &);

  void add_pdf_to_weights(Event_data &) const;

private:
  LHAPDF::GridPDF gridpdf;
  int id1, id2;
}

#else
// Do this cracefully if no PDF is found
#endif
