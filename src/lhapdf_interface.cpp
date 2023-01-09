#include "lhapdf_interface.h"

#if LHAPDF_FOUND
PDF::PDF(const Process& proc, const Settings& s){
  id1 =  1;
  id2 = -1;

  gridpdf = LHAPDF::GridPDF (s.pdfset, s.pdfmember);
}

void PDF::add_pdf_to_weights(Event_data & evt) {
  (void)evt;
}


#endif
