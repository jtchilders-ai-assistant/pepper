#include "lhapdf_interface.h"

#if LHAPDF_FOUND

PDF::PDF(const Process& proc, const Settings& s, double scale)
{
  disabled = (s.pdf_disabled || s.me2_only);
  if (disabled)
    return;
  id1 = proc[0];
  id2 = proc[1];
  gridpdf = new LHAPDF::GridPDF(s.pdfset, s.pdfmember);
  fixed_scale = scale;
}

void PDF::add_pdf_to_weights(Event_data & evt) const {
  if (disabled)
    return;
  // at some point we want this to be the sum over all PDF's of the group
  // but since there is currently no notion of a Process-group we use the
  // 'usual' way for now
  double x1, x2, xfx1, xfx2, pdffact;
  for (int i {0}; i < evt.batch_size(); ++i) {
    // this is probably not ideal, might break the lock on gpus
    // currently required because apes can produce too large momenta which
    // raises errors in LHAPDF
    if(evt.w(i) != 0.0){
      x1 = evt.x1(i);
      x2 = evt.x2(i);
      // do not add pdffactors if both x's are exactly one
      if(x1 == 1.0 and x2 == 1.0) continue;
      xfx1 = gridpdf->xfxQ2(id1,x1,fixed_scale);
      xfx2 = gridpdf->xfxQ2(id2,x2,fixed_scale);
      pdffact = xfx1 * xfx2 / (x1*x1 * x2*x2);
      evt.w(i) *= pdffact;
    }
  }
}

void PDF::set_fixed_scale(double scale) {
  fixed_scale = scale;
}


#endif
