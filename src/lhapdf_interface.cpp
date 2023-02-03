#include "lhapdf_interface.h"

#if LHAPDF_FOUND

#include "flavour_process.h"

PDF::PDF(const Settings& s, double scale)
{
  disabled = (s.pdf_disabled || s.me2_only);
  if (disabled)
    return;
  gridpdf = new LHAPDF::GridPDF(s.pdfset, s.pdfmember);
  fixed_scale = scale;
}

void PDF::update_weights(Event_data& evt) const
{
  if (disabled)
    return;
  // At some point we want this to be the sum over all PDFs of the process
  // group but since there is currently no notion of such a group we use the
  // 'usual' way for now.
  double x1, x2, xfx1, xfx2, pdffact;
  int p1 = -evt.ptcl(0) ? evt.ptcl(0) != 21 : 21;
  int p2 = -evt.ptcl(1) ? evt.ptcl(1) != 21 : 21;

  for (int i {0}; i < evt.batch_size(); ++i) {
    if (evt.w(i) != 0.0) {
      x1 = evt.x1(i);
      x2 = evt.x2(i);
      // do not add PDFs if both x1 and x2 are exactly one
      if (x1 == 1.0 and x2 == 1.0)
        continue;
      xfx1 = gridpdf->xfxQ2(p1, x1, fixed_scale);
      xfx2 = gridpdf->xfxQ2(p2, x2, fixed_scale);
      pdffact = xfx1 * xfx2 / (x1 * x1 * x2 * x2);
      evt.w(i) *= pdffact;
    }
  }
}

void PDF::set_fixed_scale(double scale) { fixed_scale = scale; }

#endif
