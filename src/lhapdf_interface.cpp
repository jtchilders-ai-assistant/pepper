#include "lhapdf_interface.h"

#if LHAPDF_FOUND

#include "flavour_process.h"

PDF::PDF(const Settings& s, double scale) : xfx1(13), xfx2(13)
{
  disabled = (s.pdf_disabled || s.me2_only);
  if (disabled)
    return;
  gridpdf = new LHAPDF::GridPDF(s.pdfset, s.pdfmember);
  fixed_scale = scale;
}

void PDF::update_weights(Event_data& evt, Flavour_process& flav_proc) const
{
  if (disabled)
    return;
  for (int i {0}; i < evt.batch_size(); ++i) {
    if (evt.w(i) == 0.0)
      continue;

    const double x1 {evt.x1(i)};
    const double x2 {evt.x2(i)};

    if (x1 == 1.0 and x2 == 1.0)
      continue;

    update_xfx(flav_proc[0], x1, xfx1);
    update_xfx(flav_proc[1], x2, xfx2);

    evt.w(i) *= (xfx1[pdf_id(flav_proc[0])] * xfx2[pdf_id(flav_proc[1])]) /
                (x1 * x1 * x2 * x2);
  }
}

void PDF::update_xfx(Ptcl_num p, double x, std::vector<double>& xfx) const
{
  /// fill xfx vectors in the PDF ID order [-6, -5, ..., -1, 21, 1, ... 5, 6],
  /// i.e. quark PDF values will be at vector index pid+6 and the gluon at
  /// index 6.
  if (p == GLUON) {
    xfx[6] = gridpdf->xfxQ2(x, fixed_scale, GLUON);
  }
  else {
    gridpdf->xfxQ2(x, fixed_scale, xfx);
  }
}

void PDF::set_fixed_scale(double scale) { fixed_scale = scale; }

#endif
