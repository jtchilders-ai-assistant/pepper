#include "pdf_and_alpha_s.h"

#include "process.h"
#include "timing.h"

#include <cassert>

Pdf_and_alpha_s::Pdf_and_alpha_s(const Settings& s, const SM_parameters& sm)
    : g_em {sm.ew.g()},
      fixed_alpha_s {s.fixed_alpha_s},
      _pdf_enabled {!s.pdf_disabled && !s.me2_only}
#if LHAPDF_FOUND
      ,
      xfx1(13),
      xfx2(13)
#endif
{
  if (!_pdf_enabled && fixed_alpha_s != -1.0) {
    VERBOSE("PDF: disabled");
    return;
  }
#if LHAPDF_FOUND
  if (s.pdfset == "dummy") {
    dummy_pdf_enabled = true;
    VERBOSE("PDF: dummy, i.e. constant f(x, Q^2) = 1.0");
    if (fixed_alpha_s == -1.0) {
      WARN("A dummy PDF must be paired with a fixed value for alpha_s."
           " Will use alpha_s = 0.118.");
      fixed_alpha_s = 0.118;
    }
  }
  else {
    // since LHAPDF output can not be redirected to cerr, we can not allow it
    LHAPDF::setVerbosity(0);
    gridpdf = std::make_unique<LHAPDF::GridPDF>(s.pdfset, s.pdfmember);
    VERBOSE("PDF: ", s.pdfset, "/", s.pdfmember);
  }
#else
  WARN("Disabling PDFs and using fixed alpha_s = 0.118,"
       " because LHAPDF is not available.");
  _pdf_enabled = false;
  fixed_alpha_s = 0.118;
#endif
}

Pdf_and_alpha_s::~Pdf_and_alpha_s()
{
  using namespace Timing;
  register_duration({Task::Event_generation, Task::Pdf_and_alpha_s},
                    update_weights_duration);
}


void Pdf_and_alpha_s::set_fixed_mu2(double mu2)
{
  fixed_mu2 = mu2;
  VERBOSE("Scales: constant mu^2 = mu_F^2 = mu_R^2 = ", mu2);
#if LHAPDF_FOUND
  if (gridpdf) {
    fixed_alpha_s = gridpdf->alphasQ2(mu2);
    VERBOSE("Strong coupling: constant alpha_s(mu_R^2) = ", fixed_alpha_s);
  }
#endif
}

void Pdf_and_alpha_s::update_weights(Event_handle& evt,
                                     Process& proc) const
{
  Timer timer;
  const auto& flav_proc {proc.current_flavour_process()};
  if (fixed_alpha_s != -1.0) {
    // calculate a fixed alpha_s once and apply to all events in the batch
    const double fac {
        flav_proc.coupling_factor(alpha_to_g(fixed_alpha_s), g_em)};
    // If Chili is used, we will push weights to device later, so we update
    // them on the host for now; if it is not used, we will use
    // apply_weight_prefactor, which will dispatch to host/device as
    // appropriate.
    // Note that this is a workaround for now, while Chili can not be
    // be run on the device.
    if (proc.ps_generator().is_host_only()) {
      for(int i=0;i<(int)evt.host.w.extent(0);++i)
        evt.host.w(i) *= fac;
    }
    else {
      evt.apply_weight_prefactor(fac);
    }
    for (int i {0}; i < evt.host.batch_size; ++i) {
      evt.host.alpha_s(i) = fixed_alpha_s;
  }
    // if a fixed alpha_s is applied, and there should be no PDF, we can return
    if (!_pdf_enabled) {
      update_weights_duration += timer.elapsed();
      return;
    }
  }

#if LHAPDF_FOUND
  const int n_ptcl {flav_proc.n_ptcl()};
  const int n_channels {flav_proc.n_channels()};
  xfx_products.resize(n_channels);
  // NOTE: For now, both PDF weights and flavour process sampling are
  // host-only. This will change as soon as we begin supporting a
  // CUDA/KOKKOS-enabled LHAPDF version.
  // As an intermediary workaround, that is very inefficient, but should give
  // correct results, as long as we pull all the data required (and below push
  // back the modified weights).
  // Note that the random numbers should already have been pulled by Generator.
  // Note also, if Chili is used, x12 and w is already present on the host and
  // do not need to be pulled again.
  if (!proc.ps_generator().is_host_only()) {
    evt.pull_x12_from_device();
    evt.pull_weights_from_device();
  }
  if (fixed_mu2 == -1.0)
    evt.pull_scales_from_device();
  for (int i {0}; i < evt.host.batch_size; ++i) {
    if (evt.host.w(i) == 0.0)
      continue;

    // get dynamic or fixed mu2 value
    const double mu2 {(fixed_mu2 == -1.0) ? evt.host.mu2(i) : fixed_mu2};

    if (fixed_alpha_s == -1.0) {
      // evaluate alpha_s and apply
      const double alpha_s {gridpdf->alphasQ2(mu2)};
      const double fac {flav_proc.coupling_factor(alpha_to_g(alpha_s), g_em)};
      evt.host.w(i) *= fac;
      evt.host.alpha_s(i) = alpha_s;
    }

    const double x1 {evt.host.x1(i)};
    const double x2 {evt.host.x2(i)};

    if (!_pdf_enabled || (x1 == 1.0 && x2 == 1.0))
      continue;

    update_xfx(flav_proc[0], x1, mu2, xfx1);
    update_xfx(flav_proc[1], x2, mu2, xfx2);

    double xfx_products_sum {0.0};
    for (int j {0}; j < n_channels; ++j) {
      xfx_products[j] = xfx1[pdf_id(flav_proc[j * n_ptcl])] *
                        xfx2[pdf_id(flav_proc[j * n_ptcl + 1])];
      xfx_products_sum += xfx_products[j];
    }

    evt.host.w(i) *= (xfx_products_sum) / (x1 * x1 * x2 * x2);

    // select flavour process channel according to their PDF weight
    const double r {evt.host.r_flav_proc()};
    double selector {0.0};
    for (int j {0}; j < n_channels; ++j) {
      selector += xfx_products[j] / xfx_products_sum;
      if (selector > r) {
        evt.set_flav_channel(i, j);
        break;
      }
    }
  }
  // Since we do not yet support device-side PDF sampling, and since
  // PDF::update_weights() happens between other weight updates on the device,
  // we need to push our result back. This of course is very inefficient, but
  // should give correct results for now.
  // Note that we do not push the flav_channel data, because it anyway is only
  // read on the host at this point, specifically by the event writers, that
  // need to know which initial-state flavours to write out.
  // Note that if Chili is used, we will push later anyway.
  if (!proc.ps_generator().is_host_only()) {
    evt.push_weights_to_device();
  }
#endif
  update_weights_duration += timer.elapsed();
}

#if LHAPDF_FOUND
void Pdf_and_alpha_s::update_xfx(Ptcl_num p, double x, double mu2,
                                 std::vector<double>& xfx) const
{
  if (dummy_pdf_enabled) {
    std::fill(xfx.begin(), xfx.end(), x);
    return;
  }
  assert(gridpdf);
  /// fill xfx vectors in the PDF ID order [-6, -5, ..., -1, 21, 1, ... 5, 6],
  /// i.e. quark PDF values will be at vector index pid+6 and the gluon at
  /// index 6.
  if (p == GLUON) {
    xfx[6] = gridpdf->xfxQ2(GLUON, x, mu2);
  }
  else {
    gridpdf->xfxQ2(x, mu2, xfx);
  }
}
#endif
