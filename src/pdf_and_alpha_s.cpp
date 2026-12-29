// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pdf_and_alpha_s.h"

#include "pepper/config.h"

#include "sycl_engine/sycl_pdf_alphas.h"
#include "sycl_engine/sycl_context.h"
#include "sycl_engine/sycl_pdf_grid.h"

#include "citations.h"
#include "diagnostics.h"
#include "event_handle.h"
#include "process.h"
#include "settings.h"
#include "sm.h"
#include "timing.h"
#include "utilities.h"
#include "run_statistics.h"

#if PEPPER_LHAPDF_DEVICE_ENABLED
#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#if !PEPPER_HAS_NATIVE_SYCL
#include "LHAPDF/KKPDF.h"
#endif
PEPPER_SUPPRESS_WARNINGS_POP
#include "pdf_and_alpha_s_kernel.h"
#endif

#include <cassert>

void validate_and_sync_particle_properties_with_pdf_info(const Settings& s)
{
  if (s.pdf_disabled || s.me2_only || s.pdfset == "dummy")
    return;
#if LHAPDF_FOUND
  INFO("PDF: ", s.pdfset, "/", s.pdfmember);
  LHAPDF::PDFInfo pdfinfo {s.pdfset, s.pdfmember};
  if (pdfinfo.has_key("MTop"))
    sm_properties::getInstance().set_mass(TOP_QUARK, pdfinfo.get_entry_as<double>("MTop"));
  if (pdfinfo.has_key("MZ"))
    sm_properties::getInstance().set_mass(Z, pdfinfo.get_entry_as<double>("MZ"));
  if (pdfinfo.has_key("NumFlavors")) {
    const int n_flav {pdfinfo.get_entry_as<int>("NumFlavors")};
    if (n_flav != 5) {
      ERROR("The selected PDF set ", s.pdfset, " has ", n_flav,
            " quark flavours, but Pepper only supports 5.");
      std::exit(1);
    }
  }
  if (pdfinfo.has_key("Particle")) {
    const int p {pdfinfo.get_entry_as<int>("Particle")};
    if (p != 2212) {
      ERROR("The selected PDF set ", s.pdfset, " is for \"", p,
            "\" particles, but Pepper only supports 2212 (protons).");
      std::exit(1);
    }
  }
  if (pdfinfo.has_key("Reference")) {
    std::string label {s.pdfset};
    replace_all(label, "_", "\\_");
    Citations::register_citation(label, pdfinfo.get_entry("Reference"));
  }
#endif
}

Pdf_and_alpha_s::Pdf_and_alpha_s(const Settings& s)
    : g_em {sm_properties::getInstance().hg_em()},
      fixed_alpha_s {s.fixed_alpha_s},
      _pdf_enabled {!s.pdf_disabled && !s.me2_only},
      should_count_number_of_negative_pdf_products {s.diagnostics &
                                                    Diagnostic::negative_events}
{
  if (!_pdf_enabled && fixed_alpha_s != -1.0) {
    INFO("PDF: disabled");
    return;
  }
#if LHAPDF_FOUND
  if (s.pdfset != "dummy")
    Citations::register_citation("LHAPDF v6", "Buckley:2014ana");
#if PEPPER_LHAPDF_DEVICE_ENABLED
  if (s.pdfset == "dummy") {
    ERROR("CUDA runs do not yet support dummy PDFs.");
    std::exit(1);
  }
  LHAPDF::setVerbosity(0);
#if PEPPER_HAS_NATIVE_SYCL
  sycl_pdf = std::make_unique<pepper::sycl_engine::Pdf_grid>(s.pdfset,
                                                             s.pdfmember);
#else
  kk_pdf = new KKPDF(s.pdfset, s.pdfmember);
#endif
  gridpdf  = std::make_unique<LHAPDF::GridPDF>(s.pdfset, s.pdfmember);
#if PEPPER_HAS_NATIVE_SYCL
  xfx_products.allocate(static_cast<std::size_t>(s.batch_size));
  abs_xfx_products.allocate(static_cast<std::size_t>(s.batch_size));
#else
  Kokkos::resize(Kokkos::WithoutInitializing, xfx_products, s.batch_size);
  Kokkos::resize(Kokkos::WithoutInitializing, abs_xfx_products, s.batch_size);
#endif
#else
  xfx1.resize(13);
  xfx2.resize(13);
  if (s.pdfset == "dummy") {
    enable_dummy_pdf();
  }
  else {
    // since LHAPDF output can not be redirected to cerr, we can not allow it
    LHAPDF::setVerbosity(0);
    gridpdf = std::make_unique<LHAPDF::GridPDF>(s.pdfset, s.pdfmember);
  }
#endif
#else
  // without LHAPDF, the best we can do is to allow using a dummy PDF
  if (s.pdfset == "dummy") {
    xfx1.resize(13);
    xfx2.resize(13);
    enable_dummy_pdf();
  }
  else {
    WARN("Disabling PDFs and using fixed alpha_s = 0.118,"
         " because LHAPDF is not available.");
    _pdf_enabled = false;
    fixed_alpha_s = 0.118;
  }
#endif
}

Pdf_and_alpha_s::~Pdf_and_alpha_s()
{
  using namespace Timing;
  register_duration({Task::Event_generation, Task::Pdf_and_alpha_s},
                    fill_pdf_duration + update_couplings_duration);
  register_duration({Task::Event_generation, Task::Pdf_and_alpha_s, Task::Pdf},
                    fill_pdf_duration);
  register_duration({Task::Event_generation, Task::Pdf_and_alpha_s, Task::Alpha_s},
                    update_couplings_duration);
  if (should_count_number_of_negative_pdf_products) {
    Run_statistics::register_occurences("Negative-PDF events", n_negative);
  }
#if PEPPER_LHAPDF_DEVICE_ENABLED && !PEPPER_HAS_NATIVE_SYCL
  delete kk_pdf;
  kk_pdf = nullptr;
#endif
}

void Pdf_and_alpha_s::enable_dummy_pdf()
{
  dummy_pdf_enabled = true;
  VERBOSE("PDF: dummy, i.e. constant f(x, Q^2) = 1.0");
  if (fixed_alpha_s == -1.0) {
    WARN("A dummy PDF must be paired with a fixed value for alpha_s."
         " Will use alpha_s = 0.118.");
    fixed_alpha_s = 0.118;
  }
}

bool Pdf_and_alpha_s::updates_me2_on_device() const
{
  if constexpr (device_pdf_enabled()) {
    // If running with device-enabled LHAPDF,
    // we will always update ME2 values on the device.
    return true;
  }
  else {
    // Otherwise, we might still update ME2 values on the device,
    // but only if the only thing we have to do
    // is to apply a constant coupling factor via set_fixed_alpha_s().
    return (fixed_alpha_s != -1.0 && !_pdf_enabled);
  }
}

void Pdf_and_alpha_s::update_me2(Event_handle& evt, Process& proc) const
{
  Kokkos::Profiling::pushRegion("Pdf_and_alpha_s::update_me2");
  Timer timer;

#if !PEPPER_LHAPDF_DEVICE_ENABLED
  // If we update phase-space weights on the host,
  // we need to make sure that we pull all the data needed:
  // - If the phase-space generation happens on-device,
  //   we need to pull x12 data.
  // - If there are dynamic scales, we need to pull them, too.
  // Note that the random numbers, required for flavour channel sampling,
  // should already have been pulled by Generator.
  if (!updates_me2_on_device()) {
    if (_pdf_enabled && !proc.ps_generator().is_host_only())
      evt.pull_x12_from_device();
    if (fixed_mu2 == -1.0)
      evt.pull_scales_from_device();
  }
#endif

  // couplings
  if (fixed_alpha_s != -1.0) {
    set_fixed_alpha_s(evt, proc);
  } else {
    update_couplings(evt, proc);
  }
  update_couplings_duration += timer.elapsed();
  timer.reset();

  // Pdfs
  if(_pdf_enabled) {
    update_pdf(evt,proc);
  }

#if !PEPPER_LHAPDF_DEVICE_ENABLED
  // If we update phase-space weights on the host,
  // we need to make sure that we push all the data generated.
  // Note that we do not push the `flav_channel` data, because it anyway is only
  // read on the host at this point. Specifically by the event writers,
  // which need to know which initial-state flavours to write out,
  // and by the leading-colour filling, which needs to know
  // the actual unmapped flavour structure.
  if (!updates_me2_on_device()) {
    if (fixed_alpha_s == -1.0)
      evt.push_alpha_s_to_device();
  }
#endif

  fill_pdf_duration += timer.elapsed();
  Kokkos::Profiling::popRegion();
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

void Pdf_and_alpha_s::set_fixed_alpha_s(Event_handle& evt, Process& proc) const
{
  const auto& flav_proc {proc.current_flavour_process()};
  // calculate a fixed alpha_s once and apply to all events in the batch
  const double fac {
    flav_proc.coupling_factor(alpha_to_g(fixed_alpha_s), g_em)};
#if PEPPER_LHAPDF_DEVICE_ENABLED
  evt.apply_me2_prefactor(fac);
#else
  if (!updates_me2_on_device()) {
    for (int i = 0; i < (int)evt.h.me2.extent(0); ++i)
      evt.h.me2(i) *= fac;
  }
  else {
    evt.apply_me2_prefactor(fac);
  }
#endif
  evt.set_fixed_alpha_s(fixed_alpha_s);
}

void Pdf_and_alpha_s::update_couplings(Event_handle& evt, Process& proc) const
{
#if !LHAPDF_FOUND
  // update_couplings should not have been called if !LHAPDF_FOUND;
  // this should be prevented by setting fixed_alpha_s = 0.118 in the ctor
  (void)evt;
  (void)proc;
  assert(false);
#else
  const auto& flav_proc {proc.current_flavour_process()};
#if PEPPER_LHAPDF_DEVICE_ENABLED
#if PEPPER_HAS_NATIVE_SYCL
  sycl_pdf->alphasQ2(evt.device.mu2.data(), evt.device.alpha_s.data(),
                     static_cast<int>(evt.device.mu2.extent(0)));
#else
  kk_pdf->alphasQ2(evt.device.mu2, evt.device.alpha_s);
#endif
  const auto& _g_em {g_em};
  const auto& _n_lepton_pairs {flav_proc.n_lepton_pairs()};
#if PEPPER_HAS_NATIVE_SYCL
  pepper::sycl_engine::apply_coupling_factor(
      evt.device.me2.data(), evt.device.alpha_s.data(), evt.device.w.data(),
      evt.n_ptcl(), _g_em, _n_lepton_pairs,
      static_cast<int>(evt.device.w.extent(0)));
#else
  RUN_KERNEL(compute_coupling_factor_kernel, evt, _g_em, _n_lepton_pairs);
#endif
  // In-order queue: host does not read results before a synchronizing call.
#else
  for (int i {0}; i < evt.h.batch_size; ++i) {
    if (evt.h.w(i) == 0.0)
      continue;

    // get dynamic or fixed mu2 value
    const double mu2 {(fixed_mu2 == -1.0) ? evt.h.mu2(i) : fixed_mu2};

    // evaluate alpha_s and apply
    const double alpha_s {gridpdf->alphasQ2(mu2)};
    const double fac {flav_proc.coupling_factor(alpha_to_g(alpha_s), g_em)};
    evt.h.me2(i) *= fac;
    evt.h.alpha_s(i) = alpha_s;
  }
#endif
#endif
}

void Pdf_and_alpha_s::update_pdf(Event_handle& evt,
				 Process& proc) const
{
  const auto& flav_proc {proc.current_flavour_process()};
  const int n_ptcl {flav_proc.n_ptcl()};
  const int n_channels {flav_proc.n_channels()};

#if PEPPER_LHAPDF_DEVICE_ENABLED
#if PEPPER_HAS_NATIVE_SYCL
  const int batch_size {evt.h.batch_size};
  const size_t cache_size {static_cast<size_t>(n_channels) *
                            static_cast<size_t>(batch_size)};
  if (abs_xfx_per_channel.extent(0) != cache_size)
    abs_xfx_per_channel.allocate(cache_size);
  // Native SYCL fused path: no deep_copy zero fills needed (first channel assigns).
  double* xfx_ptr {xfx_products.data()};
  double* abs_xfx_ptr {abs_xfx_products.data()};
  // Evaluate each unique flavour in any channel only once per batch and cache
  // the per-flavour grids (slot layout: [pid+6] with the gluon at slot 6,
  // matching the xfx slot convention used elsewhere in Pepper). Channels then
  // read the cached slices instead of re-interpolating the same (pid, x, mu2)
  // for every channel; identical kernel math per slice, so results are
  // bitwise identical to per-channel xfxQ2 calls.
  const size_t flavour_cache_size {13ull * static_cast<size_t>(batch_size)};
  if (xfx_cache1.extent(0) != flavour_cache_size) {
    xfx_cache1.allocate(flavour_cache_size);
    xfx_cache2.allocate(flavour_cache_size);
  }
  const auto slot_of = [](const int pid) { return (pid == 21) ? 6 : pid + 6; };
  bool flavours_supported {true};
  bool slot_used[13] = {};
  for (int j {0}; j < n_channels; ++j) {
    for (int s {0}; s < 2; ++s) {
      const int pid {flav_proc[j * n_ptcl + s]};
      if ((pid >= -6 && pid <= 6 && pid != 0) || pid == 21) {
        slot_used[slot_of(pid)] = true;
      } else {
        flavours_supported = false;
      }
    }
  }
  const double* r_flav_proc_row {
    evt.device._r.data() +
    static_cast<size_t>(evt.device.n_phase_space_random_numbers + 1) *
        static_cast<size_t>(batch_size)};
  if (flavours_supported) {
    // Four bits per selected slot (value = slot + 1); the zero terminator is
    // implicit after the highest selected slot.  Slot s already encodes the
    // LHAPDF flavour, so the device side needs no pid/pointer lookup arrays.
    std::uint64_t packed_slots {0};
    int n_slots {0};
    for (int slot {0}; slot < 13; ++slot) {
      if (!slot_used[slot])
        continue;
      packed_slots |= static_cast<std::uint64_t>(slot + 1)
                      << (4 * n_slots);
      ++n_slots;
    }
    // One native launch evaluates every used flavour for both beams: the
    // Q^2 cell search and Hermite basis are shared across flavours and x1/x2.
    sycl_pdf->xfxQ2_fused(evt.device.x1.data(), evt.device.x2.data(),
                          evt.device.mu2.data(), packed_slots,
                          xfx_cache1.data(), xfx_cache2.data(), batch_size);
    if (n_channels > 0 &&
        n_channels <= pepper::sycl_engine::PdfChannelMap::max_channels) {
      // One launch for all channel accumulations and the apply/selection
      // tail; the per-channel absolute products stay in registers.
      pepper::sycl_engine::PdfChannelMap channel_map;
      channel_map.n_channels = n_channels;
      for (int j {0}; j < n_channels; ++j) {
        channel_map.slot1[j] = slot_of(flav_proc[j * n_ptcl]);
        channel_map.slot2[j] = slot_of(flav_proc[j * n_ptcl + 1]);
      }
      pepper::sycl_engine::pdf_fused_tail(
          xfx_ptr, abs_xfx_ptr, xfx_cache1.data(), xfx_cache2.data(),
          channel_map, evt.device.me2.data(), evt.device.x1.data(),
          evt.device.x2.data(), evt.device.w.data(), r_flav_proc_row,
          evt.device.flav_channels.data(), batch_size);
    } else {
      for (int j {0}; j < n_channels; ++j) {
        const auto f1 = flav_proc[j * n_ptcl];
        const auto f2 = flav_proc[j * n_ptcl + 1];
        const int s1 {slot_of(f1)};
        const int s2 {slot_of(f2)};
        const int cache_offset {j * batch_size};
        pepper::sycl_engine::pdf_combine_xfxs(
            xfx_ptr, abs_xfx_ptr, abs_xfx_per_channel.data() + cache_offset,
            xfx_cache1.data() + static_cast<size_t>(s1) * batch_size,
            xfx_cache2.data() + static_cast<size_t>(s2) * batch_size,
            batch_size, j == 0);
      }
      pepper::sycl_engine::pdf_apply_and_select_flavour(
          evt.device.me2.data(), abs_xfx_ptr, xfx_ptr, evt.device.x1.data(),
          evt.device.x2.data(), evt.device.w.data(), r_flav_proc_row,
          abs_xfx_per_channel.data(), n_channels,
          evt.device.flav_channels.data(), batch_size);
    }
  } else {
    for (int j {0}; j < n_channels; ++j) {
      const auto f1 = flav_proc[j * n_ptcl];
      const auto f2 = flav_proc[j * n_ptcl + 1];
      sycl_pdf->xfxQ2(evt.device.x1.data(), evt.device.mu2.data(),
                    evt.device.xfx1.data(), f1, batch_size);
      sycl_pdf->xfxQ2(evt.device.x2.data(), evt.device.mu2.data(),
                      evt.device.xfx2.data(), f2, batch_size);
      const int cache_offset {j * batch_size};
      pepper::sycl_engine::pdf_combine_xfxs(
          xfx_ptr, abs_xfx_ptr, abs_xfx_per_channel.data() + cache_offset,
          evt.device.xfx1.data(), evt.device.xfx2.data(), batch_size,
          j == 0);
    }
  }

  if (!flavours_supported)
    pepper::sycl_engine::pdf_apply_and_select_flavour(
        evt.device.me2.data(), abs_xfx_ptr, xfx_ptr, evt.device.x1.data(),
        evt.device.x2.data(), evt.device.w.data(), r_flav_proc_row,
        abs_xfx_per_channel.data(), n_channels,
        evt.device.flav_channels.data(), batch_size);
  pepper::sycl_engine::fence();  // no-op on in-order queue; host sync otherwise

  if (should_count_number_of_negative_pdf_products) {
    n_negative += pepper::sycl_engine::count_negative_xfx(
        xfx_products.data(), static_cast<std::size_t>(xfx_products.extent(0)));
  }
#else
  // No pre-zeroing: the first channel's kernel initializes the products.
  const int batch_size {evt.h.batch_size};
  const size_t cache_size {static_cast<size_t>(n_channels) *
                           static_cast<size_t>(batch_size)};
  if (abs_xfx_per_channel.extent(0) != cache_size)
    Kokkos::resize(Kokkos::WithoutInitializing, abs_xfx_per_channel, cache_size);
  for (int j {0}; j < n_channels; ++j) {
    const auto f1 = flav_proc[j * n_ptcl];
    const auto f2 = flav_proc[j * n_ptcl + 1];
    kk_pdf->xfxQ2(evt.device.x1, evt.device.mu2, evt.device.xfx1, f1);
    kk_pdf->xfxQ2(evt.device.x2, evt.device.mu2, evt.device.xfx2, f2);
    const auto& _xfx_products {xfx_products};
    const auto& _abs_xfx_products {abs_xfx_products};
    const auto& _abs_xfx_cache {abs_xfx_per_channel};
    const int cache_offset {j * batch_size};
    const int is_first_channel {j == 0 ? 1 : 0};
    RUN_KERNEL(combine_xfxs, evt, _xfx_products, is_first_channel);
    RUN_KERNEL(combine_abs_xfxs_cached, evt, _abs_xfx_products, _abs_xfx_cache,
               cache_offset, is_first_channel);
  }

  const auto& _xfx_products {xfx_products};
  const auto& _abs_xfx_products {abs_xfx_products};
  RUN_KERNEL(apply_pdf_to_me2_and_prepare_flavour_channel_selection, evt,
             _xfx_products, _abs_xfx_products);
  // In-order queue: the optional parallel_reduce below synchronizes itself.

  if (should_count_number_of_negative_pdf_products) {
    Kokkos::parallel_reduce(
        __func__, _xfx_products.extent(0),
        [=](const int& evt_idx, int& n) {
          if (_xfx_products(evt_idx) < 0)
            n++;
        },
        n_negative);
  }

  for (int j {0}; j < n_channels; ++j) {
    // reuse the per-channel |xfx1*xfx2| cached during the accumulation pass
    // instead of re-evaluating the PDFs
    const auto& _ab_xfx_products {abs_xfx_products};
    const auto& _abs_xfx_cache {abs_xfx_per_channel};
    const int cache_offset {j * batch_size};
    RUN_KERNEL(flavour_channel_selection_cached_kernel, evt, _ab_xfx_products,
               _abs_xfx_cache, cache_offset, j);
  }
  // In-order queue: host reads device data only via synchronizing copies
  // (pull_me2_from_device / parallel_reduce), so no host fence is needed.
#endif // PEPPER_HAS_NATIVE_SYCL
#else

  xfx_products.resize(n_channels);

  for (int i {0}; i < evt.h.batch_size; ++i) {
    if (evt.h.w(i) == 0.0)
      continue;

    // get dynamic or fixed mu2 value
    const double mu2 {(fixed_mu2 == -1.0) ? evt.h.mu2(i) : fixed_mu2};

    const double x1 {evt.h.x1(i)};
    const double x2 {evt.h.x2(i)};

    if (x1 == 1.0 && x2 == 1.0)
      continue;

    update_xfx(flav_proc[0], x1, mu2, xfx1);
    update_xfx(flav_proc[1], x2, mu2, xfx2);

    double xfx_products_sum {0.0};
    double abs_xfx_products_sum {0.0};
    for (int j {0}; j < n_channels; ++j) {
      xfx_products[j] = xfx1[pdf_id(flav_proc[j * n_ptcl])] *
                        xfx2[pdf_id(flav_proc[j * n_ptcl + 1])];
      xfx_products_sum += xfx_products[j];
      abs_xfx_products_sum += std::abs(xfx_products[j]);
    }

    evt.h.me2(i) *= (xfx_products_sum) / (x1 * x1 * x2 * x2);

    if (should_count_number_of_negative_pdf_products) {
      if (xfx_products_sum < 0.0) {
        n_negative++;
      }
    }

    // select flavour process channel according to their PDF weight
    const double r {evt.h.r_flav_proc(i)};
    double selector {0.0};
    for (int j {0}; j < n_channels; ++j) {
      selector += std::abs(xfx_products[j]) / abs_xfx_products_sum;
      if (selector > r) {
        evt.set_flav_channel(i, j);
        evt.h.xfx1(i) = xfx1[pdf_id(flav_proc[j * n_ptcl])];
        evt.h.xfx2(i) = xfx2[pdf_id(flav_proc[j * n_ptcl + 1])];
        break;
      }
    }
  }
#endif
}

void Pdf_and_alpha_s::update_xfx(Ptcl_num p, double x, double mu2,
                                 std::vector<double>& xfx) const
{
  if (dummy_pdf_enabled) {
    std::fill(xfx.begin(), xfx.end(), x);
    return;
  }
#if !LHAPDF_FOUND
  // we should never arrive here if LHAPDF is not used; only a dummy PDF set is
  // allowed when being configured without LHAPDF; this should be ensured in the
  // ctor
  (void)p;
  (void)mu2;
  assert(false);
#else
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
#endif
}
