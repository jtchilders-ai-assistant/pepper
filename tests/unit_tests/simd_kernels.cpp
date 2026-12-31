// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/colour_summer_kernel.h"
#include "src/event_handle.h"
#include "src/recursion_kernel.h"
#include "src/simd_event_data.h"

#include <Kokkos_Core.hpp>

#include <random>
#include <utility>

// The recursion kernels are generic over the event-data type. Each kernel
// runs once per event on the scalar Event_data, and once per group of W events
// on Simd_event_data of an identically filled copy. The two results must agree
// lane by lane, up to rounding where the SIMD complex type fuses products into
// FMAs.

using Host_data = Event_data<Kokkos::HostSpace>;
using Simd_view = Pepper_simd::Simd_event_data<Host_data>;
using Perm_view = Kokkos::View<int*>;

// Type-checks the entry points of the recursion for the SIMD view, and with
// perform_kernel every vertex and propagator kernel it calls.
template void perform_kernel<Simd_view>(const Simd_view&, const int&,
                                        const int&, const int&, const Ptcl_num&,
                                        const sm_properties&);
template void prepare_momenta_kernel<Perm_view, Simd_view>(const Simd_view&,
                                                           int, int,
                                                           const Perm_view&,
                                                           const int&);
template void prepare_currents_kernel<Perm_view, Simd_view>(
    const Simd_view&, const int&, const int&, const bool&, const Perm_view&,
    const int&, const sm_properties&);
template void reset_internal_currents_kernel<Simd_view>(const Simd_view&,
                                                        const int&);
template void reset_internal_currents_kernel<Simd_view>(const Simd_view&, int,
                                                        int, int);
template void update_matrix_element_kernel<Simd_view>(const Simd_view&, int,
                                                      int, double, int,
                                                      Ptcl_num, bool,
                                                      const sm_properties&);
template void update_matrix_element_with_cached_summing_kernel<Simd_view>(
    const Simd_view&, int, int, double, int, Ptcl_num, const sm_properties&);
template void update_me2_kernel<Simd_view>(const Simd_view&, int, int,
                                           const Kokkos::View<double*>&, bool,
                                           double);

namespace {

constexpr int kW {int(Pepper_simd::W)};

// Five particles with summed helicities, and a batch with a partial last
// group. Currents and momenta are random, the same for the same seed. The
// energies exceed the 3-momenta, such that p^2>0. A non-negative dead_event is
// cut away (w = 0).
Host_data make_event_data(Helicity h, int hel_conf_idx, int dead_event)
{
  Host_data data;
  data.batch_size = 3 * kW + 1;
  data.n_phase_space_random_numbers = 4;
  data.n_scale_random_numbers = 0;
  data.helicity_treatment = Pepper::Helicity_treatment::summed;
  data.n_helicity_blocks = 1;
  data.n_ptcl = 5;
  data.n_external_states = data.n_ptcl;
  data.n_internal_states = (data.n_ptcl * (data.n_ptcl - 1)) / 2;
  data.n_perm = 2;
  data.n_me = 2 * data.n_perm;
  detail::configure_helicity_state_counts(data);
  detail::configure_storage(data);
  detail::configure_weight_and_me2_storage(data);
  Kokkos::resize(data.ptcl, data.n_external_states + data.n_internal_states);
  Kokkos::resize(data.hels, data.n_internal_states);
  Kokkos::resize(data.hel_conf_idx, 1);
  data.hel_conf_idx(0) = hel_conf_idx;
  for (int i {0}; i < data.n_internal_states; ++i)
    data.internal_helicity(0, i, h);

  std::mt19937_64 rng {12345};
  std::uniform_real_distribution<double> unit {-1.0, 1.0};
  const int n_cur {data.n_internal_states + data.n_external_helicity_states};
  const int n_mom {data.n_internal_states + data.n_external_states};
  for (int evt {0}; evt < data.batch_size; ++evt) {
    for (int col {0}; col < n_cur; ++col) {
      data._c0.set(evt, col, C {unit(rng), unit(rng)});
      data._c1.set(evt, col, C {unit(rng), unit(rng)});
      data._c2.set(evt, col, C {unit(rng), unit(rng)});
      data._c3.set(evt, col, C {unit(rng), unit(rng)});
    }
    for (int col {0}; col < n_mom; ++col) {
      data.e(evt, col) = 3.5 + 0.5 * unit(rng);
      data.px(evt, col) = unit(rng);
      data.py(evt, col) = unit(rng);
      data.pz(evt, col) = unit(rng);
    }
    for (int col {0}; col < data.n_me; ++col) {
      data.me_real(evt, col) = unit(rng);
      data.me_imag(evt, col) = unit(rng);
    }
    data.me2(evt) = unit(rng);
  }
  if (dead_event >= 0)
    data.w(dead_event) = 0.0;
  return data;
}

doctest::Approx approx(double x) { return doctest::Approx(x).epsilon(1e-12); }

// Runs the kernel (a generic lambda taking the event data and the event index)
// on both paths, for both helicities of the internal currents, and checks that
// all currents, momenta and matrix elements of the full groups agree.
template <typename Kernel>
void check_lanes(const Kernel& kernel, int dead_event = -1)
{
  for (const Helicity h : {Helicity::plus, Helicity::minus}) {
    for (const int conf : {0b00000, 0b10111}) {
      DOCTEST_INFO("helicity ", int(h), ", configuration ", conf);
      const Host_data ref {make_event_data(h, conf, dead_event)};
      const Host_data vec {make_event_data(h, conf, dead_event)};
      const int n_full {ref.batch_size / kW * kW};
      for (int evt {0}; evt < n_full; ++evt)
        kernel(ref, evt);
      const Simd_view simd {vec};
      for (int g {0}; g < n_full; g += kW)
        kernel(simd, g);

      const int n_cur {ref.n_internal_states + ref.n_external_helicity_states};
      const int n_mom {ref.n_internal_states + ref.n_external_states};
      for (int evt {0}; evt < n_full; ++evt) {
        for (int col {0}; col < n_cur; ++col) {
          for (const auto& [a, b] :
               {std::pair {ref._c0.get(evt, col), vec._c0.get(evt, col)},
                std::pair {ref._c1.get(evt, col), vec._c1.get(evt, col)},
                std::pair {ref._c2.get(evt, col), vec._c2.get(evt, col)},
                std::pair {ref._c3.get(evt, col), vec._c3.get(evt, col)}}) {
            DOCTEST_CHECK(b.real() == approx(a.real()));
            DOCTEST_CHECK(b.imag() == approx(a.imag()));
          }
        }
        for (int col {0}; col < n_mom; ++col) {
          DOCTEST_CHECK(ref.e(evt, col) == vec.e(evt, col));
          DOCTEST_CHECK(ref.px(evt, col) == vec.px(evt, col));
          DOCTEST_CHECK(ref.py(evt, col) == vec.py(evt, col));
          DOCTEST_CHECK(ref.pz(evt, col) == vec.pz(evt, col));
        }
        for (int col {0}; col < ref.n_me; ++col) {
          DOCTEST_CHECK(vec.me_real(evt, col) == approx(ref.me_real(evt, col)));
          DOCTEST_CHECK(vec.me_imag(evt, col) == approx(ref.me_imag(evt, col)));
        }
        DOCTEST_CHECK(vec.me2(evt) == approx(ref.me2(evt)));
      }
    }
  }
}

const C coupling {0.3, -0.7};
const C coupling_minus {-0.2, 0.4};
const C complex_mass2 {0.8, -0.15};

} // namespace

DOCTEST_TEST_CASE("SIMD vertex kernels match the scalar path")
{
  DOCTEST_SUBCASE("ggg")
  {
    check_lanes([](const auto& evt, int i) {
      evaluate_ggg_vertex_kernel(evt, i, 0, 1, 5);
    });
  }
  DOCTEST_SUBCASE("gggg")
  {
    check_lanes([](const auto& evt, int i) {
      evaluate_gggg_vertex_kernel(evt, i, 0, 1, 2, 7);
    });
  }
  DOCTEST_SUBCASE("ffv")
  {
    check_lanes([](const auto& evt, int i) {
      evaluate_ffv_vertex_kernel(evt, i, 0, 1, 5, coupling);
    });
  }
  // The fermion-line kernels for an outgoing quark and an outgoing antiquark.
  for (const Ptcl_num p : {1, -1}) {
    DOCTEST_INFO("fermion ", p);
    check_lanes([p](const auto& evt, int i) {
      evaluate_fvf_vertex_kernel(evt, i, 0, 1, 5, p, coupling);
    });
    check_lanes([p](const auto& evt, int i) {
      evaluate_massless_qgq_vertex_kernel(evt, i, 0, 1, 5, p, coupling);
    });
    check_lanes([p](const auto& evt, int i) {
      evaluate_massive_fvf_vertex_kernel(evt, i, 0, 1, 5, p, coupling,
                                         coupling_minus);
    });
    check_lanes([p](const auto& evt, int i) {
      evaluate_massive_qgq_vertex_kernel(evt, i, 0, 1, 5, p, coupling);
    });
    check_lanes([p](const auto& evt, int i) {
      evaluate_massless_ffv_vertex_kernel(evt, i, 0, 1, 5, p);
    });
    check_lanes([p](const auto& evt, int i) {
      evaluate_massive_ffv_vertex_kernel(evt, i, 0, 1, 5, p);
    });
  }
}

DOCTEST_TEST_CASE("SIMD propagator kernels match the scalar path")
{
  check_lanes([](const auto& evt, int i) {
    evaluate_massless_boson_propagator_kernel(evt, i, 5);
  });
  check_lanes([](const auto& evt, int i) {
    evaluate_massive_boson_propagator_kernel(evt, i, 5, complex_mass2);
  });
  for (const Ptcl_num p : {1, -1}) {
    DOCTEST_INFO("fermion ", p);
    check_lanes([p](const auto& evt, int i) {
      evaluate_massless_quark_propagator_kernel(evt, i, 5, p);
    });
    check_lanes([p](const auto& evt, int i) {
      evaluate_massive_quark_propagator_kernel(evt, i, 5, p, complex_mass2);
    });
  }
}

DOCTEST_TEST_CASE("SIMD matrix-element kernels match the scalar path")
{
  const auto& smprops = sm_properties::getInstance();
  // A gluon, a massless quark and a top quark in the final contraction.
  for (const Ptcl_num pb : {GLUON, 1, 6}) {
    DOCTEST_INFO("final particle ", pb);
    for (const bool resolve : {true, false}) {
      check_lanes([&](const auto& evt, int i) {
        update_matrix_element_kernel(evt, i, 1, -1.0, 2, pb, resolve, smprops);
      });
    }
    check_lanes([&](const auto& evt, int i) {
      update_matrix_element_with_cached_summing_kernel(evt, i, 1, -1.0, 2, pb,
                                                       smprops);
    });
  }
}

DOCTEST_TEST_CASE("SIMD colour sum matches the scalar path")
{
  // The colour matrix of the two permutations, upper triangle by rows.
  Kokkos::View<double*> colour_factors {"colour_factors", 3};
  colour_factors(0) = 16.0 / 3.0;
  colour_factors(1) = -2.0 / 3.0;
  colour_factors(2) = 16.0 / 3.0;
  for (const bool cached_summing : {false, true}) {
    DOCTEST_INFO("cached summing ", cached_summing);
    // Event 1 is cut away, which leaves its SIMD group partially live.
    for (const int dead_event : {-1, 1}) {
      DOCTEST_INFO("dead event ", dead_event);
      check_lanes(
          [&](const auto& evt, int i) {
            update_me2_kernel(evt, i, 2, colour_factors, cached_summing, 0.5);
          },
          dead_event);
    }
  }
}
