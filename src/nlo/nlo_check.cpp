// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later
//
// pepper_nlo_check: standalone GPU check harness for the qcdloop-kokkos
// one-loop scalar integrals used by Pepper's NLO implementation, and a
// throughput benchmark for the same kernels.
//
// Modes:
//   --mode qcdloop       Evaluate BB/TR/BO on the GPU. Reads a JSON object
//                        from stdin (or runs a built-in self-test if stdin
//                        is empty):
//      {"mu2": 1.0,
//       "bubble":     {"m0": 0.0, "m1": 0.0, "s": 1.0},
//       "triangle_1m":{"p1": 0.0, "p2": 0.0, "p3": 1.0, "m1": 0.0, "m2": 0.0, "m3": 0.0},
//       "box_0m":     {"p": [0,0,0,0,2.0,-3.0], "m": [0,0,0,0]},
//       "box_1m":     {"p": [0,0,0,0.5,-1.5,-2.5], "m": [0,0,0,0]}}
//        Output: {"bubble": [[re,im]x3], "triangle_1m": [...],
//                 "box_0m": [...], "box_1m": [...]}
//        Index 0/1/2 == eps^0 / eps^-1 / eps^-2 Laurent coefficients.
//   --mode bench-qcdloop --n N [--reps R]
//                        Benchmark batched BB+TR+BO evaluation on N points;
//                        one untimed warm-up pass plus R timed repetitions
//                        (default 3); prints {"n": N, "wall_seconds": median,
//                        "points_per_second": ..., "reps": R,
//                        "wall_seconds_min": ..., "wall_seconds_max": ...,
//                        "checksum": <sum |Re|+|Im| over all results>}

#include <Kokkos_Core.hpp>
#include "bubbleGPU.h"
#include "triangleGPU.h"
#include "boxGPU.h"
#include "vi_dy.h"
#include "dy_splitting_kernels_gpu.h"
#include "dy_real_audit.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <array>
#include <stdexcept>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <variant>
#include <vector>
#include <cstdlib>

namespace {

// ---------------- minimal JSON ----------------
struct Json {
  using object_t = std::map<std::string, Json>;
  using array_t = std::vector<Json>;
  std::variant<std::nullptr_t, bool, double, std::string, array_t, object_t> v;
  Json() : v(nullptr) {}
  Json(double x) : v(x) {}
  Json(bool b) : v(b) {}
  Json(const std::string& s) : v(s) {}
  const object_t* obj() const { return std::get_if<object_t>(&v); }
  const array_t* arr() const { return std::get_if<array_t>(&v); }
  double num(double dflt = 0.0) const {
    if (auto d = std::get_if<double>(&v)) return *d;
    if (auto b = std::get_if<bool>(&v)) return *b ? 1.0 : 0.0;
    return dflt;
  }
  const Json* find(const std::string& key) const {
    if (auto o = obj()) {
      auto it = o->find(key);
      if (it != o->end()) return &it->second;
    }
    return nullptr;
  }
};

struct JsonParser {
  const char* p;
  explicit JsonParser(const std::string& s) { p = s.c_str(); }
  void skipws() { while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p; }
  Json parse() { skipws(); return parseValue(); }
  Json parseValue() {
    skipws();
    switch (*p) {
      case '{': return parseObject();
      case '[': return parseArray();
      case '"': return Json{parseString()};
      case 't': expect("true");  return Json{true};
      case 'f': expect("false"); return Json{false};
      case 'n': expect("null");  return Json{};
      default:  return parseNumber();
    }
  }
  void expect(const char* lit) { while (*lit) { if (*p != *lit) throw std::runtime_error("bad literal"); ++p; ++lit; } }
  Json parseObject() {
    ++p; // {
    Json::object_t o;
    skipws();
    if (*p == '}') { ++p; Json j; j.v = std::move(o); return j; }
    while (true) {
      skipws();
      std::string key = parseString();
      skipws();
      if (*p != ':') throw std::runtime_error("expected ':'");
      ++p;
      o.emplace(std::move(key), parseValue());
      skipws();
      if (*p == ',') { ++p; continue; }
      if (*p == '}') { ++p; break; }
      throw std::runtime_error("expected ',' or '}'");
    }
    Json j; j.v = std::move(o); return j;
  }
  Json parseArray() {
    ++p; // [
    Json::array_t a;
    skipws();
    if (*p == ']') { ++p; Json j; j.v = std::move(a); return j; }
    while (true) {
      a.push_back(parseValue());
      skipws();
      if (*p == ',') { ++p; continue; }
      if (*p == ']') { ++p; break; }
      throw std::runtime_error("expected ',' or ']'");
    }
    Json j; j.v = std::move(a); return j;
  }
  std::string parseString() {
    if (*p != '"') throw std::runtime_error("expected string");
    ++p;
    std::string s;
    while (*p && *p != '"') {
      if (*p == '\\') { ++p; switch (*p) { case 'n': s += '\n'; break; case 't': s += '\t'; break; default: s += *p; } ++p; }
      else s += *p++;
    }
    if (*p == '"') ++p;
    return s;
  }
  Json parseNumber() {
    const char* start = p;
    if (*p == '-' || *p == '+') ++p;
    while (std::isdigit((unsigned char)*p) || *p == '.' || *p == 'e' || *p == 'E' || *p == '-' || *p == '+') ++p;
    return Json{std::strtod(start, nullptr)};
  }
};

double getNum(const Json& j, const char* key, double dflt) {
  const Json* v = j.find(key);
  return v ? v->num(dflt) : dflt;
}

std::vector<double> getArr(const Json& j, const char* key, size_t n, const std::vector<double>& dflt) {
  const Json* v = j.find(key);
  std::vector<double> out = dflt;
  if (v && v->arr() && v->arr()->size() == n) {
    for (size_t i = 0; i < n; ++i) out[i] = (*v->arr())[i].num(dflt[i]);
  }
  return out;
}

std::string fmt(double x) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.17g", x);
  return buf;
}

std::string cplxJson(const std::array<std::pair<double, double>, 3>& c) {
  std::string s = "[";
  for (int i = 0; i < 3; ++i) {
    if (i) s += ",";
    s += "[" + fmt(c[i].first) + "," + fmt(c[i].second) + "]";
  }
  s += "]";
  return s;
}

struct Laurent {
  double re[3], im[3]; // [eps^0, eps^-1, eps^-2]
};

constexpr double PI = 3.14159265358979323846264338327950288;
constexpr double C_F = 4.0 / 3.0;

// Quark vector form factor (qcdloop-kokkos TR+BB) interfered with the Born
// amplitude, plus the universal Catani-Seymour I(epsilon) insertion for a
// single q qbar colour dipole.  All returned coefficients are real parts in
// units of B * alpha_s/(2 pi) * C_F; the qcdloop c_Gamma prefactor is kept
// consistently in V and I.  For both e+e- -> q qbar (final-final) and
// d dbar -> e+e- (initial-initial) the timelike form factor is identical and
// the pole parts of I are the same; the finite I below is the CS 2-parton
// insertion with (mu^2/s)^eps expanded using the real logarithm
// Lr = ln(mu^2/s).
struct FormFactorResult {
  double born, v2, v1, v0, i2, i1, i0, vi, pole2, pole1;
};

FormFactorResult form_factor_vi(double s, double mu_r, double alpha_s)
{
  Kokkos::View<Kokkos::complex<double>*[3]> res_bub("ff_bub", 1);
  Kokkos::View<Kokkos::complex<double>*[3]> res_tri("ff_tri", 1);
  Kokkos::View<double*> mu2v("ff_mu2", 1);
  Kokkos::View<double*[2]> bub_m("ff_bub_m", 1);
  Kokkos::View<double*[1]> bub_p("ff_bub_p", 1);
  Kokkos::View<double*[3]> tri_m("ff_tri_m", 1);
  Kokkos::View<double*[3]> tri_p("ff_tri_p", 1);
  auto h_mu2 = Kokkos::create_mirror_view(mu2v);
  auto h_bm = Kokkos::create_mirror_view(bub_m);
  auto h_bp = Kokkos::create_mirror_view(bub_p);
  auto h_tm = Kokkos::create_mirror_view(tri_m);
  auto h_tp = Kokkos::create_mirror_view(tri_p);
  h_mu2(0) = mu_r * mu_r;
  h_bm(0, 0) = 0.0; h_bm(0, 1) = 0.0; h_bp(0, 0) = s;
  h_tm(0, 0) = 0.0; h_tm(0, 1) = 0.0; h_tm(0, 2) = 0.0;
  h_tp(0, 0) = 0.0; h_tp(0, 1) = 0.0; h_tp(0, 2) = s;
  Kokkos::deep_copy(mu2v, h_mu2);
  Kokkos::deep_copy(bub_m, h_bm);
  Kokkos::deep_copy(bub_p, h_bp);
  Kokkos::deep_copy(tri_m, h_tm);
  Kokkos::deep_copy(tri_p, h_tp);
  Kokkos::parallel_for("nlo_form_factor", 1, KOKKOS_LAMBDA(int) {
    ql::BB(res_bub, mu2v, bub_m, bub_p, 0);
    ql::TR(res_tri, mu2v, tri_m, tri_p, 0);
  });
  Kokkos::fence();
  auto h_b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), res_bub);
  auto h_t = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), res_tri);

  const double Lr = std::log(mu_r * mu_r / s);
  const double as2pi = alpha_s / (2.0 * PI);
  const double born = 1.0;
  FormFactorResult r{};
  r.born = born;
  // -2 s I_3 - 3 I_2 - 2, taking the real part (2 Re <M0|M1>).
  r.v2 = born * as2pi * C_F * (-2.0 * s * h_t(0, 2).real() - 3.0 * h_b(0, 2).real());
  r.v1 = born * as2pi * C_F * (-2.0 * s * h_t(0, 1).real() - 3.0 * h_b(0, 1).real());
  r.v0 = born * as2pi * C_F * (-2.0 * s * h_t(0, 0).real() - 3.0 * h_b(0, 0).real() - 2.0);
  r.i2 = born * as2pi * C_F * 2.0;
  r.i1 = born * as2pi * C_F * (3.0 + 2.0 * Lr);
  r.i0 = born * as2pi * C_F * (10.0 - PI * PI + 3.0 * Lr + Lr * Lr);
  r.vi = r.v0 + r.i0;
  r.pole2 = std::abs(r.v2 + r.i2) / std::max(std::abs(r.v2), std::abs(r.i2));
  r.pole1 = std::abs(r.v1 + r.i1) / std::max(std::abs(r.v1), std::abs(r.i1));
  return r;
}

std::string form_factor_json(const FormFactorResult& r)
{
  std::ostringstream os;
  os << "{\"born\": " << fmt(r.born)
     << ", \"v_eps2\": " << fmt(r.v2)
     << ", \"v_eps1\": " << fmt(r.v1)
     << ", \"v_fin\": " << fmt(r.v0)
     << ", \"i_eps2\": " << fmt(r.i2)
     << ", \"i_eps1\": " << fmt(r.i1)
     << ", \"i_fin\": " << fmt(r.i0)
     << ", \"vi_fin\": " << fmt(r.vi)
     << ", \"rel_pole_err_eps2\": " << fmt(r.pole2)
     << ", \"rel_pole_err_eps1\": " << fmt(r.pole1) << "}";
  return os.str();
}

// Exact massless e+e- -> q qbar g tree matrix element (photon channel), in
// units of B * alpha_s/(2 pi) * C_F, with x_i = 2 E_i/sqrt(s).
double real_ee3j(double x1, double x2)
{
  return (x1 * x1 + x2 * x2) / ((1.0 - x1) * (1.0 - x2));
}

// Exact Catani-Seymour final-final dipole for q -> q g with spectator qbar
// (and its qbar-g crossed partner), in units of B*alpha_s/(2 pi)*C_F:
//   D_q = (1/y_qg) [2/x_g - 1 - z_q],  z_q = (1-x_g)/x_qbar,
// with y_qg = s_qg/s = 1-x_qbar and x_g = 2-x_q-x_qbar.  The crossed
// dipole follows by q <-> qbar.  Unlike the energy-fraction approximation
// z=x_q/(x_q+x_g), this invariant form has the correct soft AND collinear
// limits and integrates to the exact inclusive real-subtracted correction
// (R-D) = -C_F [y/(1-y') + y'/(1-y)] (see nlo_engine.cpp).
double cs_dipole(double y_qg, double x_g, double z)
{
  return (1.0 / y_qg) * (2.0 / x_g - 1.0 - z);
}

} // namespace

int main(int argc, char** argv) {
  std::string mode = "qcdloop";
  long nBench = 262144;
  int nReps = 3;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (std::string(argv[i]) == "--n" && i + 1 < argc) nBench = std::atol(argv[++i]);
    else if (std::string(argv[i]) == "--reps" && i + 1 < argc) nReps = std::atoi(argv[++i]);
  }
  if (nReps < 1) nReps = 1;

  Kokkos::initialize(argc, argv);
  {
    if (mode == "real-dy-audit") {
      std::string input((std::istreambuf_iterator<char>(std::cin)),
                        std::istreambuf_iterator<char>());
      double s = 91.1876 * 91.1876;
      double alpha_s = 0.118;
      std::vector<double> y_values = {1.e-3, 1.e-5, 1.e-7};
      if (input.find_first_not_of(" \t\r\n") != std::string::npos) {
        Json root = JsonParser(input).parse();
        s = getNum(root, "s", s);
        alpha_s = getNum(root, "alpha_s", alpha_s);
        if (const Json* yv = root.find("y_values"))
          if (const auto* a = yv->arr()) {
            y_values.clear();
            for (const auto& x : *a) y_values.push_back(x.num(1.e-3));
          }
      }
      const auto result =
          pepper::nlo::run_dy_real_audit(s, alpha_s, y_values);
      std::cout << pepper::nlo::dy_real_audit_json(result) << "\n";
      Kokkos::finalize();
      return 0;
    }

    if (mode == "vi-dy") {
      std::string input((std::istreambuf_iterator<char>(std::cin)),
                        std::istreambuf_iterator<char>());
      double s = 91.1876 * 91.1876;
      double mu_r = 91.1876;
      double alpha_s = 0.118;
      if (input.find_first_not_of(" \t\r\n") != std::string::npos) {
        Json root = JsonParser(input).parse();
        s = getNum(root, "s", s);
        mu_r = getNum(root, "mu_r", mu_r);
        alpha_s = getNum(root, "alpha_s", alpha_s);
      }
      const auto result = pepper::nlo::evaluate_vi_dy(s, mu_r, alpha_s);
      std::cout << pepper::nlo::vi_dy_json(result) << "\n";
      Kokkos::finalize();
      return 0;
    }

    if (mode == "bench-qcdloop") {
      // Keep all Kokkos views inside an inner scope: they must be
      // deallocated before Kokkos::finalize(), otherwise Kokkos aborts
      // ("allocation ... is being deallocated after Kokkos::finalize").
      {
      const int N = static_cast<int>(nBench);
      Kokkos::View<Kokkos::complex<double>*[3]> res("res", N);
      Kokkos::View<double*> mu2("mu2", N);
      Kokkos::View<double*[1]> s("s", N);
      Kokkos::View<double*[2]> m2("m2", N);
      Kokkos::View<double*[3]> mt("mt", N);
      Kokkos::View<double*[3]> pt("pt", N);
      Kokkos::View<double*[4]> mb("mb", N);
      Kokkos::View<double*[6]> pb("pb", N);
      auto h_mu2 = Kokkos::create_mirror_view(mu2);
      auto h_s = Kokkos::create_mirror_view(s);
      auto h_m2 = Kokkos::create_mirror_view(m2);
      auto h_mt = Kokkos::create_mirror_view(mt);
      auto h_pt = Kokkos::create_mirror_view(pt);
      auto h_mb = Kokkos::create_mirror_view(mb);
      auto h_pb = Kokkos::create_mirror_view(pb);
      for (int i = 0; i < N; ++i) {
        double u = 1.0 + 1e-6 * (i % 1000);
        h_mu2(i) = 1.0;
        h_s(i, 0) = 2.0 * u;
        h_m2(i, 0) = 0.0; h_m2(i, 1) = 0.0;
        h_mt(i, 0) = 0.0; h_mt(i, 1) = 0.0; h_mt(i, 2) = 0.0;
        h_pt(i, 0) = 0.0; h_pt(i, 1) = 0.0; h_pt(i, 2) = 2.0 * u;
        h_mb(i, 0) = 0.0; h_mb(i, 1) = 0.0; h_mb(i, 2) = 0.0; h_mb(i, 3) = 0.0;
        h_pb(i, 0) = 0.0; h_pb(i, 1) = 0.0; h_pb(i, 2) = 0.0; h_pb(i, 3) = 0.0;
        h_pb(i, 4) = 2.0 * u; h_pb(i, 5) = -3.0 * u;
      }
      Kokkos::deep_copy(mu2, h_mu2);
      Kokkos::deep_copy(s, h_s);
      Kokkos::deep_copy(m2, h_m2);
      Kokkos::deep_copy(mt, h_mt);
      Kokkos::deep_copy(pt, h_pt);
      Kokkos::deep_copy(mb, h_mb);
      Kokkos::deep_copy(pb, h_pb);

      Kokkos::fence();
      // One untimed warm-up repetition (kernel/module load,
      // instruction-cache and clock ramp), then nReps timed repetitions.
      auto run_once = [&]() {
        Kokkos::parallel_for("bench_qcdloop", Kokkos::RangePolicy<>(0, N), KOKKOS_LAMBDA(int i) {
          ql::BB(res, mu2, m2, s, i);
          ql::TR(res, mu2, mt, pt, i);
          ql::BO(res, mu2, mb, pb, i);
        });
        Kokkos::fence();
      };
      run_once();

      std::vector<double> times;
      times.reserve(static_cast<size_t>(nReps));
      for (int rep = 0; rep < nReps; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        run_once();
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double>(t1 - t0).count());
      }
      std::vector<double> sorted = times;
      std::sort(sorted.begin(), sorted.end());
      const double t_min = sorted.front();
      const double t_max = sorted.back();
      const double t_med = (nReps % 2 == 1) ? sorted[nReps / 2]
                                            : 0.5 * (sorted[nReps / 2 - 1] + sorted[nReps / 2]);

      // Checksum of all results so a no-op or mislaunched kernel cannot
      // masquerade as a fast benchmark. Deterministic for fixed inputs.
      double checksum = 0.0;
      {
        auto h_res = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), res);
        for (int i = 0; i < N; ++i)
          for (int j = 0; j < 3; ++j)
            checksum += std::abs(h_res(i, j).real()) + std::abs(h_res(i, j).imag());
      }
      std::cout << "{\"n\": " << N << ", \"wall_seconds\": " << fmt(t_med)
                << ", \"points_per_second\": " << fmt(N / t_med)
                << ", \"reps\": " << nReps
                << ", \"wall_seconds_min\": " << fmt(t_min)
                << ", \"wall_seconds_max\": " << fmt(t_max)
                << ", \"checksum\": " << fmt(checksum) << "}\n";
      }
      Kokkos::finalize();
      return 0;
    }

    if (mode == "vi-ee2j" || mode == "vi-dy") {
      std::string input((std::istreambuf_iterator<char>(std::cin)),
                        std::istreambuf_iterator<char>());
      double s = 91.1876 * 91.1876, mu_r = 91.1876, alpha_s = 0.118;
      if (input.find_first_not_of(" \t\r\n") != std::string::npos) {
        Json root = JsonParser(input).parse();
        s = getNum(root, "s", s);
        mu_r = getNum(root, "mu_r", mu_r);
        alpha_s = getNum(root, "alpha_s", alpha_s);
      }
      const FormFactorResult r = form_factor_vi(s, mu_r, alpha_s);
      std::cout << form_factor_json(r) << "\n";
      Kokkos::finalize();
      return 0;
    }

    if (mode == "dipole-ee3j") {
      std::string input((std::istreambuf_iterator<char>(std::cin)),
                        std::istreambuf_iterator<char>());
      double s = 91.1876 * 91.1876;
      std::vector<double> y_values = {1e-3, 1e-5, 1e-7};
      if (input.find_first_not_of(" \t\r\n") != std::string::npos) {
        Json root = JsonParser(input).parse();
        s = getNum(root, "s", s);
        if (const Json* yv = root.find("y_values"))
          if (const auto* a = yv->arr()) {
            y_values.clear();
            for (const auto& x : *a) y_values.push_back(x.num(1e-3));
          }
      }
      std::ostringstream os;
      os << "{\"rel_diff_list\": [";
      for (size_t k = 0; k < y_values.size(); ++k) {
        const double y = y_values[k];
        // Symmetric q||g configuration: x1 = x3 = (1+y)/2, x2 = 1-y.
        const double x1 = 0.5 * (1.0 + y);
        const double x2 = 1.0 - y;
        const double x3 = 0.5 * (1.0 + y);
        const double sqrts = std::sqrt(s);
        const double E1 = 0.5 * x1 * sqrts;
        const double E3 = 0.5 * x3 * sqrts;
        const double cos_th = 1.0 - 2.0 * y / (x1 * x3);
        const double sin_th = std::sqrt(std::max(0.0, 1.0 - cos_th * cos_th));
        const double p1[4] = {E1, 0.0, 0.0, E1};
        const double p3[4] = {E3, E3 * sin_th, 0.0, E3 * cos_th};
        const double p2[4] = {sqrts - E1 - E3, -p3[1], -p3[2], -E1 - p3[3]};
        auto dot = [](const double a[4], const double b[4]) {
          return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
        };
        const double s_qg = 2.0 * dot(p1, p3);
        const double s_qbarg = 2.0 * dot(p2, p3);
        const double y1 = s_qg / s;
        const double y2 = s_qbarg / s;
        const double z1 = (1.0 - x3) / x2;
        const double z2 = (1.0 - x3) / x1;
        const double R = real_ee3j(x1, x2);
        const double D = cs_dipole(y1, x3, z1) + cs_dipole(y2, x3, z2);
        const double rel = std::abs(R - D) / R;
        if (k) os << ", ";
        os << fmt(rel);
      }
      os << "]}";
      std::cout << os.str() << "\n";
      Kokkos::finalize();
      return 0;
    }

    if (mode != "qcdloop") {
      std::cerr << "pepper_nlo_check: mode '" << mode
                << "' not implemented in this build (supported: 'qcdloop', "
                   "'bench-qcdloop', 'vi-ee2j', 'vi-dy', 'dipole-ee3j', "
                   "'real-dy-audit')\n";
      Kokkos::finalize();
      return 2;
    }

    // read stdin (if any)
    std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    bool have_input = input.find_first_not_of(" \t\r\n") != std::string::npos;

    // defaults: built-in self-test point
    double mu2 = 1.0;
    std::vector<double> bub_m = {0.0, 0.0}; double bub_s = 1.0;
    std::vector<double> tri_p = {0.0, 0.0, 1.0}, tri_m = {0.0, 0.0, 0.0};
    std::vector<double> box0_p = {0.0, 0.0, 0.0, 0.0, 2.0, -3.0}, box0_m = {0.0, 0.0, 0.0, 0.0};
    std::vector<double> box1_p = {0.0, 0.0, 0.0, 0.5, -1.5, -2.5}, box1_m = {0.0, 0.0, 0.0, 0.0};

    if (have_input) {
      Json root = JsonParser(input).parse();
      mu2 = getNum(root, "mu2", 1.0);
      if (const Json* b = root.find("bubble")) {
        bub_m = {getNum(*b, "m0", 0.0), getNum(*b, "m1", 0.0)};
        bub_s = getNum(*b, "s", 1.0);
      }
      if (const Json* t = root.find("triangle_1m")) {
        tri_p = {getNum(*t, "p1", 0.0), getNum(*t, "p2", 0.0), getNum(*t, "p3", 1.0)};
        tri_m = {getNum(*t, "m1", 0.0), getNum(*t, "m2", 0.0), getNum(*t, "m3", 0.0)};
      }
      if (const Json* b0 = root.find("box_0m")) {
        box0_p = getArr(*b0, "p", 6, box0_p);
        box0_m = getArr(*b0, "m", 4, box0_m);
      }
      if (const Json* b1 = root.find("box_1m")) {
        box1_p = getArr(*b1, "p", 6, box1_p);
        box1_m = getArr(*b1, "m", 4, box1_m);
      }
    }

    Kokkos::View<Kokkos::complex<double>*[3]> res_bub("res_bub", 1);
    Kokkos::View<Kokkos::complex<double>*[3]> res_tri("res_tri", 1);
    Kokkos::View<Kokkos::complex<double>*[3]> res_b0("res_b0", 1);
    Kokkos::View<Kokkos::complex<double>*[3]> res_b1("res_b1", 1);
    Kokkos::View<double*> mu2v("mu2", 1);
    Kokkos::View<double*[2]> bub_mv("bub_mv", 1);
    Kokkos::View<double*[1]> bub_sv("bub_sv", 1);
    Kokkos::View<double*[3]> tri_mv("tri_mv", 1);
    Kokkos::View<double*[3]> tri_pv("tri_pv", 1);
    Kokkos::View<double*[4]> box0_mv("box0_mv", 1);
    Kokkos::View<double*[6]> box0_pv("box0_pv", 1);
    Kokkos::View<double*[4]> box1_mv("box1_mv", 1);
    Kokkos::View<double*[6]> box1_pv("box1_pv", 1);

    auto h_mu2 = Kokkos::create_mirror_view(mu2v);
    auto h_bm = Kokkos::create_mirror_view(bub_mv);
    auto h_bs = Kokkos::create_mirror_view(bub_sv);
    auto h_tm = Kokkos::create_mirror_view(tri_mv);
    auto h_tp = Kokkos::create_mirror_view(tri_pv);
    auto h_0m = Kokkos::create_mirror_view(box0_mv);
    auto h_0p = Kokkos::create_mirror_view(box0_pv);
    auto h_1m = Kokkos::create_mirror_view(box1_mv);
    auto h_1p = Kokkos::create_mirror_view(box1_pv);

    h_mu2(0) = mu2;
    h_bm(0, 0) = bub_m[0]; h_bm(0, 1) = bub_m[1]; h_bs(0, 0) = bub_s;
    for (int k = 0; k < 3; ++k) { h_tm(0, k) = tri_m[k]; h_tp(0, k) = tri_p[k]; }
    for (int k = 0; k < 4; ++k) { h_0m(0, k) = box0_m[k]; h_1m(0, k) = box1_m[k]; }
    for (int k = 0; k < 6; ++k) { h_0p(0, k) = box0_p[k]; h_1p(0, k) = box1_p[k]; }

    Kokkos::deep_copy(mu2v, h_mu2);
    Kokkos::deep_copy(bub_mv, h_bm);
    Kokkos::deep_copy(bub_sv, h_bs);
    Kokkos::deep_copy(tri_mv, h_tm);
    Kokkos::deep_copy(tri_pv, h_tp);
    Kokkos::deep_copy(box0_mv, h_0m);
    Kokkos::deep_copy(box0_pv, h_0p);
    Kokkos::deep_copy(box1_mv, h_1m);
    Kokkos::deep_copy(box1_pv, h_1p);

    Kokkos::parallel_for("qcdloop_eval", 1, KOKKOS_LAMBDA(int) {
      ql::BB(res_bub, mu2v, bub_mv, bub_sv, 0);
      ql::TR(res_tri, mu2v, tri_mv, tri_pv, 0);
      ql::BO(res_b0, mu2v, box0_mv, box0_pv, 0);
      ql::BO(res_b1, mu2v, box1_mv, box1_pv, 0);
    });
    Kokkos::fence();

    auto dump = [&](Kokkos::View<Kokkos::complex<double>*[3]>& r) {
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r);
      std::array<std::pair<double, double>, 3> out{};
      for (int i = 0; i < 3; ++i) out[i] = {h(0, i).real(), h(0, i).imag()};
      return cplxJson(out);
    };

    std::cout << "{\"bubble\": " << dump(res_bub)
              << ", \"triangle_1m\": " << dump(res_tri)
              << ", \"box_0m\": " << dump(res_b0)
              << ", \"box_1m\": " << dump(res_b1);
    const auto split = pepper::nlo::evaluate_splitting_gpu_selftest();
    std::cout << ", \"splitting_selftest\": "
              << pepper::nlo::splitting_gpu_result_json(split) << "}\n";
    if (!split.passed) {
      std::cerr << "DGLAP splitting-kernel GPU self-test failed\n";
      Kokkos::finalize();
      return 3;
    }
  }
  Kokkos::finalize();
  return 0;
}
