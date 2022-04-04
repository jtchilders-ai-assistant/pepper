#include "rambo.h"
#include "event_data.h"
#include "math.h"
#include "print.h"
#include "vec3.h"
#include "vec4.h"

#include <array>

Massless_rambo::Massless_rambo(int _n, double _e_cms)
    : n {_n}, e_cms {_e_cms}, gamma_product {static_cast<double>(
                                  factorial(n - 3) * factorial(n - 4))}
{
}

void Massless_rambo::fill_momenta(Event_data& evt) const
{
  if (!fixed_momenta.empty()) {
    fill_fixed_momenta(evt);
    return;
  }

  for (int i {0}; i < evt.batch_size(); ++i) {

    // Incoming particles
    evt.e(i, 0) = -evt.x1(i) * e_cms / 2.0;
    evt.px(i, 0) = 0.0;
    evt.py(i, 0) = 0.0;
    evt.pz(i, 0) = -evt.x1(i) * e_cms / 2.0;
    evt.e(i, 1) = -evt.x2(i) * e_cms / 2.0;
    evt.px(i, 1) = 0.0;
    evt.py(i, 1) = 0.0;
    evt.pz(i, 1) = evt.x2(i) * e_cms / 2.0;

    // In the cms frame, p1+p2 = (w,0,0,0).
    const double w = sqrt(evt.x1(i) * evt.x2(i)) * e_cms;

    // Apply trafo (3.1) in Computer Physics Communications 40 (1986) 359—373
    // and calculate sum of momenta Q to prepare the transformation in (2.5).
    Vec4 Q {0.0, 0.0, 0.0, 0.0};
    for (int p {2}; p < n; p++) {
      const double c = 2.0 * evt.r(i, (p - 2) * 4 + 0) - 1.0;
      const double phi = 2.0 * M_PI * evt.r(i, (p - 2) * 4 + 1);
      evt.e(i, p) =
          -std::log(evt.r(i, (p - 2) * 4 + 2) * evt.r(i, (p - 2) * 4 + 3));
      evt.px(i, p) = evt.e(i, p) * std::sqrt(1.0 - c * c) * std::cos(phi);
      evt.py(i, p) = evt.e(i, p) * std::sqrt(1.0 - c * c) * std::sin(phi);
      evt.pz(i, p) = evt.e(i, p) * c;
      Q[0] += evt.e(i, p);
      Q[1] += evt.px(i, p);
      Q[2] += evt.py(i, p);
      Q[3] += evt.pz(i, p);
    }

    // Apply trafo (2.5) in Computer Physics Communications 40 (1986) 359—373
    const double M = Q.abs();
    const double gamma = Q[0] / M;
    const double a = 1.0 / (1.0 + gamma);
    const double x = w / M;
    Vec3 b = Q.vec3() / (-M);

    // Apply trafo (2.4) in Computer Physics Communications 40 (1986) 359—373
    for (int p {2}; p < n; p++) {
      const double bq =
          b[0] * evt.px(i, p) + b[1] * evt.py(i, p) + b[2] * evt.pz(i, p);
      const double q0 = evt.e(i, p);
      evt.e(i, p) = x * (gamma * q0 + bq);
      evt.px(i, p) = x * (evt.px(i, p) + b[0] * q0 + a * bq * b[0]);
      evt.py(i, p) = x * (evt.py(i, p) + b[1] * q0 + a * bq * b[1]);
      evt.pz(i, p) = x * (evt.pz(i, p) + b[2] * q0 + a * bq * b[2]);
    }
    // Boost the momenta in the respective rest frame
    const double beta = -(evt.x1(i) - evt.x2(i)) / (evt.x1(i) + evt.x2(i));
    const double gamma_factor = sqrt(1. / (1. - beta * beta));
    for (int p {2}; p < n; p++) {
      const double e = evt.e(i, p);
      const double pz = evt.pz(i, p);
      evt.e(i, p) = gamma_factor * (e - beta * pz);
      evt.pz(i, p) = gamma_factor * (pz - beta * e);
    }
  }
}

void Massless_rambo::update_weights(Event_data& evt) const
{
  for (int i {0}; i < evt.batch_size(); ++i) {
    if (evt.w(i) == 0.0)
      continue;
    // Corresponds to (2.14) in Computer Physics Communications 40 (1986)
    // 359—373
    const double w = sqrt(evt.x1(i) * evt.x2(i)) * e_cms;
    const double dlips = pow(2 * M_PI, 4) * 1. / pow(2 * M_PI, 3 * (n - 2));
    const double Vn =
        pow(M_PI / 2., n - 3) * pow(w, 2 * (n - 2) - 4) / gamma_product * dlips;
    evt.w(i) *= Vn;
  }
}

double Massless_rambo::flux_factor() const { return 1.0 / (2 * e_cms * e_cms); }

void Massless_rambo::fill_fixed_momenta(Event_data& evt) const
{
  assert(fixed_momenta.size() == (size_t)n);
  for (int p {0}; p < n; ++p) {
    for (int i {0}; i < evt.batch_size(); ++i) {
      evt.e(i, p) = fixed_momenta[p][0];
      evt.px(i, p) = fixed_momenta[p][1];
      evt.py(i, p) = fixed_momenta[p][2];
      evt.pz(i, p) = fixed_momenta[p][3];
    }
  }
}
