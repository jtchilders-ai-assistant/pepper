#include "rambo.h"
#include "event_data.h"
#include "math.h"
#include "print.h"

#include <array>

Massless_rambo::Massless_rambo(int _n, double _e_cms)
    : n {_n}, e_cms {_e_cms}, gamma_product {static_cast<double>(
                                  factorial(n - 3) * factorial(n - 4))}
{
}

void Massless_rambo::fill_momenta(Event_data& evt) const
{
  for (int i {0}; i < evt.batch_size; ++i) {

    // Incoming particles
    evt.e[0 * evt.batch_size + i] = -evt.x1[i] * e_cms / 2.0;
    evt.px[0 * evt.batch_size + i] = 0.0;
    evt.py[0 * evt.batch_size + i] = 0.0;
    evt.pz[0 * evt.batch_size + i] = -evt.x1[i] * e_cms / 2.0;
    evt.e[1 * evt.batch_size + i] = -evt.x2[i] * e_cms / 2.0;
    evt.px[1 * evt.batch_size + i] = 0.0;
    evt.py[1 * evt.batch_size + i] = 0.0;
    evt.pz[1 * evt.batch_size + i] = evt.x2[i] * e_cms / 2.0;
    VAR(evt.e);
    VAR(evt.px);
    VAR(evt.py);
    VAR(evt.pz);

    // In the cms frame, p1+p2 = (w,0,0,0).
    const double w = sqrt(evt.x1[i] * evt.x2[i]) * e_cms;
    VAR(w);

    // Apply trafo (3.1) in Computer Physics Communications 40 (1986) 359—373
    // and calculate sum of momenta Q to prepare the transformation in (2.5).
    std::array<double, 4> Q {0.0, 0.0, 0.0, 0.0};
    for (int p {2}; p < n; p++) {
      const double c =
          2.0 * evt.r[((p - 2) * 4 + 0) * evt.batch_size + i] - 1.0;
      const double phi =
          2.0 * M_PI * evt.r[((p - 2) * 4 + 1) * evt.batch_size + i];
      evt.e[p * evt.batch_size + i] =
          -std::log(evt.r[((p - 2) * 4 + 2) * evt.batch_size + i] *
                    evt.r[((p - 2) * 4 + 3) * evt.batch_size + i]);
      evt.px[p * evt.batch_size + i] = evt.e[p * evt.batch_size + i] *
                                       std::sqrt(1.0 - c * c) * std::cos(phi);
      evt.py[p * evt.batch_size + i] = evt.e[p * evt.batch_size + i] *
                                       std::sqrt(1.0 - c * c) * std::sin(phi);
      evt.pz[p * evt.batch_size + i] = evt.e[p * evt.batch_size + i] * c;
      Q[0] += evt.e[p * evt.batch_size + i];
      Q[1] += evt.px[p * evt.batch_size + i];
      Q[2] += evt.py[p * evt.batch_size + i];
      Q[3] += evt.pz[p * evt.batch_size + i];
    }
    VAR(evt.e);
    VAR(evt.px);
    VAR(evt.py);
    VAR(evt.pz);

    // Apply trafo (2.5) in Computer Physics Communications 40 (1986) 359—373
    const double M =
        sqrt(Q[0] * Q[0] - Q[1] * Q[1] - Q[2] * Q[2] - Q[3] * Q[3]);
    const double gamma = Q[0] / M;
    const double a = 1.0 / (1.0 + gamma);
    const double x = w / M;
    std::array<double, 3> b {-Q[1] / M, -Q[2] / M, -Q[3] / M};

    // Apply trafo (2.4) in Computer Physics Communications 40 (1986) 359—373
    for (int p {2}; p < n; p++) {
      const double bq = b[0] * evt.px[p * evt.batch_size + i] +
                        b[1] * evt.py[p * evt.batch_size + i] +
                        b[2] * evt.pz[p * evt.batch_size + i];
      const double q0 = evt.e[p * evt.batch_size + i];
      evt.e[p * evt.batch_size + i] = x * (gamma * q0 + bq);
      evt.px[p * evt.batch_size + i] =
          x * (evt.px[p * evt.batch_size + i] + b[0] * q0 + a * bq * b[0]);
      evt.py[p * evt.batch_size + i] =
          x * (evt.py[p * evt.batch_size + i] + b[1] * q0 + a * bq * b[1]);
      evt.pz[p * evt.batch_size + i] =
          x * (evt.pz[p * evt.batch_size + i] + b[2] * q0 + a * bq * b[2]);
    }
    // Boost the momenta in the respective rest frame
    const double beta = -(evt.x1[i] - evt.x2[i]) / (evt.x1[i] + evt.x2[i]);
    const double gamma_factor = sqrt(1. / (1. - beta * beta));
    for (int p {2}; p < n; p++) {
      const double e = evt.e[p * evt.batch_size + i];
      const double pz = evt.pz[p * evt.batch_size + i];
      evt.e[p * evt.batch_size + i] = gamma_factor * (e - beta * pz);
      evt.pz[p * evt.batch_size + i] = gamma_factor * (pz - beta * e);
    }
  }
}

void Massless_rambo::fill_weights(Event_data& evt) const
{
  for (int i {0}; i < evt.batch_size; ++i) {
    // Corresponds to (2.14) in Computer Physics Communications 40 (1986)
    // 359—373
    const double w = sqrt(evt.x1[i] * evt.x2[i]) * e_cms;
    const double dlips = pow(2 * M_PI, 4) * 1. / pow(2 * M_PI, 3 * (n - 2));
    const double Vn =
        pow(M_PI / 2., n - 3) * pow(w, 2 * (n - 2) - 4) / gamma_product * dlips;
    evt.w[i] = Vn;
  }
}
