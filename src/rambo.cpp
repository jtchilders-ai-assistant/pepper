#include "rambo.h"
#include "math.h"
#include "event_data.h"

Massless_rambo::Massless_rambo(int _n, double _e_cms)
    : n {_n}, e_cms {_e_cms}, gamma_product {static_cast<double>(
                                  factorial(n - 3) * factorial(n - 4))}
{
}

void Massless_rambo::fill_weights(Event_data& evt) const
{
  for (int i {0}; i < evt.batch_size; ++i) {
    // Corresponds to (2.14) in Computer Physics Communications 40 (1986)
    // 359—373.
    const double w = sqrt(evt.x1[i] * evt.x2[i]) * e_cms;
    const double dlips = pow(2 * M_PI, 4) * 1. / pow(2 * M_PI, 3 * (n - 2));
    const double Vn =
        pow(M_PI / 2., n - 3) * pow(w, 2 * (n - 2) - 4) / gamma_product * dlips;
    evt.w[i] = Vn;
  }
}
