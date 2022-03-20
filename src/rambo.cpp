#include "rambo.h"
#include "math.h"

Massless_rambo::Massless_rambo(int _n, double _e_cms)
    : n {_n}, e_cms {_e_cms},
    gamma_product {static_cast<double>(factorial(n - 3) * factorial(n - 4))}
{
}
