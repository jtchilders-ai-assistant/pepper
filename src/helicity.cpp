#include "helicity.h"
#include "weyl.h"

std::ostream& operator<<(std::ostream& os, Helicity h)
{
  switch (h) {
    case Helicity::random:
      return os << "random";
    case Helicity::plus:
      return os << "+";
    case Helicity::minus:
      return os << "-";
  }
}

// Auxiliary vector k used to build polarisation vectors.
// These correspond to the k^\pm defined in arXiv:0808.3674.
const Vec4 k {1.0, M_SQRT1_2, M_SQRT1_2, 0.0};
const Weyl k_plus {Helicity::plus, k};
const Weyl k_minus {Helicity::minus, k};

// This corresponds to Eq. (36) in arXiv:0808.3674, evaluating the spinor scalar
// product using the Weyl--van-der-Waerden--Formalism as laid down in
// arXiv:hep-ph/9805445 (using a different Gamma matrices convention!)
// or in
// https://de.m.wikipedia.org/wiki/Spinor-Helizitäts-Formalismus
// which uses the same convention as arXiv:0808.3674.
// Note also that this and all expressions in weyl.h are equivalent to the
// implementation in Sherpa in METOOLS::Polarization_Tools and ATOOLS::Spinor.
CVec4 build_massless_polarisation_vector(const Vec4& p, Helicity h)
{
  if (h == Helicity::plus) {
    Weyl weyl {Helicity::minus, p};
    return CVec4 {k_plus, weyl} / (M_SQRT2 * std::conj(k_minus * weyl));
  }
  else {
    Weyl weyl {Helicity::plus, p};
    return CVec4 {weyl, k_minus} / (M_SQRT2 * std::conj(k_plus * weyl));
  }
}
