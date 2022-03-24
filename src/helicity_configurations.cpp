#include "helicity_configurations.h"
#include "event_data.h"
#include "print.h"
#include "process.h"
#include "rng.h"
#include "vec4.h"
#include <array>
#include <string>

std::string to_string(Helicity_mode h)
{
  switch (h) {
  case Helicity_mode::sampling:
    return "Sampling";
  case Helicity_mode::summing:
    return "Summing";
  case Helicity_mode::cached_summing:
    return "Cached summing";
  }
}

Helicity_mode to_helicity_mode(const std::string& s)
{
  if (s.find("amp") != std::string::npos)
    return Helicity_mode::sampling;
  if (s.find("ach") != std::string::npos)
    return Helicity_mode::cached_summing;
  if (s.find("um") != std::string::npos)
    return Helicity_mode::summing;
  throw std::invalid_argument {"`" + s +
                               "' can not be translated to a helicity mode."};
}

bool Helicity_configurations::advance()
{
  current++;
  VAR(current);
  switch (mode) {
  case Helicity_mode::summing:
  case Helicity_mode::cached_summing:
    return (current < n_helicities);
  case Helicity_mode::sampling:
    return (current < 1);
  }
}

void Helicity_configurations::construct_external_state(
    Event_data& evt, const Process& proc, const Helicity fixed_helicity) const
{
  const int n_ptcl = evt.n_ptcl();
  const int batch_size = evt.batch_size();

  for (int p {0}; p < n_ptcl; ++p) {
    const int ptcl {proc.particle_all_outgoing(p)};

    for (int i {0}; i < batch_size; ++i) {

      // Determine selected helicity configuration
      int current_i {-1};
      if (fixed_helicity == Helicity::random) {
        current_i =
            r_to_int_range(evt.r(i, (n_ptcl - 2) * 4), 0, n_helicities - 1);
      }

      // Determine helicity
      Helicity helicity {fixed_helicity};
      if (helicity == Helicity::random) {
        helicity = static_cast<Helicity>((current_i & (1 << p)) >> p);
      }

      Vec4 mom = evt.p(i, p);

      if (ptcl == 0) {
        build_polarisation_vector(mom, helicity);
        // TODO: Implement gluon-only case first and test it against
        // BlockGen-MELIA NOTE: It does need no rs or bs, for now, only the
        // polarisation vectors must be calculated and correctly stored for now.
        // TODO: replace this nonsensical rhs in this assignment.
        // TODO: Use the new Vec4 class and only fill momentum at the
        // end, to clean up the code.
        // evt.external_c0(i, p, fixed_helicity) = evt.e(i, p);
        // std::array<double, 4> mom {evt.e(i, p), evt.px(i, p), evt.py(i, p),
        //                           evt.pz(i, p)};

      }
    }
  }
}

void Helicity_configurations::precalculate_all_external_states(
    Event_data& evt, const Process& proc) const
{
  for (int h {0}; h < 2; ++h) {
    construct_external_state(evt, proc, static_cast<Helicity>(h));
  }
}

void Helicity_configurations::precalculate_external_states(
    Event_data& evt, const Process& proc) const
{
  construct_external_state(evt, proc);
}

Current build_polarisation_vector(const Vec4& mom, Helicity h)
{
  // TODO: implement
  (void)mom;
  (void)h;
  return {};
        /*
         *
         * MINUS::
         *
        #define SQRT_05 0.70710678118654757
        Mom<double> m_k{1.0, SQRT_05, SQRT_05, 0.0};
        Weyl m_kp(1, m_k);
        Weyl m_km(-1, m_k);
        q = p - p.Abs2 / (2.0 * m_k * p) * m_k
        Weyl pp(1, q);
        CVec4 e(VT(pp, m_km));
        return e / (sqrttwo * std::conj(m_kp * pp));

CVec4 VT(Weyl &a, Weyl &b) {
  CVec4 e;
  e[0] = a.U1() * b.U1() + a.U2() * b.U2();
  e[1] = a.U1() * b.U2() + a.U2() * b.U1();
  e[2] = std::complex<double>(0.0, 1.0) * (a.U1() * b.U2() - a.U2() * b.U1());
  e[3] = a.U1() * b.U1() - a.U2() * b.U2();
  return e;
  }

  Weyl(const int &r, const Mom<double> &p){
    // THIS IS A HACK!
    // I *think* the sign of r is switched wrt. ATOOLS
    m_b = 1;
    m_r = -r;
    _Spinor(1,-r,p);
  }
  void _Spinor(const int &b, const int &r, const Mom<double> &p){
    double pp(p.PPlus()), pm(p.PMinus());
    Complex rpp(sqrt(Complex(p.PPlus())));
    Complex rpm(sqrt(Complex(p.PMinus())));
    Complex pt(Complex(p[1], p[2]));
    if(pt != Complex(0.0, 0.0))
      rpm = Complex(pt.real(), r < 0 ? pt.imag() : -pt.imag()) / rpp;

    m_b = b;
    m_r = r;
    m_u1 = rpp;
    m_u2 = rpm;

    if (pp<0.0 || pm<0.0) {
      if (m_r<0) {
        m_u1=Complex(-m_u1.imag(),m_u1.real());
        m_u2=Complex(-m_u2.imag(),m_u2.real());
      }
      else {
        m_u1=-Complex(-m_u1.imag(),m_u1.real());
        m_u2=-Complex(-m_u2.imag(),m_u2.real());
      }
    }
  }
  inline T PPlus() const { return data[0] + data[3]; }

  inline T PMinus() const { return data[0] - data[3]; }
        */
}
