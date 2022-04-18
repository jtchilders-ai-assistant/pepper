#ifndef EVENT_DATA_H
#define EVENT_DATA_H

#include "cvec4.h"
#include "helicity.h"
#include "helicity_configurations.h"
#include "math.h"
#include "vec4.h"
#include <vector>

class Event_data {

public:
  Event_data(int __n_ptcl, Helicity_mode hmode, int _n_perm,
             int __batch_size = 1)
      : _batch_size {__batch_size}, _n_ptcl {__n_ptcl}, n_perm {_n_perm},
        helicity_mode {hmode},

        n_internal_states {(_n_ptcl * (_n_ptcl - 1)) / 2},
        n_external_states {_n_ptcl},

        // For helicity sampling, we need a random number per event to sample
        // its helicity configuration, and we need to hold the corresponding
        // external states.
        // For helicity summing, we want to precalculate and hold external
        // states in both their "+" and "-" helicities.
        n_external_helicity_states {
            hmode == Helicity_mode::sampling ? _n_ptcl : 2 * _n_ptcl},
        n_random_numbers_per_event {hmode == Helicity_mode::sampling
                                        ? 4 * (_n_ptcl - 2) + 1
                                        : 4 * (_n_ptcl - 2)},
        n_me {n_perm * (hmode == Helicity_mode::cached_summing ? 2 : 1)},

        _w(_batch_size, 1.0),
        _r(_batch_size * n_random_numbers_per_event, -1.0),

        _e(_batch_size * (n_internal_states + n_external_states), 0.0),
        _px(_batch_size * (n_internal_states + n_external_states), 0.0),
        _py(_batch_size * (n_internal_states + n_external_states), 0.0),
        _pz(_batch_size * (n_internal_states + n_external_states), 0.0),

        _x1(_batch_size, 1.0), _x2(_batch_size, 1.0),

        _c0(_batch_size * (n_internal_states + n_external_helicity_states)),
        _c1(_batch_size * (n_internal_states + n_external_helicity_states)),
        _c2(_batch_size * (n_internal_states + n_external_helicity_states)),
        _c3(_batch_size * (n_internal_states + n_external_helicity_states)),

        _ptcl(n_internal_states + n_external_helicity_states),
        _hels(_batch_size * n_internal_states),

        _me_real(_batch_size * n_me, 0.0), _me_imag(_batch_size * n_me, 0.0),
        _me2(_batch_size, 0.0)
  {
    (void)helicity_mode;
  }

  int batch_size() const { return _batch_size; };
  int n_ptcl() const { return _n_ptcl; };

  double xs_sum() const;
  double xs2_sum() const;

  double& w(int evt) { return _w[evt]; }
  double w(int evt) const { return _w[evt]; }
  void apply_weight_prefactor(double fac)
  {
    for (auto& w_i : _w)
      w_i *= fac;
  }

  // This must not be used to change the form of _r, just to update its entries.
  std::vector<double>& r() { return _r; }
  double r(int evt, int i) const { return _r[i * _batch_size + evt]; }

  Vec4 p(int evt, int ptcl) const
  {
    return {e(evt, ptcl), px(evt, ptcl), py(evt, ptcl), pz(evt, ptcl)};
  }
  Vec4 internal_p(int evt, int i) const
  {
    return {internal_e(evt, i), internal_px(evt, i), internal_py(evt, i),
            internal_pz(evt, i)};
  }

  double& e(int evt, int ptcl) { return _e[ptcl * _batch_size + evt]; }
  double e(int evt, int ptcl) const { return _e[ptcl * _batch_size + evt]; }

  double& px(int evt, int ptcl) { return _px[ptcl * _batch_size + evt]; }
  double px(int evt, int ptcl) const { return _px[ptcl * _batch_size + evt]; }

  double& py(int evt, int ptcl) { return _py[ptcl * _batch_size + evt]; }
  double py(int evt, int ptcl) const { return _py[ptcl * _batch_size + evt]; }

  double& pz(int evt, int ptcl) { return _pz[ptcl * _batch_size + evt]; }
  double pz(int evt, int ptcl) const { return _pz[ptcl * _batch_size + evt]; }

  double& x1(int evt) { return _x1[evt]; }
  double x1(int evt) const { return _x1[evt]; }

  double& x2(int evt) { return _x2[evt]; }
  double x2(int evt) const { return _x2[evt]; }

  double& internal_e(int evt, int i)
  {
    return _e[(n_external_states + i) * _batch_size + evt];
  }
  double internal_e(int evt, int i) const
  {
    return _e[(n_external_states + i) * _batch_size + evt];
  }
  double& internal_px(int evt, int i)
  {
    return _px[(n_external_states + i) * _batch_size + evt];
  }
  double internal_px(int evt, int i) const
  {
    return _px[(n_external_states + i) * _batch_size + evt];
  }
  double& internal_py(int evt, int i)
  {
    return _py[(n_external_states + i) * _batch_size + evt];
  }
  double internal_py(int evt, int i) const
  {
    return _py[(n_external_states + i) * _batch_size + evt];
  }
  double& internal_pz(int evt, int i)
  {
    return _pz[(n_external_states + i) * _batch_size + evt];
  }
  double internal_pz(int evt, int i) const
  {
    return _pz[(n_external_states + i) * _batch_size + evt];
  }

  CVec4 c(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    CVec4 ret;
    ret[0] = c0(evt, i, helicity);
    ret[1] = c1(evt, i, helicity);
    ret[2] = c2(evt, i, helicity);
    ret[3] = c3(evt, i, helicity);
    return ret;
  }
  CVec4 internal_c(int evt, int i) const
  {
    CVec4 ret;
    ret[0] = internal_c0(evt, i);
    ret[1] = internal_c1(evt, i);
    ret[2] = internal_c2(evt, i);
    ret[3] = internal_c3(evt, i);
    return ret;
  }
  void set_c(int evt, int i, const CVec4& c,
             Helicity helicity = Helicity::unset)
  {
    c0(evt, i, helicity) = c[0];
    c1(evt, i, helicity) = c[1];
    c2(evt, i, helicity) = c[2];
    c3(evt, i, helicity) = c[3];
  }
  void set_internal_c(int evt, int i, const CVec4& c)
  {
    internal_c0(evt, i) = c[0];
    internal_c1(evt, i) = c[1];
    internal_c2(evt, i) = c[2];
    internal_c3(evt, i) = c[3];
  }
  C& c0(int evt, int i, Helicity helicity = Helicity::unset)
  {
    return _c0[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                   _batch_size +
               evt];
  }
  C c0(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    return _c0[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                   _batch_size +
               evt];
  }
  C& c1(int evt, int i, Helicity helicity = Helicity::unset)
  {
    return _c1[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                   _batch_size +
               evt];
  }
  C c1(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    return _c1[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                   _batch_size +
               evt];
  }
  C& c2(int evt, int i, Helicity helicity = Helicity::unset)
  {
    return _c2[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                   _batch_size +
               evt];
  }
  C c2(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    return _c2[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                   _batch_size +
               evt];
  }
  C& c3(int evt, int i, Helicity helicity = Helicity::unset)
  {
    return _c3[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                   _batch_size +
               evt];
  }
  C c3(int evt, int i, Helicity helicity = Helicity::unset) const
  {
    return _c3[(i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl) *
                   _batch_size +
               evt];
  }

  C& internal_c0(int evt, int c)
  {
    return _c0[(n_external_helicity_states + c) * _batch_size + evt];
  }
  C internal_c0(int evt, int c) const
  {
    return _c0[(n_external_helicity_states + c) * _batch_size + evt];
  }
  C& internal_c1(int evt, int c)
  {
    return _c1[(n_external_helicity_states + c) * _batch_size + evt];
  }
  C internal_c1(int evt, int c) const
  {
    return _c1[(n_external_helicity_states + c) * _batch_size + evt];
  }
  C& internal_c2(int evt, int c)
  {
    return _c2[(n_external_helicity_states + c) * _batch_size + evt];
  }
  C internal_c2(int evt, int c) const
  {
    return _c2[(n_external_helicity_states + c) * _batch_size + evt];
  }
  C& internal_c3(int evt, int c)
  {
    return _c3[(n_external_helicity_states + c) * _batch_size + evt];
  }
  C internal_c3(int evt, int c) const
  {
    return _c3[(n_external_helicity_states + c) * _batch_size + evt];
  }

  int& ptcl(int p)
  {
    return _ptcl[p];
  }
  int ptcl(int p) const
  {
    return _ptcl[p];
  }

  int& internal_ptcl(int p)
  {
    return _ptcl[n_external_helicity_states + p];
  }
  int internal_ptcl(int p) const
  {
    return _ptcl[n_external_helicity_states + p];
  }

  Helicity& helicity(int evt, int p)
  {
    return _hels[p * _batch_size + evt];
  }
  Helicity helicity(int evt, int p) const
  {
    return _hels[p * _batch_size + evt];
  }

  double& me_real(int evt, int perm)
  {
    return _me_real[perm * _batch_size + evt];
  }
  double me_real(int evt, int perm) const
  {
    return _me_real[perm * _batch_size + evt];
  }

  double& me_imag(int evt, int perm)
  {
    return _me_imag[perm * _batch_size + evt];
  }
  double me_imag(int evt, int perm) const
  {
    return _me_imag[perm * _batch_size + evt];
  }

  double& alt_me_real(int evt, int perm)
  {
    return _me_real[(n_perm + perm) * _batch_size + evt];
  }
  double alt_me_real(int evt, int perm) const
  {
    return _me_real[(n_perm + perm) * _batch_size + evt];
  }

  double& alt_me_imag(int evt, int perm)
  {
    return _me_imag[(n_perm + perm) * _batch_size + evt];
  }
  double alt_me_imag(int evt, int perm) const
  {
    return _me_imag[(n_perm + perm) * _batch_size + evt];
  }

  double& me2(int evt) { return _me2[evt]; }
  double me2(int evt) const { return _me2[evt]; }
  void apply_me2_prefactor(double fac)
  {
    for (auto& me2_i : _me2)
      me2_i *= fac;
  }

  void debug_p(int evt);
  void debug_c(int evt);
  void debug_internal_c(int evt);
  void debug_me(int evt);

private:
  int _batch_size;
  int _n_ptcl;
  int n_perm;
  Helicity_mode helicity_mode;
  int n_internal_states;
  int n_external_states;
  int n_external_helicity_states;
  int n_random_numbers_per_event;
  int n_me;

  // Weights
  std::vector<double> _w;

  // Random numbers
  std::vector<double> _r;

  // Momenta
  std::vector<double> _e;
  std::vector<double> _px;
  std::vector<double> _py;
  std::vector<double> _pz;

  // Longitudinal momentum fractions
  std::vector<double> _x1;
  std::vector<double> _x2;

  // Currents
  std::vector<C> _c0;
  std::vector<C> _c1;
  std::vector<C> _c2;
  std::vector<C> _c3;

  // Particle types and helicities
  std::vector<int> _ptcl;
  std::vector<Helicity> _hels;

  // Matrix elements
  std::vector<double> _me_real;
  std::vector<double> _me_imag;
  std::vector<double> _me2;
};

#endif
