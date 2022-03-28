#ifndef EVENT_DATA_H
#define EVENT_DATA_H

#include "cvec4.h"
#include "helicity.h"
#include "math.h"
#include "vec4.h"
#include <vector>

class Event_data {

public:
  Event_data(int __n_ptcl, int _n_currents, int _n_external_currents,
             int _n_random_numbers_per_event, int _n_perm, int _n_me,
             int __batch_size = 1)
      : _batch_size {__batch_size}, _n_ptcl {__n_ptcl}, n_perm {_n_perm},
        n_currents {_n_currents}, _w(_batch_size, 1.0),
        _r(_batch_size * _n_random_numbers_per_event, -1.0),
        _e(_batch_size * _n_ptcl, 0.0), _px(_batch_size * _n_ptcl, 0.0),
        _py(_batch_size * _n_ptcl, 0.0), _pz(_batch_size * _n_ptcl, 0.0),
        _x1(_batch_size, 1.0), _x2(_batch_size, 1.0),
        _c0(_batch_size * (n_currents + _n_external_currents)),
        _c1(_batch_size * (n_currents + _n_external_currents)),
        _c2(_batch_size * (n_currents + _n_external_currents)),
        _c3(_batch_size * (n_currents + _n_external_currents)),
        _me_real(_batch_size * _n_me, 0.0), _me_imag(_batch_size * _n_me, 0.0)
  {
  }

  int batch_size() { return _batch_size; };
  int n_ptcl() { return _n_ptcl; };

  double& w(int evt) { return _w[evt]; }
  double w(int evt) const { return _w[evt]; }

  // This must not be used to change the form of _r, just to update its entries.
  std::vector<double>& r() { return _r; }
  double r(int evt, int i) const { return _r[i * _batch_size + evt]; }

  Vec4 p(int evt, int ptcl) const;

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

  C& c0(int evt, int c) { return _c0[c * _batch_size + evt]; }
  C c0(int evt, int c) const { return _c0[c * _batch_size + evt]; }

  CVec4 external_c(int evt, int i, Helicity helicity = Helicity::random)
  {
    CVec4 ret;
    ret[0] = external_c0(evt, i, helicity);
    ret[1] = external_c1(evt, i, helicity);
    ret[2] = external_c2(evt, i, helicity);
    ret[3] = external_c3(evt, i, helicity);
    return ret;
  }
  void set_external_c(int evt, int i, const CVec4& c,
                      Helicity helicity = Helicity::random)
  {
    external_c0(evt, i, helicity) = c[0];
    external_c1(evt, i, helicity) = c[1];
    external_c2(evt, i, helicity) = c[2];
    external_c3(evt, i, helicity) = c[3];
  }
  C& external_c0(int evt, int i, Helicity helicity = Helicity::random)
  {
    return _c0[(n_currents +
                (i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl)) *
                   _batch_size +
               evt];
  }
  C external_c0(int evt, int i, Helicity helicity = Helicity::random) const
  {
    return _c0[(n_currents +
                (i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl)) *
                   _batch_size +
               evt];
  }
  C& external_c1(int evt, int i, Helicity helicity = Helicity::random)
  {
    return _c1[(n_currents +
                (i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl)) *
                   _batch_size +
               evt];
  }
  C external_c1(int evt, int i, Helicity helicity = Helicity::random) const
  {
    return _c1[(n_currents +
                (i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl)) *
                   _batch_size +
               evt];
  }
  C& external_c2(int evt, int i, Helicity helicity = Helicity::random)
  {
    return _c2[(n_currents +
                (i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl)) *
                   _batch_size +
               evt];
  }
  C external_c2(int evt, int i, Helicity helicity = Helicity::random) const
  {
    return _c2[(n_currents +
                (i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl)) *
                   _batch_size +
               evt];
  }
  C& external_c3(int evt, int i, Helicity helicity = Helicity::random)
  {
    return _c3[(n_currents +
                (i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl)) *
                   _batch_size +
               evt];
  }
  C external_c3(int evt, int i, Helicity helicity = Helicity::random) const
  {
    return _c3[(n_currents +
                (i + ((static_cast<int>(helicity) + 1) % 2) * _n_ptcl)) *
                   _batch_size +
               evt];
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

  void debug_p(int evt);
  void debug_c(int evt);

private:
  int _batch_size;
  int _n_ptcl;
  int n_perm;
  int n_currents;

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

  // Matrix elements
  std::vector<double> _me_real;
  std::vector<double> _me_imag;
};

#endif
