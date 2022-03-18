#ifndef EVENT_DATA_H
#define EVENT_DATA_H

#include <complex>
#include <vector>

struct Event_data {

  Event_data(int _n_ptcl, int _n_currents, int _batch_size = 1)
      : batch_size {_batch_size}, e(_batch_size * _n_ptcl, 0.0),
        px(_batch_size * _n_ptcl, 0.0), py(_batch_size * _n_ptcl, 0.0),
        pz(_batch_size * _n_ptcl, 0.0), c0(_batch_size * _n_currents),
        c1(_batch_size * _n_currents), c2(_batch_size * _n_currents),
        c3(_batch_size * _n_currents)
  {
  }

  // Number of events per batch
  int batch_size;

  // Momenta
  std::vector<double> e;
  std::vector<double> px;
  std::vector<double> py;
  std::vector<double> pz;

  // Currents
  std::vector<std::complex<double>> c0;
  std::vector<std::complex<double>> c1;
  std::vector<std::complex<double>> c2;
  std::vector<std::complex<double>> c3;
};

#endif
