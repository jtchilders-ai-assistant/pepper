#ifndef EVENT_DATA_H
#define EVENT_DATA_H

#include <complex>
#include <vector>

struct Event_data {

  Event_data(int _n_ptcl, int _n_currents, int n_random_numbers_per_event, int _batch_size = 1)
      : batch_size {_batch_size}, w(_batch_size, 1.0),
        r(_batch_size * n_random_numbers_per_event, -1.0),
        e(_batch_size * _n_ptcl, 0.0), px(_batch_size * _n_ptcl, 0.0),
        py(_batch_size * _n_ptcl, 0.0), pz(_batch_size * _n_ptcl, 0.0),
        x1(_batch_size, 1.0), x2(_batch_size, 1.0),
        c0(_batch_size * _n_currents), c1(_batch_size * _n_currents),
        c2(_batch_size * _n_currents), c3(_batch_size * _n_currents)
  {
  }

  // Number of events per batch
  int batch_size;

  // Weights
  std::vector<double> w;

  // Random numbers
  std::vector<double> r;

  // Momenta
  std::vector<double> e;
  std::vector<double> px;
  std::vector<double> py;
  std::vector<double> pz;

  // Longitudinal momentum fractions
  std::vector<double> x1;
  std::vector<double> x2;

  // Currents
  std::vector<std::complex<double>> c0;
  std::vector<std::complex<double>> c1;
  std::vector<std::complex<double>> c2;
  std::vector<std::complex<double>> c3;
};

#endif
