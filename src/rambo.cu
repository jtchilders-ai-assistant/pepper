#include "device_event_data.cuh"
#include "event_data.h"
#include "rambo.h"
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

// Define kernel for filling massless Rambo momenta
// TODO: Is there any way we can just pass Device_event_data and re-use the same code?
__global__ void d_massless_rambo_fill_momenta(double* e, double* px, double* py,
                                              double* pz, double* x1,
                                              double* x2, double* r, int n_t,
                                              int n, double e_cms)
{
  const size_t t {threadIdx.x + blockDim.x * blockIdx.x};

  // Incoming momenta
  e[t + 0 * n_t] = -x1[t] * e_cms / 2.0;
  pz[t + 0 * n_t] = -x1[t] * e_cms / 2.0;
  px[t + 0 * n_t] = 0.0;
  py[t + 0 * n_t] = 0.0;
  e[t + 1 * n_t] = -x2[t] * e_cms / 2.0;
  pz[t + 1 * n_t] = x2[t] * e_cms / 2.0;
  px[t + 1 * n_t] = 0.0;
  py[t + 1 * n_t] = 0.0;

  // In the cms frame, p1+p2 = (w,0,0,0).
  const double w {sqrt(x1[t] * x2[t]) * e_cms};

  // Apply trafo (3.1) in Computer Physics Communications 40 (1986) 359—373
  // and calculate sum of momenta Q to prepare the transformation in (2.5).
  // TODO: Define Vec4 as a class that can be used on the device
  double Q[4] = {0.0, 0.0, 0.0, 0.0};
  for (int p {2}; p < n; p++) {
    const double c = 2.0 * r[t + (4 * (p - 2) + 0) * n_t] - 1.0;
    const double phi = 2.0 * M_PI * r[t + (4 * (p - 2) + 1) * n_t];
    e[t + p * n_t] = -std::log(r[t + (4 * (p - 2) + 2) * n_t] *
                               r[t + (4 * (p - 2) + 3) * n_t]);
    px[t + p * n_t] = e[t + p * n_t] * std::sqrt(1.0 - c * c) * std::cos(phi);
    py[t + p * n_t] = e[t + p * n_t] * std::sqrt(1.0 - c * c) * std::sin(phi);
    pz[t + p * n_t] = e[t + p * n_t] * c;
    Q[0] += e[t + p * n_t];
    Q[1] += px[t + p * n_t];
    Q[2] += py[t + p * n_t];
    Q[3] += pz[t + p * n_t];
  }
  const double M = std::sqrt(Q[0]*Q[0] - Q[1]*Q[1] - Q[2]*Q[2] - Q[3]*Q[3]);
  const double gamma = Q[0] / M;
  const double a = 1.0 / (1.0 + gamma);
  const double x = w / M;
  // TODO: Define Vec3 as a class that can be used on the device
  const double b[3] = {-Q[1]/M, -Q[2]/M, -Q[3]/M};

  // Apply trafo (2.4) in Computer Physics Communications 40 (1986) 359—373
  for (int p {2}; p < n; p++) {
    const double bq =
        b[0] * px[t + p * n_t] + b[1] * py[t + p * n_t] + b[2] * pz[t + p * n_t];
    const double q0 = e[t + p * n_t];
    e[t + p * n_t] = x * (gamma * q0 + bq);
    px[t + p * n_t] = x * (px[t + p * n_t] + b[0] * q0 + a * bq * b[0]);
    py[t + p * n_t] = x * (py[t + p * n_t] + b[1] * q0 + a * bq * b[1]);
    pz[t + p * n_t] = x * (pz[t + p * n_t] + b[2] * q0 + a * bq * b[2]);
  }
  // Boost the momenta in the respective rest frame
  const double beta = -(x1[t] - x2[t]) / (x1[t] + x2[t]);
  const double gamma_factor = sqrt(1. / (1. - beta * beta));
  for (int p {2}; p < n; p++) {
    const double _e = e[t + p * n_t];
    const double _pz = pz[t + p * n_t];
    e[t + p * n_t] = gamma_factor * (_e - beta * _pz);
    pz[t + p * n_t] = gamma_factor * (_pz - beta * _e);
  }
}

void Rambo::fill_fixed_momenta(Event_data& evt) const
{
  // Copy fixed momenta into device memory
  for (size_t p {0}; p < fixed_momenta.size(); ++p) {
    thrust::fill(evt.d->e.begin() + p * evt.batch_size(),
                 evt.d->e.begin() + (p + 1) * evt.batch_size(),
                 fixed_momenta[p][0]);
    thrust::fill(evt.d->px.begin() + p * evt.batch_size(),
                 evt.d->px.begin() + (p + 1) * evt.batch_size(),
                 fixed_momenta[p][1]);
    thrust::fill(evt.d->py.begin() + p * evt.batch_size(),
                 evt.d->py.begin() + (p + 1) * evt.batch_size(),
                 fixed_momenta[p][2]);
    thrust::fill(evt.d->pz.begin() + p * evt.batch_size(),
                 evt.d->pz.begin() + (p + 1) * evt.batch_size(),
                 fixed_momenta[p][3]);
  }

  // TODO: Later, there will be no need to copy back into host memory,
  // but for now, we need this for our iterative porting.
  thrust::copy(evt.d->e.begin(), evt.d->e.end(), &evt.e(0, 0));
  thrust::copy(evt.d->px.begin(), evt.d->px.end(), &evt.px(0, 0));
  thrust::copy(evt.d->py.begin(), evt.d->py.end(), &evt.py(0, 0));
  thrust::copy(evt.d->pz.begin(), evt.d->pz.end(), &evt.pz(0, 0));
}

void Massless_rambo::fill_momenta(Event_data& evt) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  d_massless_rambo_fill_momenta<<<256, evt.batch_size()/256>>>(
      thrust::raw_pointer_cast(&evt.d->e[0]),
      thrust::raw_pointer_cast(&evt.d->px[0]),
      thrust::raw_pointer_cast(&evt.d->py[0]),
      thrust::raw_pointer_cast(&evt.d->pz[0]),
      thrust::raw_pointer_cast(&evt.d->x1[0]),
      thrust::raw_pointer_cast(&evt.d->x2[0]),
      thrust::raw_pointer_cast(&evt.d->r[0]),
      evt.batch_size(),
      evt.n_ptcl(),
      e_cms);
  d_massless_rambo_fill_momenta<<<1, evt.batch_size() % 256>>>(
      thrust::raw_pointer_cast(&evt.d->e[0] + 256 * (evt.batch_size()/256)),
      thrust::raw_pointer_cast(&evt.d->px[0] + 256 * (evt.batch_size()/256)),
      thrust::raw_pointer_cast(&evt.d->py[0] + 256 * (evt.batch_size()/256)),
      thrust::raw_pointer_cast(&evt.d->pz[0] + 256 * (evt.batch_size()/256)),
      thrust::raw_pointer_cast(&evt.d->x1[0] + 256 * (evt.batch_size()/256)),
      thrust::raw_pointer_cast(&evt.d->x2[0] + 256 * (evt.batch_size()/256)),
      thrust::raw_pointer_cast(&evt.d->r[0] + 256 * (evt.batch_size()/256)),
      evt.batch_size(),
      evt.n_ptcl(),
      e_cms);
  CUDA_CALL(cudaDeviceSynchronize());
  const auto t1 = std::chrono::high_resolution_clock::now();
  fill_momenta_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);

  // TODO: Later, there will be no need to copy back into host memory,
  // but for now, we need this for our iterative porting.
  thrust::copy(evt.d->e.begin(), evt.d->e.end(), &evt.e(0, 0));
  thrust::copy(evt.d->px.begin(), evt.d->px.end(), &evt.px(0, 0));
  thrust::copy(evt.d->py.begin(), evt.d->py.end(), &evt.py(0, 0));
  thrust::copy(evt.d->pz.begin(), evt.d->pz.end(), &evt.pz(0, 0));
}
