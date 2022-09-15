#include "device_event_data.cuh"
#include "event_data.h"
#include "helicity_configurations.h"

void Device_event_data_deleter::operator()(Device_event_data* d) { delete d; }

Device_event_data::Device_event_data(const Process& proc,
                                     const Helicity_settings& hel_settings,
                                     int _n_perm, int _batch_size)
    : batch_size {_batch_size}, n_ptcl {proc.n_ptcl()}, n_perm {_n_perm},
      n_external_states {n_ptcl}
{
  const int n_internal_states {(n_ptcl * (n_ptcl - 1)) / 2};

  // For helicity sampling, we need to hold the corresponding external
  // states only.  For helicity summing, we want to precalculate and hold
  // external states in both their "+" and "-" helicities.
  // Strictly speaking, we do not need one of 2*n_ptcl states when using
  // parity-symmetric summing, but its calculation time is negligible.
  n_external_helicity_states = n_ptcl;
  if (hel_settings.treatment == Helicity_treatment::summed)
    n_external_helicity_states *= 2;

  // For cached helicity summing, we need to store twice the number of
  // matrix elements, both for the "+" and the "-" helicity of the final
  // current.
  int n_me = n_perm;
  if (hel_settings.cached_summing())
    n_me *= 2;

  w.resize(batch_size, 1.0);

  // TODO: Reduce duplication with Event_data::Event_data

  // Random numbers for sampling momenta
  int n_random_numbers {batch_size * (4 * (n_ptcl - 2))};
  // Optionally add one random number for helicity sampling
  if (hel_settings.treatment == Helicity_treatment::sampled)
    n_random_numbers++;
  r.resize(n_random_numbers, -1.0);

  e.resize(batch_size * (n_internal_states + n_external_states), 0.0);
  px.resize(batch_size * (n_internal_states + n_external_states), 0.0);
  py.resize(batch_size * (n_internal_states + n_external_states), 0.0);
  pz.resize(batch_size * (n_internal_states + n_external_states), 0.0);

  x1.resize(batch_size, 1.0);
  x2.resize(batch_size, 1.0);

  y.resize(batch_size * (n_ptcl - 2));
  phi.resize(batch_size * (n_ptcl - 2));

  c0.resize(batch_size * (n_internal_states + n_external_helicity_states));
  c1.resize(batch_size * (n_internal_states + n_external_helicity_states));
  c2.resize(batch_size * (n_internal_states + n_external_helicity_states));
  c3.resize(batch_size * (n_internal_states + n_external_helicity_states));

  ptcl.resize(n_internal_states + n_external_states, 1.0);
  for (int i {0}; i < n_ptcl; ++i) {
    ptcl[i] = proc.particle_all_outgoing(i);
  }
  hels.resize(n_internal_states);

  me_real.resize(batch_size * n_me, 0.0);
  me_imag.resize(batch_size * n_me, 0.0);
  me2.resize(batch_size, 0.0);

  initialise_device_data();
}

Device_event_data::Device_event_data(const Device_event_data& other)
    : batch_size {other.batch_size}, n_ptcl {other.n_ptcl},
      n_perm {other.n_perm}, n_external_states {other.n_external_states},
      n_external_helicity_states {other.n_external_helicity_states},
      w {other.w}, r {other.r}, e {other.e}, px {other.px}, py {other.py},
      pz {other.pz}, x1 {other.x1}, x2 {other.x2}, y {other.y}, phi {other.phi},
      c0 {other.c0}, c1 {other.c1}, c2 {other.c2}, c3 {other.c3},
      ptcl {other.ptcl}, hels {other.hels}, me_real {other.me_real},
      me_imag {other.me_imag}, me2 {other.me2}
{
  initialise_device_data();
}

Device_event_data& Device_event_data::operator=(const Device_event_data& other)
{
  batch_size = other.batch_size;
  n_ptcl = other.n_ptcl;
  n_perm = other.n_perm;
  n_external_states = other.n_external_states;
  n_external_helicity_states = other.n_external_helicity_states;
  w = other.w;
  r = other.r;
  e = other.e;
  px = other.px;
  py = other.py;
  pz = other.pz;
  x1 = other.x1;
  x2 = other.x2;
  y = other.y;
  phi = other.phi;
  c0 = other.c0;
  c1 = other.c1;
  c2 = other.c2;
  c3 = other.c3;
  ptcl = other.ptcl;
  hels = other.hels;
  me_real = other.me_real;
  me_imag = other.me_imag;
  me2 = other.me2;
  initialise_device_data();
  return *this;
}

Device_event_data::~Device_event_data() { CUDA_CALL(cudaFree(d)); }

void Device_event_data::initialise_device_data()
{
  D_device_event_data data;
  data.batch_size = batch_size;
  data._n_ptcl = n_ptcl;
  data.n_perm = n_perm;
  data.n_external_states = n_external_states;
  data.n_external_helicity_states = n_external_helicity_states;
  data._w = thrust::raw_pointer_cast(&w[0]);
  data._r = thrust::raw_pointer_cast(&r[0]);
  data._e = thrust::raw_pointer_cast(&e[0]);
  data._px = thrust::raw_pointer_cast(&px[0]);
  data._py = thrust::raw_pointer_cast(&py[0]);
  data._pz = thrust::raw_pointer_cast(&pz[0]);
  data._x1 = thrust::raw_pointer_cast(&x1[0]);
  data._x2 = thrust::raw_pointer_cast(&x2[0]);
  data._y = thrust::raw_pointer_cast(&y[0]);
  data._phi = thrust::raw_pointer_cast(&phi[0]);
  data._c0 = thrust::raw_pointer_cast(&c0[0]);
  data._c1 = thrust::raw_pointer_cast(&c1[0]);
  data._c2 = thrust::raw_pointer_cast(&c2[0]);
  data._c3 = thrust::raw_pointer_cast(&c3[0]);
  data._ptcl = thrust::raw_pointer_cast(&ptcl[0]);
  data._hels = thrust::raw_pointer_cast(&hels[0]);
  data._me_real = thrust::raw_pointer_cast(&me_real[0]);
  data._me_imag = thrust::raw_pointer_cast(&me_imag[0]);
  data._me2 = thrust::raw_pointer_cast(&me2[0]);
  CUDA_CALL(cudaMalloc((void**)&d, sizeof(D_device_event_data)));
  CUDA_CALL(cudaMemcpy(d, &data, sizeof(D_device_event_data),
                       cudaMemcpyHostToDevice));
}
