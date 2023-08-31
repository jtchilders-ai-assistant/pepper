#include "event_handle.h"
#include "floating_point_comparisons.h"
#include "helicity_configurations.h"
#include "print.h"
#include "process.h"
#include<KokkosBlas1_dot.hpp>
#include<KokkosBlas1_nrm2_squared.hpp>
#include<KokkosBlas1_scal.hpp>

#include <array>
#include <iomanip>

// Event_handle::Event_handle(const Event_handle& evt)
// {
//   h = evt.h;
//   copy_device_data(evt);
// }

// Event_handle& Event_handle::operator=(const Event_handle& evt)
// {
//   h = evt.h;
//   copy_device_data(evt);
//   return *this;
// }

Event_handle::Event_handle(const Process& proc_group,
                       const Helicity_settings& hel_settings,
                       long _batch_size,
                       int n_phase_space_random_numbers)
{
   reset(proc_group,hel_settings,_batch_size,n_phase_space_random_numbers);
}

void Event_handle::reset(const Process& proc_group,
           const Helicity_settings& hel_settings,
           long _batch_size,
           int n_phase_space_random_numbers) {
  host.batch_size = _batch_size;
  host.n_phase_space_random_numbers = n_phase_space_random_numbers;
  host.n_active_helicities() = proc_group.max_n_active_helicities();
  if (hel_settings.treatment == Helicity_treatment::sampled) {
    host.n_helicity_blocks = (_batch_size - 1) / HELICITY_BLOCK_SIZE + 1;
  }
  else {
    host.n_helicity_blocks = 1;
  }
  host.n_ptcl = proc_group.n_ptcl();
  host.n_perm = proc_group.max_n_perm();

  detail::configure_internal_state_count(host, proc_group.n_lepton_pairs());
  host.n_external_states = host.n_ptcl;

  detail::configure_helicity_state_counts(host, hel_settings.treatment);

  detail::configure_matrix_element_counts(host, hel_settings);

  // takes care of RNG, X12, Momenta, Currents, ME-real/imag
  detail::configure_storage(host, hel_settings.treatment);

  detail::configure_particle_and_helicity_storage(host, hel_settings.treatment);
  detail::configure_weight_and_me2_storage(host);
  detail::configure_scale_storage(host);
  detail::configure_coupling_storage(host);

  device = host;

  // For now, flavour channels are only sampled on the host. Therefore we
  // allocate the storage here, unconditionally. Note that this will change
  // later, when we begin supporting a version of LHAPDF that runs on the
  // device.
  flav_channels.resize(_batch_size, 0);
}

double Event_handle::xs_sum() const
{
  return KokkosBlas::dot(device.w,device.me2);
}

double Event_handle::xs2_sum() const
{
  double sum {0.0};
  const auto& devdata = device;
  Kokkos::parallel_reduce(__func__,devdata.w.extent(0), KOKKOS_LAMBDA(const int& i,double& local_sum){
    local_sum += devdata.w(i) * devdata.w(i) * devdata.me2(i) * devdata.me2(i);
  },sum);
  return sum;
}

int Event_handle::n_nonzero() const
{
  int num_nonzero = 0;
  const auto& devdata = device;
  Kokkos::parallel_reduce(__func__,devdata.w.extent(0), KOKKOS_LAMBDA(const int& i, int& sum) {
    if(devdata.w(i) != 0) sum++;
  },num_nonzero);
  return num_nonzero;
}

void Event_handle::apply_weight_prefactor(double fac)
{
  KokkosBlas::scal(device.w,fac,device.w);
}

void Event_handle::reset_me(int perm)
{ 
  const auto& devdata = device;
  Kokkos::parallel_for(__func__,device.me_real.extent(0),KOKKOS_LAMBDA(const int& evt_idx){
    if(devdata.w(evt_idx) != 0){
      devdata.me_real(evt_idx, perm) = 0.0;
      devdata.me_imag(evt_idx, perm) = 0.0;
    }
  });
}

void Event_handle::reset_alt_me(int perm)
{
  const auto& devdata = device;
  Kokkos::parallel_for(__func__,device.me_real.extent(0),KOKKOS_LAMBDA(const int& evt_idx){
    if(devdata.w(evt_idx) != 0){
      devdata.alt_me_real(evt_idx, perm, 0.0);
      devdata.alt_me_imag(evt_idx, perm, 0.0);
    }
  });
}

void Event_handle::debug_w(const int& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Weight for evt ", evt + 1, "/", host.batch_size, " = ", host.w(evt));
}

void Event_handle::debug_r(const int& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Random numbers for evt ", evt + 1, "/", host.batch_size, ':');
  for (int ptcl {2}; ptcl < host.n_ptcl; ++ptcl) {
    DEBUG("p #", ptcl, " = ", host.r_rambo(evt, ptcl, 0));
    DEBUG("p #", ptcl, " = ", host.r_rambo(evt, ptcl, 1));
    DEBUG("p #", ptcl, " = ", host.r_rambo(evt, ptcl, 2));
    DEBUG("p #", ptcl, " = ", host.r_rambo(evt, ptcl, 3));
  }
  for (int i {0}; i < host.n_helicity_blocks; ++i) {
    DEBUG("h #", i, " = ", host.r_hel(i));
  }
}

void Event_handle::debug_p(const int& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("External momenta for evt ", evt + 1, "/", host.batch_size, ':');
  for (int ptcl {0}; ptcl < host.n_ptcl; ++ptcl) {
    DEBUG("p #", ptcl, " = ", host.p(evt, ptcl), ", m = ", host.p(evt, ptcl).signed_abs());
  }
}

void Event_handle::debug_c(const int& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  if (host.n_external_helicity_states == host.n_ptcl) {
    // For each particle, only a single helicity has been stored. This means
    // that we are dealing with a random sample of helicities or a fixed
    // helicity.
    DEBUG("External currents for evt ", evt + 1, "/", host.batch_size, ':');
    for (int p {0}; p < host.n_ptcl; ++p) {
      CVec4 current {host.c(evt, p, Helicity::unset)};
      DEBUG("j #", p, " (", std::setw(2), host.ptcl(p), ") = ", current);
    }
  }
  else {
    // For each particle, several helicities have been stored. This means that
    // we are dealing with a full set of precalculated external states intended
    // for helicity summing.
    for (int hel {0}; hel < 2; ++hel) {
      DEBUG("External currents for evt ", evt + 1, "/", host.batch_size,
            ", helicity=", hel, ':');
      for (int p {0}; p < host.n_ptcl; ++p) {
        CVec4 current {host.c(evt, p, static_cast<Helicity>(hel))};
        DEBUG("j #", p, " (", std::setw(2), host.ptcl(p), ") = ", current);
      }
    }
  }
}

void Event_handle::debug_internal_c(const int& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Internal currents for evt ", evt + 1, "/", host.batch_size, ':');
  const int block {evt / HELICITY_BLOCK_SIZE};
  pull_currents_from_device();
  for (int c {0}; c < host.n_internal_states; ++c) {
    CVec4 current {host.internal_c(evt, c)};
    DEBUG("j #", c, " (", std::setw(2), host.internal_ptcl(block, c), ' ',
          host.internal_helicity(block, c), ") = ", current);
  }
}

void Event_handle::debug_me(const int& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Matrix elements:");
  for (int p {0}; p < host.n_perm; ++p) {
    C me {host.me_real(evt, p), host.me_imag(evt, p)};
    DEBUG("perm #", p, " = ", me);
  }
}

std::ostream& operator<<(std::ostream& os, const Event_handle& evt)
{
  os << "{\n";
  os << "  batch_size: " << evt.host.batch_size << '\n';
  os << "  n_helicity_blocks: " << evt.host.n_helicity_blocks << '\n';
  os << "  n_active_helicities: " << evt.host.n_active_helicities() << '\n';
  os << "  n_ptcl: " << evt.host.n_ptcl << '\n';
  os << "  n_perm: " << evt.host.n_perm << '\n';
  os << "  n_internal_states: " << evt.host.n_internal_states << '\n';
  os << "  n_external_states: " << evt.host.n_external_states << '\n';
  os << "  n_external_helicity_states: " << evt.host.n_external_helicity_states << '\n';
  os << "  n_me: " << evt.host.n_me << '\n';
  os << "  weights: " << evt.host.w[0] << '\n';
  os << "  random numbers: " << evt.host._r(0) << '\n';
  os << "   e: " << evt.host.e(0,2) << '\n';
  os << "   px: " << evt.host.px(0,2) << '\n';
  os << "   py: " << evt.host.py(0,2) << '\n';
  os << "   pz: " << evt.host.pz(0,2) << '\n';
  os << "   x1: " << evt.host.x1[0] << '\n';
  os << "   x2: " << evt.host.x2[0] << '\n';
  os << "    y: " << evt.host.y(0,0) << '\n';
  os << "  phi: " << evt.host.phi(0,0) << '\n';
  os << "   c0: " << evt.host._c0(0,2).real() << '\n';
  os << "   c1: " << evt.host._c1(0,2).real() << '\n';
  os << "   c2: " << evt.host._c2(0,2).real() << '\n';
  os << "   c2: " << evt.host._c3(0,2).real() << '\n';
  os << " ptcl: " << evt.host.ptcl[0] << '\n';
  os << " hels: " << evt.host.hels[0] << '\n';
  os << "  hel conf idx: " << evt.host.hel_conf_idx[0] << '\n';
  os << "  active hel conf idx: " << evt.host.active_hel_conf_idx[0] << '\n';
  os << "  active hels: " << evt.host.active_hels[0] << '\n';
  os << "  sel weights: " << evt.host.hel_selection_weights[0] << '\n';
  os << "  me_real: [";
  for(int i=0;i<(int)evt.host.me_real.extent(0);++i)
   for(int j=0;j<(int)evt.host.me_real.extent(1);++j)
      os << " " << evt.host.me_real(i,j);
  os << "]\n";
  os << "  me_imag: [";
  for(int i=0;i<(int)evt.host.me_imag.extent(0);++i)
   for(int j=0;j<(int)evt.host.me_imag.extent(1);++j)
      os << " " << evt.host.me_imag(i,j);
  os << "]\n";
  os << "  me2: " << evt.host.me2[0] << '\n';
  os << "}";
  return os;
}
