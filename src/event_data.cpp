#include "event_data.h"
#include "floating_point_comparisons.h"
#include "helicity_configurations.h"
#include "print.h"
#include "process.h"
#include<KokkosBlas1_dot.hpp>
#include<KokkosBlas1_nrm2_squared.hpp>
#include<KokkosBlas1_scal.hpp>

#include <array>
#include <iomanip>

// Event_data::Event_data(const Event_data& evt)
// {
//   h = evt.h;
//   copy_device_data(evt);
// }

// Event_data& Event_data::operator=(const Event_data& evt)
// {
//   h = evt.h;
//   copy_device_data(evt);
//   return *this;
// }

Event_data::Event_data(const Process& proc_group,
                       const Helicity_settings& hel_settings,
                       int _batch_size,
                       int n_phase_space_random_numbers)
{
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

  detail::configure_internal_state_count(host);
  host.n_external_states = host.n_ptcl;

  detail::configure_helicity_state_counts(host, hel_settings.treatment);

  detail::configure_matrix_element_counts(host, hel_settings);

#if !PEPPER_CUDA_FOUND
  detail::configure_storage(host, hel_settings.treatment);
#endif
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

#if !PEPPER_CUDA_FOUND
// void Event_data::pull_nonzero_events_from_device() {}
// void Event_data::pull_random_numbers_from_device() {}
// void Event_data::pull_weights_from_device() {}
// void Event_data::pull_x12_from_device() {}
// void Event_data::pull_momenta_from_device() {}
// void Event_data::pull_internal_momenta_from_device() {}
// void Event_data::pull_current_from_device(int) {}
// void Event_data::pull_currents_from_device() {}
// void Event_data::pull_me2_from_device() {}
// void Event_data::pull_internal_particles_from_device() {}
// void Event_data::pull_helicities_from_device() {}
// void Event_data::pull_active_helicity_configuration_indexes_from_device() {}

// void Event_data::push_weights_to_device() {}
// void Event_data::push_currents_to_device() {}
// void Event_data::push_particles_to_device() {}
// void Event_data::push_internal_particles_to_device() {}
// void Event_data::push_helicities_to_device() {}
// void Event_data::push_helicity_configurations_to_device() {}
// void Event_data::push_active_helicities_to_device() {}
// void Event_data::push_helicity_selection_weights_to_device() {}

// void Event_data::initialise_device_data(const Process&,
//                                         const Helicity_settings&) {}
// void Event_data::copy_device_data(const Event_data&) {}

double Event_data::xs_sum() const
{
  return KokkosBlas::dot(device.w,device.me2);
}

double Event_data::xs2_sum() const
{
  double sum {0.0};
  const auto& devdata = device;
  Kokkos::parallel_reduce(__func__,devdata.w.extent(0), KOKKOS_LAMBDA(const int& i,double& local_sum){
    local_sum += devdata.w(i) * devdata.w(i) * devdata.me2(i) * devdata.me2(i);
  },sum);
  return sum;
}

int Event_data::n_nonzero() const
{
  int num_nonzero = 0;
  const auto& devdata = device;
  Kokkos::parallel_reduce(__func__,devdata.w.extent(0), KOKKOS_LAMBDA(const int& i, int& sum) {
    if(devdata.w(i) != 0 && devdata.me2(i) != 0) sum++;
  },num_nonzero);
  return num_nonzero;
}

void Event_data::apply_weight_prefactor(double fac)
{
  KokkosBlas::scal(device.w,fac,device.w);
}

void Event_data::reset_me(int perm)
{ 
  const auto& devdata = device;
  Kokkos::parallel_for(__func__,device.me_real.extent(0),KOKKOS_LAMBDA(const int& evt_idx){
    if(devdata.w(evt_idx) != 0){
      devdata.me_real(evt_idx, perm) =  0.0;
      devdata.me_imag(evt_idx, perm) = 0.0;
    }
  });
}

void Event_data::reset_alt_me(int perm)
{
  const auto& devdata = device;
  Kokkos::parallel_for(__func__,device.me_real.extent(0),KOKKOS_LAMBDA(const int& evt_idx){
    if(devdata.w(evt_idx) != 0){
      devdata.alt_me_real(evt_idx, perm, 0.0);
      devdata.alt_me_real(evt_idx, perm, 0.0);
    }
  });
}

#endif

void Event_data::debug_w(const int& evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
#if PEPPER_CUDA_FOUND
  DEBUG("Weight for evt ", evt + 1, "/", host.batch_size, " is on device");
#else
  DEBUG("Weight for evt ", evt + 1, "/", host.batch_size, " = ", host.w(evt));
#endif
}

void Event_data::debug_r(const int& evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
#if PEPPER_CUDA_FOUND
  DEBUG("Random numbers for evt ", evt + 1, "/", host.batch_size, " are on device");
#else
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
#endif
}

void Event_data::debug_p(const int& evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
#if PEPPER_CUDA_FOUND
  DEBUG("Momenta for evt ", evt + 1, "/", host.batch_size, " are on device");
#else
  DEBUG("External momenta for evt ", evt + 1, "/", host.batch_size, ':');
  for (int ptcl {0}; ptcl < host.n_ptcl; ++ptcl) {
    DEBUG("p #", ptcl, " = ", host.p(evt, ptcl), ", m = ", host.p(evt, ptcl).signed_abs());
  }
#endif
}

void Event_data::debug_c(const int& evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
#if PEPPER_CUDA_FOUND
  DEBUG("Currents for evt ", evt + 1, "/", host.batch_size, " are on device");
#else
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
#endif
}

void Event_data::debug_internal_c(const int& evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Internal currents for evt ", evt + 1, "/", host.batch_size, ':');
  // const int block {evt / HELICITY_BLOCK_SIZE};
  // for (int c {0}; c < host.n_internal_states; ++c) {
  //   CVec4 current {internal_c(evt, c)};
  //   // DEBUG("j #", c, " (", std::setw(2), internal_ptcl(block, c), ' ',
  //   //       internal_helicity(block, c), ") = ", current);
  // }
}

void Event_data::debug_me(const int& evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
#if PEPPER_CUDA_FOUND
  DEBUG("Matrix elements for evt ", evt + 1, "/", host.batch_size, " are on device");
#else
  DEBUG("Matrix elements:");
  for (int p {0}; p < host.n_perm; ++p) {
    C me {host.me_real(evt, p), host.me_imag(evt, p)};
    DEBUG("perm #", p, " = ", me);
  }
#endif
}

std::ostream& operator<<(std::ostream& os, const Event_data& evt)
{
  os << "{\n";
  os << "  batch_size: " << evt.host.batch_size << '\n';
  os << "  n_helicity_blocks: " << evt.host.n_helicity_blocks << '\n';
  // os << "  n_active_helicities: " << evt.host.n_active_helicities << '\n';
  os << "  n_ptcl: " << evt.host.n_ptcl << '\n';
  os << "  n_perm: " << evt.host.n_perm << '\n';
  os << "  n_internal_states: " << evt.host.n_internal_states << '\n';
  os << "  n_external_states: " << evt.host.n_external_states << '\n';
  os << "  n_external_helicity_states: " << evt.host.n_external_helicity_states << '\n';
  os << "  n_me: " << evt.host.n_me << '\n';
  // os << "  weights: " << evt.host.w << '\n';
  // os << "  random numbers: " << evt.host.r << '\n';
  // os << "   e: " << evt.host.e << '\n';
  // os << "   px: " << evt.host.px << '\n';
  // os << "   py: " << evt.host.py << '\n';
  // os << "   pz: " << evt.host.pz << '\n';
  // os << "   x1: " << evt.host.x1 << '\n';
  // os << "   x2: " << evt.host.x2 << '\n';
#if !PEPPER_CUDA_FOUND
  // os << "    y: " << evt.host.y << '\n';
  // os << "  phi: " << evt.host.phi << '\n';
#endif
  // os << "   c0: " << evt.host.c0 << '\n';
  // os << "   c1: " << evt.host.c1 << '\n';
  // os << "   c2: " << evt.host.c2 << '\n';
  // os << "   c2: " << evt.host.c3 << '\n';
  // os << " ptcl: " << evt.host.ptcl << '\n';
  // os << " hels: " << evt.host.hels << '\n';
  // os << "  hel conf idx: " << evt.host.hel_conf_idx << '\n';
  // os << "  active hel conf idx: " << evt.host.active_hel_conf_idx << '\n';
  // os << "  active hels: " << evt.host.active_hels << '\n';
  // os << "  me_real: " << evt.host.me_real << '\n';
  // os << "  me_imag: " << evt.host.me_imag << '\n';
  // os << "  me2: " << evt.host.me2 << '\n';
  os << "}";
  return os;
}
