#ifndef PEPPER_EVENT_DATA_H
#define PEPPER_EVENT_DATA_H

#include "config.h"
#include "cuda_utilities.h"
#include "cvec4.h"
#include "helicity_configurations.h"
#include "host_event_data.h"
#include "vec4.h"
#include "Kokkos_Core.hpp"
#include <algorithm>
#include <memory>

#define HELICITY_BLOCK_SIZE 32

#if PEPPER_CUDA_FOUND
// We are trying to get away with a unique_ptr to a forward declaration Device_event_data,
// because it requires a CUDA compiler to compile,
// and we prefer to compile as much with the host compiler as possible.
// We an use example code for the PIMPL idiom to make this work:
// https://en.cppreference.com/w/cpp/language/pimpl
// However, for GCC < 9.2 this does not work due to a compiler bug.
// The workaround is to define a custom deleter function, see:
// https://stackoverflow.com/questions/58375922/compile-error-with-gcc-when-in-class-initializing-unique-ptr-of-incomplete-type?rq=1
class Device_event_data;
struct Device_event_data_deleter
{
  void operator()(Device_event_data*);
};
#endif

// struct CountNonzero {
//   const Kokkos::View<double*>& array;
//   int value_count = 0;
//   CountNonzero(const Kokkos::View<double*>& inarray): array(inarray){};

//   KOKKOS_INLINE_FUNCTION
//   void operator() (const int& i, int& sum) const {
//     if(array[i] > 0){
//       sum += 1;
//     }
//   }
// };

class Process;

class Event_data {

public:
  Event_data(const Process&, const Helicity_settings&, int batch_size,
             int n_phase_space_random_numbers);

  Event_data(const Event_data&);
  Event_data& operator=(const Event_data&);

  friend std::ostream& operator<<(std::ostream&, const Event_data&);

  int batch_size() const { return h.batch_size; }
  int n_helicity_blocks() const { return h.n_helicity_blocks; }
  int n_ptcl() const { return h.n_ptcl; }
  int n_active_helicities() const { return h.n_active_helicities; }

  double xs_sum() const;
  double xs2_sum() const;

  int n_nonzero() const;

  double& w(const int& evt) { return h.w[evt]; }
  double w(const int& evt) const { return h.w[evt]; }
  void apply_weight_prefactor(double);

  // overweight events statistics (non-CUDA only for now)
#if !PEPPER_CUDA_FOUND
  KOKKOS_INLINE_FUNCTION int n_overweight() const { return h.n_overweight(); }
  KOKKOS_INLINE_FUNCTION double max_overweight() const { return h.max_overweight(); }
  KOKKOS_INLINE_FUNCTION void record_overweight(const double abs_rel_w) const
  {
    h.n_overweight() = h.n_overweight() + 1;
    h.max_overweight() = std::max(h.max_overweight(), abs_rel_w);
  }
#endif

  double r(const int& evt, const int& i) const { return h.r[i * h.batch_size + evt]; }

  // Convenience methods to pick the appropriate random number for each purpose.
  double r_rambo(int evt, int p, int c) const { return r(evt, (p - 2) * 4 + c); }
  double r_proc() const { return r(0, h.n_phase_space_random_numbers + 1); }
  double r_flav_proc() const { return r(1, h.n_phase_space_random_numbers + 1); }
  double r_hel(int block) const { return r(block + 2, h.n_phase_space_random_numbers + 1); }
  double r_unweighting(const int& evt) const { return r(evt, h.n_phase_space_random_numbers); }

  Vec4 p(const int& evt, const int& ptcl) const
  {
    return {e(evt, ptcl), px(evt, ptcl), py(evt, ptcl), pz(evt, ptcl)};
  }
  Vec4 internal_p(const int& evt, const int& i) const
  {
    return {internal_e(evt, i), internal_px(evt, i), internal_py(evt, i),
            internal_pz(evt, i)};
  }

  double& e(const int& evt, const int& ptcl) { return h.e[ptcl * h.batch_size + evt]; }
  double e(const int& evt, const int& ptcl) const { return h.e[ptcl * h.batch_size + evt]; }
  void e(const int& evt, const int& ptcl,const double& val) const { h.e[ptcl * h.batch_size + evt] = val; }

  double& px(const int& evt, const int& ptcl) { return h.px[ptcl * h.batch_size + evt]; }
  double px(const int& evt, const int& ptcl) const { return h.px[ptcl * h.batch_size + evt]; }
  void px(const int& evt, const int& ptcl,const double& val) const { h.px[ptcl * h.batch_size + evt] = val; }

  double& py(const int& evt, const int& ptcl) { return h.py[ptcl * h.batch_size + evt]; }
  double py(const int& evt, const int& ptcl) const { return h.py[ptcl * h.batch_size + evt]; }
  void py(const int& evt, const int& ptcl,const double& val) const { h.py[ptcl * h.batch_size + evt] = val; }

  double& pz(const int& evt, const int& ptcl) { return h.pz[ptcl * h.batch_size + evt]; }
  double pz(const int& evt, const int& ptcl) const { return h.pz[ptcl * h.batch_size + evt]; }
  void pz(const int& evt, const int& ptcl,const double& val) const { h.pz[ptcl * h.batch_size + evt] = val; }

  double& x1(const int& evt) { return h.x1[evt]; }
  double x1(const int& evt) const { return h.x1[evt]; }
  void x1(const int& evt,const double& val) const { h.x1[evt] = val; }

#if !PEPPER_CUDA_FOUND
  double& y(const int& evt, const int& ptcl) { return h.y[(ptcl - 2) * h.batch_size + evt]; }
  double y(const int& evt, const int& ptcl) const { return h.y[(ptcl - 2) * h.batch_size + evt]; }
  void y(const int& evt, const int& ptcl,const double& val) const { h.y[(ptcl - 2) * h.batch_size + evt] = val; }

  double& phi(const int& evt, const int& ptcl) { return h.phi[(ptcl - 2) * h.batch_size + evt]; }
  double phi(const int& evt, const int& ptcl) const { return h.phi[(ptcl - 2) * h.batch_size + evt]; }
  void phi(const int& evt, const int& ptcl,const double& val) const { h.phi[(ptcl - 2) * h.batch_size + evt] = val; }
#endif

  double& x2(const int& evt) { return h.x2[evt]; }
  double x2(const int& evt) const { return h.x2[evt]; }
  void x2(const int& evt,const double& val) const { h.x2[evt] = val; }

  double& internal_e(const int& evt, const int& i)
  {
    return h.e[(h.n_external_states + i) * h.batch_size + evt];
  }
  void internal_e(const int& evt, const int& i,const double& val) const
  {
    h.e[(h.n_external_states + i) * h.batch_size + evt] = val;
  }
  double internal_e(const int& evt, const int& i) const
  {
    return h.e[(h.n_external_states + i) * h.batch_size + evt];
  }

  double& internal_px(const int& evt, const int& i)
  {
    return h.px[(h.n_external_states + i) * h.batch_size + evt];
  }
  void internal_px(const int& evt, const int& i,const double& val) const
  {
    h.px[(h.n_external_states + i) * h.batch_size + evt] = val;
  }
  double internal_px(const int& evt, const int& i) const
  {
    return h.px[(h.n_external_states + i) * h.batch_size + evt];
  }

  double& internal_py(const int& evt, const int& i)
  {
    return h.py[(h.n_external_states + i) * h.batch_size + evt];
  }
  void internal_py(const int& evt, const int& i,const double& val) const
  {
    h.py[(h.n_external_states + i) * h.batch_size + evt] = val;
  }
  double internal_py(const int& evt, const int& i) const
  {
    return h.py[(h.n_external_states + i) * h.batch_size + evt];
  }

  double& internal_pz(const int& evt, const int& i)
  {
    return h.pz[(h.n_external_states + i) * h.batch_size + evt];
  }
  void internal_pz(const int& evt, const int& i,const double& val) const
  {
    h.pz[(h.n_external_states + i) * h.batch_size + evt] = val;
  }
  double internal_pz(const int& evt, const int& i) const
  {
    return h.pz[(h.n_external_states + i) * h.batch_size + evt];
  }

  CVec4 c(const int& evt, const int& i, const Helicity helicity = Helicity::unset) const
  {
    CVec4 ret;
    ret[0] = c0(evt, i, helicity);
    ret[1] = c1(evt, i, helicity);
    ret[2] = c2(evt, i, helicity);
    ret[3] = c3(evt, i, helicity);
    return ret;
  }
  CVec4 internal_c(const int& evt, const int& i) const
  {
    CVec4 ret;
    ret[0] = internal_c0(evt, i);
    ret[1] = internal_c1(evt, i);
    ret[2] = internal_c2(evt, i);
    ret[3] = internal_c3(evt, i);
    return ret;
  }
  void set_c(const int& evt, const int& i, const CVec4& c,
             Helicity helicity = Helicity::unset) const
  {
    c0(evt, i, helicity, c[0]);
    c1(evt, i, helicity, c[1]);
    c2(evt, i, helicity, c[2]);
    c3(evt, i, helicity, c[3]);
  }
  void set_internal_c(const int& evt, const int& i, const CVec4& c) const
  {
    internal_c0(evt, i, c[0]);
    internal_c1(evt, i, c[1]);
    internal_c2(evt, i, c[2]);
    internal_c3(evt, i, c[3]);
  }
  C& c0(const int& evt, const int& i, Helicity helicity = Helicity::unset)
  {
    return h.c0[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  C c0(const int& evt, const int& i, Helicity helicity = Helicity::unset) const
  {
    return h.c0[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  void c0(const int& evt, const int& i, Helicity helicity, const C& val) const
  {
    h.c0[(i + ((int(helicity) + 1) % 2) * h.n_ptcl) * h.batch_size + evt] = val;
  }

  C& c1(const int& evt, const int& i, Helicity helicity = Helicity::unset)
  {
    return h.c1[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  C c1(const int& evt, const int& i, Helicity helicity = Helicity::unset) const
  {
    return h.c1[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  void c1(const int& evt, const int& i, Helicity helicity, const C& val) const
  {
    h.c1[(i + ((int(helicity) + 1) % 2) * h.n_ptcl) * h.batch_size + evt] = val;
  }

  C& c2(const int& evt, const int& i, Helicity helicity = Helicity::unset)
  {
    return h.c2[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  C c2(const int& evt, const int& i, Helicity helicity = Helicity::unset) const
  {
    return h.c2[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  void c2(const int& evt, const int& i, Helicity helicity, const C& val) const
  {
    h.c2[(i + ((int(helicity) + 1) % 2) * h.n_ptcl) * h.batch_size + evt] = val;
  }

  C& c3(const int& evt, const int& i, Helicity helicity = Helicity::unset)
  {
    return h.c3[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  C c3(const int& evt, const int& i, Helicity helicity = Helicity::unset) const
  {
    return h.c3[(i + ((static_cast<int>(helicity) + 1) % 2) * h.n_ptcl) *
                    h.batch_size +
                evt];
  }
  void c3(const int& evt, const int& i, Helicity helicity, const C& val) const
  {
    h.c3[(i + ((int(helicity) + 1) % 2) * h.n_ptcl) * h.batch_size + evt] = val;
  }

  C& internal_c0(int evt, int c)
  {
    return h.c0[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }
  void internal_c0(int evt, int c,const C& val) const
  {
    h.c0[(h.n_external_helicity_states + c) * h.batch_size + evt] = val;
  }
  C internal_c0(int evt, int c) const
  {
    return h.c0[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }
  C& internal_c1(int evt, int c)
  {
    return h.c1[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }
  void internal_c1(int evt, int c,const C& val) const
  {
    h.c1[(h.n_external_helicity_states + c) * h.batch_size + evt] = val;
  }
  C internal_c1(int evt, int c) const
  {
    return h.c1[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }
  C& internal_c2(int evt, int c)
  {
    return h.c2[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }
  void internal_c2(int evt, int c,const C& val) const
  {
    h.c2[(h.n_external_helicity_states + c) * h.batch_size + evt] = val;
  }
  C internal_c2(int evt, int c) const
  {
    return h.c2[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }
  C& internal_c3(int evt, int c)
  {
    return h.c3[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }
  void internal_c3(int evt, int c,const C& val) const
  {
    h.c3[(h.n_external_helicity_states + c) * h.batch_size + evt] = val;
  }
  C internal_c3(int evt, int c) const
  {
    return h.c3[(h.n_external_helicity_states + c) * h.batch_size + evt];
  }

  Ptcl_num& ptcl(int p) { return h.ptcl[p]; }
  Ptcl_num ptcl(int p) const { return h.ptcl[p]; }

  Ptcl_num& internal_ptcl(int block, int p)
  {
    block = std::min(block, h.n_helicity_blocks - 1);
    return h.ptcl[h.n_external_states + h.n_internal_states * h.active_hel_conf_idx[block] + p];
  }
  void internal_ptcl(int block, int p,const Ptcl_num& val) const
  {
    block = std::min(block, h.n_helicity_blocks - 1);
    h.ptcl[h.n_external_states + h.n_internal_states * h.active_hel_conf_idx[block] + p] = val;
  }
  Ptcl_num internal_ptcl(int block, int p) const
  {
    block = std::min(block, h.n_helicity_blocks - 1);
    return h.ptcl[h.n_external_states + h.n_internal_states * h.active_hel_conf_idx[block] + p];
  }

  // The following internal_ptcl functions should only be used when not
  // sampling helicities or when accessing particles on the diagonal of the
  // Berends-Giele recursion matrix. In these cases, the helicity block does
  // not matter and we can just the first one.
  Ptcl_num& internal_ptcl(int p)
  {
    return internal_ptcl(0, p);
  }
  Ptcl_num internal_ptcl(int p) const
  {
    return internal_ptcl(0, p);
  }

  Helicity helicity(int block, int p) const
  {
    block = std::min(block, h.n_helicity_blocks - 1);
    return calculate_helicity(h.hel_conf_idx[block], p);
  }

  Helicity& internal_helicity(int block, int p)
  {
    block = std::min(block, h.n_helicity_blocks - 1);
    return h.hels[h.n_internal_states * h.active_hel_conf_idx[block] + p];
  }
  void internal_helicity(int block, int p,const Helicity& hel) const
  {
    block = std::min(block, h.n_helicity_blocks - 1);
    h.hels[h.n_internal_states * h.active_hel_conf_idx[block] + p] = hel;
  }
  Helicity internal_helicity(int block, int p) const
  {
    block = std::min(block, h.n_helicity_blocks - 1);
    return h.hels[h.n_internal_states * h.active_hel_conf_idx[block] + p];
  }

  Kokkos::vector<int>& hel_conf_idx() { return h.hel_conf_idx; }
  const Kokkos::vector<int>& hel_conf_idx() const { return h.hel_conf_idx; }
  void set_hel_conf_idx(int block, int idx) { h.hel_conf_idx[block] = idx; }

  Kokkos::vector<int>& active_hel_conf_indexes() { return h.active_hel_conf_idx; }
  const Kokkos::vector<int>& active_hel_conf_indexes() const { return h.active_hel_conf_idx; }
  int active_hel_conf_idx(int block) const { return h.active_hel_conf_idx[block]; }
  void set_active_hel_conf_idx(int block, int idx) { h.active_hel_conf_idx[block] = idx; }

  Kokkos::vector<int>& active_hels() { return h.active_hels; }
  const Kokkos::vector<int>& active_hels() const { return h.active_hels; }
  int active_hel(int idx) const { return h.active_hels[idx]; }

  void set_n_active_helicities(int n) { h.n_active_helicities = n; }

  double& helicity_selection_weight(int idx)
  {
    return h.hel_selection_weights[idx];
  }
  double helicity_selection_weight(int idx) const
  {
    return h.hel_selection_weights[idx];
  }

  int flav_channel(const int& evt) const { return h.flav_channels[evt]; }
  void set_flav_channel(const int& evt, const int& i) { h.flav_channels[evt] = i; }

  void reset_me(int perm);
  void reset_alt_me(int perm);

  double& me_real(int evt, int perm)
  {
    return h.me_real[perm * h.batch_size + evt];
  }
  double me_real(int evt, int perm) const
  {
    return h.me_real[perm * h.batch_size + evt];
  }
  void me_real(int evt, int perm,const double& val) const
  {
    h.me_real[perm * h.batch_size + evt] = val;
  }

  double& me_imag(int evt, int perm)
  {
    return h.me_imag[perm * h.batch_size + evt];
  }
  double me_imag(int evt, int perm) const
  {
    return h.me_imag[perm * h.batch_size + evt];
  }
  void me_imag(int evt, int perm,const double& val) const
  {
    h.me_imag[perm * h.batch_size + evt] = val;
  }

  double& alt_me_real(int evt, int perm)
  {
    return h.me_real[(h.n_perm + perm) * h.batch_size + evt];
  }
  double alt_me_real(int evt, int perm) const
  {
    return h.me_real[(h.n_perm + perm) * h.batch_size + evt];
  }
  void alt_me_real(int evt, int perm,const double& val) const
  {
    h.me_real[(h.n_perm + perm) * h.batch_size + evt] = val;
  }

  double& alt_me_imag(int evt, int perm)
  {
    return h.me_imag[(h.n_perm + perm) * h.batch_size + evt];
  }
  double alt_me_imag(int evt, int perm) const
  {
    return h.me_imag[(h.n_perm + perm) * h.batch_size + evt];
  }
  void alt_me_imag(int evt, int perm,const double& val) const
  {
    h.me_imag[(h.n_perm + perm) * h.batch_size + evt] = val;
  }

  double& me2(const int& evt) { return h.me2[evt]; }
  double me2(const int& evt) const { return h.me2[evt]; }
  void apply_me2_prefactor(double fac)
  {
    for (auto& me2_i : h.me2)
      me2_i *= fac;
  }

  void debug_w(const int& evt);
  void debug_r(const int& evt);
  void debug_p(const int& evt);
  void debug_c(const int& evt);
  void debug_internal_c(const int& evt);
  void debug_me(const int& evt);

  void pull_nonzero_events_from_device();
  void pull_random_numbers_from_device();
  void pull_weights_from_device();
  void pull_x12_from_device();
  void pull_momenta_from_device();
  void pull_internal_momenta_from_device();
  void pull_current_from_device(int c);
  void pull_currents_from_device();
  void pull_me2_from_device();
  void pull_internal_particles_from_device();
  void pull_helicities_from_device();
  void pull_active_helicity_configuration_indexes_from_device();

  void push_weights_to_device();
  void push_currents_to_device();
  void push_particles_to_device();
  void push_internal_particles_to_device();
  void push_helicities_to_device();
  void push_helicity_configurations_to_device();
  void push_active_helicities_to_device();
  void push_helicity_selection_weights_to_device();

  int proc_idx {0};

  Host_event_data h;
#if PEPPER_CUDA_FOUND
  std::unique_ptr<Device_event_data, Device_event_data_deleter> d;
#endif

private:
  void initialise_host_data(const Process&, const Helicity_settings&,
                            int _batch_size, int n_phase_space_random_numbers);
  void initialise_device_data(const Process&, const Helicity_settings&);
  void copy_device_data(const Event_data&);
};

namespace detail {

template <typename T>
void configure_helicity_state_counts(T& data,
                                     const Helicity_treatment hel_treatment)
{
  // For helicity sampling, we need to hold the corresponding external
  // states only.  For helicity summing, we want to precalculate and hold
  // external states in both their "+" and "-" helicities.
  // Strictly speaking, we do not need one of 2*n_ptcl states when using
  // parity-symmetric summing, but its calculation time is negligible.
  data.n_external_helicity_states = data.n_ptcl;
  if (hel_treatment == Helicity_treatment::summed)
    data.n_external_helicity_states *= 2;
}

template <typename T>
void configure_weight_and_me2_storage(T& data)
{
  data.w.resize(data.batch_size,1.0);
  data.me2.resize(data.batch_size, 1.0);
}

template <typename T>
void configure_momentum_storage(T& data)
{
  data.e.resize(
      data.batch_size * (data.n_internal_states + data.n_external_states));
  data.px.resize(
      data.batch_size * (data.n_internal_states + data.n_external_states));
  data.py.resize(
      data.batch_size * (data.n_internal_states + data.n_external_states));
  data.pz.resize(
      data.batch_size * (data.n_internal_states + data.n_external_states));
}

template <typename T>
void configure_current_storage(T& data)
{
  data.c0.resize(data.batch_size *
                 (data.n_internal_states + data.n_external_helicity_states));
  data.c1.resize(data.batch_size *
                 (data.n_internal_states + data.n_external_helicity_states));
  data.c2.resize(data.batch_size *
                 (data.n_internal_states + data.n_external_helicity_states));
  data.c3.resize(data.batch_size *
                 (data.n_internal_states + data.n_external_helicity_states));
}

template <typename T>
void configure_storage(T& data, const Helicity_treatment hel_treatment)
{
  // Random numbers for sampling momenta
  int n_random_numbers {data.batch_size * data.n_phase_space_random_numbers};
  // TODO: Make the following two dependent on the unweighting_disabled and
  // Process::summing_enabled settings.
  // Random numbers for unweighting
  // TODO: Make this dependent on the unweighting_disabled setting.
  n_random_numbers += data.batch_size;
  // Random number for process selection
  n_random_numbers += 1;
  // Random number for flavour process channel selection
  n_random_numbers += 1;
  // Optionally add one random number for helicity sampling
  if (hel_treatment == Helicity_treatment::sampled)
    n_random_numbers += data.n_helicity_blocks;
  data.r.resize(n_random_numbers,-1);

  configure_momentum_storage(data);

  // Longitudinal momentum fractions
  data.x1.resize(data.batch_size,1.0);
  data.x2.resize(data.batch_size,1.0);

  // Kinematic information (redundant, but we need some scratch storage for
  // calculations)
  data.y.resize(data.batch_size * (data.n_ptcl - 2));
  data.phi.resize(data.batch_size * (data.n_ptcl - 2));

  configure_current_storage(data);

  data.me_real.resize(data.batch_size * data.n_me, 0.0);
  data.me_imag.resize(data.batch_size * data.n_me, 0.0);
}

template <typename T>
void configure_particle_and_helicity_storage(
    T& data, const Helicity_treatment hel_treatment)
{
  if (hel_treatment == Helicity_treatment::sampled) {
    // note that in the current context, n_active_helicities is set to the
    // maximum number of active helicities, see
    // Event_data::initialise_host_data(), hence we reserve enough storage to
    // hold the required data for any of the flavour process groups
    data.hels.resize(data.n_internal_states * data.n_active_helicities);
    data.hel_conf_idx.resize(data.n_helicity_blocks, -1);
    data.active_hel_conf_idx.resize(data.n_helicity_blocks, 0);
    data.ptcl.resize(data.n_external_states +
                     data.n_internal_states * data.n_active_helicities);
    data.hel_selection_weights.resize(data.n_active_helicities,
                                      1.0 / data.n_active_helicities);
  }
  else {
    data.hels.resize(data.n_internal_states);
    data.hel_conf_idx.resize(1, -1);
    data.active_hel_conf_idx.resize(1, 0);
    data.ptcl.resize(data.n_external_states + data.n_internal_states);

    // TODO: delete this after making sure that the helicity selection weights
    // are never accessed during summed event generation
    data.hel_selection_weights.resize(data.n_active_helicities,
                                      1.0 / data.n_active_helicities);
  }
}

template <typename T> void configure_internal_state_count(T& data)
{
  data.n_internal_states = (data.n_ptcl * (data.n_ptcl - 1)) / 2;
}

template <typename T>
void configure_matrix_element_counts(T& data,
                                     const Helicity_settings& hel_settings)
{
  // For cached helicity summing, we need to store twice the number of
  // matrix elements, both for the "+" and the "-" helicity of the final
  // current.
  data.n_me = data.n_perm;
  if (hel_settings.cached_summing())
    data.n_me *= 2;
}

} // namespace detail

#endif
