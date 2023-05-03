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

class Process;

class Event_data {

public:
  Event_data(const Process&, const Helicity_settings&, int batch_size,
             int n_phase_space_random_numbers);

  Event_data(const Event_data& rhs){device = rhs.device; host = rhs.host; };
  Event_data& operator=(const Event_data& rhs) {device= rhs.device;host=rhs.host; return (*this); };

  friend std::ostream& operator<<(std::ostream&, const Event_data&);

  // int batch_size() const { return h.batch_size; }
  // int n_helicity_blocks() const { return h.n_helicity_blocks; }
  // KOKKOS_INLINE_FUNCTION int n_ptcl() const { return h.n_ptcl; }
  // KOKKOS_INLINE_FUNCTION int n_active_helicities() const { return h.n_active_helicities(); }

  double xs_sum() const;
  double xs2_sum() const;

  int n_nonzero() const;

  // double& w(const int& evt) { return h.w[evt]; }
  // KOKKOS_INLINE_FUNCTION double w(const int& evt) const { return h.w[evt]; }
  // KOKKOS_INLINE_FUNCTION void w(const int& evt,const double& val) const { h.w[evt] = val; }
  void apply_weight_prefactor(double);

  // overweight events statistics (non-CUDA only for now)
#if !PEPPER_CUDA_FOUND
  // KOKKOS_INLINE_FUNCTION int n_overweight() const { return h.n_overweight(); }
  // KOKKOS_INLINE_FUNCTION double max_overweight() const { return h.max_overweight(); }
  // KOKKOS_INLINE_FUNCTION void record_overweight(const double abs_rel_w) const
  // {
  //   h.n_overweight() = h.n_overweight() + 1;
  //   h.max_overweight() = std::max(h.max_overweight(), abs_rel_w);
  // }
#endif

  // KOKKOS_INLINE_FUNCTION double r(const int& evt, const int& i) const { return h.r[i * h.batch_size + evt]; }

  // Convenience methods to pick the appropriate random number for each purpose.
  // double r_rambo(int evt, int p, int c) const { return r(evt, (p - 2) * 4 + c); }
  // double r_proc() const { return r(0, h.n_phase_space_random_numbers + 1); }
  // double r_flav_proc() const { return r(1, h.n_phase_space_random_numbers + 1); }
  // double r_hel(int block) const { return r(block + 2, h.n_phase_space_random_numbers + 1); }
  // double r_unweighting(const int& evt) const { return r(evt, h.n_phase_space_random_numbers); }

  // Vec4 p(const int& evt, const int& ptcl) const
  // {
  //   return {e(evt, ptcl), px(evt, ptcl), py(evt, ptcl), pz(evt, ptcl)};
  // }
  // Vec4 internal_p(const int& evt, const int& i) const
  // {
  //   return {internal_e(evt, i), internal_px(evt, i), internal_py(evt, i),
  //           internal_pz(evt, i)};
  // }

  // double& e(const int& evt, const int& ptcl) { return h.e[ptcl * h.batch_size + evt]; }
//   KOKKOS_INLINE_FUNCTION double e(const int& evt, const int& ptcl) const { return h.e(evt,ptcl); }
//   KOKKOS_INLINE_FUNCTION void e(const int& evt, const int& ptcl,const double& val) const { h.e(evt,ptcl) = val; }

//   KOKKOS_INLINE_FUNCTION double px(const int& evt, const int& ptcl) const { return h.px(evt,ptcl); }
//   KOKKOS_INLINE_FUNCTION void px(const int& evt, const int& ptcl,const double& val) const { h.px(evt,ptcl) = val; }

//   KOKKOS_INLINE_FUNCTION double py(const int& evt, const int& ptcl) const { return h.py(evt,ptcl); }
//   KOKKOS_INLINE_FUNCTION void py(const int& evt, const int& ptcl,const double& val) const { h.py(evt,ptcl) = val; }

//   KOKKOS_INLINE_FUNCTION double pz(const int& evt, const int& ptcl) const { return h.pz(evt,ptcl); }
//   KOKKOS_INLINE_FUNCTION void pz(const int& evt, const int& ptcl,const double& val) const { h.pz(evt,ptcl) = val; }

//   KOKKOS_INLINE_FUNCTION double x1(const int& evt) const { return h.x1[evt]; }
//   KOKKOS_INLINE_FUNCTION void x1(const int& evt,const double& val) const { h.x1[evt] = val; }

// #if !PEPPER_CUDA_FOUND
//   KOKKOS_INLINE_FUNCTION double y(const int& evt, const int& ptcl) const { return h.y(evt,ptcl - 2); }
//   KOKKOS_INLINE_FUNCTION void y(const int& evt, const int& ptcl,const double& val) const { h.y(evt,ptcl - 2) = val; }

//   KOKKOS_INLINE_FUNCTION double phi(const int& evt, const int& ptcl) const { return h.phi(evt,ptcl - 2); }
//   KOKKOS_INLINE_FUNCTION void phi(const int& evt, const int& ptcl,const double& val) const { h.phi(evt,ptcl - 2) = val; }
// #endif

//   KOKKOS_INLINE_FUNCTION double x2(const int& evt) const { return h.x2[evt]; }
//   KOKKOS_INLINE_FUNCTION void x2(const int& evt,const double& val) const { h.x2[evt] = val; }

//   KOKKOS_INLINE_FUNCTION void internal_e(const int& evt, const int& i,const double& val) const
//   {
//     h.e(evt,h.n_external_states + i) = val;
//   }
//   KOKKOS_INLINE_FUNCTION double internal_e(const int& evt, const int& i) const
//   {
//     return h.e(evt,h.n_external_states + i);
//   }

//   KOKKOS_INLINE_FUNCTION void internal_px(const int& evt, const int& i,const double& val) const
//   {
//     h.px(evt,h.n_external_states + i) = val;
//   }
//   KOKKOS_INLINE_FUNCTION double internal_px(const int& evt, const int& i) const
//   {
//     return h.px(evt,h.n_external_states + i);
//   }

//   KOKKOS_INLINE_FUNCTION void internal_py(const int& evt, const int& i,const double& val) const
//   {
//     h.py(evt,h.n_external_states + i) = val;
//   }
//   KOKKOS_INLINE_FUNCTION double internal_py(const int& evt, const int& i) const
//   {
//     return h.py(evt,h.n_external_states + i);
//   }

//   KOKKOS_INLINE_FUNCTION void internal_pz(const int& evt, const int& i,const double& val) const
//   {
//     h.pz(evt,h.n_external_states + i) = val;
//   }
//   KOKKOS_INLINE_FUNCTION double internal_pz(const int& evt, const int& i) const
//   {
//     return h.pz(evt,h.n_external_states + i);
//   }

//   KOKKOS_INLINE_FUNCTION CVec4 c(const int& evt, const int& i, const Helicity helicity = Helicity::unset) const
//   {
//     CVec4 ret;
//     ret[0] = c0(evt, i, helicity);
//     ret[1] = c1(evt, i, helicity);
//     ret[2] = c2(evt, i, helicity);
//     ret[3] = c3(evt, i, helicity);
//     return ret;
//   }
//   KOKKOS_INLINE_FUNCTION CVec4 internal_c(const int& evt, const int& i) const
//   {
//     CVec4 ret;
//     ret[0] = internal_c0(evt, i);
//     ret[1] = internal_c1(evt, i);
//     ret[2] = internal_c2(evt, i);
//     ret[3] = internal_c3(evt, i);
//     return ret;
//   }
//   KOKKOS_INLINE_FUNCTION void set_c(const int& evt, const int& i, const CVec4& c,
//              Helicity helicity = Helicity::unset) const
//   {
//     c0(evt, i, helicity, c[0]);
//     c1(evt, i, helicity, c[1]);
//     c2(evt, i, helicity, c[2]);
//     c3(evt, i, helicity, c[3]);
//   }
//   KOKKOS_INLINE_FUNCTION void set_internal_c(const int& evt, const int& i, const CVec4& c) const
//   {
//     internal_c0(evt, i, c[0]);
//     internal_c1(evt, i, c[1]);
//     internal_c2(evt, i, c[2]);
//     internal_c3(evt, i, c[3]);
//   }
//   KOKKOS_INLINE_FUNCTION C c0(const int& evt, const int& i, Helicity helicity = Helicity::unset) const
//   {
//     return h._c0(evt,i + ((int(helicity) + 1) % 2) * h.n_ptcl);
//   }
//   KOKKOS_INLINE_FUNCTION void c0(const int& evt, const int& i, Helicity helicity, const C& val) const
//   {
//     h._c0(evt,i + ((int(helicity) + 1) % 2) * h.n_ptcl) = val;
//   }

//   KOKKOS_INLINE_FUNCTION C c1(const int& evt, const int& i, Helicity helicity = Helicity::unset) const
//   {
//     return h._c1(evt,i + ((int(helicity) + 1) % 2) * h.n_ptcl);
//   }
//   KOKKOS_INLINE_FUNCTION void c1(const int& evt, const int& i, Helicity helicity, const C& val) const
//   {
//     h._c1(evt,i + ((int(helicity) + 1) % 2) * h.n_ptcl) = val;
//   }

//   KOKKOS_INLINE_FUNCTION C c2(const int& evt, const int& i, Helicity helicity = Helicity::unset) const
//   {
//     return h._c2(evt,i + ((int(helicity) + 1) % 2) * h.n_ptcl);
//   }
//   KOKKOS_INLINE_FUNCTION void c2(const int& evt, const int& i, Helicity helicity, const C& val) const
//   {
//     h._c2(evt,i + ((int(helicity) + 1) % 2) * h.n_ptcl) = val;
//   }

//   KOKKOS_INLINE_FUNCTION C c3(const int& evt, const int& i, Helicity helicity = Helicity::unset) const
//   {
//     return h._c3(evt,i + ((int(helicity) + 1) % 2) * h.n_ptcl);
//   }
//   KOKKOS_INLINE_FUNCTION void c3(const int& evt, const int& i, Helicity helicity, const C& val) const
//   {
//     h.c3(evt,i + ((int(helicity) + 1) % 2) * h.n_ptcl) = val;
//   }

//   KOKKOS_INLINE_FUNCTION void internal_c0(const int& evt, const int& c,const C& val) const
//   {
//     h._c0(evt,h.n_external_helicity_states + c) = val;
//   }
//   KOKKOS_INLINE_FUNCTION C internal_c0(const int& evt, const int& c) const
//   {
//     return h._c0(evt,h.n_external_helicity_states + c);
//   }
  
//   KOKKOS_INLINE_FUNCTION void internal_c1(const int& evt, const int& c,const C& val) const
//   {
//     h._c1(evt,h.n_external_helicity_states + c) = val;
//   }
//   KOKKOS_INLINE_FUNCTION C internal_c1(const int& evt, const int& c) const
//   {
//     return h._c1(evt,h.n_external_helicity_states + c);
//   }
  
//   KOKKOS_INLINE_FUNCTION void internal_c2(const int& evt, const int& c,const C& val) const
//   {
//     h._c2(evt,h.n_external_helicity_states + c) = val;
//   }
//   KOKKOS_INLINE_FUNCTION C internal_c2(const int& evt, const int& c) const
//   {
//     return h._c2(evt,h.n_external_helicity_states + c);
//   }
  
//   KOKKOS_INLINE_FUNCTION void internal_c3(const int& evt, const int& c,const C& val) const
//   {
//     h._c3(evt,h.n_external_helicity_states + c) = val;
//   }
//   KOKKOS_INLINE_FUNCTION C internal_c3(const int& evt, const int& c) const
//   {
//     return h._c3(evt,h.n_external_helicity_states + c);
//   }


//   KOKKOS_INLINE_FUNCTION Ptcl_num ptcl(const int& p) const { return h.ptcl[p]; }
//   KOKKOS_INLINE_FUNCTION void ptcl(const int& p,const Ptcl_num& val) const { h.ptcl[p] = val; }

  
//   KOKKOS_INLINE_FUNCTION void internal_ptcl(const int& block, const int& p,const Ptcl_num& val) const
//   {
//     const int local_block = std::min(block, h.n_helicity_blocks - 1);
//     h.ptcl[h.n_external_states + h.n_internal_states * h.active_hel_conf_idx[local_block] + p] = val;
//   }
//   KOKKOS_INLINE_FUNCTION Ptcl_num internal_ptcl(const int& block, const int& p) const
//   {
//     const int local_block = std::min(block, h.n_helicity_blocks - 1);
//     return h.ptcl[h.n_external_states + h.n_internal_states * h.active_hel_conf_idx[local_block] + p];
//   }

  // The following internal_ptcl functions should only be used when not
  // sampling helicities or when accessing particles on the diagonal of the
  // Berends-Giele recursion matrix. In these cases, the helicity block does
  // not matter and we can just the first one.
  // KOKKOS_INLINE_FUNCTION Ptcl_num internal_ptcl(const int& p) const
  // {
  //   return internal_ptcl(0, p);
  // }
  // KOKKOS_INLINE_FUNCTION void internal_ptcl(const int& p,const Ptcl_num& val) const
  // {
  //   internal_ptcl(0, p, val);
  // }

  // KOKKOS_INLINE_FUNCTION Helicity helicity(const int& block, const int& p) const
  // {
  //   const int local_block = std::min(block, h.n_helicity_blocks - 1);
  //   return calculate_helicity(h.hel_conf_idx[local_block], p);
  // }

  // KOKKOS_INLINE_FUNCTION void internal_helicity(const int& block, const int& p,const Helicity& hel) const
  // {
  //   const int local_block = std::min(block, h.n_helicity_blocks - 1);
  //   h.hels[h.n_internal_states * h.active_hel_conf_idx[local_block] + p] = hel;
  // }
  // KOKKOS_INLINE_FUNCTION Helicity internal_helicity(const int& block, const int& p) const
  // {
  //   const int local_block = std::min(block, h.n_helicity_blocks - 1);
  //   return h.hels[h.n_internal_states * h.active_hel_conf_idx[local_block] + p];
  // }

  // KOKKOS_INLINE_FUNCTION const Kokkos::View<int*>& hel_conf_idx() const { return h.hel_conf_idx; }
  // KOKKOS_INLINE_FUNCTION int hel_conf_idx(const int& i) const { return h.hel_conf_idx[i]; }
  // KOKKOS_INLINE_FUNCTION void set_hel_conf_idx(const int& block, const int& idx) { h.hel_conf_idx[block] = idx; }

  // KOKKOS_INLINE_FUNCTION const Kokkos::View<int*>& active_hel_conf_indexes() const { return h.active_hel_conf_idx; }
  // KOKKOS_INLINE_FUNCTION int active_hel_conf_idx(const int& block) const { return h.active_hel_conf_idx[block]; }
  // KOKKOS_INLINE_FUNCTION void set_active_hel_conf_idx(const int& block, const int& idx) { h.active_hel_conf_idx[block] = idx; }

  // KOKKOS_INLINE_FUNCTION const Kokkos::View<int*>& active_hels() const { return h.active_hels; }
  // KOKKOS_INLINE_FUNCTION int active_hel(const int& idx) const { return h.active_hels[idx]; }

  // KOKKOS_INLINE_FUNCTION void set_n_active_helicities(const int& n) { h.n_active_helicities() = n; }

  // KOKKOS_INLINE_FUNCTION double helicity_selection_weight(const int& idx) const
  // {
  //   return h.hel_selection_weights[idx];
  // }
  // KOKKOS_INLINE_FUNCTION void helicity_selection_weight(int idx, const double& val) const
  // {
  //   h.hel_selection_weights[idx] = val;
  // }

  KOKKOS_INLINE_FUNCTION int flav_channel(const int& evt) const { return flav_channels[evt]; }
  KOKKOS_INLINE_FUNCTION void set_flav_channel(const int& evt, const int& i) { flav_channels[evt] = i; }

  void reset_me(int perm);
  void reset_alt_me(int perm);

  
  // KOKKOS_INLINE_FUNCTION double me_real(const int& evt, const int& perm) const
  // {
  //   return h.me_real(evt,perm);
  // }
  // KOKKOS_INLINE_FUNCTION void me_real(const int& evt, const int& perm,const double& val) const
  // {
  //   h.me_real(evt,perm) = val;
  // }

  // KOKKOS_INLINE_FUNCTION double me_imag(const int& evt, const int& perm) const
  // {
  //   return h.me_imag(evt,perm);
  // }
  // KOKKOS_INLINE_FUNCTION void me_imag(const int& evt, const int& perm,const double& val) const
  // {
  //   h.me_imag(evt,perm) = val;
  // }

  // KOKKOS_INLINE_FUNCTION double alt_me_real(const int& evt, const int& perm) const
  // {
  //   return h.me_real(evt,h.n_perm + perm);
  // }
  // KOKKOS_INLINE_FUNCTION void alt_me_real(const int& evt, const int& perm,const double& val) const
  // {
  //   h.me_real(evt,h.n_perm + perm) = val;
  // }

  // KOKKOS_INLINE_FUNCTION double alt_me_imag(const int& evt, const int& perm) const
  // {
  //   return h.me_imag(evt,h.n_perm + perm);
  // }
  // KOKKOS_INLINE_FUNCTION void alt_me_imag(const int& evt, const int& perm,const double& val) const
  // {
  //   h.me_imag(evt,h.n_perm + perm) = val;
  // }

  // KOKKOS_INLINE_FUNCTION double me2(const int& evt) const { return h.me2[evt]; }
  // KOKKOS_INLINE_FUNCTION void me2(const int& evt,const double& val) const { h.me2[evt] = val; }
  void apply_me2_prefactor(const double& fac)
  {
    const auto& me2 = device.me2;
    Kokkos::parallel_for("apply_me2_prefactor",device.me2.extent(0),KOKKOS_LAMBDA(const int& i){
      me2[i] = me2[i] * fac;
    });
  }

  void debug_w(const int& evt);
  void debug_r(const int& evt);
  void debug_p(const int& evt);
  void debug_c(const int& evt);
  void debug_internal_c(const int& evt);
  void debug_me(const int& evt);

  void pull_nonzero_events_from_device() {
    
    // zero out host side arrays
    Kokkos::deep_copy(host.e,0.);
    Kokkos::deep_copy(host.px,0.);
    Kokkos::deep_copy(host.py,0.);
    Kokkos::deep_copy(host.pz,0.);
    Kokkos::deep_copy(host.w,0.);
    Kokkos::deep_copy(host.me2,0.);

    // Remove events that have a zero weight and Copy over events with a non-zero
    // weight. Note that the host data will be garbage beyond the number of
    // non-zero events.

    // count number of non-zero entries
    int num_nonzero = n_nonzero();

    // create buffers to hold non-zero values on device side
    const int buffer_size = int(device.w.extent(0) * 0.05) + 1;
    Kokkos::View<double*,Kokkos::DefaultExecutionSpace::array_layout> d_buffer_me2(Kokkos::ViewAllocateWithoutInitializing("buffer_me2"),num_nonzero);
    Kokkos::View<double*,Kokkos::DefaultExecutionSpace::array_layout> d_buffer_w(Kokkos::ViewAllocateWithoutInitializing("buffer_w"),num_nonzero);
    Kokkos::View<double**,Kokkos::DefaultExecutionSpace::array_layout> d_buffer_e(Kokkos::ViewAllocateWithoutInitializing("buffer_e"),num_nonzero,host.e.extent(1));
    Kokkos::View<double**,Kokkos::DefaultExecutionSpace::array_layout> d_buffer_px(Kokkos::ViewAllocateWithoutInitializing("buffer_px"),num_nonzero,host.px.extent(1));
    Kokkos::View<double**,Kokkos::DefaultExecutionSpace::array_layout> d_buffer_py(Kokkos::ViewAllocateWithoutInitializing("buffer_py"),num_nonzero,host.py.extent(1));
    Kokkos::View<double**,Kokkos::DefaultExecutionSpace::array_layout> d_buffer_pz(Kokkos::ViewAllocateWithoutInitializing("buffer_pz"),num_nonzero,host.pz.extent(1));
    
    // counter for inside parallel reduce
    Kokkos::View<int> counter("counter");
    int num_elements = 0;
    const auto& devdata = device;
    // shared counter that returns sum
    Kokkos::parallel_reduce(devdata.w.extent(0), KOKKOS_LAMBDA(const int& i, int& sum) {
      if(devdata.w(i) != 0 && devdata.me2(i) != 0) {
        unsigned int idx = Kokkos::atomic_fetch_add(&counter(),1);
        if(idx<d_buffer_w.extent(0)) {
          d_buffer_w(idx) = devdata.w(i);
          d_buffer_me2(idx) = devdata.me2(i);
          
          for(unsigned int j=0;j<d_buffer_e.extent(1);++j){
            d_buffer_e(idx,j)  = devdata.e(i,j);
            d_buffer_px(idx,j) = devdata.px(i,j);
            d_buffer_py(idx,j) = devdata.py(i,j);
            d_buffer_pz(idx,j) = devdata.pz(i,j);
          }
        }
        sum++;
      }
    }, num_elements);

    const auto h_me2 = Kokkos::subview(host.me2,Kokkos::make_pair(0,num_nonzero));
    Kokkos::deep_copy(h_me2,d_buffer_me2);
    const auto h_w = Kokkos::subview(host.w,Kokkos::make_pair(0,num_nonzero));
    Kokkos::deep_copy(h_w,d_buffer_w);

    // option 1
    const auto h_e  = Kokkos::subview(host.e,Kokkos::make_pair(0,num_nonzero),Kokkos::ALL);
    const auto h_px = Kokkos::subview(host.px,Kokkos::make_pair(0,num_nonzero),Kokkos::ALL);
    const auto h_py = Kokkos::subview(host.py,Kokkos::make_pair(0,num_nonzero),Kokkos::ALL);
    const auto h_pz = Kokkos::subview(host.pz,Kokkos::make_pair(0,num_nonzero),Kokkos::ALL);
    Kokkos::View<double**,Kokkos::DefaultExecutionSpace::array_layout, Kokkos::HostSpace> tmp_e("tmp_e",d_buffer_e.extent(0),d_buffer_e.extent(1));
    Kokkos::View<double**,Kokkos::DefaultExecutionSpace::array_layout, Kokkos::HostSpace> tmp_px("tmp_px",d_buffer_px.extent(0),d_buffer_px.extent(1));
    Kokkos::View<double**,Kokkos::DefaultExecutionSpace::array_layout, Kokkos::HostSpace> tmp_py("tmp_py",d_buffer_py.extent(0),d_buffer_py.extent(1));
    Kokkos::View<double**,Kokkos::DefaultExecutionSpace::array_layout, Kokkos::HostSpace> tmp_pz("tmp_pz",d_buffer_pz.extent(0),d_buffer_pz.extent(1));
    Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), tmp_e,  d_buffer_e);
    Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), tmp_px, d_buffer_px);
    Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), tmp_py, d_buffer_py);
    Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), tmp_pz, d_buffer_pz);
    Kokkos::DefaultExecutionSpace().fence();
    Kokkos::deep_copy(h_e,  tmp_e);
    Kokkos::deep_copy(h_px, tmp_px);
    Kokkos::deep_copy(h_py, tmp_py);
    Kokkos::deep_copy(h_pz, tmp_pz);

    // option 2
    // for(unsigned int j=0;j<data.hstdata.y.extent(1);++j){
    //   const auto d_y = Kokkos::subview(d_buffer_y,Kokkos::make_pair(0,num_elements),j);
    //   const auto h_y = Kokkos::subview(data.hstdata.y,Kokkos::make_pair(0,num_elements),j);
    //   Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(),h_y,d_y);
    // }
    // Kokkos::DefaultExecutionSpace().fence();
  }
  void pull_random_numbers_from_device() {Kokkos::deep_copy(host._r,device._r);};
  void pull_weights_from_device() {Kokkos::deep_copy(host.w,device.w);};
  void pull_x12_from_device(){
    Kokkos::deep_copy(host.x1,device.x1);
    Kokkos::deep_copy(host.x2,device.x2);
  };
  void pull_momenta_from_device(){
    Kokkos::deep_copy(host.e,device.e);
    Kokkos::deep_copy(host.px,device.px);
    Kokkos::deep_copy(host.py,device.py);
    Kokkos::deep_copy(host.pz,device.pz);
  };
  void pull_internal_momenta_from_device(){
    Kokkos::deep_copy(host.e,device.e);
    Kokkos::deep_copy(host.px,device.px);
    Kokkos::deep_copy(host.py,device.py);
    Kokkos::deep_copy(host.pz,device.pz);
  };
  void pull_current_from_device(int c){(void)c;};
  void pull_currents_from_device() {
    Kokkos::deep_copy(host._c0,device._c0);
    Kokkos::deep_copy(host._c1,device._c1);
    Kokkos::deep_copy(host._c2,device._c2);
    Kokkos::deep_copy(host._c3,device._c3);
  };
  void pull_me2_from_device() {
    Kokkos::deep_copy(host.me2,device.me2);
  };
  void pull_internal_particles_from_device() {
    Kokkos::deep_copy(host.ptcl,device.ptcl);
  };
  void pull_helicities_from_device() {
    Kokkos::deep_copy(host.hels,device.hels);
  };
  void pull_active_helicity_configuration_indexes_from_device() {
    Kokkos::deep_copy(host.active_hel_conf_idx,device.active_hel_conf_idx);
  };

  void push_random_numbers_to_device() {Kokkos::deep_copy(device._r,host._r);};
  void push_weights_to_device() {Kokkos::deep_copy(device.w,host.w);};
  void push_currents_to_device() {
    Kokkos::deep_copy(device._c0,host._c0);
    Kokkos::deep_copy(device._c1,host._c1);
    Kokkos::deep_copy(device._c2,host._c2);
    Kokkos::deep_copy(device._c3,host._c3);
  };
  void push_particles_to_device() {
    Kokkos::deep_copy(device.ptcl,host.ptcl);
  };
  void push_internal_particles_to_device() {};
  void push_helicities_to_device() {
    Kokkos::deep_copy(device.hels,host.hels);
  };
  void push_helicity_configurations_to_device() {
    Kokkos::deep_copy(device.hel_conf_idx,host.hel_conf_idx);
  };
  void push_active_helicities_to_device() {
    Kokkos::deep_copy(device.active_hels,host.active_hels);
    Kokkos::deep_copy(device.n_active_helicities,host.n_active_helicities);
  };
  void push_helicity_selection_weights_to_device() {
    Kokkos::deep_copy(device.hel_selection_weights,host.hel_selection_weights);
  };

  int proc_idx {0};

  Host_event_data<Kokkos::DefaultExecutionSpace::memory_space> device;
  Host_event_data<Kokkos::HostSpace> host;
#if PEPPER_CUDA_FOUND
  std::unique_ptr<Device_event_data, Device_event_data_deleter> d;
#endif

private:
  // void initialise_host_data(const Process&, const Helicity_settings&,
  //                           int _batch_size, int n_phase_space_random_numbers);
  // void initialise_device_data(const Process&, const Helicity_settings&);
  // void copy_device_data(const Event_data&);

  // Flavour channels (host only)
  std::vector<int> flav_channels;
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
  Kokkos::resize(data.w,data.batch_size);
  Kokkos::deep_copy(data.w,1.0);
  // data.me2.resize(data.batch_size, 1.0);
  Kokkos::resize(data.me2,data.batch_size);
  Kokkos::deep_copy(data.me2,1.0);
}

template <typename T>
void configure_scale_storage(T& data)
{
  Kokkos::resize(data.mu2,data.batch_size);
  Kokkos::deep_copy(data.mu2,1.0);
}

template <typename T>
void configure_coupling_storage(T& data)
{
  Kokkos::resize(data.alpha_s,data.batch_size);
  Kokkos::deep_copy(data.alpha_s,1.0);
}

template <typename T>
void configure_momentum_storage(T& data)
{
  Kokkos::resize(data.e,
      data.batch_size, (data.n_internal_states + data.n_external_states));
  Kokkos::resize(data.px,
      data.batch_size, (data.n_internal_states + data.n_external_states));
  Kokkos::resize(data.py,
      data.batch_size, (data.n_internal_states + data.n_external_states));
  Kokkos::resize(data.pz,
      data.batch_size, (data.n_internal_states + data.n_external_states));
}

template <typename T>
void configure_current_storage(T& data)
{
  // data.c0.resize(data.batch_size *
  //                (data.n_internal_states + data.n_external_helicity_states));
  // data.c1.resize(data.batch_size *
  //                (data.n_internal_states + data.n_external_helicity_states));
  // data.c2.resize(data.batch_size *
  //                (data.n_internal_states + data.n_external_helicity_states));
  // data.c3.resize(data.batch_size *
  //                (data.n_internal_states + data.n_external_helicity_states));

  Kokkos::resize(data._c0,data.batch_size,
                 (data.n_internal_states + data.n_external_helicity_states));
  Kokkos::resize(data._c1,data.batch_size,
                 (data.n_internal_states + data.n_external_helicity_states));
  Kokkos::resize(data._c2,data.batch_size,
                 (data.n_internal_states + data.n_external_helicity_states));
  Kokkos::resize(data._c3,data.batch_size,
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
  Kokkos::resize(data._r,n_random_numbers);
  Kokkos::deep_copy(data._r,-1);

  configure_momentum_storage(data);

  // Longitudinal momentum fractions
  // data.x1.resize(data.batch_size,1.0);
  // data.x2.resize(data.batch_size,1.0);
  Kokkos::resize(data.x1,data.batch_size);
  Kokkos::deep_copy(data.x1,1.0);
  Kokkos::resize(data.x2,data.batch_size);
  Kokkos::deep_copy(data.x2,1.0);

  // Kinematic information (redundant, but we need some scratch storage for
  // calculations)
  Kokkos::resize(data.y,data.batch_size,(data.n_ptcl - 2));
  Kokkos::resize(data.phi,data.batch_size,(data.n_ptcl - 2));

  configure_current_storage(data);

  // data.me_real.resize(data.batch_size * data.n_me, 0.0);
  // data.me_imag.resize(data.batch_size * data.n_me, 0.0);
  Kokkos::resize(data.me_real,data.batch_size,data.n_me);
  Kokkos::resize(data.me_imag,data.batch_size,data.n_me);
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
    // data.hels.resize(data.n_internal_states * data.n_active_helicities);
    // data.hel_conf_idx.resize(data.n_helicity_blocks, -1);
    // data.active_hel_conf_idx.resize(data.n_helicity_blocks, 0);
    // data.ptcl.resize(data.n_external_states +
    //                  data.n_internal_states * data.n_active_helicities);
    // data.hel_selection_weights.resize(data.n_active_helicities,
    //                                   1.0 / data.n_active_helicities);
    Kokkos::resize(data.hels,data.n_internal_states * data.n_active_helicities());
    Kokkos::resize(data.hel_conf_idx,data.n_helicity_blocks);
    Kokkos::deep_copy(data.hel_conf_idx, -1);
    Kokkos::resize(data.active_hel_conf_idx,data.n_helicity_blocks);
    Kokkos::resize(data.ptcl,data.n_external_states +
                     data.n_internal_states * data.n_active_helicities());
    Kokkos::resize(data.hel_selection_weights,data.n_active_helicities());
    Kokkos::deep_copy(data.hel_selection_weights, 1.0 / data.n_active_helicities());
  }
  else {
    // data.hels.resize(data.n_internal_states);
    // data.hel_conf_idx.resize(1, -1);
    // data.active_hel_conf_idx.resize(1, 0);
    // data.ptcl.resize(data.n_external_states + data.n_internal_states);
    Kokkos::resize(data.hels,data.n_internal_states);
    Kokkos::resize(data.hel_conf_idx,1);
    Kokkos::deep_copy(data.hel_conf_idx, -1);
    Kokkos::resize(data.active_hel_conf_idx,1);
    Kokkos::resize(data.ptcl,data.n_external_states + data.n_internal_states);

    // TODO: delete this after making sure that the helicity selection weights
    // are never accessed during summed event generation
    // data.hel_selection_weights.resize(data.n_active_helicities,
    //                                   1.0 / data.n_active_helicities);
    Kokkos::resize(data.hel_selection_weights,data.n_active_helicities());
    Kokkos::deep_copy(data.hel_selection_weights, 1.0 / data.n_active_helicities());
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
