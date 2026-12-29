#pragma once
// SYCL-native USM Buffer & View layer — strangler-fig foundation for Kokkos elimination.
// Provides Drop-in Kokkos::LayoutLeft-compatible DeviceView<T>, HostView<T>, DualBuffer<T>
// backed by sycl::malloc_device / sycl::malloc_host on pepper::sycl_engine::queue().
// No Kokkos dependency; trivially-copyable views safe to capture by value in SYCL kernels.
#include "sycl_context.h"
#include <cassert>
#include <cstddef>
#include <cstring>
#include <type_traits>

namespace pepper::sycl_engine {

template <typename T>
struct DeviceView1D {
  T* ptr_ = nullptr;
  std::size_t n0_ = 0;
  DeviceView1D() = default;
  DeviceView1D(T* p, std::size_t n0) : ptr_(p), n0_(n0) {}
  T* data() const { return ptr_; }
  std::size_t extent(int d) const { return d == 0 ? n0_ : 0; }
  std::size_t size() const { return n0_; }
  T& operator()(std::size_t i) const { assert(i < n0_); return ptr_[i]; }
  T& operator[](std::size_t i) const { return ptr_[i]; }
};

template <typename T>
struct DeviceView2D {
  T* ptr_ = nullptr;
  std::size_t n0_ = 0, n1_ = 0;
  // LayoutLeft: index = i + n0*j
  DeviceView2D() = default;
  DeviceView2D(T* p, std::size_t n0, std::size_t n1) : ptr_(p), n0_(n0), n1_(n1) {}
  T* data() const { return ptr_; }
  std::size_t extent(int d) const { return d == 0 ? n0_ : (d == 1 ? n1_ : 0); }
  T& operator()(std::size_t i, std::size_t j) const { assert(i < n0_ && j < n1_); return ptr_[i + n0_ * j]; }
};

template <typename T>
struct HostView1D {
  T* ptr_ = nullptr;
  std::size_t n0_ = 0;
  HostView1D() = default;
  HostView1D(T* p, std::size_t n0) : ptr_(p), n0_(n0) {}
  T* data() const { return ptr_; }
  std::size_t extent(int d) const { return d == 0 ? n0_ : 0; }
  std::size_t size() const { return n0_; }
  T& operator()(std::size_t i) const { assert(i < n0_); return ptr_[i]; }
  T& operator[](std::size_t i) const { return ptr_[i]; }
};

template <typename T>
class DeviceBuffer1D {
public:
  DeviceBuffer1D() = default;
  explicit DeviceBuffer1D(std::size_t n) { allocate(n); }
  ~DeviceBuffer1D() { release(); }
  DeviceBuffer1D(const DeviceBuffer1D&) = delete;
  DeviceBuffer1D& operator=(const DeviceBuffer1D&) = delete;
  DeviceBuffer1D(DeviceBuffer1D&& o) noexcept : ptr_(o.ptr_), n0_(o.n0_) { o.ptr_=nullptr; o.n0_=0; }
  DeviceBuffer1D& operator=(DeviceBuffer1D&& o) noexcept {
    if(this!=&o){ release(); ptr_=o.ptr_; n0_=o.n0_; o.ptr_=nullptr; o.n0_=0; }
    return *this;
  }
  void allocate(std::size_t n){
    release();
    n0_=n;
    if(n0_==0) return;
#if PEPPER_HAS_NATIVE_SYCL
    ptr_ = sycl::malloc_device<T>(n0_, queue());
#endif
  }
  void release(){
    if(ptr_){
#if PEPPER_HAS_NATIVE_SYCL
      sycl::free(ptr_, queue());
#endif
      ptr_=nullptr;
    }
    n0_=0;
  }
  DeviceView1D<T> view() const { return DeviceView1D<T>(ptr_, n0_); }
  T* data() const { return ptr_; }
  std::size_t size() const { return n0_; }
  std::size_t extent(int d) const { return d==0? n0_:0; }
private:
  T* ptr_ = nullptr;
  std::size_t n0_ = 0;
};

template <typename T>
class DeviceBuffer2D {
public:
  DeviceBuffer2D() = default;
  DeviceBuffer2D(std::size_t n0, std::size_t n1){ allocate(n0,n1); }
  ~DeviceBuffer2D(){ release(); }
  DeviceBuffer2D(const DeviceBuffer2D&) = delete;
  DeviceBuffer2D& operator=(const DeviceBuffer2D&) = delete;
  DeviceBuffer2D(DeviceBuffer2D&& o) noexcept : ptr_(o.ptr_), n0_(o.n0_), n1_(o.n1_) { o.ptr_=nullptr; o.n0_=0; o.n1_=0; }
  DeviceBuffer2D& operator=(DeviceBuffer2D&& o) noexcept {
    if(this!=&o){ release(); ptr_=o.ptr_; n0_=o.n0_; n1_=o.n1_; o.ptr_=nullptr; o.n0_=0; o.n1_=0; }
    return *this;
  }
  void allocate(std::size_t n0, std::size_t n1){
    release(); n0_=n0; n1_=n1;
    if(n0_==0||n1_==0) return;
#if PEPPER_HAS_NATIVE_SYCL
    ptr_ = sycl::malloc_device<T>(n0_*n1_, queue());
#endif
  }
  void release(){
    if(ptr_){
#if PEPPER_HAS_NATIVE_SYCL
      sycl::free(ptr_, queue());
#endif
      ptr_=nullptr;
    }
    n0_=0; n1_=0;
  }
  DeviceView2D<T> view() const { return DeviceView2D<T>(ptr_, n0_, n1_); }
  T* data() const { return ptr_; }
  std::size_t extent(int d) const { return d==0? n0_ : (d==1? n1_:0); }
private:
  T* ptr_ = nullptr;
  std::size_t n0_=0, n1_=0;
};

// DualBuffer: host mirror (std::vector-like via sycl::malloc_host) + device allocation
// with explicit sync helpers using queue().memcpy.
template <typename T>
class DualBuffer1D {
public:
  DualBuffer1D()=default;
  explicit DualBuffer1D(std::size_t n){ allocate(n); }
  ~DualBuffer1D(){ release(); }
  DualBuffer1D(const DualBuffer1D&)=delete;
  DualBuffer1D& operator=(const DualBuffer1D&)=delete;
  DualBuffer1D(DualBuffer1D&& o) noexcept : h_ptr_(o.h_ptr_), d_ptr_(o.d_ptr_), n0_(o.n0_) { o.h_ptr_=nullptr; o.d_ptr_=nullptr; o.n0_=0; }
  void allocate(std::size_t n){
    release(); n0_=n; if(n0_==0) return;
#if PEPPER_HAS_NATIVE_SYCL
    h_ptr_ = sycl::malloc_host<T>(n0_, queue());
    d_ptr_ = sycl::malloc_device<T>(n0_, queue());
#endif
  }
  void release(){
#if PEPPER_HAS_NATIVE_SYCL
    if(h_ptr_) sycl::free(h_ptr_, queue());
    if(d_ptr_) sycl::free(d_ptr_, queue());
#endif
    h_ptr_=nullptr; d_ptr_=nullptr; n0_=0;
  }
  void sync_h2d(){
#if PEPPER_HAS_NATIVE_SYCL
    if(n0_) queue().memcpy(d_ptr_, h_ptr_, n0_*sizeof(T)).wait();
#endif
  }
  void sync_d2h(){
#if PEPPER_HAS_NATIVE_SYCL
    if(n0_) queue().memcpy(h_ptr_, d_ptr_, n0_*sizeof(T)).wait();
#endif
  }
  HostView1D<T> host_view() const { return HostView1D<T>(h_ptr_, n0_); }
  DeviceView1D<T> device_view() const { return DeviceView1D<T>(d_ptr_, n0_); }
  T* host_data() const { return h_ptr_; }
  T* device_data() const { return d_ptr_; }
  std::size_t size() const { return n0_; }
private:
  T* h_ptr_=nullptr;
  T* d_ptr_=nullptr;
  std::size_t n0_=0;
};

} // namespace pepper::sycl_engine
