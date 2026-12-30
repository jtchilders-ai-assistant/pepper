# Pepper Native Vectorized SYCL Engine (`src/sycl_engine/`)

This directory hosts clean-room native SYCL kernels targeting Aurora Intel Data Center GPU Max 1550 (PVC).

## Key Interoperability & Hardware Guidelines
1. **Zero-copy SYCL queue interop:** Call `pepper::sycl_engine::queue()` (wrapping `Kokkos::SYCL().sycl_queue()`) to submit native `sycl::nd_range` / `sycl::local_accessor` / `sycl::ext::oneapi::experimental::command_graph` kernels directly over `Event_handle` USM device pointers (`evt.device.*.data()`).
2. **Always synchronize Kokkos/SYCL streams cleanly:** Because `pepper::sycl_engine::queue()` returns a dedicated SYCL queue or Kokkos SYCL queue, call `Kokkos::fence()` before handing USM buffers across Kokkos <-> SYCL boundaries (or reuse `Kokkos::DefaultExecutionSpace().sycl_queue()` directly!).
3. **Aurora Max 1550 (PVC) optimization levers:**
   - Explicit sub-group sizing: `[[sycl::reqd_sub_group_size(16)]]` (or `32`) aligned with `AoSoA_layout<16>`.
   - Shared Local Memory (`sycl::local_accessor`, `128 KB` per Xe-core) for `CVec4` internal currents, colour-factor matrices, and helicity/permutation tables.
   - Mega-kernel fusion across `prepare_and_reset` + `perform` + `update_matrix_elements` + `colour_summer` to eliminate Level-Zero launch overhead and host fences.
   - `sycl::ext::oneapi::experimental::command_graph` for zero-overhead batch replay.
   - Accurate float64 physics: must pass the 1,024-point fixed-input audit (`max_rel_err < 1e-12`, exact `927/1024` acceptance mask, `64` close-jet rejections).
