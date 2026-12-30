#pragma once

#include "sycl_context.h"
#include <cstddef>

namespace pepper::sycl_engine {

// AoSoA<W> helper for SIMD-coalesced 16-wide (or 32-wide) event blocks on Intel Max 1550 (PVC).
// Element (event_idx, field_idx) maps to:
//   block = event_idx / W, lane = event_idx % W
//   offset = (block * n_fields + field_idx) * W + lane
// Consecutive work-items in a sub-group (lane 0..W-1) load/store contiguous 512-bit/1024-bit cache lines.
template <int W = SIMD_WIDTH>
struct AoSoA_layout {
   int n_events {0};
   int n_fields {0};
   int n_blocks {0};

   constexpr AoSoA_layout() = default;
   constexpr AoSoA_layout(int events, int fields)
       : n_events(events), n_fields(fields), n_blocks((events + W - 1) / W) {}

   constexpr std::size_t total_scalars() const
   {
      return static_cast<std::size_t>(n_blocks) * static_cast<std::size_t>(n_fields) * W;
   }

   constexpr std::size_t offset(int evt, int field) const
   {
      const int blk = evt / W;
      const int lane = evt % W;
      return (static_cast<std::size_t>(blk) * n_fields + field) * W + lane;
   }
};

} // namespace pepper::sycl_engine
