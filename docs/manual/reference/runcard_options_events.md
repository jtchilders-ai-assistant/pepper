<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
SPDX-FileCopyrightText: © 2023 Taylor Childers

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Event generation options

## `cache_size`

Target size, in bytes, of the in-memory cache that the event output keeps
before writing its contents out. It defaults to `64M`, and accepts the same
suffixes as any other size-like option: `k`, `M`, `G` and `T`, each a decimal
step of 1000. Note that `B` is *not* a "bytes" suffix: as everywhere else in
Pepper, it is a synonym for `G`.

Pepper turns the target into a number of cached events by estimating how much
space a single event takes up, which it derives from the process: the number of
particles per event, whether per-particle information and random numbers are
written out at all, and how many random numbers each event consumes. There is
therefore no need to adjust this setting when switching between processes or
between output options.

Two caveats are worth keeping in mind:

- The target applies **per MPI rank**, so a run using 64 ranks with the default
  setting caches up to about 4 GB across the job.
- When more than one MPI rank writes to the file, the cache is written out
  collectively, which all ranks have to take part in at the same time. Pepper
  then flushes after a fixed number of batches, chosen such that the cache size
  matches the target *on average*, and the actual size fluctuates around it. A
  single-rank run flushes as soon as the cache is full instead, so there the
  target is a strict upper bound.

Setting `cache_size = none` (or `0`) disables flushing altogether: all events
are then held in memory until the output file is finalised at the end of the
run. This gives the fewest and largest writes, at the cost of a memory
footprint that grows with the number of generated events.

Only the HDF5 (LHEH5) output caches events; the setting has no effect on the
other output formats.
