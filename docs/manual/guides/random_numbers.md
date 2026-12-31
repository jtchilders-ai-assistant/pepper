<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
SPDX-FileCopyrightText: © 2026 Max Knobbe

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Random numbers and reproducibility

Pepper is a Monte Carlo generator,
so essentially everything it produces
depends on the random numbers it draws.
This guide describes where those numbers come from,
how to control them,
and — more practically —
which changes to a run leave its events untouched
and which ones do not.

The short version:
**a run repeats exactly
when the binary, the settings and the hardware concurrency all stay the same.**
Everything else in this guide
is a refinement of that sentence.

## Where the random numbers come from

Pepper draws from three separate streams.

The **event stream** provides the per-event random numbers:
the ones the phase-space generator turns into momenta,
and those used for the helicity sampling,
the leading-color selection and the unweighting.
On a device backend
these come from a `Kokkos::Random_XorShift64_Pool`,
filled a whole batch at a time;
in a `FORCE_HOST_RNG` build
they come from a host `std::mt19937_64` instead.

The **host stream** is that same `std::mt19937_64`,
used for the comparatively few decisions
that are always taken on the host,
such as picking the flavor process for a batch
and flipping the beam direction of an event.

The **trials stream** is a third generator, used by the event writers.
When zero-weight events are dropped,
the trials of a batch have to be spread
over the events that survive,
so that the total cross section stays normalized;
which of them receive the one extra trial of the remainder
is randomized so that an event's trial count
does not correlate with its position in its batch.
This stream is deliberately kept apart from the other two.
Were it to share them,
the generated events would depend
on the output format, on whether output is enabled at all,
and on the buffer size chosen by a host application —
none of which should influence physics.

All three are seeded from the same setting,
each with its own additional offset
on top of the seed offset set by the user
(see next section).

The event generation starts from its own seed,
which differs from the one used for the warmup,
i.e. for the helicity survey, the optimization and the integration.
Otherwise, the first events would be the very points
to which the sampling has been adapted,
which would bias their cross section.

## Setting the seed

The seed is `seed` in the `[main]` section,
or `-s`/`--seed` on the command line:

```ini
[main]
seed = 42
```

It is an *offset* on Pepper's internal default seed,
not the seed itself,
which is why the default value of `0` is a perfectly good seed.

Two offsets are applied on top of it automatically:

- **the MPI rank**, so that ranks do not duplicate each other's events;
- **a per-`Process` block**, when a host application drives several
  `Pepper::Process` instances at once (for example one per jet multiplicity in
  a merged Sherpa sample). Each instance is given a disjoint range of offsets,
  wide enough for every rank. Run with `verbosity = info` to see the ranges
  that were handed out.

## What is reproducible

Given the same Pepper binary, the same settings and the same seed,
the following all produce **bit-identical events**:

- **Repeating a run.** The obvious case, and the one everything else rests on.
- **A warm cache versus a cold one.** Whether the optimization results are
  computed or read back from `pepper_cache/{process}` makes no difference to
  the events. See [](reusing_cached_results.md).
- **Writing a different output format**, or writing no events at all. The
  choice of writer, and settings such as `zero_weight_output_disabled`, do not
  perturb the event stream.
- **The buffer size requested by a host application.** When Pepper is driven
  through its event-buffer API rather than as a standalone program, the host
  asks for events in chunks; the chunk size is a performance knob and does not
  change the events, only how they are grouped.
- **Asking for more events.** A longer run reproduces a shorter one as a
  prefix: raising `n_events` extends the event sequence rather than changing
  it.

```{note}
Pepper versions before 1.14.1 do not have these properties.
They wrote their cache with too few digits to round-trip a double,
distributed the trials from a seed taken from system entropy,
and did not reset the random number generator
when filling event buffers for a host application,
so none of the first four items above could be relied on there.
```

## What is not reproducible

Some changes reshuffle the random numbers
even though nothing about the physics setup has changed.
The results remain statistically equivalent —
they are a different sample of the same distribution,
not a different distribution —
but they are not the same events,
so do not use them for bit-level comparisons.

- **`batch_size`.** Random numbers are drawn for a whole batch at a time, and
  a work item's position within the batch decides which generator state it
  gets. Changing the batch size therefore changes every event, not just the
  batch boundaries.
- **The backend, the device, or the available concurrency.** The pool of
  generator states is sized by the execution space's concurrency, so the same
  run on a different backend — or on the same backend with a different number
  of threads or a different GPU — assigns different states to the same events.
- **The number of MPI ranks.** Each rank draws from its own rank-offset seed
  and covers its own share of the work, so re-running with a different rank
  count gives a different sample.
- **A different compiler, optimization level or architecture.** Floating-point
  results differ in their last digits, which is enough to flip a borderline
  unweighting decision and desynchronize everything after it.
- **A different Pepper version.** Reproducibility is a property of a fixed
  binary. Any change that adds, removes or reorders a draw shifts the stream,
  and such changes are not treated as breaking.

### Determinism on GPUs

By default, each phase-space point always draws its random numbers
from the same generator,
whatever order the GPU happens to process the points in.
This makes runs reproducible on the same type of device;
it does not make results portable across devices,
since the number of generators depends on the device in use.
Setting

```ini
[dev]
deterministic_random_numbers_enabled = false
```

lets each point take whichever generator happens to be free,
which is slightly faster but, on GPUs, not reproducible
even between two runs of the same binary.

## Practical advice

When comparing two runs that ought to agree,
change one thing at a time,
and keep `batch_size`, the backend and the rank count fixed —
those are the settings most likely
to make an unrelated change look like a real difference.

If two runs that should agree do not,
`pepper_cache/{process}` is a good first place to look:
delete it and re-run both,
so that neither run starts from stale optimization results.

Reproducing a run from the phase-space points it wrote out
is a related but separate matter,
with conditions of its own;
see
[](#guides-reusing-phase-space-points-reproducing).

If you need a genuinely independent sample
rather than a repetition,
change `seed`.
That is the only knob intended for the purpose;
the others in the previous section will also give you a different sample,
but as a side effect of changing something else.
