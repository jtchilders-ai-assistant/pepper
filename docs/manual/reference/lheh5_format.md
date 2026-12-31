<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2026 Christian Gütschow <chris.g@cern.ch>
SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# LHEH5 event file format

Pepper writes parton-level events in the **LHEH5** format,
an HDF5-based binary event file format designed for scalable I/O
on high-performance computing systems.
The database-like layout of HDF5 is well-suited to
collective parallel I/O via MPI-IO and to
direct ingestion by machine-learning frameworks.

The format was first introduced in {cite}`Hoeche:2019rti`
and extended to next-to-leading order (NLO) QCD precision
and improved I/O performance in {cite}`Bothmann:2023ozs`.
The variant written by Pepper includes additional datasets
for random numbers and run statistics.

LHEH5 stores the same physical information as the XML-based
Les Houches Event File (LHEF) standard {cite}`Alwall:2006yp`,
but organizes it into a set of flat HDF5 datasets
rather than per-event XML blocks.

Many dataset columns correspond directly to fields of the `HEPRUP` and `HEPEUP`
structures defined in the original Les Houches Accord {cite}`Boos:2001cv`;
for those, the column tables below list the LHEF keyword.
Keywords marked "(LHEF v3)" have no counterpart in the original accord,
but correspond to XML tags or attributes introduced in version 3
of the LHEF standard {cite}`Butterworth:2014efa`.

```{note}
The LHEH5 datasets, their column names, and the format version
are all encoded as HDF5 dataset attributes called `properties`.
Readers should use these attributes, not column indices,
to locate specific quantities robustly.
```

## Format version

The format version is stored in a dataset named `version`
as a 1D array of three integers `[major, minor, patch]`.
Strictly speaking, the versioning tracks changes and bugfixes
in Pepper's implementation of the specification in {cite}`Bothmann:2023ozs`,
and does not track changes in the specification itself.
However, optional fields and added columns are introduced,
which can be formalized in a future formal specification of the LHEH5 standard.
Pepper writes according to the most recent version in the changelog:

| Version | Change |
|---------|--------|
| 2.0.0 | Specification of {cite}`Bothmann:2023ozs` |
| 2.0.1 | Include pb/GeV² conversion factor in event weights |
| 2.0.2 | Make `particles` dataset optional; if absent, the event's `start` field is set to `-1`. Add optional `randomNumbers` dataset; `numRandomNumbers` appended to `procInfo` when present |
| 2.1.0 | Fix dataset attribute containers names uniformly to `properties` |
| 2.2.0 | Add two auxiliary weight columns to `events`: `EXTRA__MEWeight` and `EXTRA__PSWeight` |
| 2.3.0 | Fix `npLO` output to not include the initial-state particles in the counting |
| 2.4.0 | Always write `numRandomNumbers` in `procInfo`, also when the `randomNumbers` dataset is absent |
| 2.5.0 | Describe the generator in the attributes `generatorName`, `generatorVersion` and `phasespaceGenerator` of the `init` dataset |
| 2.6.0 | Revert 2.3.0: `npLO` counts all particles again, incoming and outgoing; also, add `description` to the `init` dataset |
| 2.7.0 | Allow further weight columns in `events` after `NOMINAL`, in any order; let `numRandomNumbers = -1` signal that the number of random numbers is not provided; let the split into `EXTRA__MEWeight` and `EXTRA__PSWeight` be generator-specific; describe rows that only carry trials; interpret `weightingStrategy` and `unitWeight` as `IDWTUP` and `XMAXUP` in the Les Houches Accord, including negative weighting strategies, such that Pepper flags weighted events with -4 instead of 1, and unweighted events with -3 instead of 3 |

## Datasets overview

The table below lists all datasets in a Pepper LHEH5 file.
Datasets marked "(optional)" are only present when the corresponding
feature is enabled.
Datasets marked "(Pepper-specific)" are not necessarily written
by other generators.

| Dataset | Shape | Type | Description |
|---------|-------|------|-------------|
| `version` | `(3,)` | int | Format version `[major, minor, patch]` |
| `init` | `(10,)` | double | Global run properties |
| `procInfo` | `(P, 7)` | double | Per-process metadata; only 6 columns in files written before version 2.4.0 without random numbers output |
| `events` | `(N, 9 + W)` | double | Per-event record (9 LHEF fields + `W` (≥ 1) further (auxiliary) weight columns) |
| `particles` | `(N × M, 13)` | double | Per-particle record, `M` slots per event |
| `ctevents` | `(N, 9)` | double | Counterterm data for MC@NLO S-events (optional, NLO only) |
| `ctparticles` | `(N × M, 4)` | double | Counterterm particle momenta (optional, NLO only) |
| `randomNumbers` | `(N, R)` | double | Phase-space random numbers per event (optional, Pepper-specific) |
| `randomNumbersInfo` | `(P, 3)` | int | Random-number metadata per process (optional, Pepper-specific) |
| `weights` | `(N, 1)` | double | Phase-space map Jacobian per event (optional, Pepper-specific) |
| `generatedResult` | `(2,)` | double | Total cross section and its uncertainty (written by Pepper and Sherpa) |
| `runStatistics` | `(3,)` | long | Summary counters for the run (Pepper-specific) |

Here `P` is the number of subprocess entries, `N` is the number of events,
`M` is the maximum number of particles per event, `R` is the number
of random numbers per event, and `W` is the number of (auxiliary) weights per
event. Pepper writes a nominal weight and two auxiliary weights, i.e. `W = 3`.

---

## `init`

Global run properties, analogous to the `<init>` block in LHEF.
A 1D array of 10 doubles; column names are stored in the `properties` attribute.

| Column | Type | LHEF keyword | Description |
|--------|------|--------------|-------------|
| `beamA` | double | `IDBMUP(1)` | PDG ID of beam A (2212 for protons; -1 if undetermined) |
| `beamB` | double | `IDBMUP(2)` | PDG ID of beam B |
| `energyA` | double | `EBMUP(1)` | Energy of beam A in GeV (= √s / 2 for symmetric colliders) |
| `energyB` | double | `EBMUP(2)` | Energy of beam B in GeV |
| `PDFgroupA` | double | `PDFGUP(1)` | PDF group ID for beam A (currently always 0) |
| `PDFgroupB` | double | `PDFGUP(2)` | PDF group ID for beam B (currently always 0) |
| `PDFsetA` | double | `PDFSUP(1)` | LHAPDF ID for beam A (-1 if no PDF is used) |
| `PDFsetB` | double | `PDFSUP(2)` | LHAPDF ID for beam B |
| `weightingStrategy` | double | `IDWTUP` | ±1 = weighted events whose maximum weight is given by `unitWeight`; ±3 = unweighted events; ±4 = weighted events whose maximum weight is not provided; negative values signal that weights can be negative (see below) |
| `numProcesses` | double | `NPRUP` | Number of rows in `procInfo` |

### Weighting

The `weightingStrategy` and the `unitWeight` column of `procInfo`
are interpreted as `IDWTUP` and `XMAXUP`
in the Les Houches Accord {cite}`Boos:2001cv`,
as summarized in the following table.
A negative `weightingStrategy` signals that event weights can be negative,
while a positive one promises that all of them are positive.
Since negative weights can never be ruled out,
e.g. at NLO, but also at LO when using PDFs with negative values,
Pepper and Sherpa always write negative values.

| `weightingStrategy` | Events | `unitWeight` | Can a reader unweight the events? |
|---------------------|--------|--------------|-----------------------------------|
| ±1 | weighted | maximum absolute weight | yes |
| ±3 | unweighted | common absolute weight | — |
| ±4 | weighted | no meaning | no |

The Accord's strategy ±2 is not used.
Unlike in the Accord, the `NOMINAL` weight of unweighted events
is not normalized to ±1, but given in pb,
i.e. its absolute value is the `unitWeight`.
Pepper writes -4 for weighted events, since it does not determine their
maximum weight, and -3 for unweighted events.
Sherpa writes -1 for weighted events and -3 for unweighted events.
Before version 2.7.0, Pepper wrote 1 for weighted events,
together with a `unitWeight` of 1.0,
hence readers can not rely on the `unitWeight` of these files
being the maximum weight.

### Generator attributes

Next to the `properties` attribute holding the column names,
the `init` dataset carries three string attributes
describing the program that wrote the file,
analogous to the `<generator>` tag of LHEF v3.
Moreover, a `description` attribute is present,
an equivalent of the XML comment in LHEF.
Not every version writes every attribute
(see the "Present since LHEH5 version" column in the table below),
so readers should consult the `version` dataset before accessing them.

| Attribute | LHEF keyword | Description | Present since LHEH5 version |
|-----------|--------------|-------------| --------------------------- |
| `generatorName` | `<generator>` (LHEF v3) | Name of the event generator that wrote the file | 2.5.0 |
| `generatorVersion` | `version` (LHEF v3) | Version of that event generator | 2.5.0 |
| `phasespaceGenerator` | — | Phase-space generator used to produce the events | 2.5.0 |
| `description` | — | Equivalent of the XML comment in ASCII LHEF | 2.6.0 |

When phase-space points are read back in from an LHEH5 file
(see [](../guides/reusing_phase_space_points.md)),
the phase-space generator attribute is taken over from the input file
and written out again unchanged,
such that the origin of the points is not lost along the chain.
Files that predate version 2.5.0 do not identify their phase-space generator.
Newer files can leave it unspecified too, by writing an empty attribute,
which is what the utility scripts do when they copy events
out of a file that predates 2.5.0.
Either way, the phase-space generator is then reported in the output
as `Unknown`.

---

## `procInfo`

Per-process metadata, analogous to the process block inside `<init>` in LHEF.
A 2D array of shape `(P, 7)`; column names are stored in the `properties`
attribute. Files written before version 2.4.0 only have the seventh column,
`numRandomNumbers`, when random numbers output is enabled, so readers should
check the `properties` attribute before accessing it.

| Column | Type | LHEF keyword | Description |
|--------|------|--------------|-------------|
| `procId` | double | `LPRUP` | Process identifier (1-indexed) |
| `npLO` | double | — | Particle multiplicity at LO, counting all particles, incoming and outgoing; -1 for NLO processes. In files written with versions 2.3.0 to 2.5.0 this counted the final-state particles only |
| `npNLO` | double | — | Particle multiplicity at NLO, counting all particles, incoming and outgoing, of the underlying Born configuration, i.e. one less than that of the real-emission configuration; -1 for LO processes. Pepper does not write NLO processes yet, so it always writes -1 |
| `xSection` | double | `XSECUP` | Partial cross section for this process in pb |
| `error` | double | `XERRUP` | Statistical uncertainty on the partial cross section in pb |
| `unitWeight` | double | `XMAXUP` | Maximum absolute event weight in pb for `weightingStrategy` ±1; common absolute event weight in pb for ±3; no meaning for ±4, for which Pepper writes 1.0 (see below) |
| `numRandomNumbers` | double | — | Number of random numbers drawn per event: those consumed by the phase-space generator, plus one for the helicity selection if helicities are sampled; -1 if not provided, which is the case e.g. for files written by Sherpa (since version 2.7.0) *(only present in files written before version 2.4.0 when `randomNumbers` is enabled)* |

```{note}
Pepper currently operates in a Sherpa-compatibility mode in which
all subprocess contributions are summed into a **single** row in `procInfo`
(with `procId = 1`) regardless of how many partonic subprocesses
were evaluated internally.
Event rows in `events` therefore carry `pid = 1` for all events.
```

---

## `events`

Per-event data.
A 2D array of shape `(N, 9 + W)`;
column names are stored in the `properties` attribute.
The first ten columns, up to and including `NOMINAL`, always come in the order
given below. Since version 2.7.0, all further columns can come in any order,
such that readers must locate them by name.

| Column | Type | LHEF keyword | Description |
|--------|------|--------------|-------------|
| `pid` | double | `IDPRUP` | Process ID; references `procId` in `procInfo` |
| `nparticles` | double | `NUP` | Number of particles in this event |
| `start` | double | — | Row index of the first particle of this event in `particles`; -1 if `particles` is absent |
| `trials` | double | — | Number of weighted events generated to produce this accepted event |
| `scale` | double | `SCALUP` | Hard-process scale μ in GeV |
| `fscale` | double | `muf` (LHEF v3) | Factorization scale μ_F in GeV |
| `rscale` | double | `mur` (LHEF v3) | Renormalization scale μ_R in GeV |
| `aqed` | double | `AQEDUP` | Value of α_QED used in this event |
| `aqcd` | double | `AQCDUP` | Value of α_s(μ_R) used in this event |
| `NOMINAL` | double | `XWGTUP` | Event weight in pb |
| `EXTRA__MEWeight` | double | `<weights>` (LHEF v3) | Matrix-element component of the weight (squared ME × color/symmetry/flux/PDF factors × pb conversion) |
| `EXTRA__PSWeight` | double | `<weights>` (LHEF v3) | Phase-space component of the weight (phase-space Jacobian) |
| further weights | double | `<weights>` (LHEF v3) | Any number of further weights, e.g. for on-the-fly variations, named as the generator sees fit (since version 2.7.0) |

The three weight columns satisfy `NOMINAL = EXTRA__MEWeight × EXTRA__PSWeight`.
`NOMINAL` is always in pb.
Columns whose names start with `EXTRA__` are auxiliary,
i.e. they are not weights of the event in their own right.
`EXTRA__MEWeight` and `EXTRA__PSWeight` are individually dimensionful in a process-dependent way
(the Jacobian carries units of GeV^(2n_f − 4) for n_f final-state particles),
so only their product has a fixed unit.

```{note}
How the nominal weight is split into the two components is generator-specific
(since version 2.7.0); the definitions above are those of Pepper.
Sherpa defines them as for its HepMC3 output instead:
`EXTRA__MEWeight` is the matrix-element weight of the selected partonic
process, without the pb conversion, and `EXTRA__PSWeight` is the remainder
`NOMINAL / EXTRA__MEWeight`, which therefore absorbs, besides the
phase-space Jacobian, the pb conversion, the selection weights,
and any factor applied during unweighting.
Hence `EXTRA__PSWeight` is only a phase-space Jacobian
if the file has been written by Pepper.
```

The `trials` counter is crucial for cross-section normalization,
because the cross section is equal to the sum of event weights
divided by the sum of trials.
When zero-weight events are suppressed (the default),
and events are generated in batches,
the trials of rejected events are redistributed among the accepted events
in the same batch.
Other generators can instead account for the trials of rejected events
by rows that only carry trials (since version 2.7.0).
Sherpa does so when unweighting events for its LHEH5 output,
writing such a row whenever it flushes its output cache.
In these rows, all weight columns are zero,
`nparticles` is equal to `M`,
and the `M` corresponding rows in `particles` are zero-padded,
i.e. their particle IDs are zero.
Readers should add up the trials of these rows,
but must not interpret them as events.

---

## `particles`

Per-particle data.
A 2D array of shape `(N × M, 13)`,
where `M` is the maximum number of particles per event.
Each event occupies exactly `M` consecutive rows;
unused trailing rows within an event are zero-padded.
The starting row for event `i` is given by `events[i, start]`.
Column names are stored in the `properties` attribute.

`M` is not stored directly. Consumers derive it from the `procInfo` columns
`npLO` and `npNLO` as `max(npLO, npNLO + 1)` over all rows, where the `+ 1`
accounts for `npNLO` being the multiplicity of the underlying Born
configuration.
Note that `events[i, nparticles]` gives the number of particles
of that individual event, which is at most `M` and need not equal it
in a sample that mixes multiplicities.

| Column | Type | LHEF keyword | Description |
|--------|------|--------------|-------------|
| `id` | double | `IDUP` | PDG particle ID |
| `status` | double | `ISTUP` | LHE particle status: -1 for incoming, 1 for outgoing particles |
| `mother1` | double | `MOTHUP(1)` | Row index (within the event) of the first mother particle |
| `mother2` | double | `MOTHUP(2)` | Row index of the second mother particle |
| `color1` | double | `ICOLUP(1)` | Leading-color flow tag (0 if color information is not written) |
| `color2` | double | `ICOLUP(2)` | Anti-color flow tag |
| `px` | double | `PUP(1)` | x-component of the 3-momentum in GeV |
| `py` | double | `PUP(2)` | y-component of the 3-momentum in GeV |
| `pz` | double | `PUP(3)` | z-component of the 3-momentum in GeV |
| `e` | double | `PUP(4)` | Energy in GeV |
| `m` | double | `PUP(5)` | Pole mass in GeV |
| `lifetime` | double | `VTIMUP` | Proper lifetime (always 0.0 in current Pepper output) |
| `spin` | double | `SPINUP` | Twice the spin quantum number (e.g. 1 for quarks, 2 for gluons); not the helicity |

### Momentum convention

Momenta are given in their laboratory frame,
with incoming initial-state momenta and outgoing final-state momenta.

The order of the two initial-state partons does not tell which beam they come
from, since Pepper mirrors half of the events along the beam axis if the
initial-state partons differ.
Instead, a parton with positive (negative) `pz` comes from beam A (B),
so readers should swap the two partons if the first one has a negative `pz`.

### Mother indices

Indices in `mother1` and `mother2` are 1-based row indices within the particle
block of the same event.
Initial-state partons (the first two particles) have `mother1 = mother2 = 0`.
All final-state particles have `mother1 = 1` and `mother2 = 2`.

### Color flow

Color flow information is written only when the
`leading_color_flow_output_enabled` setting is active.
When disabled, `color1 = color2 = 0` for all particles.
When enabled, the tags follow the momentum convention,
i.e. the color flow of the initial-state partons is given as incoming,
while the color flow of the final-state partons is given as outgoing.

---

## `ctevents` and `ctparticles` (NLO only)

These datasets are present only for NLO QCD calculations
using the MC@NLO matching scheme {cite}`Bothmann:2023ozs`.

### `ctevents`

Per-event counterterm data for S-events.
A 2D array of shape `(N, 9)`.

| Column | Type | Description |
|--------|------|-------------|
| `ijt` | double | Combined index (ij, t) of the Born-level QCD dipole used to define the real-emission phase space |
| `kt` | double | Index k_T for the spectator in the dipole |
| `i` | double | Emitter index at real-emission level |
| `j` | double | Emitted parton index at real-emission level |
| `k` | double | Spectator index at real-emission level |
| `z1` | double | First MC integration variable for the KP contribution |
| `z2` | double | Second MC integration variable for the KP contribution |
| `bbpsw` | double | Born-level phase-space weight dΦ_B |
| `tlpsw` | double | Single-emission phase-space weight dΦ_{+1,ijk} |

### `ctparticles`

Counterterm particle momenta.
A 2D array of shape `(N × M, 4)`.
Each row stores the four-momentum
of one particle in the combined phase-space point (Φ_B, Φ_{+1,ijk}).

| Column | Type | Description |
|--------|------|-------------|
| `px` | double | x-component of the 3-momentum in GeV |
| `py` | double | y-component of the 3-momentum in GeV |
| `pz` | double | z-component of the 3-momentum in GeV |
| `e` | double | Energy in GeV |

---

## `randomNumbers` (optional, Pepper-specific)

Phase-space random numbers used to generate each event,
stored as a 2D array of shape `(N, R)`,
where `R` equals `numRandomNumbers` in `procInfo`.
All values are uniform on [0, 1).

If helicity sampling is enabled, the last entry is the
random number used to select the helicity configuration.

This dataset is written only when `random_numbers_output_enabled = true`
in the `[events]` section of the runcard.

---

## `randomNumbersInfo` (optional, Pepper-specific)

Metadata describing the random-number layout for each process.
A 2D array of shape `(P, 3)`;
column names are stored in the `properties` attribute.

| Column | Type | Description |
|--------|------|-------------|
| `proc_id` | int | Process identifier (matches `procId` in `procInfo`) |
| `n_random_numbers` | int | Number of random numbers per event for this process |
| `n_nonzero_helicities` | int | Number of non-zero helicity configurations for this process |

This dataset is written only when `random_numbers_output_enabled = true`
in the `[events]` section of the runcard.

---

## `weights` (optional, Pepper-specific)

The Jacobian of the adaptive phase-space map ψ,
stored as a 2D array of shape `(N, 1)`.
This is the weight that transforms the uniformly distributed
random numbers in `randomNumbers` back to the undeformed
unit-hypercube measure.

This dataset is only present when `randomNumbers` is also written.
It is used by machine-learning applications
that operate directly on the raw random numbers.

---

## `generatedResult`

Total integrated cross section for the run.
A 1D array of 2 doubles;
column names are stored in the `properties` attribute.

| Column | Type | Description |
|--------|------|-------------|
| `xSection` | double | Total cross section in pb |
| `error` | double | Statistical uncertainty (standard deviation) in pb |

The total cross section can be reconstructed from the event file as
`xSection = ∑_i NOMINAL_i / trials_total`,
where `trials_total = ∑_i trials_i` sums over all stored events.
The `generatedResult` dataset contains this same quantity as computed
by the generator at the end of the run.
It is written by Pepper and, since version 2.7.0, also by Sherpa.

---

## `runStatistics` (Pepper-specific)

Summary counters accumulated over the entire run.
A 1D array of 3 longs;
column names are stored in the `properties` attribute.

| Column | Type | Description |
|--------|------|-------------|
| `trials` | long | Total number of phase-space points evaluated |
| `nonzeroAfterCuts` | long | Number of phase-space points with non-zero weight after applying cuts |
| `nonzero` | long | Number of phase-space points with non-zero weight after cuts and unweighting |
