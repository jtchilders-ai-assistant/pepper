<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
SPDX-FileCopyrightText: © 2026 Max Knobbe

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
As of the version 1.2.0 releases, breaking changes are marked
as suggested in [Common Changelog](https://common-changelog.org).


## [1.15.0] - 2026-12-03

### Added

- Add support for cross-event SIMD vectorization
  on CPU backends, enabled with the `PEPPER_SIMD_ENABLED`
  and `Kokkos_ARCH_NATIVE` (or similar) build options
  (see the "Configuring Kokkos" guide)
  ([!332](https://gitlab.com/spice-mc/pepper/-/merge_requests/332),
  [!333](https://gitlab.com/spice-mc/pepper/-/merge_requests/333),
  [!336](https://gitlab.com/spice-mc/pepper/-/merge_requests/336),
  [!337](https://gitlab.com/spice-mc/pepper/-/merge_requests/337))

- Add Sherpa's top-pair production core scale setter (`TTBar` in Sherpa),
  available as `mu2 = Sherpa_ttbar`
  ([ea365e55](https://gitlab.com/spice-mc/pepper/-/commit/ea365e55b87115e7d8d0648d79217e126fa5a9ac),
  [!349](https://gitlab.com/spice-mc/pepper/-/merge_requests/349))

- Document the `Sherpa_default_hh` scale setter
  ([14b33dfc](https://gitlab.com/spice-mc/pepper/-/commit/14b33dfc758bfd0fd0df67ddaa330c5094c91296),
  [!349](https://gitlab.com/spice-mc/pepper/-/merge_requests/349))

- Document the shipped process data in the process guide
  which processes and multiplicities come with complete process data,
  which come without color data, how missing color factors are
  calculated with FORM at first use, and where to download
  and how to extract the precomputed color data instead
  ([!353](https://gitlab.com/spice-mc/pepper/-/merge_requests/353))

- Report the progress of `fill_lheh5_buffer` at verbose level,
  with single-line live updates of the cross section
  and the number of events filled so far
  ([cfc04950](https://gitlab.com/spice-mc/pepper/-/commit/cfc049502df9ac2568f2d4d14075b6a17bae8271),
  [!349](https://gitlab.com/spice-mc/pepper/-/merge_requests/349))

### Changed

- Update the process data to version 3.0.0. Its process files for jets
  and top pairs with jets no longer map flavor channels onto base channels
  with a different matrix element, which made contributions beyond 2->2
  scattering inexact with version 2.2.1, and it fixes the color factor
  of g g -> (colorless) final states. It also adds Z b bbar, Z+6j,
  W+6j with at most four quarks, Higgs and diphoton process files,
  and the color factors that were missing for the base set.
  The six-jet processes are shipped as process files only;
  their color data are provided as separate tarballs
  in the same Zenodo record
  ([f573bf54](https://gitlab.com/spice-mc/pepper/-/commit/f573bf549fdde86e1a5f3a4af4cd62158c2ab7ed),
  [!351](https://gitlab.com/spice-mc/pepper/-/merge_requests/351))

- Generate random numbers deterministically on GPUs by default,
  such that runs are reproducible on the same type of device;
  the setting `[dev] deterministic_random_numbers_on_cuda_enabled` is renamed
  to `deterministic_random_numbers_enabled` (the old name is still accepted),
  and setting it to `false` gives slightly faster
  but non-reproducible generation on GPUs.
  The non-zero events are also kept in order when copied from the device
  ([df0ff2d6](https://gitlab.com/spice-mc/pepper/-/commit/df0ff2d6a9406a52ea450003992dfc766e839eed),
  [b1b444af](https://gitlab.com/spice-mc/pepper/-/commit/b1b444af66ad1ab5651ff6b2f99133c7481b0289),
  [!329](https://gitlab.com/spice-mc/pepper/-/merge_requests/329))

- Raise the default batch size from 1 to 8, such that SIMD speedups
  take immediate effect; this changes the random number draw,
  so runs without an explicit batch size might produce
  slightly different results
  ([d47b99c4](https://gitlab.com/spice-mc/pepper/-/commit/d47b99c4a693df6ba12d8b0be5c9670e8e1cb030),
  [!337](https://gitlab.com/spice-mc/pepper/-/merge_requests/337))

- The helicity optimization evaluates all helicity configurations at once,
  one per helicity block of a full batch, and also disables configurations
  that vanish up to rounding errors (e.g. all-plus gluons); cached helicity
  masks of older versions are no longer used
  ([3f082cdf](https://gitlab.com/spice-mc/pepper/-/commit/3f082cdfab1478284344777ae9c978e8746d7f4a),
  [!344](https://gitlab.com/spice-mc/pepper/-/merge_requests/344))

- Bump the embedded Kokkos version from 5.0.0 to 5.0.1, which fixes
  crashes on the first device allocation of HIP builds for the MI300A
  with ROCm 7
  ([3d6884b5](https://gitlab.com/spice-mc/pepper/-/commit/3d6884b556d266a604453eae9d3ea1ca9103cfeb),
  [!340](https://gitlab.com/spice-mc/pepper/-/merge_requests/340))

- Bump the LHEH5 format version to 2.7.0, which accommodates Sherpa's LHEH5
  output: the `events` data set can have further weight columns after
  `NOMINAL`, e.g. for on-the-fly variations, which can come in any order and
  must hence be located by name; `numRandomNumbers = -1` signals that the
  number of random numbers is not provided; the split into `EXTRA__MEWeight`
  and `EXTRA__PSWeight` is generator-specific; and rows that only carry the
  trials of events rejected during unweighting are described.
  The files written by Pepper itself are unchanged, apart from the version
  and the following change.
  ([680da6c3](https://gitlab.com/spice-mc/pepper/-/commit/680da6c3c5bac7150e9296a250f6939817435346),
  [!327](https://gitlab.com/spice-mc/pepper/-/merge_requests/327))

- **Breaking:** Flag weighted events with a `weightingStrategy` of -4
  instead of 1, and unweighted events with -3 instead of 3. As for `IDWTUP`
  in the Les Houches Accord, 1 promises that `unitWeight` is the maximum
  weight, which Pepper does not determine for weighted events, and positive
  values promise that all weights are positive, which can never be ruled
  out, e.g. for PDFs with negative values
  ([2a66f74b](https://gitlab.com/spice-mc/pepper/-/commit/2a66f74b7c3ade3698aa75a5dcc5ff4e2e624704),
  [!327](https://gitlab.com/spice-mc/pepper/-/merge_requests/327))

- **Breaking:** Rename `LHEH5::lhef_weight_keys` to
  `LHEH5::pepper_weight_keys` and `LHEH5::hdf5_event_keys` to
  `LHEH5::pepper_event_keys` in the public LHEH5 headers, since the weight
  columns after `NOMINAL` are generator-specific, i.e. they are not part of
  the LHEH5 standard
  ([1cc211b7](https://gitlab.com/spice-mc/pepper/-/commit/1cc211b77c629fe5ee8761fb37a3d436066e0471),
  [!327](https://gitlab.com/spice-mc/pepper/-/merge_requests/327))

- **Breaking:** Rename `LHEH5::lhef_ctparticle_keys` to
  `LHEH5::hdf5_ctevent_keys` in the public LHEH5 headers, since it returns
  the column names of the `ctevents` dataset, which have no LHEF counterpart
  ([3a41d46e](https://gitlab.com/spice-mc/pepper/-/commit/3a41d46e26e5ef903eec96e8263bc0eb46f8449f),
  [!327](https://gitlab.com/spice-mc/pepper/-/merge_requests/327))

### Fixed

- Fix the leading-color flows of mapped flavor channels, which were wrong
  or invalid e.g. for processes with more than four quarks; process files
  that map flavor channels other than by a consistent relabeling of quark
  flavors and lepton generations (or, for pure QCD, by conjugating all
  quarks) are now rejected with an error
  ([86c8c473](https://gitlab.com/spice-mc/pepper/-/commit/86c8c473c59a5926b578d557a070034139302ee9),
  [!351](https://gitlab.com/spice-mc/pepper/-/merge_requests/351))

- Select the leading-color configuration according to the helicity-summed
  weights, instead of those of the last helicity configuration only
  ([3f082cdf](https://gitlab.com/spice-mc/pepper/-/commit/3f082cdfab1478284344777ae9c978e8746d7f4a),
  [!344](https://gitlab.com/spice-mc/pepper/-/merge_requests/344))

- Fix `Pepper::Process::me2` with a fixed external current: for summed
  helicities, a fixed current on a final-state particle was ignored,
  changing the results for non-parity-symmetric processes
  (e.g. d db -> e+ e- g), and for batch sizes larger than one,
  fixed currents were not copied to the device correctly,
  which could also lead to crashes
  ([0e940e69](https://gitlab.com/spice-mc/pepper/-/commit/0e940e69917cb450200ec2b96915c020b63f1847),
  [!335](https://gitlab.com/spice-mc/pepper/-/merge_requests/335))

- Fix the `ppeemumu` and `ppeeee` process specifiers,
  which failed with a missing process file
  ([9d96b0d5](https://gitlab.com/spice-mc/pepper/-/commit/9d96b0d5ef0c08db9ca653ea4299e5e102ca62dd),
  [!354](https://gitlab.com/spice-mc/pepper/-/merge_requests/354))

- Fix a sporadic crash with LHAPDF-Kokkos for zero-weight events,
  which occurred often e.g. for pp -> ZZ + jets
  ([7ae6f8f4](https://gitlab.com/spice-mc/pepper/-/commit/7ae6f8f462d5b8a09c837ef72d200bae3d7ed0a4),
  [!355](https://gitlab.com/spice-mc/pepper/-/merge_requests/355))

- Fix the negative-PDF event count diagnostic with LHAPDF-Kokkos,
  which only reported the last batch and also counted zero-weight events
  ([526d490f](https://gitlab.com/spice-mc/pepper/-/commit/526d490ff3069ce6fca9c82e46d02b121402d7d5),
  [!355](https://gitlab.com/spice-mc/pepper/-/merge_requests/355))

- Fix generating color factors with FORM 5
  ([9987a6d1](https://gitlab.com/spice-mc/pepper/-/commit/9987a6d11f71adefcbd767386107392f617b2b58),
  [!352](https://gitlab.com/spice-mc/pepper/-/merge_requests/352))

- Print the final generation progress on the main MPI rank only,
  instead of once per rank
  ([2812a86c](https://gitlab.com/spice-mc/pepper/-/commit/2812a86c97a1c2e49cceeb9e759ea7319ff860b6))

- Fix compilation of HIP builds for the MI300A APU
  ([1f40a84a](https://gitlab.com/spice-mc/pepper/-/commit/1f40a84a537485377dd65998849242d29eb8d331),
  [!340](https://gitlab.com/spice-mc/pepper/-/merge_requests/340))

- Fix building against Kokkos 5 on macOS
  ([0e6be5ef](https://gitlab.com/spice-mc/pepper/-/commit/0e6be5efe54212f41d65d0734337708607977e8c),
  [!343](https://gitlab.com/spice-mc/pepper/-/merge_requests/343))

- Fix building the rapidfuzz dependency with GCC on Apple silicon
  ([24e4e17b](https://gitlab.com/spice-mc/pepper/-/commit/24e4e17bb987b52b58624b44f2bc3a6256262ff5),
  [!349](https://gitlab.com/spice-mc/pepper/-/merge_requests/349))

- Fence the reset kernels before stopping their timers, such that the
  timing diagnostics are correct on asynchronous backends, e.g. CUDA
  ([b5f38c3d](https://gitlab.com/spice-mc/pepper/-/commit/b5f38c3d3347c550e6a6ec301046f386e182c4ca),
  [!331](https://gitlab.com/spice-mc/pepper/-/merge_requests/331))

- Write `start = -1` for events without particles, as specified,
  instead of the largest `size_t` value
  ([01d9f40c](https://gitlab.com/spice-mc/pepper/-/commit/01d9f40c88080305899ad1be02d9d04af1260db2),
  [!327](https://gitlab.com/spice-mc/pepper/-/merge_requests/327))

- Locate the columns of phase-space point input files by name
  ([3fc9b433](https://gitlab.com/spice-mc/pepper/-/commit/3fc9b433926b1a50f0f47393ed6bfed753a165ba),
  [!327](https://gitlab.com/spice-mc/pepper/-/merge_requests/327))

- Only re-use phase-space points from files written by Pepper,
  since other generators, e.g. Sherpa, define `EXTRA__PSWeight` differently
  ([5184ad8c](https://gitlab.com/spice-mc/pepper/-/commit/5184ad8cdd20549194bc5ed36e84dc12a4b94efb),
  [!327](https://gitlab.com/spice-mc/pepper/-/merge_requests/327))

- Treat `numRandomNumbers = -1` as not provided when reading files
  ([dea2b067](https://gitlab.com/spice-mc/pepper/-/commit/dea2b06757cbd9e5cb220cefdc782ac93d27df72),
  [!327](https://gitlab.com/spice-mc/pepper/-/merge_requests/327))

- Pass on all weight columns in `pepper-h5edit`,
  and name the `ctevents` column attribute `properties`
  ([5300c8ac](https://gitlab.com/spice-mc/pepper/-/commit/5300c8ac1984683b7d986e13dc0defc94214ea0d),
  [57598a0e](https://gitlab.com/spice-mc/pepper/-/commit/57598a0e4fd8a48b4dea5d3327c226379f99fd2a),
  [!327](https://gitlab.com/spice-mc/pepper/-/merge_requests/327))

- Refuse to merge LHEH5 files with different weights in `pepper-h5edit`,
  and refuse to write LHEH5 events with the wrong number of weight columns,
  instead of silently truncating or zero-padding the weights
  ([6470def5](https://gitlab.com/spice-mc/pepper/-/commit/6470def570f19d118108a70fb49dc40b87c3cb37),
  [2758babc](https://gitlab.com/spice-mc/pepper/-/commit/2758babcbb751b8a08882357edaa1eda54069ca5),
  [!327](https://gitlab.com/spice-mc/pepper/-/merge_requests/327))

### Performance

- Store the downloaded process data archive in `external/downloads`,
  such that it is reused across build directories
  instead of being downloaded again for each of them
  ([fa719893](https://gitlab.com/spice-mc/pepper/-/commit/fa7198938c08f2f9c3b302c3c74551cc6e52b022),
  [!346](https://gitlab.com/spice-mc/pepper/-/merge_requests/346))

- Drop a full complex multiplication from the three-gluon vertex,
  speeding up event generation for processes with gluons by 5-22% on CPUs
  (depending on the vector instruction set) and 1-2% on GPUs
  ([cbd69db0](https://gitlab.com/spice-mc/pepper/-/commit/cbd69db0f5fe0d0c83bd3514049132f89ca34a28),
  [!328](https://gitlab.com/spice-mc/pepper/-/merge_requests/328))

- Fuse multiply-adds in the ggg and gggg vertices and the quark recursion
  kernels on CPUs, and complex multiply-adds on GPUs
  ([77c00415](https://gitlab.com/spice-mc/pepper/-/commit/77c00415f59cbd1e9fb55df740f519901dd7449d),
  [!338](https://gitlab.com/spice-mc/pepper/-/merge_requests/338),
  [f919bb4a](https://gitlab.com/spice-mc/pepper/-/commit/f919bb4aee7f78f180dc16e5ffd80b82cffedaa1),
  [!339](https://gitlab.com/spice-mc/pepper/-/merge_requests/339))

- Inline all device code in HIP builds with ROCm versions before 7,
  speeding up the current computation on the MI300A by up to 1.24x
  ([f249a1b9](https://gitlab.com/spice-mc/pepper/-/commit/f249a1b9748c71224474b03b859c11eacd0b1cc1),
  [!340](https://gitlab.com/spice-mc/pepper/-/merge_requests/340))

- Speed up the color sum by summing into a local variable
  (1.05-1.6x on CPUs, 1.04-1.15x on GPUs), and in SIMD builds
  dispatch it over SIMD groups (3.7-7.3x with AVX-512
  for processes with three or more jets)
  ([9fb6946a](https://gitlab.com/spice-mc/pepper/-/commit/9fb6946aa93236e1d610f3e3504f05a36a556942),
  [!341](https://gitlab.com/spice-mc/pepper/-/merge_requests/341))

- In SIMD builds, dispatch the recursion kernels over SIMD groups
  ([aef972e6](https://gitlab.com/spice-mc/pepper/-/commit/aef972e65635bee8f45ad0f853fd3f81d7c80dc7),
  [!337](https://gitlab.com/spice-mc/pepper/-/merge_requests/337)),
  skip view reference counting in the SIMD dispatch
  ([ad1fe09f](https://gitlab.com/spice-mc/pepper/-/commit/ad1fe09f3093207348a70fe1249b49be5118ac8d),
  [!342](https://gitlab.com/spice-mc/pepper/-/merge_requests/342)),
  and place the event tables cache-friendly and back them with huge pages
  ([ceb3bf11](https://gitlab.com/spice-mc/pepper/-/commit/ceb3bf110ce7cc2a0c9c81b05cb333022ce1074f),
  [5634ff78](https://gitlab.com/spice-mc/pepper/-/commit/5634ff785037cebb691c1ef2c349f023dfafd522),
  [!348](https://gitlab.com/spice-mc/pepper/-/merge_requests/348))


## [1.14.1] - 2026-10-11

### Added

- Add `[events] cache_size` setting to set the events cache size;
  this is currently only used when writing LHEH5 files
  ([!326](https://gitlab.com/spice-mc/pepper/-/merge_requests/326))

- Add topic guide on random numbers and reproducibility in the manual
  ([!325](https://gitlab.com/spice-mc/pepper/-/merge_requests/325))

### Fixed

- Fix dropping of info when shuffling LHEH5 files
  ([fb57d2a4](https://gitlab.com/spice-mc/pepper/-/commit/fb57d2a4a495d44d81f5066cb93fd9810826a982),
  [!324](https://gitlab.com/spice-mc/pepper/-/merge_requests/324))
- Use process-dependent LHEH5 shuffling length
  ([249a8fad](https://gitlab.com/spice-mc/pepper/-/commit/249a8fad40ef28790c74860936e07210610d4b27),
  [!324](https://gitlab.com/spice-mc/pepper/-/merge_requests/324))
- Fix issues with reproducibility across cache states
  ([!325](https://gitlab.com/spice-mc/pepper/-/merge_requests/325))
  - Store cache floats at full double precision
  - Distribute book-kept trials when not writing zero-weight events
    over a batch reproducibly
  - Reset the RNG after filling the cache when using `fill_lheh5_buffer`
- Remove correlation in book-kept trials distribution
  when using `fill_lheh5_buffer`
  ([!325](https://gitlab.com/spice-mc/pepper/-/merge_requests/325))

### Performance

- Use a larger event cache default when writing LHEH5 files
  ([!326](https://gitlab.com/spice-mc/pepper/-/merge_requests/326))
- Lay out the HDF5 data sets in LHEH5 files in chunks of about a MB
  ([!326](https://gitlab.com/spice-mc/pepper/-/merge_requests/326))


## [1.14.0] - 2026-09-02

### Added

- Add massive Q-V-Q vertex, adding support for Vbb and Vtt processes
  ([!312](https://gitlab.com/spice-mc/pepper/-/merge_requests/312))

- Add a `Pepper::Process` constructor overload taking a per-process
  `n_max_quark_pairs` limit, so a host application driving several jet
  multiplicities can restrict each of them separately instead of only
  run-wide via `[main] n_max_quark_pairs`; this also adds missing documentation
  for the setting
  ([!321](https://gitlab.com/spice-mc/pepper/-/merge_requests/321))

- Add process group files for definite-charge W-boson production,
  selectable via the `ppwm` and `ppwp` base specifiers
  (with up to six additional jets),
  next to the existing charge-summed `ppev` specifier
  ([!323](https://gitlab.com/spice-mc/pepper/-/merge_requests/323))

- Add a process group file for pp -> 6j,
  along with the color factor files needed for this process
  ([479c65b3](https://gitlab.com/spice-mc/pepper/-/commit/479c65b3eaf93a7331e4604cc4282c496a13143b))

- Add description attribute to the file metadata
  ([!320](https://gitlab.com/spice-mc/pepper/-/merge_requests/320))

### Fixed

- Refer to the photon as "A" and parse particle names case-insensitively
  ([1be71bbd](https://gitlab.com/spice-mc/pepper/-/commit/1be71bbdb1dbb3b5014a8fd3b973061b2096fe0f))

### Changed

- **Breaking:** Revert the 2.3.0 LHEH5 change and count all particles,
  incoming and outgoing, in `npLO` again, bumping the format version to 2.6.0.
  This restores agreement with Sherpa's LHEH5 writer
  and with Pepper's own `Event_reader`. Counting all particles is however
  inconsistent with the definition in arXiv:2309.13154, so that's a trade-off.
  However, ultimately we deemed it more important to be consistent
  with actual implementations.
  ([!319](https://gitlab.com/spice-mc/pepper/-/merge_requests/319))


## [1.13.1] - 2026-09-02

### Added

- The `init` data set now carries `generatorName`, `generatorVersion` and
  `phasespaceGenerator` attributes, in the spirit of the `<generator>` tag
  of the LHEF v3 specification, so that an event file states which program
  produced it and how its phase-space points were sampled.
  ([5f1a22bd](https://gitlab.com/spice-mc/pepper/-/commit/5f1a22bdbe92630bb037315620d46ffc2d91c6dc),
  [!311](https://gitlab.com/spice-mc/pepper/-/merge_requests/311))

### Fixed

- Fix a race condition by indexing particles per helicity block,
  instead of per active helicity configuration
  ([c5a786b3](https://gitlab.com/spice-mc/pepper/-/commit/c5a786b3b136a28b37e6b0e85f0a5cf12e69e1ba))

- Fix a crash when running Pepper as a backend via the API on the GPU
  ([c2d50892](https://gitlab.com/spice-mc/pepper/-/commit/c2d50892c751c78898b0fc651d607008bde00a85))

- Fix missing Chili outlier filtering when reading in events
  ([!311](https://gitlab.com/spice-mc/pepper/-/merge_requests/311))

- Fix bug in the application of cuts for W boson resonances
  ([d9e0dde5](https://gitlab.com/spice-mc/pepper/-/commit/d9e0dde519eed456c4c9db210649402d1d3600dc))

- Fix V pT enhancement, replacing MT2 -> PT2
  ([cd784004](https://gitlab.com/spice-mc/pepper/-/commit/cd784004ab1438ad08e4892e2bccf3013c0784bb))

- Improve lookup of color files, by also considering equivalent flavor labelings
  ([cdb29905](https://gitlab.com/spice-mc/pepper/-/commit/cdb29905901bf117a62ecc8994465feecc2dab6d))

- Fix handling of dead di-boson phase-space points;
  before they were still processed (reducing performance),
  and they were wrongly added to the number of nonzero points
  ([052c3edc](https://gitlab.com/spice-mc/pepper/-/commit/052c3edc40def9126abbe862c6f7b4e772bbd4ee))

### Performance

- Fix the upper mass bound in the resonance phase-space sampling;
  this did not bias cross sections,
  but it did reduce phase-space sampling efficiency by a small fraction
  ([0ab5c95f](https://gitlab.com/spice-mc/pepper/-/commit/0ab5c95fb1f93fcda123ee2d86471524d4289484))


## [1.13.0] - 2026-08-08

### Added

- Add ZZ production with leptonic decays (both same and different flavors)
  ([!297](https://gitlab.com/spice-mc/pepper/-/merge_requests/297))

- Add convergence-based stopping criterion for phase-space optimization
  ([e3ad5d05](https://gitlab.com/spice-mc/pepper/-/commit/e3ad5d05de7af2fbdde57a91683e7693360605f5),
  [!304](https://gitlab.com/spice-mc/pepper/-/merge_requests/304))

- Add live per-batch progress output during phase-space optimization steps
  ([a81c2df8](https://gitlab.com/spice-mc/pepper/-/commit/a81c2df8bc0262ee22c23ff62ae1a85dd45188e4),
  [!306](https://gitlab.com/spice-mc/pepper/-/merge_requests/306))

- Document phase-space options and reading phase-space points from an HDF5 file
  ([8838f5ab](https://gitlab.com/spice-mc/pepper/-/commit/8838f5ab25381b7049bc9d9eea1be8a852e9e470),
  [!308](https://gitlab.com/spice-mc/pepper/-/merge_requests/308))

- Add diagnostic output if there might be problems
  when reading phase-space points from an HDF5 file
  ([d15b95fc](https://gitlab.com/spice-mc/pepper/-/commit/d15b95fcd545a6453dbee36b64ee330beba48912),
  [!308](https://gitlab.com/spice-mc/pepper/-/merge_requests/308))

- Add LHEF v3 keywords to LHEH5 format documentation
  ([0a37d8fa](https://gitlab.com/spice-mc/pepper/-/commit/0a37d8fac25b3e4209dff8a324ee634a4daa3fc5),
   [!300](https://gitlab.com/spice-mc/pepper/-/merge_requests/300))

- Make number of checked phase-space points in unit tests configurable
  ([e3cec607](https://gitlab.com/spice-mc/pepper/-/commit/e3cec6078ef886b8769c1371456a9e378c84aeed))

### Changed

- Reproduce original random-number sequence when reading phase-space points
  to allow for an exact reproduction of the original run generating the points
  ([015a6cc3](https://gitlab.com/spice-mc/pepper/-/commit/015a6cc33d44fc62054281e52649321ee8eb8dac),
  [!308](https://gitlab.com/spice-mc/pepper/-/merge_requests/308))

- Always record number of random numbers per event
  ([0b5459f8](https://gitlab.com/spice-mc/pepper/-/commit/0b5459f8136a6630f28579c4fb21844f6cf6922d),
  [!308](https://gitlab.com/spice-mc/pepper/-/merge_requests/308))

- Read cache also for non-optimizable PS generators
  ([4eed03a5](https://gitlab.com/spice-mc/pepper/-/commit/4eed03a5aa4a29a59fcf1a31329b0cf56afb7716),
  [!308](https://gitlab.com/spice-mc/pepper/-/merge_requests/308))

- Use American spelling in Pepper's output
  ([!309](https://gitlab.com/spice-mc/pepper/-/merge_requests/309))

- Include original process ID in color factor reading log message
  ([731931bf](https://gitlab.com/spice-mc/pepper/-/commit/731931bf3ce4514d49638da52dedd7b2cca28f57),
  [!297](https://gitlab.com/spice-mc/pepper/-/merge_requests/297))

### Performance

- Share color factor files between flavor-relabeled processes
  ([f0fab251](https://gitlab.com/spice-mc/pepper/-/commit/f0fab251e891db1e63ae548be9f1f8109ac57d78),
  [!297](https://gitlab.com/spice-mc/pepper/-/merge_requests/297))

- Partition tests into levels and parallelize expensive unit tests
  ([769798bf](https://gitlab.com/spice-mc/pepper/-/commit/769798bf1ac0cbe16ac27dbd6eacae2ceded8b99),
  [!297](https://gitlab.com/spice-mc/pepper/-/merge_requests/297))


## [1.12.3] - 2026-08-08

### Fixed

- Fix/complete phase-space section of the defaults runcard
  ([b0cbd8bb](https://gitlab.com/spice-mc/pepper/-/commit/b0cbd8bb95de437bba1795fe83fbac1801bcbccf))

- Guard event reader against missing `numRandomNumbers` field
  in the process information
  ([c4d97705](https://gitlab.com/spice-mc/pepper/-/commit/c4d9770505547593f5d49e35aa57b707a67410df))

- Do not (again) shuffle the z direction of externally provided momenta
  ([8fe0f0d5](https://gitlab.com/spice-mc/pepper/-/commit/8fe0f0d5a2faaf4747b13e804faf48a7c97ede00))

- Set momentum fractions when reading phase-space points
  ([8f390994](https://gitlab.com/spice-mc/pepper/-/commit/8f390994ffaf09f0aa2811f5d33649348f0f701f))

- Fix out-of-bounds column access in phase-space reader
  ([0a9d2602](https://gitlab.com/spice-mc/pepper/-/commit/0a9d2602991e08b586f4ba349ee367810c0b7696))

- Fix compilation of the host-only RNG path
  ([c3040bb2](https://gitlab.com/spice-mc/pepper/-/commit/c3040bb2b865089c7a1d922974adea0273f4d798))


## [1.12.2] - 2026-07-25

### Fixed

- Fix --fixed-helicities CLI flag writing to the wrong section
  ([749646db](https://gitlab.com/spice-mc/pepper/-/commit/749646db86f791c727c72f68f572444fdae9dc1f))

- Fix process string parsing for long inputs
  ([90345bfd](https://gitlab.com/spice-mc/pepper/-/commit/90345bfd1fbaf7eb6aec75606a703c1742ddbc75))

- Fix falsy path and helicity values failing to parse
  ([0f5c8992](https://gitlab.com/spice-mc/pepper/-/commit/0f5c8992ead1af133f9eafb143a8c21bcc0fe841))

- Fix parsing `no*` as "no diagnostics"
  ([1e61f2ba](https://gitlab.com/spice-mc/pepper/-/commit/1e61f2ba2f814a3a88a84642a3b195f33904016d))


## [1.12.1] - 2026-07-19

### Added

- Add LHEF keyword column to LHEH5 format documentation
  [!300](https://gitlab.com/spice-mc/pepper/-/merge_requests/300))

### Fixed

- Fix LHE status codes of incoming particles in HDF5 output
  ([5939a4d1](https://gitlab.com/spice-mc/pepper/-/commit/5939a4d1992123a8c995b381bbf1b572c9180bf8),
  [!300](https://gitlab.com/spice-mc/pepper/-/merge_requests/300))

- Drop native flag from CI builds to fix occasional SIGILL
  ([d0c346b7](https://gitlab.com/spice-mc/pepper/-/commit/d0c346b702e2b4f4e24f573c20965cbc59aa631a),
  [!300](https://gitlab.com/spice-mc/pepper/-/merge_requests/300))

### Performance

- Update process selection weights after each optimization iteration
  ([!301](https://gitlab.com/spice-mc/pepper/-/merge_requests/301))


## [1.12.0] - 2026-07-06

### Added

- Add new phase-space biaser for W bosons
  ([!296](https://gitlab.com/spice-mc/pepper/-/merge_requests/296))

- Handle interruptions gracefully
  ([!282](https://gitlab.com/spice-mc/pepper/-/merge_requests/282))

- Add public API features
  ([!293](https://gitlab.com/spice-mc/pepper/-/merge_requests/293),
  [!291](https://gitlab.com/spice-mc/pepper/-/merge_requests/291))
  - Add API settings to write-out of resolved runcard
  - Write resolved runcard per API Process
  - Add API to set the helicity treatment
  - Add API to get the process ID
  - Add API to set the jet separation cut dR
  - Add API to set the scale setter
  - Add API to set particle masses and widths
  - Add API to set the electroweak scheme and parameters
  - Add API to set PDFs
  - Print Kokkos configuration when running via the API
  - Add API to set the verbosity
  - Add API to set the lepton-pair mass window
  - Add API `fill_lheh5_buffer` to fill an in-memory LHEH5 event buffer
  - Add "[Pepper]" prefix for output when running via the API

- Add Sherpa's default hadron-hadron collision core scale setter
  ([fbeadbd8](https://gitlab.com/spice-mc/pepper/-/commit/fbeadbd8cea836a562ced8233c1f8abda9886613),
  [!293](https://gitlab.com/spice-mc/pepper/-/merge_requests/293))

- Add `init_only` option,
  and write out resolved runcard immediately after initialization is done
  ([!293](https://gitlab.com/spice-mc/pepper/-/merge_requests/293))

- Print additional information
  ([!293](https://gitlab.com/spice-mc/pepper/-/merge_requests/293))
  - Seed offset(s)
  - Information on the strong coupling
  - The Scale-setter choice
  - A "Set particle data" header line
    to contextualize the following output on individual settings
  - Add verbose output for the lepton-pair mass window
    ([cc372a0c](https://gitlab.com/spice-mc/pepper/-/commit/cc372a0c193e04571d0868a92db323323b44f132),
    [!291](https://gitlab.com/spice-mc/pepper/-/merge_requests/291))

- Add guide for configuring Pepper without internet connectivity
  ([!288](https://gitlab.com/spice-mc/pepper/-/merge_requests/288))

- Add LHEH5 reference to manual
  ([!295](https://gitlab.com/spice-mc/pepper/-/merge_requests/295))

- Allow overriding the temporary directory
  via a new environment variable `PEPPER_TMPDIR`
  ([!294](https://gitlab.com/spice-mc/pepper/-/merge_requests/294))

### Fixed

- Fix reading particle properties
  ([e64bf75a](https://gitlab.com/spice-mc/pepper/-/commit/e64bf75a44c475d137338df011ca7108dc2f3251),
  [!293](https://gitlab.com/spice-mc/pepper/-/merge_requests/293))

- Fix path handling in multi-process runs
  ([fda76a52](https://gitlab.com/spice-mc/pepper/-/commit/fda76a52f01e7b00a0a6e8b55aaa4d710a6ba035),
  [!293](https://gitlab.com/spice-mc/pepper/-/merge_requests/293))

- Fix typo in output describing the `G_mu` scheme
  ([2c2715ca](https://gitlab.com/spice-mc/pepper/-/commit/2c2715ca3568d358305be9e8ee523cb3056ce579),
  [!293](https://gitlab.com/spice-mc/pepper/-/merge_requests/293))

- Add missing `e_cms`/process print-out in API
  ([da9d7465](https://gitlab.com/spice-mc/pepper/-/commit/da9d7465e3c2c72297b47a971c7841f514b11a22),
  [!293](https://gitlab.com/spice-mc/pepper/-/merge_requests/293))

- Add missing "weights" dataset in datasets list
  ([1cc21a0d](https://gitlab.com/spice-mc/pepper/-/commit/1cc21a0d230a6ae70add1bcf68b9f9120046f93d),
  [!295](https://gitlab.com/spice-mc/pepper/-/merge_requests/295))

- Wrap t-channel in namespace to avoid clashes
  ([4cc35494](https://gitlab.com/spice-mc/pepper/-/commit/4cc35494ca86136990a18a7d5388632b771893f0),
  [!291](https://gitlab.com/spice-mc/pepper/-/merge_requests/291))

- Allow to initialize the API with `argc = 0`
  ([ed3b9605](https://gitlab.com/spice-mc/pepper/-/commit/ed3b960512dfe41534e95b1a0eae33d30cfc6f46),
  [!291](https://gitlab.com/spice-mc/pepper/-/merge_requests/291))

- Fix issues with linking against pepperlib
  ([5160ab63](https://gitlab.com/spice-mc/pepper/-/commit/5160ab63eec135b39d40827ec359c60ef313b2c1),
  [!290](https://gitlab.com/spice-mc/pepper/-/merge_requests/290))

- Fix typo `hpcc` -> `hipcc` in documentation
  ([!289](https://gitlab.com/spice-mc/pepper/-/merge_requests/289))

- Resolve error when running with mpiexec and `--color`
  ([bf8b0342](https://gitlab.com/spice-mc/pepper/-/commit/bf8b0342db292d972cb86a6ebc0413673d9475fd),
  [!287](https://gitlab.com/spice-mc/pepper/-/merge_requests/287))

- `pepper-h5edit`: add missing `clear()` for shuffling mode
  ([!286](https://gitlab.com/spice-mc/pepper/-/merge_requests/286))

- Add missing CMake test labels if the process data download is skipped
  ([!283](https://gitlab.com/spice-mc/pepper/-/merge_requests/283))

- Fix python bindings example if `n_batches = 0`
  ([e17b250d](https://gitlab.com/spice-mc/pepper/-/commit/e17b250db13d9fe9a2c88d2dff5c40a768836e40),
  [!282](https://gitlab.com/spice-mc/pepper/-/merge_requests/282))

### Changed

- **Breaking:** Fix `npLO` output to not include IS particles
  ([5b0f4704](https://gitlab.com/spice-mc/pepper/-/commit/5b0f4704caf2040328029407b056d174cba85617),
  [!295](https://gitlab.com/spice-mc/pepper/-/merge_requests/295))

- **Breaking:** Add seed offsets when using multiple API processes
  ([a7d6ab28](https://gitlab.com/spice-mc/pepper/-/commit/a7d6ab2849e8a3018ef7237439961912c16cf701),
  [!293](https://gitlab.com/spice-mc/pepper/-/merge_requests/293))

- **Breaking:** Change public API default to using cached results
  ([ffe8b9a3](https://gitlab.com/spice-mc/pepper/-/commit/ffe8b9a3399b21a9933c728492479e31a7839428),
  [!293](https://gitlab.com/spice-mc/pepper/-/merge_requests/293))

- **Breaking:** Use dynamic `alpha_s` as a default also for the public API
  ([438d16d6](https://gitlab.com/spice-mc/pepper/-/commit/438d16d6d0023389f53eb9beb56e76bba633be8f),
  [!293](https://gitlab.com/spice-mc/pepper/-/merge_requests/293))

- Make generated FORM scripts report progress instead of flooding the log
  ([5ded7756](https://gitlab.com/spice-mc/pepper/-/commit/5ded7756c503f47df7aa860345b4e2b5a95ff244),
  [!294](https://gitlab.com/spice-mc/pepper/-/merge_requests/294))

### Removed

- Remove public API that was never implemented: `void set_fixed_current(...)`
  ([c7447926](https://gitlab.com/spice-mc/pepper/-/commit/c7447926c0b047eed542b56fa2e5fd2fbf0996df),
  [!291](https://gitlab.com/spice-mc/pepper/-/merge_requests/291))

### Performance

- Fix Breit-Wigner channel in the t-channel kernel
  ([c9298344](https://gitlab.com/spice-mc/pepper/-/commit/c9298344e209bd8401a8a2d6b6266be0e43543ef),
  [!296](https://gitlab.com/spice-mc/pepper/-/merge_requests/296))


## [1.11.1] - 2026-05-14

### Fixed

- Fix bug when using Pepper as a library in Sherpa which was caused
  by free unscoped function with the same name
  ([785597a5](https://gitlab.com/spice-mc/pepper/-/commit/785597a5d29a3b7cad73be1bb892d95bab3bd962))

- Fix crash when initializing Pepper as a library
  without passing command line arguments
  ([745e4814](https://gitlab.com/spice-mc/pepper/-/commit/745e4814cc4fb28a153f9c64f1218a88a294aad0))

- Fix issues with linking against pepperlib
  ([54563a20](https://gitlab.com/spice-mc/pepper/-/commit/54563a20727c9c42dba6d6e8cbe5f8a22551f28d))

- Fix typo hpcc -> hipcc in the documentation
  ([111b8e8b](https://gitlab.com/spice-mc/pepper/-/commit/111b8e8b6a82f6f6d56080fe98b5af7eecea1777))

- Fix a bug when parsing arguments with specific choices
  ([f5ffb4af](https://gitlab.com/spice-mc/pepper/-/commit/f5ffb4afbf8b5be5184f509fd401c1a434a5d528))

- `pepper-h5edit`: add missing clean-up when using the shuffling mode
  ([3749aee6](https://gitlab.com/spice-mc/pepper/-/commit/3749aee6c606f14d85d2407553012664e16d0685))

- Add missing CMake test labels
  ([58b1b534](https://gitlab.com/spice-mc/pepper/-/commit/58b1b534ec0bbb2d11c2cdd971919773edda0ee2))

- Fix python bindings example when using `n_batches = 0`
  ([c1c804ad](https://gitlab.com/spice-mc/pepper/-/commit/c1c804ad3f9260f49dc0a4c7407c39d69db39637))


## [1.11.0] - 2026-02-21

### Added

- Write process information to the cache
  ([103da459](https://gitlab.com/spice-mc/pepper/-/commit/103da459b415a3b0914e790f580199eeea19606f),
  [!278](https://gitlab.com/spice-mc/pepper/-/merge_requests/278))

- Add cache merging script
  ([7178f7b8](https://gitlab.com/spice-mc/pepper/-/commit/7178f7b811e9271ed6197dc7e5f889bb1891207d),
  [!278](https://gitlab.com/spice-mc/pepper/-/merge_requests/278))

- Enable random number output for non-zero event output
  ([05eff372](https://gitlab.com/spice-mc/pepper/-/commit/05eff3724a4f002865ab5590770ee994fa7c9d3d),
  [!277](https://gitlab.com/spice-mc/pepper/-/merge_requests/277))

- Add VEGAS Jacobian output to the HDF5 writer
  ([21ede63e](https://gitlab.com/spice-mc/pepper/-/commit/21ede63edfd7d6c46341436bb579729d9afcccc2),
  [!275](https://gitlab.com/spice-mc/pepper/-/merge_requests/275))

### Fixed

- Bump example's LHEH5 version 2.0.0 -> 2.2.0
  ([d7d7c4ad](https://gitlab.com/spice-mc/pepper/-/commit/d7d7c4add25da9e85b2ab92ba1e00075b57f425f),
  [!275](https://gitlab.com/spice-mc/pepper/-/merge_requests/275))

- Bump event reader LHEH5 version 2.0.0 -> 2.2.0
  ([fc30743c](https://gitlab.com/spice-mc/pepper/-/commit/fc30743cd9743aa3bce5ddd6f1727e19b730eb01),
  [!275](https://gitlab.com/spice-mc/pepper/-/merge_requests/275))

- Fix crash in event reader's `procInfo` dataset processing
  ([c743c0e6](https://gitlab.com/spice-mc/pepper/-/commit/c743c0e62131bc4dc1df50c52b87789a7951ee48),
  [!275](https://gitlab.com/spice-mc/pepper/-/merge_requests/275))

### Changed

- **Breaking:** Change top mass default to Sherpa v3.0.x default
  ([5eb86192](https://gitlab.com/spice-mc/pepper/-/commit/5eb86192e72696fcbb6c93766fd23708c3c958fe),
  [!271](https://gitlab.com/spice-mc/pepper/-/merge_requests/271))

- **Breaking:** Adopt LHEH5 standard for phase-space files
  ([14618924](https://gitlab.com/spice-mc/pepper/-/commit/14618924b219194c5b9273a8c5c20a1a2450a14d),
  [!275](https://gitlab.com/spice-mc/pepper/-/merge_requests/275))

- **Breaking:** Move `fixed_alpha_s` `[main]` -> `[model]`
  ([3a0430a8](https://gitlab.com/spice-mc/pepper/-/commit/3a0430a878655d471c5f7051cad5144adf1b6c1d),
  [!271](https://gitlab.com/spice-mc/pepper/-/merge_requests/271))

- **Breaking:** Replace `[vegas].n_bins_start` and `n_bins_max` -> `n_bins`
  ([845baae7](https://gitlab.com/spice-mc/pepper/-/commit/845baae7ecdfbf64202ca0ccd211196e785f4ebf),
  [!270](https://gitlab.com/spice-mc/pepper/-/merge_requests/270))

### Removed

- **Breaking:** Remove external Chili library support
  ([eefd66d7](https://gitlab.com/spice-mc/pepper/-/commit/eefd66d7c513847b6fe4704da3b334a8b0e15f19),
  [!270](https://gitlab.com/spice-mc/pepper/-/merge_requests/270))

### Performance

- Only copy required nonzero event data components
  ([bbde5a95](https://gitlab.com/spice-mc/pepper/-/commit/bbde5a952795452b3f616d1720be062555d366dc),
  [!277](https://gitlab.com/spice-mc/pepper/-/merge_requests/277))


## [1.10.2] - 2026-02-21

### Fixed

- Fix h5show when "particles" dataset is absent
  ([3245cd6d](https://gitlab.com/spice-mc/pepper/-/commit/3245cd6d4abcf5fdff4e709dee7b1c00fe3707a4),
  [!275](https://gitlab.com/spice-mc/pepper/-/merge_requests/275))


## [1.10.1] - 2026-01-27

### Fixed

- Fix `CMAKE_INSTALL_PREFIX` usage in README.md
  ([61e0a955](https://gitlab.com/spice-mc/pepper/-/commit/61e0a955394b0b2610b3c711fa8eed3014590dce),
  [!274](https://gitlab.com/spice-mc/pepper/-/merge_requests/274))

- Make integer input parsing more consistent
  ([1a301ff2](https://gitlab.com/spice-mc/pepper/-/commit/1a301ff2b97696c13872365341aeb0c40cafca2a),
  [!269](https://gitlab.com/spice-mc/pepper/-/merge_requests/269))

- Fix display issue in CMake configuration summary
  ([11e0599b](https://gitlab.com/spice-mc/pepper/-/commit/11e0599b8b130efa9d72a40b63c09e6decf913d4),
  [!268](https://gitlab.com/spice-mc/pepper/-/merge_requests/268))


## [1.10.0] - 2026-01-06

### Added

- Add list of CI tested systems to manual
  ([7c84513c](https://gitlab.com/spice-mc/pepper/-/commit/7c84513ce2fb1f545635985b8a4925aa4d3b9260))

- Report the build target system and architecture
  ([c79c982f](https://gitlab.com/spice-mc/pepper/-/commit/c79c982f9a9b64b56db9390c34ce6cb7e6e34127))

- Add compatibility with Kokkos 5.0.0 or later,
  expanding the list of available backends (and removing a few very old ones)
  ([9709094e](https://gitlab.com/spice-mc/pepper/-/commit/9709094eea15a31cbcd3f70c704dc1cbdec20127),
  [!265](https://gitlab.com/spice-mc/pepper/-/merge_requests/265))

### Fixed

- Fix PIC entry in the configuration summary table
  ([13d03cea](https://gitlab.com/spice-mc/pepper/-/commit/13d03ceae62cfa886c940df1e2a273c82aeea4b8))

- Update CMake and compiler requirements in manual
  ([e2494162](https://gitlab.com/spice-mc/pepper/-/commit/e2494162105034d33424b579c501d76a55d1d51b))

- Fix `enhance_function` option names `Htp2` -> `Ht2`
  (the old wrong form still works and a warning is printed
  to alert the user that actually `Ht2` is calculated)
  ([45702e16](https://gitlab.com/spice-mc/pepper/-/commit/45702e16121f8550705aab9e59c3d4ec56ef4a27),
  [!266](https://gitlab.com/spice-mc/pepper/-/merge_requests/266))

- Fix ABI issues by using proper LHAPDF API
  ([5e1db0ba](https://gitlab.com/spice-mc/pepper/-/commit/5e1db0ba9861017ada9a7e2d3e849e38fb649ada),
  [!265](https://gitlab.com/spice-mc/pepper/-/merge_requests/265))

### Changed

- Add sections to the build summary table
  ([a3f581a8](https://gitlab.com/spice-mc/pepper/-/commit/a3f581a8eef266ea935ef1d3ecd6421bf731f6e7))

- Bump CMake minimum version 3.19 -> 3.22
  (to simplify compatibiliy with Kokkos 5.0)
  ([d6f8b07f](https://gitlab.com/spice-mc/pepper/-/commit/d6f8b07f6887d646e5906370a3d007f4e9bcc1c1),
  [!265](https://gitlab.com/spice-mc/pepper/-/merge_requests/265))

- Remove citation header from the citation file
  ([c305d07a](https://gitlab.com/spice-mc/pepper/-/commit/c305d07a986d5ef01f68eeecf5ba4c0c196ea533))


## [1.9.2] - 2025-12-25

### Added

- Add `pp_eej.ini` example
  ([59541587](https://gitlab.com/spice-mc/pepper/-/commit/59541587009890bb02703d0e5500ad1d00fe9bff))

### Fixed

- Update "Running for the first time" tutorial
  ([9e3cab1d](https://gitlab.com/spice-mc/pepper/-/commit/9e3cab1d3ec36be0ca689d6225d66b993638b3d4),
  [#66](https://gitlab.com/spice-mc/pepper/-/issues/66))

- Fix default for collision energy 14 -> 13.6 TeV
  ([51e28961](https://gitlab.com/spice-mc/pepper/-/commit/51e28961dce67594de8e17732eb5be3ba5c36bda))

- Print error and exit if failing to read helicity mask cache file
  ([2291f398](https://gitlab.com/spice-mc/pepper/-/commit/2291f3988bdab7e46bcb3d7a899560c7a0c60b02),
  [#91](https://gitlab.com/spice-mc/pepper/-/issues/91))


## [1.9.1] - 2025-12-15

### Fixed

- Print error and exit when failing to read caches
  ([0eea9f70](https://gitlab.com/spice-mc/pepper/-/commit/0eea9f70f5605cc2c6f88d046f5bf657b6416978),
  [#86](https://gitlab.com/spice-mc/pepper/-/issues/86))

- Use colored ERROR label for exceptions
  ([b510d9cc](https://gitlab.com/spice-mc/pepper/-/commit/b510d9cc99350771266c15ccffbbe8724c088f00))

### Changed

- Bump embedded Kokkos version 4.5.01 -> 4.7.02
  ([af6a2357](https://gitlab.com/spice-mc/pepper/-/commit/af6a23575d900f4a7df3dffdd7789efdface8903),
  [#87](https://gitlab.com/spice-mc/pepper/-/issues/87))
  

### Performance

- Introduce upper limit to cache size in LHEH5 writer
  ([a3293fca](https://gitlab.com/spice-mc/pepper/-/commit/a3293fcac1fb3d2ec2d217ef103bd38f304f0347),
  [!262](https://gitlab.com/spice-mc/pepper/-/merge_requests/262))


## [1.9.0] - 2025-12-06

### Added

- Add support for neutrino pair production via Z -> vv
  ([b82445d1](https://gitlab.com/spice-mc/pepper/-/commit/b82445d1c33eabcc88a6575759722c2681b130d4),
  [!257](https://gitlab.com/spice-mc/pepper/-/merge_requests/257))

- Add lepton-pair transverse momentum cut setting
  ([580b3e81](https://gitlab.com/spice-mc/pepper/-/commit/580b3e81959935322fe5b48fc5cd62fe70cd233b),
  [!259](https://gitlab.com/spice-mc/pepper/-/merge_requests/259))

- Add Pyper API to get and set the flavor group process
  ([!244](https://gitlab.com/spice-mc/pepper/-/merge_requests/244))

- Add phase-space cut setters to the C++ API
  ([9fc1029c](https://gitlab.com/spice-mc/pepper/-/commit/9fc1029c538fc28b2e70a88a775b6bbd5d3209c7),
  [!258](https://gitlab.com/spice-mc/pepper/-/merge_requests/258))

- Extend and update processes guide in the manual
  ([1ec274be](https://gitlab.com/spice-mc/pepper/-/commit/1ec274be2e6e3cc1121e757395ded429f0d4a736))

### Fixed

- Handle CTRL-C when running within Pyper
  ([06efd290](https://gitlab.com/spice-mc/pepper/-/commit/06efd290f1b972e73461318e812ec2b1a80e768b),
  ([bdb917b5](https://gitlab.com/spice-mc/pepper/-/commit/bdb917b57dfb1c4186a2c68259521e014d699dde))

- Update getting-started guides, improve LHAPDF installation instructions
  ([3b4a4e5b](https://gitlab.com/spice-mc/pepper/-/commit/3b4a4e5be303265f218b58614fb617b1340dea11),
  ([97203e18](https://gitlab.com/spice-mc/pepper/-/commit/97203e18f6b2d7a806e457a96292c85fa71ed969),
  [!251](https://gitlab.com/spice-mc/pepper/-/merge_requests/251))

- Add missing reset of the ME2 Update timer
  ([acc30381](https://gitlab.com/spice-mc/pepper/-/commit/acc3038136213b58aae3690fb4431a3d3fffe677))

- Remove verbose output in the Pyper example which can cause a crash
  ([1948c6e7](https://gitlab.com/spice-mc/pepper/-/commit/1948c6e74f7ca4e3904fb5e0385b3ef0389b7c1a))

### Changed

- Change default collision energy from 14 TeV to 13.6 TeV
  ([69dd9e1c](https://gitlab.com/spice-mc/pepper/-/commit/69dd9e1cafa39715d3d0165896c112790ffce2b8))

- Change default cuts `pT_min` from 30 GeV to 20 GeV, and `y_max` from 5.0 to infinity
  ([a1ce23b9](https://gitlab.com/spice-mc/pepper/-/commit/a1ce23b99544c8485a9d83a8ec126a6a8fba9465),
  [!258](https://gitlab.com/spice-mc/pepper/-/merge_requests/258))

- Improve CMake configuration summary table
  ([400f0b13](https://gitlab.com/spice-mc/pepper/-/commit/400f0b13e27eb62fb95f22c9eb2081f9e2b4938a))

- Rename library output name from `pepperlib` to `pepper`
  ([0b45423e](https://gitlab.com/spice-mc/pepper/-/commit/0b45423ea2e3bd96cc0ffef25e46bf74e4aba5f4))


## [1.8.3] - 2025-12-06

### Fixed

- Fix shared library builds on Linux
  ([476c151e](https://gitlab.com/spice-mc/pepper/-/commit/476c151e5b54c5898117061e8bac435ae1a14333))

- Fix `RPATH` handling on Linux
  ([!261](https://gitlab.com/spice-mc/pepper/-/merge_requests/261))

- Update process data to add missing color factors
  ([!260](https://gitlab.com/spice-mc/pepper/-/merge_requests/260))


## [1.8.2] 2025-11-28

### Fixed

- Remove `optimize()` from python bindings to fix a crash when writing to HDF5,
  but not first reading in cached results from a previous run
  ([!256](https://gitlab.com/spice-mc/pepper/-/merge_requests/256))


## [1.8.1] - 2025-11-26

### Fixed

- Fix error and early exit when using `--device-id`
  ([!253](https://gitlab.com/spice-mc/pepper/-/merge_requests/253))


## [1.8.0] - 2025-11-23

### Added

- Add support for full hadronic W+jets production
  ([!246](https://gitlab.com/spice-mc/pepper/-/merge_requests/246))

- Add CPack support for source packages creation
  ([535b646d](https://gitlab.com/spice-mc/pepper/-/commit/535b646dd30d4fd9332ac10e65748ed787ba4d51))

- Add `PEPPER_STANDALONE_SOURCE_PACKAGE_ENABLED`, which can be used
  to modify the `package-source` target to include all external dependencies
  for use on hosts without internet connection
  ([c0bc6875](https://gitlab.com/spice-mc/pepper/-/commit/c0bc6875ce46457908073bef1aac8ad1607dc3f7),
  [!245](https://gitlab.com/spice-mc/pepper/-/merge_requests/245))

- Allow to use k, M, and B after `n_nonzero_min` to multiply preceding number
  by a thousand, million, or billion, respectively
  ([!248](https://gitlab.com/spice-mc/pepper/-/merge_requests/248))

- Add explicit `BUILD_SHARED_LIBS` option and support for shared library builds
  ([c6db12af](https://gitlab.com/spice-mc/pepper/-/commit/c6db12af609e4b4d80f0c9b805998302ef8d02f8),
  [4bb92375](https://gitlab.com/spice-mc/pepper/-/commit/4bb923759c0f43e2c1c6d1347b954480baaabf2d))

### Fixed

- Fallback to local temporary directory if the system one is not writable
  ([!247](https://gitlab.com/spice-mc/pepper/-/merge_requests/247))

- Fix inconsistent build paths in manual
  ([df02fc0f](https://gitlab.com/spice-mc/pepper/-/commit/df02fc0f9674184f0da2ba839af929810981a8e8))

- Ensure event generation progress updates don't overwrite events
  written to the terminal
  ([1f6c4868](https://gitlab.com/spice-mc/pepper/-/commit/1f6c486880c3abede8c1a4b579d1d31171a15f6d))

- Fix crash when color factors are not available
  ([e21d41f3](https://gitlab.com/spice-mc/pepper/-/commit/e21d41f32b8f4f392ea4a0c45483e9161927dabd))

- Install embedded Kokkos to a private location
  ([d80f9a7b](https://gitlab.com/spice-mc/pepper/-/commit/d80f9a7b32d1b4557734df941ae078de1a4a9ac5))

- Update installation instructions in the README
  ([!243](https://gitlab.com/spice-mc/pepper/-/merge_requests/243))

- Download tarballs instead of cloning git repositories
  for external dependencies during the configure step.
  This reduces the required data transfer and storage significantly
  ([!245](https://gitlab.com/spice-mc/pepper/-/merge_requests/245))

### Changed

- Use proper installation paths of data and citation files
  ([380c16bb](https://gitlab.com/spice-mc/pepper/-/commit/380c16bb0dddcfda463a518a8fcdd0b8246dfdf4))


## [1.7.0] - 2025-11-10

### Added

- Add support for W+jets production (partonic channels only so far)
  ([6eb2cddb](https://gitlab.com/spice-mc/pepper/-/commit/6eb2cddb90fee06bae7e8caf5e0e60b2247bfd06),
  [7d3c2ddf](https://gitlab.com/spice-mc/pepper/-/commit/7d3c2ddfd7c8b51c4308bab7db59e83c3bf0e4cc),
  [57a4c561](https://gitlab.com/spice-mc/pepper/-/commit/57a4c5612fb993e655b18e5b2189e8890f3c4ff4),
  [48726803](https://gitlab.com/spice-mc/pepper/-/commit/48726803d493969e554da6b70bafba84428b98ec),
  [0d033551](https://gitlab.com/spice-mc/pepper/-/commit/0d03355131608e88750fcc53018fd01d1b57eb55),
  [!241](https://gitlab.com/spice-mc/pepper/-/merge_requests/241))

- Add user settings for electroweak parameters
  ([9de6463c](https://gitlab.com/spice-mc/pepper/-/commit/9de6463c2305f318fc5848fd7f815aa64242d3d6),
  [!232](https://gitlab.com/spice-mc/pepper/-/merge_requests/232))

- Add phase-space weight output to HDF5 writer
  ([749ee841](https://gitlab.com/spice-mc/pepper/-/commit/749ee84106e287fe066e490d6e9169c5413869a7),
  [!231](https://gitlab.com/spice-mc/pepper/-/merge_requests/231))

- Add tooling support for merging LHEH5 files
  ([dba74963](https://gitlab.com/spice-mc/pepper/-/commit/dba74963cfb9ba3757338ebdb5c794dae8b9fcc2),
  [!238](https://gitlab.com/spice-mc/pepper/-/merge_requests/238))

- Validate setting keys and suggest corrections
  ([483ef175](https://gitlab.com/spice-mc/pepper/-/commit/483ef175cbc1715dc1d433c417771880bd8bb524),
  [!240](https://gitlab.com/spice-mc/pepper/-/merge_requests/240))

- Add colon separator for `--settings` to allow for unambiguous passing
  of settings via the command line
  ([9495a2c6](https://gitlab.com/spice-mc/pepper/-/commit/9495a2c6187c2db68a03549a9eb615bebcf87882))

- Per default, in Release builds, catch all exceptions;
  add environment variable `PEPPER_CATCH_ALL_EXCEPTIONS` to disable/enable this
  ([c58d80db](https://gitlab.com/spice-mc/pepper/-/commit/c58d80db34befd766c419611b38f118deea576c2))

- Add `PEPPER_DATA_FETCHING_ENABLED` CMake option
  ([1d20dee2](https://gitlab.com/spice-mc/pepper/-/commit/1d20dee2b7af9e023fcc1ef36edb464e4f940646),
  [!236](https://gitlab.com/spice-mc/pepper/-/merge_requests/236))

- Add some spice to the progress bar
  ([f38e8f60](https://gitlab.com/spice-mc/pepper/-/commit/f38e8f6097c50750065f0cf55453c94058066a97),
  [!233](https://gitlab.com/spice-mc/pepper/-/merge_requests/233))

- Update documentation of available processes,
  adding Z+6j production and partonic W+jets channels
  ([a12b88e1](https://gitlab.com/spice-mc/pepper/-/commit/a12b88e1701300ba090173a919fd090283d54924))

- Update documentation of native/main releases,
  since native is not longer actively developed
  ([302b3c67](https://gitlab.com/spice-mc/pepper/-/commit/302b3c6731f0d80ce80757a5da3f84a7dccac7d0),
  [fb81a2f5](https://gitlab.com/spice-mc/pepper/-/commit/fb81a2f586c29d5144cc6a30ecf1ad8b1ead2f67))

- Update documentation of scale choices
  ([89e26f9a](https://gitlab.com/spice-mc/pepper/-/commit/89e26f9a5397a72e910221702220963addff11d5))

- Add manual contents about the optimization stages
  ([edf904a9](https://gitlab.com/spice-mc/pepper/-/commit/edf904a9690f233eac48577aae28536374317e9b))

### Fixed

- Fix LHEH5 read-in by Sherpa for weighted events
  ([ef9b4c4d](https://gitlab.com/spice-mc/pepper/-/commit/ef9b4c4d7f4e37c8a5175608181e5c934bf6f7fe))

- Fix crash in event generation without PDFs
  ([f9fc2393](https://gitlab.com/spice-mc/pepper/-/commit/f9fc239312bbdb06d301e3d2b61bf8fef365f1c9))

- Make runcard file operations safer
  ([a2fcbe85](https://gitlab.com/spice-mc/pepper/-/commit/a2fcbe85b14f76d3405829e63ed2d901d7cd9644))

- Update CMake requirement in README.md
  ([44e91ff5](https://gitlab.com/spice-mc/pepper/-/commit/44e91ff5ff409165ac2fb1b3cf631587d871f2b0))

- Pin `jupyter-book` version to 1.0.4 to fix failing manual builds
  with the recently released version 2
  ([8638f08e](https://gitlab.com/spice-mc/pepper/-/commit/8638f08e6dddbbf188a2d8e9573a575cfe0d718b))

- Fix outdated environment variable name `BG2_NO_COLOR`
  ([3f21b3db](https://gitlab.com/spice-mc/pepper/-/commit/3f21b3db59b0095e97a951d94d2a0c61e6846266))

- Fix compiler warning
  ([bb3dfc13](https://gitlab.com/spice-mc/pepper/-/commit/bb3dfc13fdfa96b16cef377bc388f828abb404b3))

### Changed

- **Breaking:** Apply `ll.m_min` and `ll.m_max` cuts also to W bosons,
  and change defaults to 1 GeV and infinity for the two limits
  ([0112b31a](https://gitlab.com/spice-mc/pepper/-/commit/0112b31ab6c5c5a0750aad4942d4d03c63fb1817))

- **Breaking:** Switch to default EW scheme of Sherpa 3
  ([84e9aab0](https://gitlab.com/spice-mc/pepper/-/commit/84e9aab0a153107ee1033f59c52c7628e07ef7e4),
  [!242](https://gitlab.com/spice-mc/pepper/-/merge_requests/242))

- **Breaking:** Use EXTRA weights instead of (ab)using `ctptcl` LHEH5 fields
  ([9c3ebcdb](https://gitlab.com/spice-mc/pepper/-/commit/9c3ebcdbddbbd670fd65c70f21108a51f75b989e))

- Streamline terminal color flags
  ([99df8dad](https://gitlab.com/spice-mc/pepper/-/commit/99df8dad5ba624bcb170b79f958b99493e98471b),
  [607e37de](https://gitlab.com/spice-mc/pepper/-/commit/607e37de6bc88b8fb784669e115d1202623e90da),
  [!237](https://gitlab.com/spice-mc/pepper/-/merge_requests/237))

- Handle HDF5-file access error more gracefully in `pepper-h5edit`
  ([2e245bf1](https://gitlab.com/spice-mc/pepper/-/commit/2e245bf1f9e9bad6e9339f085526809a2e420c0f),
  [!239](https://gitlab.com/spice-mc/pepper/-/merge_requests/239))

- Include host-to-device copy operation in fill-momenta duration
  ([ae737a32](https://gitlab.com/spice-mc/pepper/-/commit/ae737a32f23b7025042596b664f32f7bc8b0df52))

- Let PDF, AlphaS and helicity sampling update the ME2 value
  ([45ba1be7](https://gitlab.com/spice-mc/pepper/-/commit/45ba1be79587ac2e29cc304b7783f166dc7a1cf4))

- Use verbose output level for reading color factors
  ([42a8e873](https://gitlab.com/spice-mc/pepper/-/commit/42a8e873c1be5c1e3d055cffe374a1696edac185))

### Performance

- Remove unnecessary device-to-host copy operation when reading weights
  ([a3690cc8](https://gitlab.com/spice-mc/pepper/-/commit/a3690cc8890014bde43ea7e892003b1366cf97e5))

- Remove redundant ME2 check during non-zero events copying from device to host
  ([f0e14536](https://gitlab.com/spice-mc/pepper/-/commit/f0e14536106d0ad7e671004b7a674fa5713e48ae))

- Remove obsolete device-to-host copy operation of ME2 values
  ([f5f9590e](https://gitlab.com/spice-mc/pepper/-/commit/f5f9590e113994977c968da7d70ef67d8e1d3b36))


## [1.6.3] - 2025-09-16

### Added

- Add Pyper guide to manual
  ([c1495504](https://gitlab.com/spice-mc/pepper/-/commit/c1495504c500c356f50eeacf9e76475a470b892e),
  [!230](https://gitlab.com/spice-mc/pepper/-/merge_requests/230))

### Fixed

- Fix seed setting in `pepper-h5edit`
  ([198822e0](https://gitlab.com/spice-mc/pepper/-/commit/198822e0fa2a4faf6eeef5b89ba112cd6482593f),
  [!229](https://gitlab.com/spice-mc/pepper/-/merge_requests/229))

- Fix stalls when finding active helicity configurations
  ([865ed5a1](https://gitlab.com/spice-mc/pepper/-/commit/865ed5a1c3f853fbd27890aefc348546666cfdd1),
  [!228](https://gitlab.com/spice-mc/pepper/-/merge_requests/228))

- Fix too low precision for some cached values
  ([b82f99d4](https://gitlab.com/spice-mc/pepper/-/commit/b82f99d4a69d41779218e330fe2bd9e722b9522e),
  [!227](https://gitlab.com/spice-mc/pepper/-/merge_requests/227))

### Changed

- Update QED coupling value to latest Sherpa v3 value to allow
  for more straightforward exact comparisons between the two tools’ calculations
  ([93156fdc](https://gitlab.com/spice-mc/pepper/-/commit/93156fdc049239b15457f70c6814415ceb090e1a),
  [!227](https://gitlab.com/spice-mc/pepper/-/merge_requests/227))


## [1.6.2] - 2025-09-10

### Added

- Clarify options passing for embedded/external Kokkos
  ([c49cfd78](https://gitlab.com/spice-mc/pepper/-/commit/c49cfd7868eaee87c63b5232f0d36ce7af2aba94))

### Fixed

- Fix crash when evaluating PDFs on the GPU with Pepper’s diagnostics enabled
  ([be497da9](https://gitlab.com/spice-mc/pepper/-/commit/be497da97d49603ae7a7477d72dce5392236a8b8),
  [!226](https://gitlab.com/spice-mc/pepper/-/merge_requests/226))

- Fix indexing in FORM output for large multiplicities
  ([a5a72cc3](https://gitlab.com/spice-mc/pepper/-/commit/a5a72cc31d090239c1db2648a1e8672f308cb2df),
  [!225](https://gitlab.com/spice-mc/pepper/-/merge_requests/225))

- Fix lowercase phase-space biaser selection
  ([89ff806f](https://gitlab.com/spice-mc/pepper/-/commit/89ff806f5da71266df1a08409c99335cf79a9050),
  [!224](https://gitlab.com/spice-mc/pepper/-/merge_requests/224))


## [1.6.1] - 2025-08-24

### Added

- Add check for required Kokkos options
  ([48133d4b](https://gitlab.com/spice-mc/pepper/-/commit/48133d4b50b3b91f2de9cd62b5e67c67ec11a4d2),
  [!221](https://gitlab.com/spice-mc/pepper/-/merge_requests/221))


### Changed

- Add beam center-of-mass energy to output
  ([d9d2edea](https://gitlab.com/spice-mc/pepper/-/commit/d9d2edeaf089a73ec41e391d7615618a349cc8e4),
  [!223](https://gitlab.com/spice-mc/pepper/-/merge_requests/223))


## [1.6.0] - 2025-08-15

_As of this release, there will be no more synchronized “kokkos” and “native”
variants. Instead, the releases will only be based on the “kokkos” variant.
As this is now the only variant, the “kokkos” label will no longer be used
as part of the release name. There might be further bugfixes of the “native”
variant in the future, but they will be tracked separately._

### Added

- Add python bindings with multi-event batch processing.
  An example is provided on how to use the bindings with PyTorch.
  ([!137](https://gitlab.com/spice-mc/pepper/-/merge_requests/137),
  ([!215](https://gitlab.com/spice-mc/pepper/-/merge_requests/215))
- Add new `[dev].diagnostics` setting to control which diagnostics are enabled.
  Currently, one can choose any combination of the following flags:
  `all`, `timing`, `negative events`, `NaN events`, `optimisation`,
  `unweighting`, `phase space`.
  ([!190](https://gitlab.com/spice-mc/pepper/-/merge_requests/190))
- The new `NaN events` and `negative events` diagnostic flags enable
  diagnostics that count the number of NaN and negative-weight events during
  the event generation, respectively.
  The latter also includes counting events with a negative PDF weight.
  ([!190](https://gitlab.com/spice-mc/pepper/-/merge_requests/190))
- Print cache path during start-up,
  add missing "Done" after writing paths in verbose output.
  ([645938a6](https://gitlab.com/spice-mc/pepper/-/commit/645938a64507ec6571e7ebf11af2a93d90d14039),
  [2e6a9cd6](https://gitlab.com/spice-mc/pepper/-/commit/2e6a9cd6c1d977c1dd3e99771f3c66271ed82ae0),
  [1b4272b6](https://gitlab.com/spice-mc/pepper/-/commit/1b4272b69ceb4e0cc8fb23a174294561e061ff8d))
- Adopt the REUSE copyright and licensing specification,
  update author information.
  ([!219](https://gitlab.com/spice-mc/pepper/-/merge_requests/219))

### Fixed

- Add missing MPI synchronization of external Chili settings.
  ([5202885e](https://gitlab.com/spice-mc/pepper/-/commit/5202885e52fbc16f1535747a6424ff2bd25e75bb))
- Fix double-width emoji printing in some terminals
  by printing it at the end of the output line.
  ([f8f9f745](https://gitlab.com/spice-mc/pepper/-/commit/f8f9f74541683e2011de462d079ece75c9dff20f))
- Write resolved INI file when diagnostics is enabled,
  even if there is no input INI file.
  ([!216](https://gitlab.com/spice-mc/pepper/-/merge_requests/216))
- Fix output issue when using the `--quiet` verbosity option.
  ([e8e9cda7](https://gitlab.com/spice-mc/pepper/-/commit/e8e9cda795bb5e02408191d39cc615e6569aafcb))
- Validate user-specified `CMAKE_BUILD_TYPE`.
  ([!217](https://gitlab.com/spice-mc/pepper/-/merge_requests/217))

### Changed

- Removed `[phase_space.vegas].disabled` setting,
  use the new `[phase_space].optimiser = none` setting instead
  to disable the default optimization by Vegas.
  ([!137](https://gitlab.com/spice-mc/pepper/-/merge_requests/137))
- Move examples for using the single-event C++ bindings
  to examples/using-serial-cpu-only-cpp-bindings.
  ([711d274c](https://gitlab.com/spice-mc/pepper/-/commit/711d274ce0b11697e518d6f50da84979e41ac607))
- Replace "Begin generating" -> "Generate" in status output line.
  ([6fac7dd0](https://gitlab.com/spice-mc/pepper/-/commit/6fac7dd0010a25ea4c9f7ee0cc6c50590cdba1f7))
- Renamed `diagnostic_path` setting to `diagnostics_path`.
  ([cfa0092a](https://gitlab.com/spice-mc/pepper/-/commit/cfa0092a03c1c9148a9eeeb70f3bb313f14dd549))
- The user must now explicitly provide an event generation target
  (number of batches, number of events, and/or an error target).
  ([!218](https://gitlab.com/spice-mc/pepper/-/merge_requests/218))
- Renamed the `nu_max` setting to the more appropriate `y_max`.
  The old setting name can still be used,
  such that old setups remain compatible.
  ([!220](https://gitlab.com/spice-mc/pepper/-/merge_requests/220))

### Removed

- When using the older single-point serial API, resolved settings
  and diagnostics are not written to files any longer,
  because the previous implementation was buggy.
  ([20fe9b29](https://gitlab.com/spice-mc/pepper/-/commit/20fe9b291d08a4c976adb193747c31a0847397f2))


## [1.5.0-kokkos] [1.5.0-native] - 2025-07-20

### Added

- Add `n_events` (with option `-N` and default `0`)
  and `rel_stddev` (with option `-S` and default `none`,
  i.e. no active error target) to the main section of the settings.
  Event generation stops only when all three criteria are met.
  ([!180](https://gitlab.com/spice-mc/pepper/-/merge_requests/180),
  ([!209](https://gitlab.com/spice-mc/pepper/-/merge_requests/209))
- Show a time-per-event statistics also for non-zero unweighted events
  at the end of the event generation.
  ([!180](https://gitlab.com/spice-mc/pepper/-/merge_requests/180))
- Very small event generation durations are now shown in ms and µs.
  ([!180](https://gitlab.com/spice-mc/pepper/-/merge_requests/180))
- Allow using multiple `--settings` options.
  ([!203](https://gitlab.com/spice-mc/pepper/-/merge_requests/203))
- Increase unit-test code coverage.
  ([!203](https://gitlab.com/spice-mc/pepper/-/merge_requests/203),
  [!209](https://gitlab.com/spice-mc/pepper/-/merge_requests/209))
- Add support for HepMC3 output to the pepper-h5edit script.
  ([!208](https://gitlab.com/spice-mc/pepper/-/merge_requests/208))

### Fixed

- Fix shuffling event samples with `pepper-h5edit`.
  ([!204](https://gitlab.com/spice-mc/pepper/-/merge_requests/204))
- Clarify installation instructions of the LHAPDF dependency.
  ([!203](https://gitlab.com/spice-mc/pepper/-/merge_requests/203))
- Suppress compiler warnings when compiling some 3rd-party components.
  ([!203](https://gitlab.com/spice-mc/pepper/-/merge_requests/203))
- Allow to disable VEGAS (`[phase_space.vegas].disabled = 1`) safely
  between runs.
  ([!189](https://gitlab.com/spice-mc/pepper/-/merge_requests/189))
- [main] Remove a misleading warning about pulling random numbers
  from the device while there is actually no device.
  ([!209](https://gitlab.com/spice-mc/pepper/-/merge_requests/209))
- Report an error if a batch size of zero is used
  during the warm-up phases which would otherwise stall them.
  ([!209](https://gitlab.com/spice-mc/pepper/-/merge_requests/209))

### Changed

- The default value of `n_batches` is changed from `1` to `0`.
  ([!180](https://gitlab.com/spice-mc/pepper/-/merge_requests/180))
- Remove misleading Q-value warnings during optimization.
  ([!203](https://gitlab.com/spice-mc/pepper/-/merge_requests/203))
- Improve output for parallel configuration
  and for the final MPI-reduced result.
  ([!209](https://gitlab.com/spice-mc/pepper/-/merge_requests/209))

### Performance

- The upper size limits for the HDF5 data sets for LHEH5 event output
  are now set to unlimited, instead of using `n_batches * batch_size`,
  which was a very large overestimate.
  ([!180](https://gitlab.com/spice-mc/pepper/-/merge_requests/180))


## [1.4.0-kokkos] [1.4.0-native] - 2025-06-22

### Added

- Add utility tools pepper-h5show and pepper-h5edit to inspect, filter and shuffle LHEH5 files
  ([!173](https://gitlab.com/spice-mc/pepper/-/merge_requests/173),
  ([!175](https://gitlab.com/spice-mc/pepper/-/merge_requests/175),
  ([!196](https://gitlab.com/spice-mc/pepper/-/merge_requests/196))
- Add `n_max_quark_pairs` setting
  ([93eb6a5d](https://gitlab.com/spice-mc/pepper/-/commit/93eb6a5d2edbf2778f19f34ac35e8e5afc0e6929))
- Add new "a:b:c" format for `device_id`, where "a", "b" and "c" are non-negative integers.
  The resolved device identifier is then evaluated as $a + (rank\_id * c) % b$,
  where "rank\_id" is the MPI rank number.
  ([!178](https://gitlab.com/spice-mc/pepper/-/merge_requests/178))
- Add support for an embedded Kokkos installation to simplify installing Pepper
  ([!201](https://gitlab.com/spice-mc/pepper/-/merge_requests/201))

### Fixed

- Fix time-per-event output issue
  when generating more than $2^31$ trial events
  ([3b5ebf7e](https://gitlab.com/spice-mc/pepper/-/commit/3b5ebf7e6b55837e9df4f24e84d7dc37c5fdeb68))
- Fix phase-space biasing bugs
  ([!183](https://gitlab.com/spice-mc/pepper/-/merge_requests/183),
  [!193](https://gitlab.com/spice-mc/pepper/-/merge_requests/193),
  [!195](https://gitlab.com/spice-mc/pepper/-/merge_requests/195))
- Add missing cross section entry in HepMC3 event output
  for unweighted event generation
  ([!183](https://gitlab.com/spice-mc/pepper/-/merge_requests/183))
- Fix weight maxima read-in ordering bug for processes
  with more than one subprocess
  ([5745f4d3](https://gitlab.com/spice-mc/pepper/-/commit/5745f4d3f92ce591bd20b88b0db1c007baf346a3))
- Fix process file vs. flavor spec heuristics
  ([!171](https://gitlab.com/spice-mc/pepper/-/merge_requests/171))
- Update process setting documentation in defaults.ini example
  ([069c91c7](https://gitlab.com/spice-mc/pepper/-/commit/069c91c70b4fe19555ab69be1a5824e5fa19d936))
- Add missing device-specific batch size MPI sync,
  which otherwise defaulted to 1 for all MPI ranks other than main
  ([!181](https://gitlab.com/spice-mc/pepper/-/merge_requests/181))
- [main] Fix the logic for enabling VCL support.
  Accidentally, it was unconditionally disabled in all cases.
  Now it is enabled per default when CUDA is not used.
  ([!183](https://gitlab.com/spice-mc/pepper/-/merge_requests/183))
- Add missing PDF info in HDF5/LHEH5 output.
  ([!198](https://gitlab.com/spice-mc/pepper/-/merge_requests/198))

### Changed

- Increase LHEH5 output file format version to 2.1.0. All attribute container
  keys are now called "properties". Previously the attribute container for the
  dataset "events" was also called "events".
  ([!173](https://gitlab.com/spice-mc/pepper/-/merge_requests/173))
- Enforce a minimum selection weight for distinct flavor processes
  during the event unweighting optimization. This makes sure
  that less additional iterations are needed to find results
  for all distint flavor processes.
  ([!188](https://gitlab.com/spice-mc/pepper/-/merge_requests/188))
- Change VEGAS dampening factor ("alpha") default from 1.0 to 0.8
  to improve its numerical stability
  ([!188](https://gitlab.com/spice-mc/pepper/-/merge_requests/188))
- Change integration defaults to the following new values:
  ```ini
  [phase_space.optimisation]
  n_iter = 15
  n_nonzero_min = 10000
  n_nonzero_min_growth_factor = 1

  [phase_space.integration]
  n_iter = 3
  n_nonzero_min = 50000
  n_nonzero_min_growth_factor = 1
  ```
  Before, a growth factor was used during optimization,
  but the benefit was not clear.
  ([!188](https://gitlab.com/spice-mc/pepper/-/merge_requests/188))
- Show unbiased cross section in output when using phase-space biasing
  ([!183](https://gitlab.com/spice-mc/pepper/-/merge_requests/183))
- Do not automatically enable `cppcheck` support during configuration.
  Instead, use `-DPEPPER_CPPCHECK_ENABLED=1` to enable it.
  ([!183](https://gitlab.com/spice-mc/pepper/-/merge_requests/183))


## [1.3.0-kokkos] [1.3.0-native] - 2025-03-28

### Added

- **Breaking:** Allow usage of multiple processes via the API
  ([!135](https://gitlab.com/spice-mc/pepper/-/merge_requests/135))
- **Breaking:** As a default, generate "full" events also when using the API
  (instead of only generating ME2), and apply phase-space cuts.
  This change should make sure that results are the same between the API
  and normal standalone event generation, when using the same runcard.
  ([!168](https://gitlab.com/spice-mc/pepper/-/merge_requests/168))
- Add API for calculating ME2 with a single fixed polarization vector,
  and using a set of random numbers as input. Minimal examples are provided
  ([!135](https://gitlab.com/spice-mc/pepper/-/merge_requests/135))
- Add API to obtain the four momenta after generating a point
  ([6fa06bff](https://gitlab.com/spice-mc/pepper/-/commit/6fa06bff32704220e21498fd9f14b4e356195914))
- Add Dockerfiles (for CPU and GPU evaluation)
  and build containers as part of the CI
  ([!148](https://gitlab.com/spice-mc/pepper/-/merge_requests/148),
  [!150](https://gitlab.com/spice-mc/pepper/-/merge_requests/150))
- Add guide for contributions to Pepper
  [d350fe77](https://gitlab.com/spice-mc/pepper/-/commit/d350fe771faa8d421a38ca1ccee726e57b8af0e1))
- Runcard data can now be provided to Pepper via stdin,
  for example by using a UNIX pipe
  [19dfce5d4](https://gitlab.com/spice-mc/pepper/-/commit/19dfce5d46f676c1822f9c1f421a0a28c8391fe5))
- Add --settings command line argument, which allows to provide
  any runcard setting also as a command line option
  [88b3d2705](https://gitlab.com/spice-mc/pepper/-/commit/88b3d2705f81cb0a233500e92d48a7efeea18c1e))
- Add finalize-run output with citation reminder
  [dca96129](https://gitlab.com/spice-mc/pepper/-/commit/dca9612957c84f361ced2bd19d93c9fd069a4a40))
- Add unit-test coverage reporting to the build system and the CI
  ([!156](https://gitlab.com/spice-mc/pepper/-/merge_requests/156))
- Add contact details for support requests
  ([!164](https://gitlab.com/spice-mc/pepper/-/merge_requests/164))
- [main] Allow for an architecture dependent batch size setting
  ([!165](https://gitlab.com/spice-mc/pepper/-/merge_requests/165))

### Removed

- **Breaking:** Remove -S flag
  ([c00e4c1b0e71137a40c844847ad7d2efe8aa6445](https://gitlab.com/spice-mc/pepper/-/commit/c00e4c1b0e71137a40c844847ad7d2efe8aa6445))

### Fixed

- [native] Add missing [phase_space].cache_path setting
  ([b0278169](https://gitlab.com/spice-mc/pepper/-/commit/b0278169))
- [native] Fix CUDA dependency setup in PepperConfig.cmake,
  such that the CUDA architecture is now properly propagated
  [!152](https://gitlab.com/spice-mc/pepper/-/merge_requests/152))
- Add missing `collision_energy` settings to the defaults.ini example config
  ([00e82c2b](https://gitlab.com/spice-mc/pepper/-/merge_requests/135/diffs?commit_id=00e82c2b90b8a8b6f8e1fe60eff1d1595300cce0))
- Fix bug in HDF5 random number output when summing helicities
  ([1fab609d7](https://gitlab.com/spice-mc/pepper/-/commit/1fab609d7d933f6656376c69b6d7068d04bf30eb))
- Fix compiler warnings
  ([6220ebb14](https://gitlab.com/spice-mc/pepper/-/commit/6220ebb1431248cde5f90a5249357e0c4b672ad3),
  [35b0b5a7d](https://gitlab.com/spice-mc/pepper/-/commit/35b0b5a7ddd6e60884ce9b41e62457bfd6a2b53e))
- Fix crash when phase-space optimization is skipped,
  but unweighting optimization is enabled
  [!154](https://gitlab.com/spice-mc/pepper/-/merge_requests/154))
- Fix runcard argument help output
  ([856187eb8](https://gitlab.com/spice-mc/pepper/-/commit/856187eb8a5a1cca669a9e410203cefbfc0a4769),
  [bc88a87da](https://gitlab.com/spice-mc/pepper/-/commit/bc88a87dabd5f5becd88d9eb8c056436d6779a4f))

### Changed

- **Breaking:** Make public API inclusion more straightforward to use
  ([65cc354b](https://gitlab.com/spice-mc/pepper/-/commit/65cc354b13921378289f199b137d449b684fdde0))
- **Breaking:** Use physical convention for passing momenta to Pepper’s API
  ([74220f94](https://gitlab.com/spice-mc/pepper/-/commit/74220f94c63b2fde7462b28a0bf43e12da020bb9))
- **Breaking:** Add --helicity-sampling flag to complement --helicity-summing one
  ([c00e4c1b](https://gitlab.com/spice-mc/pepper/-/commit/c00e4c1b0e71137a40c844847ad7d2efe8aa6445))
- A new pepper logo is now used in the manual and the README.
  This replaces the previous bee logo.
  [!149](https://gitlab.com/spice-mc/pepper/-/merge_requests/149))
- Bump version of included HighFive dependency 2.6 -> 2.10.1
  ([c2f0fcdc](https://gitlab.com/spice-mc/pepper/-/commit/c2f0fcdc72157ce9318be103819115c8852c5244))
- [native] Bump default CUDA architecture from `sm_70` to `sm_75`,
  since more recent CUDA toolkits warn about future deprecation of `sm_70`.
  Note that the architecture can be set during configuration using CMAKE_CUDA_ARCHITECTURES
  ([158e90a46](https://gitlab.com/spice-mc/pepper/-/commit/158e90a461eb8e3faf37a109dd453f2a2ac61c78))
- Replace bee with chili emoji in banner, and omit the banner when using `-q`
  ([8a8376380](https://gitlab.com/spice-mc/pepper/-/commit/8a83763803c8b9edf1450c9d0c5da900db7363fe))
- The table of occurrences of diagnostic events is now written
  to the `pepper_diagnostics` directory, and only when using `-g`.
  Before, it was written to the error output stream.
  ([589b0efe7](https://gitlab.com/spice-mc/pepper/-/commit/589b0efe7252d1cd2a0ac11a38d4105f1ebbfd28))

### Performance

- Reduce file I/O in MPI runs by reading the runcard file only on the main rank
  ([39ff2bfb9](https://gitlab.com/spice-mc/pepper/-/commit/39ff2bfb95d67215c8fc7e502b9405e6b5fb86bc))


## [1.2.0-kokkos] [1.2.0-native] - 2025-01-30

### Added

- Improved quality control by adding build and test jobs for macOS and CUDA
  images in the GitLab CI. This should help to prevent bugs in the future. (!144)
- Add optional random number dataset to HDF5 event output files. It can be
  enabled using `--random-number-output-enabled`, or, alternatively, using the
  corresponding setting `random_numbers_output_enabled = True` in the
  `[events]` section of the runcard. (!146)
- Add option to disable particle dataset in HDF5 event output files,
  via `--particle-output-disabled`, or, alternatively, using the
  corresponding setting `particles_output_enabled = False` in the
  `[events]` section of the runcard. (!146)
- Add new `[phase_space.vegas]` runcard section,
  which contains the two new settings `disabled`
  (to disable VEGAS, default = False)
  and `alpha` (to change the damping factor of the optimization algorithm,
  default = 1.0). A smaller `alpha` might give better results
  for more complicated phase-space integrations (i.e. for a large number
  of final-state jets). (!146)
- Add HDF5-based event reader, which currently allows to read in
  random numbers for the phase phase and for the helicity selection
  (when sampling), as well as the phase-space weights. (!146)
- Add example for using the new HDF5-based event reader.
  It also illustrates using the new random number output. (!146)
- Add VEGAS-like statistical analysis of the phase-space optimization. (!146)
- Add manual guide about reading events. (!146)
- HDF5 event writing can now be configured to include
  also the events with a zero weight. (!146)
- Allow to skip phase-space (including helicity sampling)
  optimization completely by setting `[phase_space.optimisation].n_iter`
  to `0`. A cached optimization will still be used if available. (!146)

### Fixed

- [main] Always disable VCL support, since trying to enable it currently causes
  compilation issues.
- Increase required CMake version to 3.19.0 to avoid reported issues with
  versions 3.17 and 3.18. Thanks to @dakonst. (!139)
- [main] Make sure that Kokkos picks up Pepper's `device_id` setting. (!143)
- Declare missing HDF5 dependency in the CMake configuration used
  for including Pepper as an external library. (!146)
- Fix a crash (segmentation fault). (!146)

### Removed

- **Breaking:** The `-C` short option flag
  (long form: `--leading-colour-flow-output-disabled`) has been removed,
  as it is not feasible to have such short options
  for all event output modifier settings. (!146)
- **Breaking:** Remove the setting `[phase_space.chili].should_optimize` (!146).
- Remove the `chili_integration.ini` example, since it did not contribute much.
  In the end, it comes down to changing the `phase_space.generator` setting.

### Changed

- **Breaking:** Change the default phase-space generator
  to the internal "Basic Chili" implementation and use "Basic Chili"
  instead of "Chili(basic)" to refer to it
  (the old name can still be used, but the new one is preferred).
- **Breaking:** Rename/move VEGAS-related settings (!146):
  - `[phase_space.chili].start_vegas_bins` -> `[phase_space.vegas].n_bins_start`
  - `[phase_space.chili].max_vegas_bins` -> `[phase_space.vegas].n_bins_max`
- **Breaking:** Swap default for zero-weight event output.
  Accordingly, the command line argument
  `-z|--zero-weight-output-disabled` is replaced with
  `-z|--zero-weight-output-enabled`, and now enables instead of disabled
  zero-weight event output. (!146)
- Change setting name `device|--device` -> `device_id|--device-id`.
  The old setting name can still be used as an alias.

### Performance

- Only generate and read in color factor files on the main MPI node. The
  results are then broadcasted to the other nodes. This should reduce filesystem
  I/O on large HPC systems.
- Improve performance when using host-only PDF. (!146)


## [1.1.1-kokkos] [1.1.1-native] - 2024-06-06

### Added

- A manual guide on which processes are supported by Pepper,
  and how to select them.

### Fixed

- [main] Fixed a compiler error when using Kokkos' CUDA device support.


## [1.1.0-kokkos] [1.1.0-native] - 2024-05-28

Version 1.1.0 comes in a portable main Kokkos-based variant
and a "native" variant
that only supports serial execution on CPU
and parallel execution on CUDA devices using native CUDA bindings.
We prefix items in the added/fixed/changed lists below with "[main]" or
"[native]", if they are only relevant for the respective variant.

### Added

- Add the option to bias the phase space e.g. to create more events in the
  tails of distributions. This can be enabled using the `enhance_function`
  option in the `[phase_space]` settings. Possible values are `Zpt`,
  `Max(Htp2,Zpt2)` and `Max(Htp2,ttpt2)`. Phase-space biasing is currently
  only supported by the `Chili(basic)` phase-space generator.
- Add basic support to use Pepper as a library, with API to calculate matrix
  elements. So far this is a working proof-of-principle, but is not yet
  optimized for speed etc. Later releases will expand on this, e.g. to allow
  using Pepper for on-device training of neural networks etc.
- An HDF5 phase space file reader has been added, this can be enabled by
  specifying the `points_file` option in the `[phase_space]` settings.
- The helicity configuration can now be fixed using the `fixed_helicities`
  option in the `[main]` settings section. This option was previously in the
  `[dev]` section, and not very useful for users because the helicities were
  assigned in an unexpected way. This is not rectified and the option should
  behave as expected.
- More details have been added to the "Getting started" tutorials.
- More details have been added to the "Running Pepper for the first time"
  tutorial (previously called "Create your first event sample").
- [main] Pepper's configuration now prints additional helpful details when it
  fails because Kokkos is not found.

### Fixed

- The detection of the LHAPDF package has been improved.
- Compilations and runtime issues when LHAPDF was not found have been fixed.
- Tests can now be run without recalculating color factors when Pepper
  has not been installed; this is achieved by falling back to the color factor
  data files in the build directory if they have not been installed yet.
- Fix parsing of process strings that are not purely made of jets.
- Fix compilation error when using CUDA and external Chili in the native
  variant.
- Fix weight handling if phase-space is generated on the host, but the PDF are
  evaluated on the device.
- Fix configuration issue when certain CMake variables ended up being empty.
- Fix phase space compilation if HDF5 is not found.
- Improve finding the right python executable to be used for running tests.
- Fix a CMake check for availability of an MPI library; this might fix CMake
  configuration in situations where MPI is not found (but not explicitly
  disabled).
- Fix configurations on CMake versions before v3.24.
- HighFive headers are not erroneously installed any longer.
- Fix small issues in shell snippets listed in the Getting Started tutorials in
  the manual, and streamline these tutorials.
- Improve portability of finding the Thrust dependency for the "native"
  variant.

### Changed

- Reduce LHAPDF version requirement from 6.5.4 to 6.5.


## [1.0.1-kokkos] [1.0.1-native] - 2023-11-26

Version 1.0.1 comes in a portable main Kokkos-based variant
and a "native" variant
that only supports serial execution on CPU
and parallel execution on CUDA devices using native CUDA bindings.

### Added

- Correct Pepper release paper Inspire TexKey as used in the
  `pepper_citations.tex` file written out after a run
- Summary of the most important switches after the configuration
- New logo
- Detailed build instructions and bootstrap scripts; this was in particular
  lacking before for the Kokkos variant

### Fixed

- Remove accidental writeout of a `vegas.txt` file into the working directory
- Fix typos in manpage and command line help output
- Add missing color factors in the downloaded process data

### Changed

- Simplify process specification (#34)
    - The `process_file` setting is deprecated. It can still be used, but is
      now equivalent to the process setting. This also means that process
      files can now also be specified on the cmd line using `-p|--process`.
    - It is still possible to directly specify the process filename, e.g.
      "z2j.csv". However, it is now also possible, and preferred, to give a
      specification that follows the [OpenLoops conventions](https://openloops.hepforge.org/process_library_ol.php?repo=public&version=2). For the above
      example, this would be "ppzjj", which is then parsed and transformed
      to the correct Pepper filename before trying to read the file.
    - There is no longer a default process.
- Change default of `phase_space.optimisation.n_steps` to 7 and
  `phase_space.integration.n_nonzero_min` to 45000
- Use CMake's FetchContent method instead of git submodules to fetch external
  codes during the configuration (#36). This allows us to generate working tarballs.


## [1.0.0-kokkos] [1.0.0-native] - 2023-11-13

Version 1.0.0 comes in a portable main Kokkos-based variant
and a "native" variant
that only supports serial execution on CPU
and parallel execution on CUDA devices using native CUDA bindings.

### Added

- Citation file (CITATIONS.cff) and command line flag `--cite` to print it (#18)
- Writeout of a `pepper_citations.tex` file that can be uploaded to
  [bibliography-generator](https://inspirehep.net/bibliography-generator) to
  generate a bibliography for the given setup
- `H_TM^2/2` and `m_t^2` scale setters
- Max epsilon setting (!104)
- Output of remaining time (#29)
- Support enabling clang tidy
- Add run stats to hdf5 writeout (!111)
- Timers for event filtering and pulling
- Copyright notices, acknowledgements, GPLv3 license and MCnet guidelines

### Fixed

- Properly sync VEGAS grids for t-channel integrator "Chili(mild)" across MPI
  ranks
- On-device performance when using the t-channel integrator "Chili(mild)" (#17)
- Color factor generation via FORM when using MPI (#13)
- Bug when CuPDF.h is found while CUDA itself is not found
- Bug in color factor generation for `g g -> t tb g g g g g` (!94)
- Wrong HDF5 database size calculation
- Flavor selection when some partonic fluxes are zero (#23)
- Scale writeout when generating events on device
- Compilation with Thrust v2.0.1 (#26)
- Race condition in on-device production of Drell-Yan events (#24)
- Fix helicity survey dependence on the phase space point (3929facc7)
- Integer overflow for optimization/integration phases with large nonzero event
  numbers (approx. > 2 billion)
- Distribution of no. of trials over the nonzero events that are written out
  (this is now done statistically) (#32)

### Removed

- Obsolete GPU workflow topic guide (#11)
- Unused `selection_weights_ignored` setting

### Changed

- The short-form command line options -c|-C are not longer associated with the
  long-form --color|--no-color flags.
- Synchronize particle properties with the used PDF set
- Event generation output is now updated instead of appended (if colored output
  is enabled) (#29)

### Performance

- Improve performance when using HDF5 and on-device event generation (!90)
- Improve t-channel integrator "Chili(mild)" by using smarter variable offsets (!109)


## [0.0.3] - 2023-09-28

This is the first version which is fully usable to generate complete
input for Sherpa and Pythia. It should therefore be close to a public
release now, barring of course some optimization improvements and
bugfixes that might become necessary towards working to the release.

### Added

- Support for using host-only Chili when otherwise running on device
- Beam energy setting
- Compatibility of HDF5 output with the Sherpa reader
- Full PDF and beam information in HepMC3 output
- Cross section information in HDF5 output (in the "/generatedResult" field)
- LHEF event output
- Leading color configuration information in event output
- VEGAS-optimized t-channel (plus one s-channel) integrator "Chili(mild)" with
  CUDA support
- Support for CUDA LHAPDF
- Environment variable PEPPER_DEVICE_ID for setting the CUDA device used
- Nested internal timing diagnostics
- H_Tp^2/2 and H_T^2/2 scale definitions
- Manual guide on reusing cached results
- Manual tutorial "Getting started"
- Manual reference on Runcard options

### Fixed

- Do MPI sum before updating helicity selection weights
- Enable Chili max eta cuts for jets
- Only stop optimization/integration when all processes have been sampled at
  least once
- Fix read-in of selection weights
- Fix too low output precision of cached results
- Fix bug when returning a zero standard deviation/variance if the number of
  trials is one
- Fix non positive definite standard deviation (and hence selection weights)
- Use correct scale information in HDF5 output
- Improve heuristics to set beams in HDF5 output
- Increase FORM max. term number to fix color factor generation bug
- Fix moving FORM-generated files to a across filesystem
- Fix crash in HDF5 output for weighted events
- Fill dummy cross sections for auxiliary weights to suppress new HepMC3
  warnings
- Fix integer overflow bug when MPI summing MC event counters for many ranks
- Remove dummy-event zero counting in HDF5 output, which broke the Sherpa
  readin
- Fix crash in HDF5 output when all events are zero
- Correct reported LHEH5 version string from 2.0.0 to 2.0.1
- Fix GPU device selection for MPI use
- Fix accidental correlation in the random flavor channel selection
- Fill correct scales and couplings in various output formats

### Changed

- Scale min. number of nonzero events per optimization/integration step with
  the number of helicity configuration and divide by the number of MPI ranks
  for easier usage
- Make CMake configuration output a bit more verbose
- Improve output when zero events are requested

### Performance

- Add CPU vector instructions for some vertices
- Improve performance of resetting particle information in the recursion
- Remove unnecessary D->H copies of particle information
- Remove redundant helicity selection weight updates
- Make H->D copy of random numbers for FORCE_HOST_RNG=1 faster
- Evaluate Z/photon currents simultaneously
- Improve performance of the momentum storage handling in the Chili interface
- Use minimal storage for matrix elements
- Cache the non-zero helicity configuration, which speeds up initialization of
  subsequent runs in particular on the device


## [0.0.2] - 2023-03-29

This is the first version capable of dynamic scale setting, which should
allow us to generate practically useful results now.

Important bugfixes include the calculation of phi (which affected the
application of cuts and thus physics results), fixing the unweighting
for processes with more than process flavor group, and properly
enabling the cache of Chili results (which also includes a fix on the
Chili side).


## [0.0.1] - 2023-03-11

This is the first version capable of generating physical (parton-level)
LHC events, with the last building block being the proper symmetrization
of the initial state.


[1.15.0]: https://gitlab.com/spice-mc/pepper/-/compare/1.14.1...1.15.0
[1.14.1]: https://gitlab.com/spice-mc/pepper/-/compare/1.14.0...1.14.1
[1.14.0]: https://gitlab.com/spice-mc/pepper/-/compare/1.13.1...1.14.0
[1.13.1]: https://gitlab.com/spice-mc/pepper/-/compare/1.13.0...1.13.1
[1.13.0]: https://gitlab.com/spice-mc/pepper/-/compare/1.12.3...1.13.0
[1.12.3]: https://gitlab.com/spice-mc/pepper/-/compare/1.12.2...1.12.3
[1.12.2]: https://gitlab.com/spice-mc/pepper/-/compare/1.12.1...1.12.2
[1.12.1]: https://gitlab.com/spice-mc/pepper/-/compare/1.12.0...1.12.1
[1.12.0]: https://gitlab.com/spice-mc/pepper/-/compare/1.11.1...1.12.0
[1.11.1]: https://gitlab.com/spice-mc/pepper/-/compare/1.11.0...1.11.1
[1.11.0]: https://gitlab.com/spice-mc/pepper/-/compare/1.10.2...1.11.0
[1.10.2]: https://gitlab.com/spice-mc/pepper/-/compare/1.10.1...1.10.2
[1.10.1]: https://gitlab.com/spice-mc/pepper/-/compare/1.10.0...1.10.1
[1.10.0]: https://gitlab.com/spice-mc/pepper/-/compare/1.9.2...1.10.0
[1.9.2]: https://gitlab.com/spice-mc/pepper/-/compare/1.9.1...1.9.2
[1.9.1]: https://gitlab.com/spice-mc/pepper/-/compare/1.9.0...1.9.1
[1.9.0]: https://gitlab.com/spice-mc/pepper/-/compare/1.8.3...1.9.0
[1.8.3]: https://gitlab.com/spice-mc/pepper/-/compare/1.8.2...1.8.3
[1.8.2]: https://gitlab.com/spice-mc/pepper/-/compare/1.8.1...1.8.2
[1.8.1]: https://gitlab.com/spice-mc/pepper/-/compare/1.8.0...1.8.1
[1.8.0]: https://gitlab.com/spice-mc/pepper/-/compare/1.7.0...1.8.0
[1.7.0]: https://gitlab.com/spice-mc/pepper/-/compare/1.6.3...1.7.0
[1.6.3]: https://gitlab.com/spice-mc/pepper/-/compare/1.6.2...1.6.3
[1.6.2]: https://gitlab.com/spice-mc/pepper/-/compare/1.6.1...1.6.2
[1.6.1]: https://gitlab.com/spice-mc/pepper/-/compare/1.6.0...1.6.1
[1.6.0]: https://gitlab.com/spice-mc/pepper/-/compare/1.5.0-kokkos...1.6.0
[1.5.0-kokkos]: https://gitlab.com/spice-mc/pepper/-/compare/1.4.0-kokkos...1.5.0-kokkos
[1.5.0-native]: https://gitlab.com/spice-mc/pepper/-/compare/1.4.0-native...1.5.0-native
[1.4.0-kokkos]: https://gitlab.com/spice-mc/pepper/-/compare/1.3.0-kokkos...1.4.0-kokkos
[1.4.0-native]: https://gitlab.com/spice-mc/pepper/-/compare/1.3.0-native...1.4.0-native
[1.3.0-kokkos]: https://gitlab.com/spice-mc/pepper/-/compare/1.2.0-kokkos...1.3.0-kokkos
[1.3.0-native]: https://gitlab.com/spice-mc/pepper/-/compare/1.2.0-native...1.3.0-native
[1.2.0-kokkos]: https://gitlab.com/spice-mc/pepper/-/compare/1.1.1-kokkos...1.2.0-kokkos
[1.2.0-native]: https://gitlab.com/spice-mc/pepper/-/compare/1.1.1-native...1.2.0-native
[1.1.1-kokkos]: https://gitlab.com/spice-mc/pepper/-/compare/1.1.0-kokkos...1.1.1-kokkos
[1.1.1-native]: https://gitlab.com/spice-mc/pepper/-/compare/1.1.0-native...1.1.1-native
[1.1.0-kokkos]: https://gitlab.com/spice-mc/pepper/-/compare/1.0.1-kokkos...1.1.0-kokkos
[1.1.0-native]: https://gitlab.com/spice-mc/pepper/-/compare/1.0.1-native...1.1.0-native
[1.0.1-kokkos]: https://gitlab.com/spice-mc/pepper/-/compare/1.0.0-kokkos...1.0.1-kokkos
[1.0.1-native]: https://gitlab.com/spice-mc/pepper/-/compare/1.0.0-native...1.0.1-native
[1.0.0-kokkos]: https://gitlab.com/spice-mc/pepper/-/compare/0.0.3...1.0.0-kokkos
[1.0.0-native]: https://gitlab.com/spice-mc/pepper/-/compare/0.0.3...1.0.0-native
[0.0.3]: https://gitlab.com/spice-mc/pepper/-/compare/0.0.2...0.0.3
[0.0.2]: https://gitlab.com/spice-mc/pepper/-/compare/0.0.1...0.0.2
[0.0.1]: https://gitlab.com/spice-mc/pepper/-/compare/0.0.0...0.0.1
