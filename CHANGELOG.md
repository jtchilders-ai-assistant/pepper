# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

No unreleased changes logged yet.

## [1.0.0-native] [1.0.0-kokkos] - 2023-11-13

Version 1.0.0 comes in a "native" (= not Kokkos-based, with native CUDA
support) and a Kokkos-based variant.

A description of changes with respect to 0.0.3 will be given here soon.

## [0.0.3] - 2023-09-28

This is the first version which is fully usable to generate complete
input for Sherpa and Pythia. It should therefore be close to a public
release now, barring of course some optimisation improvements and
bugfixes that might become necessary towards working to the release.

### Added

- Support for using host-only Chili when otherwise running on device
- Beam energy setting
- Compatibility of HDF5 output with the Sherpa reader
- Full PDF and beam information in HepMC3 output
- Cross section information in HDF5 output (in the "/generatedResult" field)
- LHEF event output
- Leading colour configuration information in event output
- VEGAS-optimised t-channel (plus one s-channel) integrator "Chili(mild)" with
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
- Only stop optimisation/integration when all processes have been sampled at
  least once
- Fix read-in of selection weights
- Fix too low output precision of cached results
- Fix bug when returning a zero standard deviation/variance if the number of
  trials is one
- Fix non positive definite standard deviation (and hence selection weights)
- Use correct scale information in HDF5 output
- Improve heuristics to set beams in HDF5 output
- Increase FORM max. term number to fix colour factor generation bug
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
- Fix accidental correlation in the random flavour channel selection
- Fill correct scales and couplings in various output formats

### Changed

- Scale min. number of nonzero events per optimisation/integration step with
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
- Cache the non-zero helicity configuration, which speeds up initialisation of
  subsequent runs in particular on the device

## [0.0.2] - 2023-03-29

This is the first version capable of dynamic scale setting, which should
allow us to generate practically useful results now.

Important bugfixes include the calculation of phi (which affected the
application of cuts and thus physics results), fixing the unweighting
for processes with more than process flavour group, and properly
enabling the cache of Chili results (which also includes a fix on the
Chili side).

## [0.0.1] - 2023-03-11

This is the first version capable of generating physical (parton-level)
LHC events, with the last building block being the proper symmetrisation
of the initial state.

[Unreleased]: https://gitlab.com/spice-mc/pepper/-/compare/1.0.0-native...main
[1.0.0-native]: https://gitlab.com/spice-mc/pepper/-/compare/0.0.3...1.0.0-native
[1.0.0-kokkos]: https://gitlab.com/spice-mc/pepper/-/compare/0.0.3...1.0.0-kokkos
[0.0.3]: https://gitlab.com/spice-mc/pepper/-/compare/0.0.2...0.0.3
[0.0.2]: https://gitlab.com/spice-mc/pepper/-/compare/0.0.1...0.0.2
[0.0.1]: https://gitlab.com/spice-mc/pepper/-/compare/0.0.0...0.0.1
