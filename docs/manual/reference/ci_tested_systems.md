<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Systems tested by Pepper’s CI

The following systems are regularly tested by Pepper’s CI,
to ensure that Pepper builds successfully.
Most build checks are succeeded by runtime tests
(both unit tests and systems tests, column "Tests" in the table).

Note that not all base images used are currently pinned to a specific version.
Therefore, the versions reported in the table might be outdated.
We try to update the information regularly.

| CI job               | Base image                                    | OS              | Distribution                    | CMake  | C Compiler                 | C++ Compiler               | Platform | Processor          | Kokkos | CUDA               | Tests |
|----------------------|-----------------------------------------------|-----------------|---------------------------------|--------|----------------------------|----------------------------|----------|--------------------|--------|--------------------|-------|
| Base build           | gcc                                           | Linux 5.15.154+ | Debian GNU/Linux 13 (trixie)    | 3.31.6 | GNU 15.2.0                 | GNU 15.2.0                 | x86_64   | Unknown AMD family | 4.7.1  | —                  | ✓     |
| SIMD build           | gcc                                           | Linux 5.15.154+ | Debian GNU/Linux 13 (trixie)    | 3.31.6 | GNU 15.2.0                 | GNU 15.2.0                 | x86_64   | Unknown AMD family | 4.7.1  | —                  | ✓     |
| Container base build | almalinux:9.6-20250909                        | Linux 5.15.154+ | AlmaLinux 9.7 (Moss Jungle Cat) | 3.26.5 | GNU 11.5.0                 | GNU 11.5.0                 | x86_64   | Unknown AMD family | 4.7.1  | —                  | ✓     |
| CUDA build           | nvcr\.io/nvidia/cuda:12.3.1-devel-ubuntu22.04 | Linux 6.1.75+   | Ubuntu 22.04.3 LTS              | 3.22.1 | GNU 11.4.0                 | GNU 11.4.0                 | x86_64   | Unknown P6 family  | 4.7.1  | 12.3.103 (VOLTA70) | ✓     |
| Container CUDA build | nvcr\.io/nvidia/cuda:12.8.0-devel-rockylinux9 | Linux 5.15.154+ | Rocky Linux 9.7 (Blue Onyx)     | 3.26.5 | GNU 11.5.0                 | GNU 11.5.0                 | x86_64   | Unknown AMD family | 4.7.1  | 12.8.93 (VOLTA70)  | ✓     |
| macOS build          | GitLab\.com runner tag: saas-macos-medium-m1  | macOS 15.6.1    | —                               | 4.1.1  | AppleClang 17.0.0.17000013 | AppleClang 17.0.0.17000013 | arm64    | Apple M1 (Virtual) | 4.7.1  | —                  | ✓     |
| MPI build            | p7113/openmpi4.1.0-ubuntu20.04:v1             | Linux 5.15.154+ | Ubuntu 20.04.6 LTS              | 3.28.1 | GNU 9.4.0                  | GNU 9.4.0                  | x86_64   | Unknown AMD family | 4.7.1  | —                  | —     |
| Pyper build          | python:slim                                   | Linux 5.15.154+ | Debian GNU/Linux 13 (trixie)    | 3.31.6 | GNU 14.2.0                 | GNU 14.2.0                 | x86_64   | Unknown AMD family | 4.7.1  | —                  | ✓     |
