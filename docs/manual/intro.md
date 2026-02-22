<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Introduction

Pepper
(**P**ortable **E**ngine for the **P**roduction of **P**arton-level **E**vent **R**ecords)
is an efficient parton-level event generator to simulate high-energy physics
at colliders such as the Large Hadron Collider (LHC).
It is scalable from a laptop to large High Performance Computing (HPC) clusters.

If you have a question that is not covered in this manual,
please [get in touch](./about/contact.md).

```{admonition} The Kokkos and native variants of Pepper
Pepper versions has come in two variants
from version 1.0.0 to version 1.5.0.
The main or Kokkos variant uses [Kokkos](https://github.com/kokkos/kokkos)
to provide cross-platform support with parallel algorithm implementations.
It is the only version further developed since version 1.6.0.
The now retired native variant allows to either compile natively
for running serially on a CPU, or to compile using the Nvidia CUDA API
for supported GPU.
Below you can find tutorials for getting started for both variants.
```

```{tableofcontents}
```
