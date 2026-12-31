<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Configuring Pepper without internet connectivity

Some of Pepper's dependencies are fetched automatically
during the configuration step using CMake's `FetchContent` mechanism.
On systems without external connectivity, this will fail.
The most prominent example is Kokkos,
which Pepper will download and build as an embedded dependency
if no existing installation is found
(see [Configuring Kokkos](kokkos.md)).

## Disabling automatic fetching

To prevent CMake from attempting to download any dependency,
pass `-DFETCHCONTENT_FULLY_DISCONNECTED=ON` during configuration:

``` bash
cmake -DFETCHCONTENT_FULLY_DISCONNECTED=ON -S <source-dir> -B <build-dir> [options]
```

With this option set, CMake will not attempt any network access
and will use only locally available sources.
You must therefore ensure that all required sources are already present,
either by providing existing installations of the dependencies
or by fetching the sources beforehand (see below).
For Kokkos specifically, you can point to an existing installation
via `Kokkos_ROOT`; see [Configuring Kokkos](kokkos.md) for details.

## Installing on a remote server without internet access

Pepper stores the sources of its external dependencies
in the `external/` directory of the repository.
When you configure Pepper on a machine that has internet access,
these sources are checked out automatically.
You can then transfer the repository — including the `external/` directory —
to the remote server and configure, build, and install Pepper there
without any internet connection.

The recommended workflow is:

1. On a machine with internet access,
   change to the pepper repository’s directory,
   and configure Pepper once to populate the `external/` directory:

   ``` bash
   cd <pepper-dir>
   cmake -S . -B build [options]
   ```

2. Copy the repository, including the `external/` directory,
   to the remote server.
   The following commands transfer all git-tracked files
   and then copy the `external/` directory separately:

   ``` bash
   git archive HEAD | ssh <user>@<server> "mkdir -p <pepper-dir> && tar -x -C <pepper-dir>"
   rsync -av external/ <user>@<server>:<pepper-dir>/external/
   ```

3. On the remote server, configure, build, and install Pepper
   with `FETCHCONTENT_FULLY_DISCONNECTED` enabled:

   ``` bash
   ssh <user>@<server>
   cd <pepper-dir>
   cmake -DFETCHCONTENT_FULLY_DISCONNECTED=ON -S . -B build [options]
   cmake --build build
   cmake --install build
   ```
