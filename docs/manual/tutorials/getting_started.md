# Getting started

This is a short overview of how to obtain and run Pepper.

## Installation instructions

The Pepper repository is hosted at https://gitlab.com/spice-mc/pepper
and can be cloned into the current working directory
via ssh:

```sh
git clone git@gitlab.com:spice-mc/pepper.git
```

Or, alternatively, via https:

```sh
git clone https://gitlab.com/spice-mc/pepper.git
```

Pepper's build system requires a recent version of `CMake` to be installed, v3.22.1 or later,
and a compiler that supports the C++17 standard.
The following three steps configure, build and install Pepper:

```sh
cd pepper
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target install -j 4 -DCMAKE_INSTALL_PREFIX=/path/to/install
```

Replace `/path/to/install` with the path that Pepper should be installed into.

```{note}
Note that the first `cmake` run will download some required dependencies,
which might take a few moments and requires an internet connection.
```

If `/path/to/install/bin` is in your `$PATH`, you can now display Pepper's help using `pepper -h`.


## Optional dependencies

For some functions/setups you will need to provide additional dependencies.

### `LHAPDF6`
 A very important one is `LHAPDF6`, which is needed for
  the evaluation of parton density functions (PDF) for proton-proton collisions, and/or running strong couplings.
  The configuration step, `cmake -S . -B build`, will automatically find `LHAPDF6` and enable its use with Pepper.
  For this to work the directory `<prefix>/lib/pkgconfig`
  must be included in the `PKG_CONFIG_PATH` environment variable.
  Here, `<prefix>` is the installation prefix of your `LHAPDF6` installation.
  For details on how to select a specific PDF set for a Pepper run,
  cf. the [PDF runcard options](../reference/runcard_options_pdf.md).

### `Chili`
- To make use of the full `Chili` multi-channel phase space generator. Chili can be obtained via:
```sh
git clone git@gitlab.com:spice-mc/pepper.git
```

Or, alternatively, via https:

```sh
git clone https://gitlab.com/spice-mc/pepper.git
```

For further installation information refer to the `Chili` manual. For make sure `Chili` in enabled
when running pepper, make sure the installation directory is included in the `CMAKE_PREFIX_PATH`
enviroment variable.
