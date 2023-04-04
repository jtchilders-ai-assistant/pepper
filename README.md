# Pepper

Pepper
(**P**ortable **E**ngine for the **P**roduction of **P**arton-level **E**vent **R**ecords)
is an efficent parton-level event generator
to simulate high-energy physics at colliders such as the LHC.

Pepper's mascot is a racing honey bee,
because both Pepper and a bee hive embrace parallelism and efficiency.

````
        \\//
 (((  -<(((°)
        ´´´
````

Configuring the project requires `CMake` v3.22.1,
`git` and a compiler supporting C++17.

To configure:
```
cmake -S . -B build
```
To build:
```
cmake --build build
```
To test:
```
ctest --test-dir build
```
To install:
```
cmake --build build --target install -DCMAKE_INSTALL_PREFIX=/path/to/install
```
To run:
```
pepper [<path/to/pepper.ini>]
```

# Optional dependencies

During configuration,
Pepper tries to find the following external packages:

- `CUDA`
- `HepMC3`
- `HDF5`
- `MPI`
- `Chili`
- `LHAPDF`

Use the following option to manually specify
the location of a package,
e.g. if it is not in a standard location:
```
cmake -D<PACKAGE>_ROOT=/path/to/package/prefix
```
The exception is `LHAPDF`. In this case,
instead of setting `<PACKAGE_ROOT>`,
make sure that the directory containing
the file `lhapdf.pc` is included in the `PKG_CONFIG_PATH` environment variable.

You can prevent Pepper from trying to find these packages:
```
cmake -D<PACKAGE>_DISABLED=TRUE
```

For both `<PACKAGE>_ROOT` and `<PACKAGE>_DISABLED` options,
`<PACKAGE>` is one of the above listed packages,
and must be given case-sensitively,
i.e. `HepMC3_ROOT` is correct,
while `HEPMC3_ROOT` is incorrect and will have no effect.
