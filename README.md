# BlockGen 2

BlockGen 2 is an efficent parton-level event generator
to simulate high-energy physics at colliders such as the LHC.

Its mascot is a racing honey bee,
because both BlockGen and a bee hive embrace parallelism and efficiency.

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
cmake --build build --target test
```
To install:
```
cmake --build build --target install -DCMAKE_INSTALL_PREFIX=/path/to/install
```
To run:
```
bg2
```

# Optional dependencies

BlockGen 2 tries to find the following external packages:

- `CUDA`
- `HepMC3`
- `HDF5`
- `MPI`
- `Apes`
- `LHAPDF`

To prevent BlockGen 2 from finding those packages:
```
cmake -D<PACKAGE>_DISABLED=TRUE
```
where `<PACKAGE>` is one of the above package names in all-caps.
