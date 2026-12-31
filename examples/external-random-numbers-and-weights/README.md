<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>

SPDX-License-Identifier: GPL-3.0-or-later
-->

A small example for reading in externally provided random numbers
and their associated weights, which could represent the Jacobian
for non-uniform random numbers.

You can run it as follows.
First, generate a dataset containing random numbers and weights:

```
python generate_input_datasets.py
```

The output is written to `random_numbers.hdf5`.
It can be inspected using `h5dump random_numbers.hdf5`.
Next, we use it as an input dataset for an event generation run:

```
pepper
```

This will use the runcard `pepper.ini`, which sets everything up
to 1) read in data from `random_numbers.hdf5`,
and also 2) to write out data in the same format.
This allows us to run a closure test like this:

```
h5diff -p 1e-12 -v random_numbers.hdf5 pepper_events.hdf5 /randomNumbers
```

This compares the random numbers stored in the input and the output files.
Since we disable further remapping using the `optimizer = None` setting
in the runcard, they must be identical.
Therefore, the `h5diff` command should report no differences
and return successfully with a return code equal to 0,
which can be printed using `echo $?`.

Note that the closure test as described is run in Pepper’s CI.
