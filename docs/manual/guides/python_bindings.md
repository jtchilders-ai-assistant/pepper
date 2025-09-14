<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
SPDX-FileCopyrightText: © 2025 Carla Lopez

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Python bindings

Pyper is Pepper’s Python interface.
It enables to directly access Pepper’s portable matrix element calculations
and cross section evaluations from an external Python app,
cutting out the need to read/write event files from disk storage.

By giving access to Pepper’s batch-based on-device calculations,
Pyper integrates naturally into machine learning workflows
for training phase-space sampling models or matrix-element surrogate models.

The implementation fully preserves Pepper’s features
such as optimization and diagnostics,
while exposing a user-friendly API
that makes the system more accessible and extensible,
enabling Pepper's deeper integration into the HEP toolchain.  

Pyper provides Pepper’s Python API
using [Pybind11](https://pybind11.readthedocs.io/en/stable/). 
Pybind11 is a lightweight header-only library
that enables interoperability between C++ and Python
by exposing C++ types in Python and vice versa.
Pepper usually
generates uniformly distributed random numbers internally
and then uses Vegas to remap these numbers
to perform efficient phase-space sampling.
With Pyper, the user can instead
provide their own externally generated random numbers,
including those drawn from custom distributions.

## Installation

Pepper is built and compiled using CMake.
Pyper is built as one of the default targets.
Note that the Position-Independent Code (PIC) compiler flag is used
when Pyper is enabled, which is a technical requirement.
During the CMake configuration,
the current Python environment is queried via a Python system call.
Shared object files for Pyper are then compiled
based on the detected Python version.

The Pyper shared object is installed
to the same installation prefix as Pepper.
Once installed, the user should update their `PYTHONPATH` environment variable
so that the `pyper` python package can be located and used.
This can be done as follows:
```bash
export PYPERPATH=$(python -c "from distutils import sysconfig as sc; \
    print(sc.get_python_lib(prefix='', plat_specific=True))")
export PYTHONPATH="$PYPERPATH:$PYTHONPATH"
```

## Data transfer

Pepper relies on Kokkos to manage arrays through its `Views` class
and memory space specification, which provides a unified abstraction
over CPU and GPU usage. 
Pyper was designed to ensure that the arrays allocated in Python
retain their original device placement and can be used
to perform calculations in C++.
In practice, input arrays (random numbers)
and output arrays (squared matrix elements or cross section)
are created in Python and passed by reference
through the `process_batch` function. 
Some copying of the input data is unavoidable,
since the random numbers corresponding to phase space points
are only a subset of a larger array used by Pepper.
However, for outputs, no copying is necessary:
the pointer of the output array in Pepper
is redirected to the output array pointer provided by Pyper.

## Function descriptions

We provide a description of the most important functions:

- **Constructor**:
  The constructor of the Python object calls the function `createSettings`
  to parse the arguments from Python to C++
  and to instantiate a new object of the class.  
  Pyper's constructor requires a list of arguments,
  where the first one must be the string `pepper`.
  If a runcard is specified,
  it should be included as `--pepper-runcard-path=<runcard\_path>`.
  To simplify usage and prevent crashes,
  Pyper provides a helper function, `parse\_cml\_args`.
  A file under the sudirectory `examples` in the Pepper repository
  contains an example that demonstrates the use of the library,
  which can be used running the command
  `python main.py (runcard\_path) arguments...`

- **Optimize**:
  This optional step follows initialization and performs tasks
  related to event sampling optimization.
  These include adjusting the Vegas bins (if enabled),
  setting the helicity-configuration weights,
  and determining the channel-selection weights for the various subprocesses.
  Once the optimization is complete,
  the Vegas grids and selection weights are frozen.
  At this stage, a large number of additional events are generated
  to determine the maximum event weight required for unweighting
  (which translates to estimating the total cross section).
  
  To avoid repeating this computational intensive procedure,
  the optimization results can be written to files and reused in later runs.
  This caching mechanism significantly reduces runtime for complex processes.
  Note that the optimization step will not take user-provided input numbers,
  but will use the default uniform distribution generated internally by Pepper.
    
- **Process batch**:
  The process batch function is the main function of interest.  
  It reuses existing Pepper functions as a back-end
  to compute the matrix elements of a given process.
  The main difference with Pepper is that in this context,
  we process one batch at a time,
  so the loop over batches must be done in the Python layer.

  The user should pass the pointers of an array for inputs
  and an array for outputs, of type `uintptr_t`.
  If using Pytorch, the pointer is simply obtained
  using the function `torch.Tensor.data_ptr`.
  From numpy, you can also retrieve it using
  the [`ctypes` library](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.ctypes.html),
  with the function `numpy.ndarray.ctypes.data_as`.
  Since we are working with pointers,
  the size of the array must also be given as an argument.
  The function has a check to verify that the size of the array
  specified by the user is the expected size.
  If the input contains a uniform distribution of random numbers,
  Pyper should replicate statistically the results of Pepper.
  In the context of ML training applications,
  this function can serve as the learning function inside the training loop. 

- **Finalize**:
  This method resets the internal implementation pointer,
  ensuring that all associated resources are de-allocated
  and that the object is left in a clean state. 
  After calling this function, no further computations should be performed
  in the Python process because
  [the behavior after finalizing MPI is undefined](https://docs.open-mpi.org/en/v5.0.x/man-openmpi/man3/MPI_Finalize.3.html).
  In such cases, the process must be closed. 
  This function is also optional,
  since objects will anyway be destructed once the process is closed.
