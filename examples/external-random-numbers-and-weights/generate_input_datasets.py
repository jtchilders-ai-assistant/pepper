# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2025 Max Knobbe
#
# SPDX-License-Identifier: GPL-3.0-or-later

# small example to generate random number file that can be read in by Pepper
import h5py
from numpy import random, ones

def main():
    filename = "random_numbers.hdf5"
    n_ptcl = 4
    # For each point/event,
    # generate random numbers for the usual 3n-4 d.o.f. for a process
    # with n final-state particles,
    # plus two random numbers for the longitudinal momentum fractions
    # of the initial-state particles,
    # plus one random numbers for the selection of the helicity configuration.
    n_rans = 3 * (n_ptcl - 2) - 4 + 2 + 1
    # Generate 10 points,
    # corresponding to the 10 events requested in pepper.ini.
    # Note that the number of points and random numbers per point
    # defined here corresponds exactly to what Pepper needs,
    # but one could also simply generate more random numbers in each dimension,
    # Pepper simply selects the subset it needs from the dataset.
    # Generating less random numbers than needed, however,
    # would result in a crash.
    n_pts = 100

    random.seed(0)

    with h5py.File(filename, "w") as f:
        # Note that the following version data does not correspond
        # to the versioning used by LHEH5 event files written out by Pepper;
        # because it does not claim to be complete event file.
        # Instead, it's a phase-space points file, which is different
        # and has a different structure even though
        # there is some overlap in the structure of the stored datasets.
        #
        # Here is a short Changelog for the output file versions:
        # - v2.0.0: The "rans" dataset has been renamed to "randomNumbers",
        #   as this is the name used by Pepper when writing random numbers.
        #   For the same reason, the "nrans" and "nptcl" keys
        #   in the "procInfo" dataset have been renamed to "numRandomNumbers"
        #   and "npLO", correspondingly.
        #
        version_data = [2, 2, 0]
        f.create_dataset("version", data = version_data, dtype='int')

        # process data
        proc_data_keys = ["procId", "npLO", "numRandomNumbers"]
        # NOTE: We use 0 as procId, because Pepper's random number reading only
        # supports a single subprocess. Process groups are not yet supported.
        proc_data = [0, n_ptcl, n_rans]
        dataset = f.create_dataset("procInfo", data = proc_data, dtype="f")
        dataset.attrs["properties"] = proc_data_keys

        # generate and store random numbers data
        random_numbers = random.random(size=(n_pts, n_rans))
        f.create_dataset("randomNumbers", data=random_numbers, dtype="float64")

        # generate and store (dummy) phase-space weights
        weights = ones(shape = n_pts)
        dataset = f.create_dataset("weights", data=weights, dtype="float64")

if __name__ == "__main__":
    main()
