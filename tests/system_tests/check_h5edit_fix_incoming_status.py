#! /usr/bin/env python3

# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

import sys, subprocess, shutil

SKIP_RETURN_CODE = 77

def main():
  try:
    import h5py
  except ImportError:
    print("h5py is not available, skipping")
    return SKIP_RETURN_CODE

  # create an input file with the incoming-particle status codes
  # erroneously set to 1, as written by Pepper versions before 1.12.1
  shutil.copy('events.hdf5', 'events-broken-status.hdf5')
  with h5py.File('events-broken-status.hdf5', 'r+') as f:
    f['particles'][:, 1] = 1.0

  result = subprocess.run([sys.argv[1], '--fix-incoming-status',
                           '-o', 'events-fixed-status.hdf5',
                           'events-broken-status.hdf5'],
                          capture_output=True, text=True)
  if result.returncode != 0:
    print(result.stdout)
    print(result.stderr)
    return 1

  with h5py.File('events-fixed-status.hdf5') as f:
    particles = f['particles'][:]
    events = f['events'][:]
  n_ptcl_max = particles.shape[0] // events.shape[0]
  for row, particle in enumerate(particles):
    is_incoming = row % n_ptcl_max < 2
    expected_status = -1.0 if is_incoming else 1.0
    if particle[1] != expected_status:
      print(f"wrong status {particle[1]} in row {row},"
            f" expected {expected_status}")
      return 1
  return 0

if __name__ == "__main__":
  sys.exit(main())
