#! /usr/bin/env python3

# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

import sys, subprocess, os

REF = """Opening file events.hdf5
Successfully opened 1 file(s).
Found 100 events
Reading input file
Format version of input file: 2.2.0
Creating output file
Shuffling enabled!
Start processing events ...

[--------------------------------------------------]   0.0%
[#########################-------------------------]  50.0%
[##################################################] 100.0%
... finished processing events!
Writing summary statistics"""

def main():
  result = subprocess.run([sys.argv[1], '-v', '-s', '-o', 'events-shuffled.hdf5', 'events.hdf5'],
                          capture_output=True, text=True)
  output = result.stdout.strip()
  print(output)
  return output != REF

if __name__ == "__main__":
  sys.exit(main())

