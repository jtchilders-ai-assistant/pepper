#! /usr/bin/env python3

# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

import sys, subprocess, os

REF = """Data objects in events.hdf5
	Number of events: 100
	Uses compression: 0
	Has random numbers: 1
	Process type: 2 -> 2
	Beam type: {2212,2212}
	Beam energy: {6800,6800}
	Number of weights: 3"""

def main():
  result = subprocess.run([sys.argv[1], 'events.hdf5'],
                          capture_output=True, text=True)
  output = result.stdout.strip()
  return output != REF

if __name__ == "__main__":
  sys.exit(main())

