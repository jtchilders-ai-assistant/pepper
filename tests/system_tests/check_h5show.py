#! /usr/bin/env python3

import sys, subprocess, os

REF = """Data objects in events.hdf5
	Number of events: 100
	Uses compression: 0
	Process type: 2 -> 2
	Beam type: {2212,2212}
	Beam energy: {7000,7000}
	Number of weights: 1"""

def main():
  result = subprocess.run([sys.argv[1], 'events.hdf5'],
                          capture_output=True, text=True)
  output = result.stdout.strip()
  return output != REF

if __name__ == "__main__":
  sys.exit(main())

