#! /usr/bin/env python3

import sys, subprocess, os

REF = """Data objects in events.hdf5
	Number of events: 100
	Number of weights: 1"""

def main():
  result = subprocess.run([sys.argv[1], 'events.hdf5'],
                          capture_output=True, text=True)
  output = result.stdout.strip()
  return output != REF

if __name__ == "__main__":
  sys.exit(main())

