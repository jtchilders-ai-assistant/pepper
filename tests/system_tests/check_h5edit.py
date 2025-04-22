#! /usr/bin/env python3

import sys, subprocess, os

REF ="""Opening file events.hdf5
File has 100 events
Reading input file
Format version of input file: 2.0.0
Creating output file
Loading shuffled events
Writing events"""

def main():
  result = subprocess.run([sys.argv[1], '-v', '-s', 'events.hdf5', 'events-shuffled.hdf5'],
                          capture_output=True, text=True)
  output = result.stdout.strip()
  return output != REF

if __name__ == "__main__":
  sys.exit(main())

