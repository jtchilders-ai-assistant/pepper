#! /usr/bin/env python3

import sys, subprocess, os

REF ="""Opening file events.hdf5
File has 100 events
Reading input file
Format version of input file: 2.0.0
Creating output file
Shuffling enabled!

[--------------------------------------------------]    0.0%
[#########################-------------------------]   50.0%
[##################################################]  100.0%"""

def main():
  result = subprocess.run([sys.argv[1], '-v', '-s', 'events.hdf5', 'events-shuffled.hdf5'],
                          capture_output=True, text=True)
  output = result.stdout.strip()
  print(output)
  return output != REF

if __name__ == "__main__":
  sys.exit(main())

