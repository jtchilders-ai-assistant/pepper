#!/usr/bin/env python3

# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2026 Max Knobbe
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compare two pepper_cache directories (e.g. combined vs reference)."""

import argparse
import sys

GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare two pepper_cache directories."
    )
    parser.add_argument("dir1", help="First directory (e.g. combined)")
    parser.add_argument("dir2", help="Second directory (e.g. reference)")
    return parser.parse_args()


def read_values(path):
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    return lines


def color_for(val, thresh_green, thresh_yellow):
    if val < thresh_green:
        return GREEN
    elif val < thresh_yellow:
        return YELLOW
    return RED


def compare_rel(label, vals1, vals2):
    """Compare using relative difference."""
    print(f"  {BOLD}{label}{RESET}")
    print(f"    {'#':<4} {'Dir 1':>20} {'Dir 2':>20} {'Rel. diff':>12}")
    print(f"    {'-'*4} {'-'*20} {'-'*20} {'-'*12}")
    for i, (v1, v2) in enumerate(zip(vals1, vals2)):
        f1, f2 = float(v1), float(v2)
        rel = abs(f1 - f2) / abs(f2) if f2 != 0 else (float('inf') if f1 != 0 else 0.0)
        c = color_for(rel, 0.05, 0.2)
        print(f"    {i:<4} {v1:>20} {v2:>20} {c}{rel:>11.4%}{RESET}")


def compare_abs(label, vals1, vals2):
    """Compare using absolute difference."""
    print(f"  {BOLD}{label}{RESET}")
    print(f"    {'#':<4} {'Dir 1':>20} {'Dir 2':>20} {'Abs. diff':>12}")
    print(f"    {'-'*4} {'-'*20} {'-'*20} {'-'*12}")
    for i, (v1, v2) in enumerate(zip(vals1, vals2)):
        f1, f2 = float(v1), float(v2)
        diff = abs(f1 - f2)
        c = color_for(diff, 0.01, 0.05)
        print(f"    {i:<4} {v1:>20} {v2:>20} {c}{diff:>12.6g}{RESET}")


def main():
    args = parse_args()
    dir1 = args.dir1
    dir2 = args.dir2

    # --- event_unweighting ---
    print(f"\n{BOLD}event_unweighting{RESET}")
    eu1 = read_values(f"{dir1}/event_unweighting")
    eu2 = read_values(f"{dir2}/event_unweighting")
    n_dirs = (len(eu1) - 1) // 3

    compare_rel("expected_efficiency", [eu1[0]], [eu2[0]])
    print(f"  {DIM}mc_results: skipped (lines 1-{n_dirs}){RESET}")
    compare_rel("max_weights", eu1[n_dirs+1:2*n_dirs+1], eu2[n_dirs+1:2*n_dirs+1])
    compare_abs("selection_weights", eu1[2*n_dirs+1:3*n_dirs+1], eu2[2*n_dirs+1:3*n_dirs+1])

    # --- event_generation ---
    print(f"\n{BOLD}event_generation{RESET}")
    eg1 = read_values(f"{dir1}/event_generation")
    eg2 = read_values(f"{dir2}/event_generation")

    compare_rel("phase_space_efficiency", [eg1[0]], [eg2[0]])
    print(f"  {DIM}mc_results & abs_mc_results: skipped (lines 1-{2*n_dirs}){RESET}")

    # Selection weights
    sw1 = eg1[2*n_dirs+1:3*n_dirs+1]
    sw2 = eg2[2*n_dirs+1:3*n_dirs+1]
    compare_abs("selection_weights", sw1, sw2)

    # Helicity blocks
    hel_start = 3*n_dirs + 1
    hel1 = eg1[hel_start:]
    hel2 = eg2[hel_start:]

    idx = 0
    dir_num = 0
    while idx < len(hel1):
        n_hel = int(hel1[idx])
        hw1 = hel1[idx+1:idx+1+n_hel]
        hw2 = hel2[idx+1:idx+1+n_hel]
        compare_abs(f"helicity_weights (dir {dir_num}, n={n_hel})", hw1, hw2)
        idx += 1 + n_hel
        dir_num += 1


if __name__ == "__main__":
    main()
