# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2025 Carla Lopez <calopez@student.ethz.ch>
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

from ._core import Pyper


def parse_cml_args(sys_argv):
    # Parse command line arguments
    if len(sys_argv) < 2:
        print("Usage: python {} <runcard-path> [options]".format(sys_argv[0]))
        print("Use argument --pepper-help for more information.")
        return 0

    args = ["pepper"]

    if not any("--pepper-runcard-path" in arg for arg in sys_argv):
        input_file = sys_argv[1]
        args += ["--pepper-runcard-path="+input_file]
        args += sys_argv[2:]
    else:
        # If the runcard path is already provided, just pass the rest of the arguments
        args += sys_argv[1:]

    return args


__all__ = ["Pyper", "parse_cml_args"]
