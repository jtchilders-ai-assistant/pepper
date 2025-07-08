from ._core import PythonInterface


def parse_cml_args(sys_argv):
    # Parse command line arguments
    if len(sys_argv) < 2:
        print("Usage: python using_pyper.py <runcard-path> [options]")
        print("Use argument --pepper-help for more information.")
        return 0

    print(sys_argv)
    args = ["pepper"]

    if not any("--pepper-runcard-path" in arg for arg in sys_argv):
        input_file = sys_argv[1]
        args += ["--pepper-runcard-path="+input_file]
        args += sys_argv[2:]
    else:
        # If the runcard path is already provided, just pass the rest of the arguments
        args += sys_argv[1:]

    return args


__all__ = ["PythonInterface", "parse_cml_args"]
