<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Running Pepper for the first time

If you followed one of the Getting Started tutorials,
`<prefix>/bin` is now in your shell's `PATH` environment variable,
where `<prefix>` denotes the path
to the installation directory used for Pepper.

In that case, your shell can find the `pepper` command.
You can confirm this by displaying Pepper's help:
```bash
pepper -h
```

If you have not set up your `PATH`,
you must specify the path to the `pepper` command:
```bash
<prefix>/pepper -h
```

Command line arguments and/or a settings file can be used
to specify event generation parameters:
which process to simulate, which collision energy to use, and so on.
It is usually a good idea to use a settings file (also called runcard)
for the baseline settings to use, and to use command line arguments only
to override a few individual settings.
Pepper will automatically look for a runcard
with the filename `pepper.ini` in the current working directory,
but you can also specify a custom runcard path:
```bash
pepper <runcard_path>
```

For your first run, create an empty directory
and copy one of Pepper's example runcards as a starting point:
```bash
mkdir my_first_pepper_run
cd my_first_pepper_run
cp <prefix>/share/pepper/examples/pp_eej.ini pepper.ini
```
This is a runcard to simulate dijet production at the LHC.
If you have a look inside the file,
you will only find a few setting lines.
Indeed, Pepper will rely on many physical and technical default settings.
To find out more,
you can inspect `<prefix>/share/pepper/examples/defaults.ini`.
In this example runcard,
all settings are specified,
and explicitly set to their respective defaults.

If run for the first time for a given setup,
Pepper must first do various optimizations
to prepare for the actual event generation.
The results of this optimization are written
into the subdirectory `pepper_cache`,
such that the optimization can be reused
in subsequent runs.

```{admonition} Keeping event generation directories separate
Pepper uses different caches for different processes,
but otherwise it is the responsibility of the user
to make sure that a given cache is still valid
after changing event generation settings.
In doubt you might want to remove cached results first
to regenerate them in the next run,
or use a different working directory altogether.
For more detailed information,
see [](../guides/reusing_cached_results.md).
```

Let's run the optimization,
but skip event generation for now
by requesting zero events (`-N 0`):
```bash
pepper -N 0
```
The output should be similar to the following:
```{code-block}
:emphasize-lines: 1,3,7,11,24,25,32,38,39
Pepper 🌶️
1.10.0 (c80817b0)
Determine paths ...
Runcard: "pepper.ini"
Data: "/Users/eno/.local/share/pepper"
Cache: "pepper_cache"
Prepare parallel execution ...
Kokkos configuration:
 -> Host Serial Execution Space:
 ->   KOKKOS_ENABLE_SERIAL: yes
Initialise processes and event generation ...
Process: "ppeej" at √s = 13600 GeV
PDF: NNPDF30_nlo_as_0118/0
 -> t mass = 173.07
 -> Z mass = 91.2
EW scheme: alpha_QED-m_Z-sin(theta_W) with complex mass scheme
Input parameters: alpha_QED, Weinberg angle theta_W, and Z boson mass and decay width
Derived parameters: W mass and decay width
 -> alpha_QED = 0.00776385
 -> sin2_theta_W = (0.23113,0)
 -> cos2_theta_W = (0.76887,-0)
 -> W mass = 79.9689
 -> W width = 2.18792
Run helicity configuration optimisation ...
Optimise event sampling ...
 1/15:   4.338e+2 pb   +-   3.956e+0 pb,   0.912 %, <1s elapsed,  6s remaining
 2/15:   4.357e+2 pb   +-   2.247e+0 pb,   0.516 %, <1s elapsed,  5s remaining
 3/15:   4.376e+2 pb   +-   1.622e+0 pb,   0.371 %,  1s elapsed,  5s remaining
...
15/15:   4.393e+2 pb   +-   0.484e+0 pb,   0.110 %,  6s elapsed
 -> Expected overall phase-space efficiency: 100.000 %
Optimise event unweighting ...
  1/3:   4.386e+2 pb   +-   0.638e+0 pb,   0.145 %,  2s elapsed,  4s remaining
  2/3:   4.384e+2 pb   +-   0.452e+0 pb,   0.103 %,  4s elapsed,  2s remaining
  3/3:   4.383e+2 pb   +-   0.369e+0 pb,   0.084 %,  6s elapsed
 -> Expected overall unweighting efficiency: 2.882 %
 -> Expected overall combined phase-space and unweighting efficiency: 2.882 %
Skipping event generation: no events requested
Finalise run ...
Please cite the references listed in "pepper_citations.tex".
```
Note that we have highlighted the status lines
of the output that denote the various run stages.
First, Pepper prints its name and a hot chili pepper,
along with versioning information.
Then it prints the various input files and paths it has used for this run.
After that, parallel execution information is printed
(here, we configured for running on a single CPU thread,
so Kokkos only reports that it uses its "SERIAL" execution space).
This is followed by some basic setup information,
such as the process generated, the PDF used
(along with any particle masses taken from the PDF information),
and the electroweak scheme and parameters used.
Finally, we go through three optimization stages.
The first one determines which non-zero helicity configurations exist.
The second one optimises the event sampling.
And the third and last one optimises the event unweighting.
The event sampling and unweighting optimisations go through a number of steps.
For each one, the current cross section result and the remaining time are printed.

```{admonition} Event sampling cross sections
In the first few event sampling optimisations steps,
the sampler has not yet adapted adequately to the integrand.
Therefore, the estimates are not yet reliable.
This usually has an imprint on the cross section estimate
of the entire event sampling optimisation stage.
Only the estimated cross sections
of the event unweighting optimisation stage
and the actual event generation
can be considered reliable.
```

Let's generate some events next.
Run
```bash
pepper -N 1k -Q
```
to generate at least 1000 unweighted events[^atleastevents]:
```{code-block}
:emphasize-lines: 1,4,11
Pepper 🌶️
1.10.0 (c80817b0)
...
Generate events ...
Target: no. of non-zero events >= 1000 (approximately)
449.398 +- 15.5479 pb (3.45972 %)
1003 of 35400 events are non-zero (2.83333 %)
35ms elapsed, 0s remaining
 -> Time per weighted event: 9.98333e-07s (3.60601e+09 events per hour)
 -> Time per unweighted event: 3.52353e-05s (1.0217e+08 events per hour)
Finalise run ...
Please cite the references listed in "pepper_citations.tex".
```
We have suppressed event output using `-Q` which is why we only get the total
cross section of the generated event sample as a result here.
In addition, timing information is printed,
such as the number of weighted/unweighted events generated per hour.

[^atleastevents]: Pepper might generate not exactly
the number of (non-zero) events specified by the user, but a few more than that.
The reason is that Pepper typically processes batches of events,
and it can not know exactly how many events survive the phase-space cuts
and the unweighting for each batch.
It will stop as soon as the number of (non-zero) events generated
is equal or greater than the number specified by the user.
