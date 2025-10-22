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
to specify event generation parameters,
i.e. which process to simulate, which collision energy to use etc.
It is usually a good idea to use a settings file (also called runcard)
for the baseline settings to use, and to use command line arguments only
to override individual settings.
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
cp <prefix>/share/pepper/examples/pp_jj.ini pepper.ini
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
by requesting zero event batches (`-n 0`):
```bash
pepper -n 0
```
The output should be similar to the following:
```{code-block}
:emphasize-lines: 2,5,7,12,13,27
🌶️ Pepper v1.3.0 (ae3c78a)
Determine paths ...
Runcard: "pepper.ini"
Data: "<prefix>/share/pepper"
Prepare parallel execution ...
None (single-threaded execution on CPU)
Initialise processes and event generation ...
Process: ppjj
PDF: NNPDF30_nlo_as_0118/0
 -> t mass = 173.07
 -> Z mass = 91.2
Run helicity configuration optimisation ...
Optimise event sampling ...
Step 1/15: 1.29973e+08 +- 1.09819e+06 pb (0.844938 %)
600075 of 763400 events are non-zero (78.6056 %)
0s elapsed, about 6s left
Step 2/15: 1.28614e+08 +- 622255 pb (0.483815 %)
1200161 of 1432800 events are non-zero (83.7633 %)
0s elapsed, about 6s left
Step 3/15: 1.28183e+08 +- 447664 pb (0.349237 %)
1800211 of 2069900 events are non-zero (86.9709 %)
1s elapsed, about 5s left
...
Step 15/15: 1.27405e+08 +- 126734 pb (0.099473 %)
9000786 of 9511400 events are non-zero (94.6316 %)
6s elapsed
Optimise event unweighting ...
Step 1/3: 1.28646e+08 +- 62604.8 pb (0.0486643 %)
3000065 of 3083800 events are non-zero (97.2847 %)
2s elapsed, about 4s left
Step 2/3: 1.28686e+08 +- 44238.3 pb (0.034377 %)
6000077 of 6167100 events are non-zero (97.2917 %)
4s elapsed, about 2s left
Step 3/3: 1.287e+08 +- 36121.7 pb (0.0280667 %)
9000077 of 9250400 events are non-zero (97.2939 %)
6s elapsed
Skipping event generation: no events requested
Finalise run ...
Please cite the references listed in "pepper_citations.tex".
```
Note that we have highlighted the status lines
of the output that denote the various run stages.
First, Pepper prints a hot chili pepper, along with versioning information.
Then it prints the various input files and paths it has used for this run.
After that, parallel execution information is printed
(here, we just run on a single CPU thread, so it prints "None").
This is followed by some basic setup information, such as the process generated
and the PDF used
(along with any particle masses taken from the PDF information).
Finally, we go through three optimization stages.
The first one determines which non-zero helicity configurations exist.
The second one optimises the event sampling.
And the third and last one optimises the event unweighting.
The event sampling and unweighting optimisations go through a number of steps.
For each one, the current cross section result is printed.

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
pepper -n 100 -Q
```
to generate 100 event batches:
```{code-block}
:emphasize-lines: 2,5,7,12
🌶️ Pepper v1.3.0 (ae3c78a)
Determine paths ...
Runcard: "pepper.ini"
Data: "<prefix>/share/pepper"
Prepare parallel execution ...
None (single-threaded execution on CPU)
Initialise processes and event generation ...
Process: ppjj
PDF: NNPDF30_nlo_as_0118/0
 -> t mass = 173.07
 -> Z mass = 91.2
Begin generating 100 event batches ...
1.28894e+08 +- 3.30832e+06 pb (2.5667 %)
1318 of 10000 events are non-zero (13.18 %)
0s elapsed
 -> Time per event: 7e-07s (5.14286e+09 events per hour)
Finalise run ...
Please cite the references listed in "pepper_citations.tex".
```
We have suppressed event output using `-Q` which is why we only get the total
cross section of the generated event sample as a result here.
In addition, timing information is printed,
such as the number of (weighted) events generated per hour.
