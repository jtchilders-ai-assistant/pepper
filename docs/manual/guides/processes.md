<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Processes

Before discussing the physics processes currently supported by Pepper,
we stress that all processes are currently available at leading order only.

## LHC processes

Pepper's focus is on those physics processes at the LHC
which have high cross sections
and appear as backgrounds in almost all physics analyses.
Therefore, on the simulation side,
large high-fidelity samples are required for these processes,
and their production takes up most of the event generation computing resources.
Currently, Pepper can generate events for the following processes:

| Process                        | Initial and final states                                                                    | Base specifier        | Max. additional jets $n$ | Process files without color data[^nocolor]   | $\alpha_{\text{ew}}$ order | $\alpha_\text{s}$ order |
| ------------------------------ | ------------------------------------------------------------------------------------------- | --------------------- | ------------------------ | -------------------------------------------- | -------------------------- | ----------------------- |
| Dijet production               | $\text{pp} \to (2 + n)\,\text{jets}$                                                        | ppjj                  | 3 (= ppjjjjj)            | ppjjjjjj                                     | 0                          | 2$\ldots$6              |
| W-boson production             | $\text{pp} \to (\text{e}^-\bar{\nu}_\text{e}$ or $\text{e}^+\nu_\text{e}) + n\,\text{jets}$ | ppev                  | 5 (= ppevjjjjj)          | ppevjjjjjj, `w6j_max_n_quarks_4.csv`[^maxq] | 2                          | 0$\ldots$6              |
| W$^-$-boson production         | $\text{pp} \to \text{e}^-\bar{\nu}_\text{e} + n\,\text{jets}$                               | ppwm                  | 5 (= ppwmjjjjj)          | ppwmjjjjjj                                   | 2                          | 0$\ldots$6              |
| W$^+$-boson production         | $\text{pp} \to \text{e}^+\nu_\text{e} + n\,\text{jets}$                                     | ppwp                  | 5 (= ppwpjjjjj)          | ppwpjjjjjj                                   | 2                          | 0$\ldots$6              |
| Charged-lepton pair production | $\text{pp} \to \text{e}^+ \text{e}^- + n\,\text{jets}$                                      | ppee                  | 5 (= ppeejjjjj)          | ppeejjjjjj, `z6j_max_n_quarks_4.csv`[^maxq] | 2                          | 0$\ldots$6              |
| Neutrino pair production       | $\text{pp} \to \nu_\text{e} \, \bar{\nu}_\text{e} + n\,\text{jets}$                         | ppvv                  | 5 (= ppvvjjjjj)          | `vv6j_max_n_quarks_4.csv`[^maxq]            | 2                          | 0$\ldots$6              |
| Z b$\bar{\text{b}}$ production | $\text{pp} \to \text{e}^+ \text{e}^- \, \text{b}\bar{\text{b}} + n\,\text{jets}$[^zbb]     | ppzbb                 | 4 (= ppzbbjjjj)          |                                              | 2                          | 2$\ldots$6              |
| ZZ production                  | $\text{pp} \to \text{e}^+ \text{e}^- \mu^+ \mu^- + n\,\text{jets}$                          | ppeemumu              | 5 (= ppeemumujjjjj)      |                                              | 4                          | 0$\ldots$5              |
| ZZ production                  | $\text{pp} \to \text{e}^+ \text{e}^- \text{e}^+ \text{e}^- + n\,\text{jets}$                | ppeeee                | 5 (= ppeeeejjjjj)        |                                              | 4                          | 0$\ldots$5              |
| Top-quark pair production      | $\text{pp} \to \mathrm{t}\bar{\mathrm{t}} + n\,\text{jets}$                                 | pptt                  | 4 (= ppttjjjj)           |                                              | 0                          | 2$\ldots$6              |

On request, we can consider to add support for additional processes.

The "Base specifier" gives the corresponding value one can use to select
the process using the `[main]` section
of the runcard (see [](../reference/runcard_options_main.md)),
or by the `-p|--process` command line option
(see [](../reference/cmd_line_interface.md)).

Additional `j` characters can be appended to add additional final-state jets.
The "Max. additional jets" column gives the highest multiplicity
for which Pepper ships complete process data.
Some higher multiplicities are shipped in part,
as listed in the "Process files without color data" column,
see [](#guide-processes-without-color-data).
This restriction is purely technical.
Please [contact us](../about/contact.md)
if you need to generate events with even higher jet multiplicities,
and we will try to add the required process data files.

```{note}
The `ppev` specifier sums over both W-boson charges,
i.e. an event sample generated with it contains
both $\text{e}^-\bar{\nu}_\text{e}$ and $\text{e}^+\nu_\text{e}$ final states.
Use `ppwm` or `ppwp` instead if you want to generate
a single charge in isolation.
```

```{note}
Jets are understood to be QCD-only jets;
as Pepper is a parton-level event generator, this simply means
that a jet is an (anti-)quark or a gluon which passes all the jet cuts.
In particular, photons are not included in the jet definition.
```

As an example, to select Drell-Yan production
in association with 4 additional jets,
add the line `process = ppeejjjj` in the `[main]` section of the runcard,
or use `pepper --process ppeejjjj` on the command line.
Similarly, $\text{e}^+ \text{e}^- \mu^+ \mu^-$ production
in association with 2 additional jets is selected
with `process = ppeemumujj`.

(guide-processes-without-color-data)=
## Process files without color data

Besides the process files,
Pepper needs color factor data to evaluate the matrix elements of a process.
For the processes listed in the "Process files without color data" column above,
Pepper ships the process file only,
since their color data would considerably increase the size
of every Pepper installation.
These processes can be selected like any other process.
At the first run, Pepper then calculates the missing color factors
with FORM, see the FORM sections of
[](../tutorials/getting_started-native.md)
and [](../tutorials/getting_started-kokkos.md),
and writes them into its data directory,
such that subsequent runs can reuse them.
Note the following:

- The data directory must be writable.
  If it is not, e.g. for a system-wide installation,
  set the `PEPPER_DATA_PATH` environment variable
  to a writable copy of the data directory.
- With eight external particles,
  calculating the color factors takes a long time.
  We therefore provide the precomputed color data
  as separate tarballs, which can be downloaded
  from [Zenodo](https://zenodo.org/records/24664030)
  along with the process data shipped with Pepper:

  | Processes                                           | Tarball                                                                                                                               |
  | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
  | ppjjjjjj                                            | [`pepper_data-6j.tar.gz`](https://zenodo.org/records/24664030/files/pepper_data-6j.tar.gz?download=1)                                 |
  | ppevjjjjjj, ppwmjjjjjj, ppwpjjjjjj                  | [`pepper_data-w6j.tar.gz`](https://zenodo.org/records/24664030/files/pepper_data-w6j.tar.gz?download=1)                               |
  | `w6j_max_n_quarks_4.csv`                            | [`pepper_data-w6j_max_n_quarks_4.tar.gz`](https://zenodo.org/records/24664030/files/pepper_data-w6j_max_n_quarks_4.tar.gz?download=1) |
  | ppeejjjjjj                                          | [`pepper_data-z6j.tar.gz`](https://zenodo.org/records/24664030/files/pepper_data-z6j.tar.gz?download=1)                               |
  | `z6j_max_n_quarks_4.csv`, `vv6j_max_n_quarks_4.csv` | [`pepper_data-z6j_max_n_quarks_4.tar.gz`](https://zenodo.org/records/24664030/files/pepper_data-z6j_max_n_quarks_4.tar.gz?download=1) |

  Each tarball extracts into a directory named after it,
  e.g. `pepper_data-w6j/`.
  To use the color data, extract its files
  directly into Pepper's data directory
  (or into the directory given by `PEPPER_DATA_PATH`) instead,
  e.g. with

  ```
  tar xzf pepper_data-w6j.tar.gz --strip-components=1 -C <data directory>
  ```

  Pepper prints the data directory it uses at the beginning of each run.

(guide-processes-partonic-channels)=
## Partonic channels

All the above assumes that you want to generate events for physical processes,
for which all contributing partonic channels are summed over.

If you need to generate events for a single partonic channel instead,
you can specify this by giving a whitespace-separated list of particles
using `->` to separate initial- and final-state particles.
An example would be `d db -> u ub`. More than one
channel can be specified by giving them as a comma-separated list,
e.g. `d db -> u ub, d db -> c cb, ...`.
Apart from all QCD only processes, Pepper also supports processes
with up to two lepton pairs, such as `e+ e- -> u ub`, `u db -> e+ ve g`,
or `d db -> e+ e- mu+ mu-`.
As whitespace is involved,
you need to use quotation marks on the command line,
e.g. `pepper --process "d db -> u ub"`.
To avoid the need for quotation marks,
you can use instead use underscores `_` to separate particles,
and double underscores to separate the initial- and the final-state particles:
`pepper --process d_db__u_ub`.

(guide-processes-partonic-channel-files)=
## Partonic channel files

The process data files shipped with Pepper, e.g. `3j.csv`,
are plain-text files listing all partonic channels of a process.
Each line contains a group index and a partonic channel,
separated by a comma, e.g.

```
0, g g -> g g g
1, g g -> g b bb
1, g g -> g c cb
```

Lines starting with `#` are ignored.
Channels with the same group index have the same squared matrix element,
which Pepper therefore evaluates only once,
for the first channel of the group.

To use a process file, give its name as the process,
e.g. `process = 3j.csv`.
Pepper first looks for the file relative to the current working directory,
and then in its data directory.
This way, you can also pass your own process files.


[^nocolor]: Pepper ships these process files without the corresponding
color factor data,
see [](#guide-processes-without-color-data).

[^maxq]: At this multiplicity,
the number of quarks in the process is limited to four.
Note that we can easily add support for the complete process on demand.
If your application requires it,
please [get in touch with us](../about/contact.md).

[^zbb]: The process data are intended for the four-flavour scheme,
i.e. with massive b quarks, which are therefore not present
in the initial state.
Set e.g. `b.mass = 4.92` in the `[model]` section of the runcard,
see [](../reference/runcard_options_model.md).
