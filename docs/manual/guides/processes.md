# Processes

## LHC processes

Pepper's focus is on those physics processes at the LHC
which have high cross sections
and appear as backgrounds in almost all physics analyses.
Therefore, on the simulation side,
large high-fidelity samples are required for these processes,
and their production takes up most of the event generation computing resources.
Currently, Pepper can generate events for the following processes:

| Process                     | Base specifier | Max. additional jets |
| --------------------------- | -------------- | -------------------- |
| Drell-Yan production        | ppee           | 5 (= ppeejjjjj)      |
| Top-antitop pair production | pptt           | 4 (= ppttjjjj)       |
| Dijet production            | ppjj           | 4 (= ppjjjjjj)       |

On request, we can consider to add support for additional processes.
In particular W boson production is a process that we can easily add on-demand.

The "Base specifier" gives the corresponding value one can use to select
the process using the `[main]` section
of the runcard (see [](../reference/runcard_options_main.md)),
or by the `-p|--process` command line option
(see [](../reference/cmd_line_interface.md)).

Additional `j` characters can be appended to add additional final-state jets.
The current maximum number of jets are given in the table above.
This restriction is purely technical.
Please contact us if you need to generate events with higher jet multiplicities,
and we will try to add the required process data files.

As an example, to select Drell-Yan production
in association with 4 additional jets,
add the line `process = ppeejjjj` in the `[main]` section of the runcard,
or use `pepper --process ppeejjjj` on the command line.

## Partonic channels

All of the above assumes that you want to generate events
for physical processes,
for which all contributing partonic channels are summed over.

If you need to generate events for a single partonic channel instead,
you can specify this by giving a whitespace-separated list of particles
using `->` to separate initial- and final-state particles.
An example would be `d db -> u ub`. More than one
channel can be specified by giving them as a comma-separated list,
e.g. `d db -> u ub, d db -> c cb, ...`.
As whitespace is involved,
you need to use quotation marks on the command line,
e.g. `pepper --process `d db -> u ub`.

## Partonic channel files

No contents yet.
