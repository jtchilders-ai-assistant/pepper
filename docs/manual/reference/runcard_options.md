# Runcard options

Pepper's runtime behaviour is steere dynamically via runcards. The runcards must be in `.ini` format and can be supplies to pepper via:

```bash
pepper run.ini
```

## Main options
Each runcard startes with a `[main]` section, setting the process and some basic
behaviour.

```ini
[main]
process = d db -> u ub
batch_size = 100
n_batches = 10
verbosity = debug
random_seed = 1234
```

Avaiable options are:
- `process`: sets the process, string should contain `->` to separate initial and final state particles. Anti-quarks are denoted using a trailing `b`.
- `batch_size`: sets the number of events processed simultaniouly.
  - Default: ???
- `n_batches`: number of batches, each of size `batch_size` generated during the event generation.
  - Default: `0`
- `verbosity`:steers the verbosity of Pepper.
  - Default: `info`
  - Options: `error`, `warn`, `info`, `verbose`, `debug`
- `color`: Sets the colourfulness of pepper's output
  - Default: `automatic`
  - Options: `automatic`, `always`, `never`
- `device`: Setting the device number when running on cuda machines with multiple devices.
  - Default: `0`
- `seed`: Random seed used for all random numbers
  - Default: `0`
- `collision_energy`: Beam energies used for the simulation
  - Default: `14000`
- `helicity_summing`: Switch whether to sample or sum helicities
  - Default: `false`
- `helicity_integrator`: Switch whether to use the helicity integrator to improve helicity sampling. Option is ignored when summing helicities
  - Default: `true`
- `helicity_summing_options`: Options to not explicitly sum all helicities, but use symmetry reductions. `c` uses cached helicities, while `p` makes use of parity symmetry.
  - Default: ` `
  - Options: `c`, `p`, `cp`
- `mu2`: Sets the factorization and renormalisation scales.
  - Default: `m_Z^2`
  - Options: `m_Z^2`, `H_Tp^2`, `H_Tp^2/2` , `H_T^2/2`
- `fixed_alpha_s`: Used to set the qcd coupling to a constant value.
  - Default: ``


### Special cases
There are two subsections:`[main.gpu]` and `[main.cpu]` which can be used to set the batch size depending on the device used. This can be useful to use the same runcard for different architectures and can be used like so:
```ini
[main.cpu]
batch_size = 100

[main.gpu]
batch_size = 1024
```

## Events
