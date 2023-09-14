# Proposed GPU Workflow

On the GPU, `pepper` currently offers phase-space generation with
the `Chili(basic)` generator, making use of vegas phase-space optimisation.
The perturbative matrix-elements are avaiable in the helicity-summed and
helicity-sampled configuration.

However, `pepper` does not allow to optimise vegas grids on the GPU. For
optimal performance, and initial run on the CPU should be performed to optimise
the vegas grid and optionally also the helicity integrator.

An intial run, can be performed using

```bash
install_cpu/pepper path/to/runcard.ini --init-only
```

After the inital run, the trained vegas grid will be stored in the
`pepper_cache` directory and can be used in following GPU runs, e.g. via

```bash
install_gpu/pepper path/to/runcard.ini
```

```{note}
Currently this does require two separate pepper installations, one using cuda
and one without.
```

```{note}
In this scenario, using `use_cached_results` should not be set to `true`. For
further information cf. [our topical guide](../guides/reusing_cached_results.md).
```

