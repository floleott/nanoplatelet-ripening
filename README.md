# Nanoplatelet ripening

A simulation of the growth and ripening of nanoplatelets (NPLs) in solution, by Florian Ott and David Ochsenbein (2016).

The default model is a population balance. For each platelet thickness `m` (in monolayers), it tracks how many platelets there are of each side length `L`:

- **Side lengths:** 25 discrete sizes (1 to 25 monolayers), followed by 100 increasingly wide bins that treat larger platelets as a continuum.
- **Lateral growth:** monomers attach to and detach from the narrow facets, which changes `L`.
- **Thickness growth:** attachment and detachment on the wide facets moves platelets between `m` and `m + 1`. Material that grows beyond the largest `m` is counted as lost.
- **Rates:** these follow from a nucleation barrier that depends on the facet width (the thickness `m` for lateral growth) and on the supersaturation `c/cstar`.

The equations are solved with `scipy.integrate.odeint`.

If you use this code, please cite the related publication:

> Ott, F. D.; Riedinger, A.; Ochsenbein, D. R.; Knüsel, P. N.; Erwin, S. C.; Mazzotti, M.; Norris, D. J. Ripening of Semiconductor Nanoplatelets. *Nano Letters* **2017**, *17* (11), 6870–6877. https://doi.org/10.1021/acs.nanolett.7b03191

## Files

| File | Purpose |
|---|---|
| `nplSimusFinal.py` | Class `nplSimus`: parameters, rates, nucleation barrier and `solve()` |
| `popRatesFinal.py` | `popRates()`: right-hand side of the population balance |
| `runner.py` | Command-line script that runs one simulation and saves the result |
| `analyzer_log.py` | Plots a saved result |

## Installation

Tested with Python 3.15.2 on macOS (Apple Silicon). `requirements.txt` sets the tested versions of numpy, scipy, matplotlib and seaborn as minimums.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick check

This small run takes about a minute. It uses a maximum thickness of 3, a low supersaturation and a shorter time range. It only checks that everything works: very little growth happens, so the result is not scientifically meaningful.

```sh
python -c "
import numpy as np, nplSimusFinal
Z = nplSimusFinal.nplSimus(m=3)
Z.physicalProperties['cstar'] = 0.0704
Z.modelSetup['t'] = np.logspace(-2, 10, 100)
Z.solve()
np.save('smoke.npy', Z.output)"
python analyzer_log.py smoke.npy
```

It should create `smoke.npy` and `Evolution_smoke.npy.pdf`. Underflow and overflow `RuntimeWarning`s are expected.

## Usage

### Run a simulation

```sh
python runner.py <initial concentration> <cstar> <kP>
python runner.py 1 0.00352 1e8      # the default parameters
```

**A run with the default parameters takes about 60–70 minutes** (estimated from a partial run).

| Argument | Meaning | Default in `nplSimus` |
|---|---|---|
| `initial concentration` | Initial amount of precursor, which converts to monomer. Keep it at 1 if you want to use the plots (see below). | 1 |
| `cstar` | Equilibrium concentration (bulk solubility). The code comment gives the unit as "monomer / A^3??", so it is uncertain. | 0.00352 |
| `kP` | Called "attempt frequency" in `runner.py`. In the population model it is the first-order rate of precursor-to-monomer conversion. No unit is given. | 1e8 |

The result is saved as `final.cstar<cstar>kP<kP>.npy`, for example `final.cstar0.00352kP100000000.0.npy`. The initial concentration is not part of the name, so runs that differ only in that value overwrite each other.

`runner.py` cannot change the maximum thickness, temperature or time range. For those, use the `nplSimus` class directly, as in the quick check.

### Load a result

```python
import numpy as np
data = np.load('final.cstar0.00352kP100000000.0.npy', allow_pickle=True).item()
```

`allow_pickle=True` can execute code stored in the file, so only load files you trust.

The population model saves these keys. `nt` is the number of time points and `m` is the maximum thickness.

| Key | Shape | Content |
|---|---|---|
| `t` | `(nt,)` | Time points |
| `c` | `(nt,)` | Monomer concentration |
| `Lm` | `m` × `nt` | Mean side length for each thickness [Å] |
| `Vtot` | `m+2` × `nt` | Material held as precursor (`[0]`), as monomer (`[1]`) and in platelets of thickness 1, 2, … (`[2:]`) |
| `pop_L` | `(125,)` | Side-length grid, in monolayers |
| `pop_y` | `(nt, 2+124m)` | Solution: precursor, monomer, then 124 platelet concentrations per thickness, matching `pop_L[1:]` |
| `fluxode` | `(nt, 124m)` | Time-integrated net flux from each thickness to the next, for each side length |
| `latRates`, `layerRates` | `nt` × `(m, 2, 24)` | Detachment and attachment rates (in that order) on the narrow and wide facets, for side lengths 2 to 25 |

### Plot a result

Run this from the folder that contains the result file, and pass only the file name:

```sh
python analyzer_log.py final.cstar0.00352kP100000000.0.npy
```

This writes `Evolution_<file>.pdf` with two panels over time:

- **a:** the monomer concentration (black) and the material in platelets of each thickness (colored, up to `m = 5`)
- **b:** the total platelet concentration for each thickness, without the largest one

A second figure, `Population_<file>.png`, is not created by default. It shows the platelet concentration over side length and time, with one panel per thickness, again without the largest one:

```sh
python -c "import analyzer_log; analyzer_log.contourPlots('final.cstar0.00352kP100000000.0.npy')"
```

Known limitations of the plots:

- They assume an initial concentration of 1. The values are not normalized, so for other values the `/c0` axis labels and the printed `loss` are wrong.
- They need a maximum thickness of at least 3. The evolution plot supports at most 6.
- The side-length axis in the population figure is labelled Å, but the values are in monolayers. Multiply by `h` (3.1 Å) to convert.

## Model options

### Parameters

Set these as arguments of `nplSimus(...)`, or change them in the dictionaries `physicalProperties` and `modelSetup` before calling `solve()`. The units are those in the code comments.

| Name | Meaning | Default | Unit |
|---|---|---|---|
| `T` | Temperature | 450 | K |
| `sigma` | Surface tension | 5.7 | meV/Å² |
| `kappa` | Line energy | 37 | meV/Å |
| `h` | Island/step height (one monolayer) | 3.1 | Å |
| `V0` | Molecular volume | 59.7 | Å³ |
| `rhoc` | Crystal density | 1/59.7 | monomer/Å³ |
| `cstar` | Bulk solubility | 0.00352 | uncertain, see above |
| `m` | Maximum thickness | 6 | monolayers |
| `t` | Output times | `np.logspace(-2, 20, 1000)` | s (the plots label it `τ`) |
| `params` | `[rate prefactor, kP]` | `[1, 1e8]` | not given |

### Model switches

These are entries in `modelSetup`. The models are independent, and `solve()` runs every one that is switched on.

| Switch | Default | Effect |
|---|---|---|
| `popModel` | 1 | Population balance, as described above |
| `newModel` | 0 | One mean side length per thickness instead of a size distribution. Writes `t`, `c` and `Lm`. |
| `oldModel` | 0 | Rate-equation model: 1 = first order, 2 = second order. Writes `old_cm`. |
| `twoStep` | 0 | Only for `newModel`: at time `tSplit`, divides the concentration by `rc` and multiplies the volume by `rc` |

Only the population model has been checked to run end to end on Python 3. The other two have problems:

- **They fail with the default settings**, because the default `y0` and `Nm` arrays have the wrong length for `m = 6`. Calling `scenarios('default')` first fixes this.
- **`newModel` and second-order `oldModel` still did not solve successfully** with the presets tried. `odeint` warned about "Excess work" and returned meaningless values, without stopping the script. Treat any result that comes with an `ODEintWarning` as invalid.

### Presets

`scenarios(name)` sets time points, initial conditions, platelet numbers and some of the switches. All presets are for `m = 6`. They do not change `popModel` or `newModel`, so set those yourself.

| Name | Effect |
|---|---|
| `default` | Concentration 10, with initial side lengths equal to the thickness |
| `initial3` | Concentration 1, with the platelets of thickness 3 starting at a side length of 1000 Å |
| `tSplit` | Like `default` with a shorter time range, and `twoStep` on at `tSplit = 1e-3` |
| `oldModel` | Concentration 10, no initial platelets, first-order `oldModel` on. Fails on a new object, because it does not set `Nm`; call `scenarios('default')` first. |
| `tests` | Prints Boltzmann factors of formation energies and changes nothing |

For example, to run the first-order rate-equation model on its own:

```python
import nplSimusFinal
Z = nplSimusFinal.nplSimus()
Z.scenarios('default')
Z.modelSetup['popModel'] = 0
Z.modelSetup['oldModel'] = 1
Z.solve()
print(Z.output['old_cm'])
```

## License

_TODO: no license has been chosen yet._ The source is marked "Copyright (C) 2016 Florian Ott, David Ochsenbein".
