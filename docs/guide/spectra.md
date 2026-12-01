# X-ray spectra

A `fc.Spectrum` holds photon energies `s.x` (keV) and relative fluence `s.y`. You can calculate kV spectra analytically, load tabulated MV spectra, use SpekPy, or supply your own.

## kV spectra from the tungsten-anode model

```python
import fastcat as fc

s = fc.calculate_spectrum(120, 12, 3, 60, monitor=None)
```

`calculate_spectrum(e_0, theta, e_min, num_e)` uses the bremsstrahlung model of [Hernández and Fernández (2016)](https://doi.org/10.1118/1.4955120), implemented in [xpecgen](https://github.com/Dih5/xpecgen):

| Argument | Meaning |
|---|---|
| `e_0` | Tube potential (kVp, equal to the electron energy in keV) |
| `theta` | Anode angle in degrees |
| `e_min` | Lowest energy calculated, in keV |
| `num_e` | Number of energy points between `e_min` and `e_0` |
| `z=74` | Anode material (atomic number). Characteristic peaks are added for tungsten only. |
| `monitor` | Progress callback; `None` for silent |

The calculation takes a few seconds.

## Filtration

`attenuate(depth, mu)` filters the beam through `depth` centimetres of a material. `fc.get_mu` returns the material's attenuation coefficient (cm⁻¹) as a function of energy (keV). It accepts an atomic number or any material name from the [data catalog](../reference/data.md#materials):

```python
s.attenuate(0.4, fc.get_mu(z=13))        # 4 mm aluminium
s.attenuate(0.089, fc.get_mu(z=22))      # 0.89 mm titanium
s.attenuate(1.0, fc.get_mu("water"))     # 1 cm water
```

## Half-value layer and norms

```python
hvl_cm = s.hvl(0.5, mu=fc.get_mu(z=13))                     # photon-fluence HVL
hvl_dose_cm = s.hvl(0.5, weight=fc.get_fluence_to_dose(),
                    mu=fc.get_mu(z=13))                     # dose-weighted HVL
```

`hvl(value, weight, mu)` returns the thickness (cm) that reduces the weighted spectrum to `value` of its original norm. `get_norm(weight)` and `set_norm(value, weight)` compute and rescale the spectrum's norm with the same weighting functions.

## Tabulated MV spectra

```python
s = fc.Spectrum()
s.load("W_spectrum_6")   # 6 MV, tungsten target
```

`load` reads a file from `fastcat/data/MV_spectra` (give the name without `.txt`). In those files the first column is energy in MeV and the second is fluence; `load` converts the energies to keV. To load your own file, pass its path ending in `.dat`, with the same two columns. `fc.list_spectra_files()` prints the included spectra, and the [data catalog](../reference/data.md#spectra) describes them.

## SpekPy spectra

If [SpekPy](https://bitbucket.org/spekpy/spekpy_release) is installed (`pip install spekpy`), `fc.Spekpy(kvp, th, **kwargs)` returns a fastcat spectrum computed by SpekPy. Extra keyword arguments go to `spekpy.Spek`.

```python
s = fc.Spekpy(120, 12)
```

## Your own spectrum

Any pair of arrays works:

```python
import numpy as np

s = fc.Spectrum()
s.x = np.linspace(10, 120, 111)        # keV
s.y = my_fluence(s.x)                  # relative fluence
```

## Plotting and export

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
s.get_plot(ax, show_mesh=False, c="r")  # normalised to its maximum
s.export_csv("spectrum.csv")
```

The [spectra example](../examples/spectra.md) puts these together.
