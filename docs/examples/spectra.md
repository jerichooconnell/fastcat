# X-ray spectra

Calculate a 100 kVp tungsten-anode spectrum, filter it, compute its half-value layer, and compare it with the MV spectra included with fastcat. Script: {download}`01_spectra.py`.

```{figure} figures/spectra_kv.png
:alt: 100 kVp spectrum, unfiltered and after aluminium and titanium filtration
:width: 80%
Each curve is normalised to its own maximum. Filtration removes the low energies (beam hardening); the tungsten K-lines at 58–69 keV remain.
```

The script prints the properties of the filtered beam:

```text
HVL (photon fluence): 7.86 mm Al
HVL (dose weighted):  7.12 mm Al
Mean energy:          61.8 keV
```

```{figure} figures/spectra_mv.png
:alt: MV spectra for tungsten, aluminium and carbon targets and the Varian TrueBeam
:width: 80%
6 MV spectra for tungsten, aluminium and carbon targets, and the Varian TrueBeam 6X. Low-Z targets give many more low-energy photons, which improves contrast in MV imaging.
```

```{literalinclude} 01_spectra.py
:language: python
```
