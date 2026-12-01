# Data catalog

fastcat's data live in `fastcat/data`. This page lists the names you can pass to fastcat functions. It is generated from the data folder each time the documentation is built, so it is always current.

You can also list them from Python:

```python
fc.list_detectors()
fc.list_spectra_files()
fc.list_filters()
fc.list_materials()
```

```{include} _generated/catalog.md
```

## Sources

- **Attenuation coefficients** (`data/mu`): NIST tabulations by Hubbell and Seltzer, fetched with [physdata](https://github.com/Dih5/physdata), and Geant4/NIST material compositions.
- **Spectrum model** (`data/cs`, `data/csda`, `data/fluence`): the tungsten-anode bremsstrahlung model of [Hernández and Fernández (2016)](https://doi.org/10.1118/1.4955120), from [xpecgen](https://github.com/Dih5/xpecgen).
- **Detectors, scatter and filters**: Monte Carlo simulations described in the [fastcat papers](../citing.md).
