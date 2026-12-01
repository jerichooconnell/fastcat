# API reference

Everything below is available directly from `import fastcat as fc`, except the functions in `fastcat.projectors`, which are imported with `from fastcat import projectors`.

## Spectra

```{eval-rst}
.. autoclass:: fastcat.spectrum.Spectrum
   :members: load, attenuate, hvl, get_norm, set_norm, get_points, get_plot, export_csv, clone

.. autofunction:: fastcat.spectrum.calculate_spectrum
.. autofunction:: fastcat.spectrum.Spekpy
.. autofunction:: fastcat.spectrum.get_mu
.. autofunction:: fastcat.spectrum.get_fluence_to_dose
.. autofunction:: fastcat.spectrum.list_spectra_files
.. autofunction:: fastcat.spectrum.list_detectors
.. autofunction:: fastcat.spectrum.list_materials
.. autofunction:: fastcat.spectrum.list_filters
```

## Detectors

```{eval-rst}
.. autoclass:: fastcat.detector.Detector
   :members: add_focal_spot, get_plot, calc_mtf, get_plot_mtf_real
```

## Simulation and reconstruction

```{eval-rst}
.. autoclass:: fastcat.simulate.Phantom
   :members: return_projs, reconstruct, get_scatter_contrib, ray_trace, plot_projs, plot_recon
```

## Phantoms

```{eval-rst}
.. automodule:: fastcat.phantoms
   :members: Catphan_404, Catphan_515, Catphan_MTF, Catphan_projections, Catphan_404_Devon

```

## CT phantoms

```{eval-rst}
.. autoclass:: fastcat.ct.CTPhantom
   :members: from_dicom, columns_to_cover
.. autofunction:: fastcat.ct.read_dicom
.. autoclass:: fastcat.ct.SchneiderConversion
   :members: density, material_index, mu_over_rho, mu, with_density_curve, material_names, n_materials
```

## Phantom files

```{eval-rst}
.. autofunction:: fastcat.utils.get_phantom_from_mhd
.. autofunction:: fastcat.utils.read_mhd
.. autofunction:: fastcat.utils.read_range_file
.. autofunction:: fastcat.utils.make_material_mu_files
```

## Backends and projectors

```{eval-rst}
.. autofunction:: fastcat.projectors.set_backend
.. autofunction:: fastcat.projectors.get_backend
.. autofunction:: fastcat.projectors.has_numba
.. autofunction:: fastcat.projectors.geometry_default
.. autoclass:: fastcat.projectors.ConeGeometry
   :members: copy
.. autofunction:: fastcat.projectors.forward_project
.. autofunction:: fastcat.projectors.backproject
.. autofunction:: fastcat.projectors.fdk
.. autofunction:: fastcat.projectors.cgls
```
