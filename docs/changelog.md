# Changelog

## Unreleased

### Runs without a GPU

- New CPU backend (`fastcat.projectors`). It re-implements TIGRE's ray tracing, FDK and CGLS with TIGRE's geometry conventions, and is compiled with numba. fastcat no longer needs TIGRE or CUDA to import or run.
- TIGRE is used automatically when it is available. Choose explicitly with `fc.set_backend()` or the `FASTCAT_BACKEND` environment variable.
- If TIGRE fails at run time, fastcat warns and continues on the CPU. Previously, simulations failed with an unrelated error.
- Phantoms now use `fc.geometry_default`, which has the same attributes as TIGRE's geometry.

### CT scans as phantoms

- `fc.read_dicom` reads a CT series, and `fc.CTPhantom` turns it into a phantom. Hounsfield units are converted to materials and densities with the Schneider method (`fc.SchneiderConversion`), ported from the `ggems_scatter` branch. TOPAS's proton stopping-power density correction is optional and off by default.
- `return_projs` supports phantoms with a per-voxel density (`phantom.density`) and their own attenuation functions (`phantom.mu_functions`).
- Integer label phantoms use a lookup table instead of one mask per material. The results are identical, with much less memory for phantoms with many materials.
- The web app can simulate your own CT: upload DICOM files, which stay in the browser.

### Fixes

- `return_projs(load_proj=..., save_proj=..., fast_noise=...)` now take effect; they were silently ignored. The folder for saved projections is created if needed.
- Works with current NumPy, SciPy and Matplotlib: `scipy.integrate.simps` (removed from SciPy) is replaced by `simpson`, and a removed Matplotlib call is updated.
- `Spectrum.get_norm` with a weighting function now works.
- `fc.Spekpy` gives a clear message when SpekPy is not installed.
- SimpleITK is only needed for reading `.mhd` files, not for importing fastcat.
- `reconstruct` raises an error for an unknown algorithm instead of doing nothing, and accepts `niter` for CGLS.
- Importing fastcat no longer switches every library's logging to DEBUG. fastcat's own messages go to the `fastcat` logger, and `silent=True` quiets only that logger.

### Packaging and documentation

- Single `pyproject.toml`. `pip install -e .` now installs all dependencies, and the license metadata matches the MIT `LICENSE` file.
- astropy is only imported by the Catphan analysis functions that use it, so `import fastcat` is lighter.
- New documentation website with a user guide, examples and an API reference.
- New [web app](web-app.md) that runs fastcat in the browser.
