# Simulating scans

```python
phantom.return_projs(det, s, angles, mgy=0.04)
```

`return_projs(detector, spectrum, angles, ...)` simulates one projection per angle (radians) and stores the result in the phantom.

## How a simulation works

fastcat splits the spectrum into the energies its Monte Carlo data were computed at: 10 to 100 keV in 10 keV steps, then 300, 500, 700, 900 keV and 1, 2, 4, 6 MeV. For each energy that carries fluence it:

1. sets every voxel to its material's attenuation coefficient at that energy,
2. ray traces the phantom to get the attenuation along every ray (on the GPU with TIGRE, or on the CPU; see [backends](backends.md)),
3. converts attenuation to the primary signal using the flood field, including any bowtie filter and anti-scatter grid,
4. adds the Monte Carlo scatter profile for that energy,
5. weights by the detector's efficiency at that energy, draws Poisson noise, and blurs with the detector's optical spread function (and focal spot).

The energies are then summed. The dose is estimated from the energy absorbed in the phantom, and the noise is scaled to match the requested dose.

## Results

| Attribute | Contents |
|---|---|
| `phantom.proj` | Projections, shape `(n_angles, detector_rows, detector_columns)`. Each value is −10 ln(I / I₀): the line integral of μ (cm⁻¹) along the ray, with path lengths in mm. |
| `phantom.intensity` | Detected signal (with noise, if any), same shape |
| `phantom.flood` | Flood-field signal (no object), one value per detector column |
| `phantom.doses` | Relative dose contribution of each energy |
| `phantom.angles` | The projection angles |

## Options

| Argument | Default | Effect |
|---|---|---|
| `mgy` | `0.0` | Dose to each projection in mGy, which sets the quantum noise. `0` means no noise. |
| `nphoton` | `None` | Set the noise by number of photons instead of by dose |
| `scat_on` | `True` | Add Monte Carlo scatter |
| `ASG` | `False` | Anti-scatter grid: reduces scatter, and transmits 72 % of the primary |
| `bowtie`, `filter` | `False`, – | Beam filter: `bowtie=True, filter="bowtie_asym"`. Names are in the [data catalog](../reference/data.md#beam-filters). |
| `convolve_on` | `True` | Detector optical blur |
| `test_intensity` | `False` | Ideal photon-counting detector; returns the counts instead of storing projections |
| `save_proj`, `load_proj`, `proj_file` | `False`, `False`, – | Save or reuse the ray-tracing results (see below) |
| `fast_noise` | `False` | Approximate noise from a small sample of random numbers. Faster, but less accurate. |
| `silent` | `False` | Only log warnings |
| `return_dose` | `False` | Return the dose calculation instead of simulating noise (used by the tests) |

## Dose and noise

The noise follows from the dose. Doubling `mgy` halves the variance:

```python
phantom.return_projs(det, s, angles, mgy=0.1)
```

The [imaging options example](../examples/imaging-options.md) shows reconstructions at three dose levels.

## Scatter

fastcat adds a scatter profile, precomputed with Monte Carlo for each energy, to the primary signal. The default profile is for a 10 cm water-equivalent object. When a bowtie filter (a `filter` name starting with `bow`) is used, the matching bowtie scatter profile is used instead. A phantom can define its own profile with the attributes `phantom.scatter` (a file in `fastcat/data/scatter`) and `phantom.scatter_coords`.

Use `scat_on=False` for scatter-free projections, and `ASG=True` to model an anti-scatter grid.

## Bowtie and flattening filters

```python
phantom.return_projs(det, s, angles, bowtie=True, filter="bowtie_asym")   # kV
phantom.return_projs(det, s, angles, bowtie=True, filter="FF_t0")          # MV
```

A filter file stores the beam transmission across the detector at each simulation energy. It shapes the flood field and also changes the dose and noise.

## Reusing the ray tracing

Ray tracing is the slowest step, and it depends only on the phantom, the geometry and the angles. When you only change the spectrum weighting, detector, dose, scatter or filters, save it once and reuse it:

```python
phantom.return_projs(det, s, angles, save_proj=True, proj_file="my_scan")
phantom.return_projs(det, s, angles, mgy=0.1, load_proj=True, proj_file="my_scan")
```

The attenuations are saved in `fastcat/user_data/raw_proj` as `my_scan_<energy>.npy`, one file per energy. Loading only works for energies that were saved, so keep the spectrum's energy range the same.
