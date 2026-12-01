# Dose, scatter and filters

Compare imaging options on the Catphan 515 low-contrast module. Ray tracing, the slowest step, does not depend on these options. The script ray traces once with `save_proj=True`, and every later simulation reuses the result with `load_proj=True`, which takes seconds instead of minutes. Script: {download}`06_imaging_options.py`.

## Dose and noise

```{figure} figures/options_dose.png
:alt: Reconstructions and noise images at three dose levels
Top: FDK reconstructions (hamming filter) at three doses. Bottom: the noise, found by subtracting a noise-free reconstruction.
```

The noise in a uniform region at the centre falls as one over the square root of the dose, as expected for quantum (Poisson) noise:

| Dose per projection | Noise σ (cm⁻¹) |
|---|---|
| 0.01 mGy | 0.0053 |
| 0.1 mGy | 0.0017 |
| 1 mGy | 0.0006 |

The streaks and the darker centre are the same at every dose, so they are not noise. The streaks come from using 180 projections for a 512 × 512 image (view aliasing); the darker centre is cupping from scatter and beam hardening.

## Scatter and anti-scatter grid

```{figure} figures/options_scatter.png
:alt: Projection profiles with and without scatter and anti-scatter grid
:width: 80%
A noise-free projection profile. Scatter adds signal behind the phantom and lowers the measured attenuation; in reconstructions this causes cupping. fastcat's grid model passes 72 % of the primary, and at these energies a similar fraction of the scatter, so for this kV beam the grid curve lies on top of the scatter curve.
```

## Bowtie filters

```{figure} figures/options_bowtie.png
:alt: Flood field profiles with bowtie filters
:width: 80%
The flood field (signal with no object) with two bowtie filters, normalised to the maximum. A bowtie filter reduces the dose at the edges of the field, where the patient is thinner. `bowtie_asym` is offset from the centre.
```

```{literalinclude} 06_imaging_options.py
:language: python
```
