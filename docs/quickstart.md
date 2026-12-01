# Quickstart

A fastcat simulation has four ingredients: an X-ray **spectrum**, a **detector**, a **phantom** with its scan geometry, and the projection **angles**. This page walks through a kV CBCT scan of the Catphan 404 sensitometry module. The complete script is in the [kV CBCT example](examples/kv-cbct.md).

## 1. Make a spectrum

```python
import numpy as np
import fastcat as fc

s = fc.calculate_spectrum(100, 14, 3, 50, monitor=None)
s.attenuate(0.4, fc.get_mu(z=13))    # 4 mm aluminium
s.attenuate(0.089, fc.get_mu(z=22))  # 0.89 mm titanium
```

`calculate_spectrum(100, 14, 3, 50)` computes a tungsten-anode spectrum for 100 kVp and a 14° anode angle, at 50 energies from 3 keV up to 100 keV. `monitor=None` turns off the progress printout. `attenuate` filters the beam: the depth is in centimetres and `fc.get_mu(z)` returns the attenuation coefficient of element `z` (or of a named material). See [X-ray spectra](guide/spectra.md) for MV spectra and more options.

## 2. Choose a detector

```python
det = fc.Detector(s, "CsI-784-micrometer")
det.add_focal_spot(1.2)  # 1.2 mm focal spot
```

The detector model is built from Monte Carlo simulations of a 784 µm pitch CsI flat panel, weighted by the spectrum. It sets how efficiently each energy is detected and how much the image is blurred. All available detectors are listed in the [data catalog](reference/data.md#detectors).

## 3. Simulate the scan

```python
phantom = fc.Catphan_404()
angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
phantom.return_projs(det, s, angles, mgy=0.04, ASG=True,
                     bowtie=True, filter="bowtie_asym")
```

`Catphan_404()` loads the phantom and its scanner geometry (1000 mm source-to-axis, 1500 mm source-to-detector, 64 × 512 detector). `return_projs` simulates one projection per angle (in radians) and stores them in `phantom.proj`, with shape `(n_angles, detector_rows, detector_columns)`.

The keyword arguments make the scan realistic:

- `mgy=0.04` sets the dose, and so the quantum noise. Leave it at 0 for a noise-free scan.
- `ASG=True` adds an anti-scatter grid.
- `bowtie=True, filter="bowtie_asym"` adds a bowtie filter.

See [Simulating scans](guide/simulation.md) for all the options.

```{figure} examples/figures/kv_projections.png
:alt: A projection and a sinogram of the Catphan 404
A simulated projection and the sinogram of detector row 32.
```

## 4. Reconstruct

```python
phantom.reconstruct("FDK", filt="hamming")
```

The reconstructed volume is in `phantom.img`, in units of linear attenuation coefficient (cm⁻¹).

```{figure} examples/figures/kv_reconstruction.png
:alt: Material map and FDK reconstructions of the Catphan 404
The phantom's material map, and the reconstruction with the ram_lak and hamming filters.
```

## How long does it take?

On a laptop CPU (8 cores) the simulation above takes about 12 minutes, almost all of it ray tracing, and the reconstruction about 10 seconds. With an NVIDIA GPU and TIGRE it is much faster. To trade a little accuracy for speed on the CPU, see [performance tips](guide/backends.md#performance-tips).

## Graphical interface

fastcat also includes a Tkinter graphical interface for building spectra and running simulations. Start it from a terminal:

```bash
fastcat
```

## Next steps

- [X-ray spectra](guide/spectra.md), [detectors](guide/detectors.md) and [phantoms](guide/phantoms.md) in more depth
- [Build your own phantom](examples/custom-phantom.md)
- [Compare dose levels, scatter and filters](examples/imaging-options.md)
