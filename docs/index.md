# fastcat

**A rapid, highly realistic, scanner-specific cone-beam CT (CBCT) simulator.**

fastcat simulates kV and MV CBCT scans in minutes. It combines analytical X-ray spectra, Monte Carlo models of real detectors, precomputed Monte Carlo scatter and dose, and fast ray tracing. The results have been validated against Monte Carlo simulations and against measurements on a Varian TrueBeam.

<p>
<a class="sd-btn sd-btn-primary sd-shadow-sm" href="web-app.html">Try it in your browser</a>
<a class="sd-btn sd-btn-outline-secondary" href="installation.html">Install</a>
</p>

```{figure} examples/figures/kv_reconstruction.png
:alt: Material map of the Catphan 404 and two simulated FDK reconstructions
A simulated kV CBCT scan of the Catphan 404 sensitometry module, made on a laptop CPU. See the [kV CBCT example](examples/kv-cbct.md).
```

```python
import numpy as np
import fastcat as fc

s = fc.calculate_spectrum(100, 14, 3, 50, monitor=None)  # 100 kVp tungsten anode
s.attenuate(0.4, fc.get_mu(z=13))                         # 4 mm aluminium
det = fc.Detector(s, "CsI-784-micrometer")                # CsI flat panel

phantom = fc.Catphan_404()
angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
phantom.return_projs(det, s, angles, mgy=0.04)            # projections with noise
phantom.reconstruct("FDK")                                # phantom.img
```

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} X-ray spectra
:link: guide/spectra
:link-type: doc
Tungsten-anode kV spectra from the xpecgen model, tabulated MV spectra, filtration and half-value layers.
:::

:::{grid-item-card} Detector models
:link: guide/detectors
:link-type: doc
Energy deposition and optical spread from Monte Carlo simulations of CsI, CdWO₄, Cu/GOS and CZT detectors.
:::

:::{grid-item-card} Phantoms
:link: guide/phantoms
:link-type: doc
High-resolution Catphan modules, patient CTs from DICOM (Schneider method), or your own NumPy array.
:::

:::{grid-item-card} Realistic imaging
:link: guide/simulation
:link-type: doc
Dose-based noise, scatter, anti-scatter grids, bowtie and flattening filters, focal spot blur.
:::

:::{grid-item-card} Reconstruction
:link: guide/reconstruction
:link-type: doc
FDK with five filters, or iterative CGLS.
:::

:::{grid-item-card} CPU or GPU
:link: guide/backends
:link-type: doc
Runs on any computer. Uses an NVIDIA GPU through TIGRE when one is available.
:::
::::

## Where to start

- Just curious? [Try fastcat in your browser](web-app.md): no installation needed.
- New to fastcat? [Install it](installation.md), then follow the [quickstart](quickstart.md).
- Want working code? Browse the [examples](examples/index.md).
- Looking for a name (detector, spectrum, filter, material)? See the [data catalog](reference/data.md).

```{toctree}
:hidden:
:caption: Getting started

installation
quickstart
web-app
```

```{toctree}
:hidden:
:caption: User guide

guide/spectra
guide/detectors
guide/phantoms
guide/simulation
guide/reconstruction
guide/backends
```

```{toctree}
:hidden:
:caption: Examples

examples/index
examples/spectra
examples/detectors
examples/kv-cbct
examples/mv-cbct
examples/custom-phantom
examples/ct-phantom
examples/imaging-options
```

```{toctree}
:hidden:
:caption: Reference

reference/api
reference/data
```

```{toctree}
:hidden:
:caption: Project

citing
changelog
```
