# Examples

Each example is a standalone script in [`docs/examples`](https://github.com/jerichooconnell/fastcat/tree/master/docs/examples). Run it with an optional folder for the figures:

```bash
python docs/examples/03_kv_cbct.py figures/
```

The figures on these pages were made by running the scripts on a laptop CPU, without a GPU.

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} X-ray spectra
:link: spectra
:link-type: doc
:img-top: figures/spectra_kv.png
kV spectra, filtration, half-value layers and MV spectra.
:::

:::{grid-item-card} Detectors
:link: detectors
:link-type: doc
:img-top: figures/detector_mtf.png
Optical spread functions, MTFs and focal spot blur.
:::

:::{grid-item-card} kV CBCT
:link: kv-cbct
:link-type: doc
:img-top: figures/kv_reconstruction.png
The Catphan 404 with a CsI flat panel, bowtie filter and anti-scatter grid.
:::

:::{grid-item-card} MV CBCT
:link: mv-cbct
:link-type: doc
:img-top: figures/mv_reconstruction.png
The Catphan 404 with a 6 MV beam and a portal imager.
:::

:::{grid-item-card} Custom phantom
:link: custom-phantom
:link-type: doc
:img-top: figures/custom_reconstruction.png
Build a phantom from a NumPy array; compare FDK and CGLS.
:::

:::{grid-item-card} Simulate a CT scan
:link: ct-phantom
:link-type: doc
:img-top: figures/ct_reconstruction.png
Read DICOM, convert HU with the Schneider method, and simulate.
:::

:::{grid-item-card} Imaging options
:link: imaging-options
:link-type: doc
:img-top: figures/options_dose.png
Dose and noise, scatter, anti-scatter grid and bowtie filters.
:::
::::
