# fastcat in your browser

<p><a class="reference external" href="app/index.html"><strong>Open the web app →</strong></a></p>

The web app runs fastcat simulations entirely in your browser, with nothing to install and nothing uploaded. Choose a beam, detector, phantom and scan settings, and get the spectrum, the projections and an FDK reconstruction in about 20 seconds. You can download the reconstructed volume as a NumPy `.npy` file.

The first visit downloads about 20 MB: Python (Pyodide), NumPy, SciPy and fastcat. Browsers cache them for later visits.

## What it offers

| Setting | Choices |
|---|---|
| Beam | kV spectra from 60 to 140 kVp (tungsten anode, 14°) with aluminium, titanium and copper filtration; the MV spectra included with fastcat |
| Detector | 784 µm CsI and CdWO₄ flat panels (kV), Cu/GOS portal imager (MV); focal spot |
| Phantom | Catphan 404 at 256 or 512 pixels, Catphan 515 at 256 pixels, a water cylinder with bone, lung, fat and aluminium rods, or **your own CT scan** (DICOM) |
| Scan | 90, 180 or 360 projections; 16, 32 or 64 detector rows; dose per projection; scatter, anti-scatter grid, bowtie filter |
| Reconstruction | FDK with any of the five filters |

## How it works

The physics is fastcat's own Python code, running in [Pyodide](https://pyodide.org) (Python compiled to WebAssembly). Two parts are different from a desktop run:

- **Ray tracing runs in parallel JavaScript workers.** Each material's line integrals are computed once, in one pass, using the same algorithm as fastcat's CPU backend. Ray tracing is linear, so fastcat's attenuation map at every energy is then projected exactly by combining these line integrals. This is faster than ray tracing every energy separately.
- **The reconstruction is a slab of eight thin slices around the centre of the scan**, inside the cone of the detector rows you choose. The built-in phantoms are uniform along the rotation axis, so these slices show their full cross-section; for your own CT they show the anatomy at the scan centre.

With noise turned off, the web app's reconstructions agree with a desktop run of fastcat to within 10⁻⁶ (relative).

If you change only the beam, detector, dose, scatter, grid or filters, the next run reuses the ray tracing and takes a few seconds less.

## Your own CT scan

Choose **Your CT scan (DICOM)…** as the phantom, then choose the DICOM files of one CT series (or its folder). The files are read in your browser with pydicom; they are never uploaded. fastcat averages the slices down to at most 256 × 256 pixels and converts the Hounsfield units to materials and densities with the [Schneider method](guide/phantoms.md#phantoms-from-ct-scans-dicom). Move the **Scan centre** slider to choose the slice at the centre of the scan, then run.

Only the slices the cone reaches are simulated, and the detector is made wide enough for the whole object (up to 1024 columns). The scatter model assumes a 10 cm water-equivalent object, so scatter is approximate for patients.

## Limits

- Uploaded CTs are reduced to 256 × 256 pixels, and compressed DICOM (for example JPEG 2000) cannot be read.
- Only 784 µm detectors are offered, because the detector pixel size sets the simulated pixel size.
- Speed depends on your computer: more CPU cores make ray tracing faster.

For your own phantoms, full-resolution scans and CGLS, [install fastcat](installation.md).

## Building the web app

The app is in the repository's `web/` folder. To build and try it locally:

```bash
python web/build_site.py web/_site
python -m http.server 8000 --bind 127.0.0.1 --directory web/_site
```

Then open <http://127.0.0.1:8000>. The app must be served by a web server; opening `index.html` directly does not work. The documentation workflow builds it into the published site at `/app/`.
