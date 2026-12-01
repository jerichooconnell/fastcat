# MV CBCT of the Catphan 404

MV CBCT uses the treatment beam of a linear accelerator and its electronic portal imaging device (EPID). This example uses a 6 MV tungsten-target spectrum, a Cu/GOS portal imager with 784 µm pixels, and 90 projections at 0.4 mGy each. Script: {download}`04_mv_cbct.py`.

```{figure} figures/mv_reconstruction.png
:alt: An MV projection and its FDK reconstruction
An MV projection and the FDK reconstruction. At MV energies attenuation is dominated by Compton scattering, so the inserts have much lower contrast than at kV, and the image is noisier.
```

MV spectra cover more of the Monte Carlo energies (up to 6 MeV) than kV spectra, so each projection takes longer to simulate.

```{literalinclude} 04_mv_cbct.py
:language: python
```
