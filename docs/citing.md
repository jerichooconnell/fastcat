# Citing fastcat

If you use fastcat in your work, please cite the two papers describing its development and validation:

1. O'Connell, J. and Bazalova-Carter, M. (2021). fastCAT: Fast cone beam CT (CBCT) simulation. *Medical Physics*, 48, 4448–4458. [doi:10.1002/mp.15007](https://doi.org/10.1002/mp.15007)

2. O'Connell, J., Lindsay, C. and Bazalova-Carter, M. (2021). Experimental validation of Fastcat kV and MV cone beam CT (CBCT) simulator. *Medical Physics*, 48, 6869–6880. [doi:10.1002/mp.15243](https://doi.org/10.1002/mp.15243)

```bibtex
@article{oconnell2021fastcat,
  title   = {fastCAT: Fast cone beam CT (CBCT) simulation},
  author  = {O'Connell, Jericho and Bazalova-Carter, Magdalena},
  journal = {Medical Physics},
  volume  = {48},
  pages   = {4448--4458},
  year    = {2021},
  doi     = {10.1002/mp.15007}
}

@article{oconnell2021validation,
  title   = {Experimental validation of Fastcat kV and MV cone beam CT (CBCT) simulator},
  author  = {O'Connell, Jericho and Lindsay, Clay and Bazalova-Carter, Magdalena},
  journal = {Medical Physics},
  volume  = {48},
  pages   = {6869--6880},
  year    = {2021},
  doi     = {10.1002/mp.15243}
}
```

## Software fastcat builds on

- The kV spectrum model is from Hernández, G. and Fernández, F. (2016). A model of tungsten anode x-ray spectra. *Medical Physics*, 43, 4655. [doi:10.1118/1.4955120](https://doi.org/10.1118/1.4955120), implemented in [xpecgen](https://github.com/Dih5/xpecgen).
- GPU ray tracing and reconstruction use [TIGRE](https://github.com/CERN/TIGRE): Biguri, A. et al. (2016). TIGRE: a MATLAB-GPU toolbox for CBCT image reconstruction. *Biomedical Physics & Engineering Express*, 2, 055010. [doi:10.1088/2057-1976/2/5/055010](https://doi.org/10.1088/2057-1976/2/5/055010)
