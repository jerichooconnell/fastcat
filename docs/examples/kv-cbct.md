# kV CBCT of the Catphan 404

A complete kV CBCT scan: a filtered 100 kVp spectrum, a CsI flat panel with a 1.2 mm focal spot, an asymmetric bowtie filter, an anti-scatter grid, and 180 projections at 0.04 mGy each. The [quickstart](../quickstart.md) explains each step. Script: {download}`03_kv_cbct.py`.

```{figure} figures/kv_projections.png
:alt: A projection and a sinogram
A projection and the sinogram of detector row 32. Values are −10 ln(I/I₀).
```

```{figure} figures/kv_reconstruction.png
:alt: Material map and two FDK reconstructions
Slice 5: the phantom's material map, and FDK reconstructions with the ram_lak and hamming filters. The hamming filter trades a little sharpness for much lower noise.
```

```{figure} figures/kv_profile.png
:alt: Central profiles through the two reconstructions
:width: 75%
A horizontal profile through the centre of the slice, crossing the two air inserts and the outer ring of the phantom. The hamming filter has much less noise than ram_lak.
```

On an 8-core laptop CPU the simulation took about 12 minutes and each reconstruction about 10 seconds. With TIGRE on a GPU it is much faster.

```{literalinclude} 03_kv_cbct.py
:language: python
```
