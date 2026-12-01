"""
Build your own phantom from a NumPy label array, simulate a kV scan and
compare FDK with iterative CGLS reconstruction.

Usage:  python 05_custom_phantom.py [output_folder]
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

import fastcat as fc

out = sys.argv[1] if len(sys.argv) > 1 else "."

# --- 1. A label volume: 0 = air, 1..N index into phan_map -------------------
nz, n = 16, 256          # slices, pixels per side
fov, dz = 200.0, 2.0     # in-plane field of view and slice thickness (mm)
xy = (np.arange(n) - (n - 1) / 2) * fov / n
Y, X = np.meshgrid(xy, xy, indexing="ij")

labels = np.zeros((nz, n, n), dtype=np.int8)
labels[:, X**2 + Y**2 <= 90**2] = 1                        # water body
for label, angle in zip([2, 3, 4], [90, 210, 330]):        # three 12 mm rods
    cx, cy = 50 * np.cos(np.radians(angle)), 50 * np.sin(np.radians(angle))
    labels[:, (X - cx) ** 2 + (Y - cy) ** 2 <= 12**2] = label
labels[:, X**2 + Y**2 <= 4**2] = 5                         # 4 mm aluminium rod

phantom = fc.Phantom()
phantom.phantom = labels
# G4_LUNG_LD_ICRP is inflated lung; G4_LUNG_ICRP is lung tissue (about 1.05 g/cm3)
phantom.phan_map = ["air", "water", "G4_BONE_CORTICAL_ICRP", "G4_LUNG_LD_ICRP",
                    "G4_ADIPOSE_TISSUE_ICRP", "13"]  # "13" = aluminium (Z = 13)
phantom.is_non_integer = False

# --- 2. Geometry (TIGRE conventions, lengths in mm) --------------------------
geo = fc.geometry_default(nVoxel=labels.shape)
geo.DSD, geo.DSO = 1500, 1000
geo.sVoxel = np.array([nz * dz, fov, fov])
geo.dVoxel = geo.sVoxel / geo.nVoxel
geo.nDetector = np.array([32, 512])
geo.dDetector = np.array([0.784, 0.784])
geo.sDetector = geo.nDetector * geo.dDetector
phantom.geomet = geo

# --- 3. Attenuation coefficients of the materials -----------------------------
energies = np.logspace(1, 3, 200)  # 10 keV to 1 MeV
fig, ax = plt.subplots(figsize=(6, 4))
for name in phantom.phan_map[1:]:
    ax.loglog(energies, fc.get_mu(name)(energies), label=name)
ax.set_xlabel("Energy (keV)")
ax.set_ylabel("μ (1/cm)")
ax.legend(fontsize=8)
ax.set_title("Attenuation coefficients used in the phantom")
fig.tight_layout()
fig.savefig(os.path.join(out, "custom_mu.png"), dpi=120)

# --- 4. Simulate and reconstruct ----------------------------------------------
s = fc.calculate_spectrum(100, 14, 3, 50, monitor=None)
s.attenuate(0.4, fc.get_mu(z=13))
det = fc.Detector(s, "CsI-784-micrometer")
angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
phantom.return_projs(det, s, angles, mgy=0.1)

phantom.reconstruct("FDK", filt="hamming")
fdk = phantom.img[nz // 2].copy()
phantom.reconstruct("CGLS", niter=10)
cgls = phantom.img[nz // 2].copy()

window = dict(vmin=0.0, vmax=0.45, cmap="gray")
fig, ax = plt.subplots(1, 3, figsize=(13, 4.4))
colours = plt.get_cmap("tab10")
ax[0].imshow(labels[nz // 2], cmap=colours, vmin=0, vmax=9, interpolation="nearest")
ax[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colours(i), label=name)
                      for i, name in enumerate(phantom.phan_map)],
             fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.02), ncol=2,
             frameon=False)
ax[0].set_title("Label map")
ax[1].imshow(fdk, **window)
ax[1].set_title("FDK (hamming)")
im = ax[2].imshow(cgls, **window)
ax[2].set_title("CGLS, 10 iterations")
for a in ax:
    a.axis("off")
fig.colorbar(im, ax=ax[1:], label="μ (1/cm)", shrink=0.85)
fig.savefig(os.path.join(out, "custom_reconstruction.png"), dpi=110, bbox_inches="tight")
print("Saved custom_mu.png and custom_reconstruction.png")
