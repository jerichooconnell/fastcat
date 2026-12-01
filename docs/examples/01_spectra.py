"""
X-ray spectra: analytical kV spectra, filtration, half-value layers and
tabulated MV spectra.

Usage:  python 01_spectra.py [output_folder]
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

import fastcat as fc

out = sys.argv[1] if len(sys.argv) > 1 else "."

# --- kV spectrum from the tungsten-anode model (xpecgen) --------------------
# 100 kVp, 14 degree anode angle, 50 energy bins starting at 3 keV
s = fc.calculate_spectrum(100, 14, 3, 50, monitor=None)

fig, ax = plt.subplots(figsize=(6, 4))
s.get_plot(ax, show_mesh=False, c="k")
s.attenuate(0.4, fc.get_mu(z=13))  # 4 mm aluminium (depth in cm)
s.get_plot(ax, show_mesh=False, c="b")
s.attenuate(0.089, fc.get_mu(z=22))  # 0.89 mm titanium
s.get_plot(ax, show_mesh=False, c="r")
ax.legend(ax.lines, ["Unfiltered", "+ 4 mm Al", "+ 0.89 mm Ti"])
ax.set_xlabel("Energy (keV)")
ax.set_ylabel("Relative fluence")
ax.set_title("100 kVp tungsten-anode spectrum")
fig.tight_layout()
fig.savefig(os.path.join(out, "spectra_kv.png"), dpi=120)

# Half-value layer in aluminium (cm), weighting by photon fluence and by dose
hvl_photons = s.hvl(0.5, mu=fc.get_mu(z=13))
hvl_dose = s.hvl(0.5, weight=fc.get_fluence_to_dose(), mu=fc.get_mu(z=13))
x, y = np.array(s.get_points()[0], float), np.array(s.get_points()[1], float)
mean_energy = np.sum(x * y) / np.sum(y)
print(f"HVL (photon fluence): {10 * hvl_photons:.2f} mm Al")
print(f"HVL (dose weighted):  {10 * hvl_dose:.2f} mm Al")
print(f"Mean energy:          {mean_energy:.1f} keV")

# --- Tabulated MV spectra ---------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4))
names = ["W_spectrum_6", "Al_spectrum_6", "C_spectrum_6", "Varian_truebeam"]
for name, colour in zip(names, ["k", "b", "g", "r"]):
    mv = fc.Spectrum()
    mv.load(name)
    mv.get_plot(ax, show_mesh=False, c=colour)
ax.legend(ax.lines, ["6 MV, tungsten target", "6 MV, aluminium target",
                     "6 MV, carbon target", "Varian TrueBeam 6X"])
ax.set_xscale("log")
ax.set_xlabel("Energy (keV)")
ax.set_ylabel("Relative fluence")
ax.set_title("MV spectra included with fastcat")
fig.tight_layout()
fig.savefig(os.path.join(out, "spectra_mv.png"), dpi=120)
print("Saved spectra_kv.png and spectra_mv.png")
