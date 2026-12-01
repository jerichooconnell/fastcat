# Installation

fastcat runs on Windows, macOS and Linux with Python 3.9 or newer. An NVIDIA GPU is optional: it makes simulations faster, but fastcat runs without one.

## Install fastcat

Clone the repository and install it in editable mode. Editable mode keeps the data files (spectra, detectors, phantoms) next to the code, where you can browse them.

```bash
git clone https://github.com/jerichooconnell/fastcat
cd fastcat
pip install -e .
```

This installs numpy, scipy, matplotlib, astropy and numba. The repository is about 400 MB, mostly phantom and detector data.

Check that it works:

```python
>>> import fastcat as fc
>>> fc.get_backend()
'cpu'
```

### Optional extras

| Command | Adds |
|---|---|
| `pip install -e ".[mhd]"` | SimpleITK, to read `.mhd` phantoms ([Phantoms](guide/phantoms.md#phantoms-from-mhd-files)) |
| `pip install -e ".[dicom]"` | pydicom, to read CT scans ([Phantoms](guide/phantoms.md#phantoms-from-ct-scans-dicom)) |
| `pip install -e ".[spekpy]"` | SpekPy, for `fc.Spekpy` spectra |
| `pip install -e ".[test]"` | pytest, to run the test suite |
| `pip install -e ".[docs]"` | Sphinx and the theme, to build this website |

## Optional: GPU acceleration with TIGRE

On a computer with an NVIDIA GPU, install CUDA and then [TIGRE](https://github.com/CERN/TIGRE), following the [TIGRE Python installation guide](https://github.com/CERN/TIGRE/blob/master/Frontispiece/python_installation.md). TIGRE is not on PyPI, so pip will not install it for you.

Once `import tigre` works, fastcat uses the GPU automatically:

```python
>>> fc.get_backend()
'tigre'
```

If TIGRE is installed but fails at run time (for example, no GPU is present), fastcat logs a warning and continues on the CPU. See [CPU and GPU backends](guide/backends.md) for details.

## Run the tests

From the repository root:

```bash
pytest fastcat/tests
```

The tests compare simulated counts, dose and MTF with Monte Carlo data, and simulated projections with measurements from a Varian TrueBeam. They take about a minute on the CPU.

## Build this website

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
python web/build_site.py docs/_build/html/app
python -m http.server 8000 --bind 127.0.0.1 --directory docs/_build/html
```

Then open <http://127.0.0.1:8000>. The web app needs a web server: it does not work when the files are opened directly. On Windows, use the `python` of the environment where you installed fastcat (or `py`), not the Microsoft Store placeholder.

The site is published to GitHub Pages by the workflow in `.github/workflows/docs.yml`.
