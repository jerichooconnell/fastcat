# fastcat web app

A version of fastcat that runs entirely in the browser: fastcat's Python code
runs in [Pyodide](https://pyodide.org), and ray tracing runs in parallel
JavaScript Web Workers. See the documentation page `docs/web-app.md` for how
it works.

| File | Purpose |
|---|---|
| `index.html`, `app.css`, `app.js` | User interface and worker orchestration |
| `sim-worker.js` | Module worker that runs fastcat in Pyodide |
| `trace-worker.js` | Ray-tracing workers (one per CPU core) |
| `kernels.js` | JavaScript ports of fastcat's CPU projector kernels |
| `fastcat_web.py` | Python glue between the app and fastcat |
| `build_site.py` | Builds the deployable folder, including `fastcat-bundle.zip` |

Build and serve locally:

```bash
python web/build_site.py web/_site
python -m http.server 8000 --bind 127.0.0.1 --directory web/_site
```

Then open http://127.0.0.1:8000 (opening `index.html` directly does not work).

The documentation workflow (`.github/workflows/docs.yml`) builds the app into
the published site at `/app/`.
