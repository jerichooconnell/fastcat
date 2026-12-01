/*
 * fastcat in the browser: user interface and worker orchestration.
 *
 * sim-worker.js runs fastcat (Python, in Pyodide). trace-worker.js does the
 * ray tracing in parallel. One run:
 *   1. "spectrum": fastcat builds the beam spectrum.
 *   2. "prepare":  fastcat builds the phantom and the ray geometry.
 *   3. The trace workers compute each material's line integrals.
 *   4. "simulate": fastcat simulates the scan and reconstructs it.
 * Steps 2-3 are skipped when only the beam, detector or dose changed.
 */
"use strict";
(function () {
  const $ = (id) => document.getElementById(id);
  const form = $("controls");
  const runButton = $("run");
  const MAX_WORKERS = 8;

  const app = {
    sim: new Worker("sim-worker.js", { type: "module" }),
    pool: [],
    pending: null,
    manifest: null,
    geometryKey: null,
    recon: null,
    lastSpectrum: null,
    lastProfile: null,
    busy: true,
    ct: null, // the uploaded CT: {id, nz, ny, nx, spacing, sagittal}
  };

  // --- Status and log ---------------------------------------------------------
  function log(text) {
    const el = $("log");
    el.textContent += text + "\n";
    el.scrollTop = el.scrollHeight;
    const m = /Simulating (\d+) keV/.exec(text);
    if (m) setStatus(`fastcat is simulating ${m[1]} keV…`);
  }
  function setStatus(text) { $("status-text").textContent = text; }
  function setProgress(value) {
    const p = $("progress");
    p.hidden = value === null;
    if (value !== null) p.value = value;
  }
  function showError(text) {
    const e = $("error");
    e.textContent = text || "";
    e.hidden = !text;
  }
  function setBusy(busy) {
    app.busy = busy;
    updateRunState();
  }
  function updateRunState() {
    const needsCt = app.manifest && form.elements.phantom.value === "dicom" && !app.ct;
    runButton.disabled = app.busy || !app.manifest || needsCt;
    runButton.textContent = app.busy ? "Running…" : needsCt ? "Choose your CT first" : "Run simulation";
    $("ct-center").disabled = app.busy;
  }

  // --- Simulation worker -------------------------------------------------------
  app.sim.onmessage = (event) => {
    const m = event.data;
    if (m.type === "log") return log(m.text);
    if (m.type === "ready") return onReady(m.info);
    if (m.type === "error") {
      if (app.pending) {
        const p = app.pending;
        app.pending = null;
        p.reject(new Error(m.text));
      } else {
        showError(m.text);
        setStatus("fastcat could not start.");
      }
      return;
    }
    if (app.pending && m.type === app.pending.expect) {
      const p = app.pending;
      app.pending = null;
      p.resolve(m);
    }
  };
  app.sim.onerror = (event) => {
    showError("The simulation worker failed: " + (event.message || "unknown error"));
  };

  function simCall(message, expect, transfer) {
    return new Promise((resolve, reject) => {
      app.pending = { resolve, reject, expect };
      app.sim.postMessage(message, transfer || []);
    });
  }

  // --- Parallel ray tracing ----------------------------------------------------
  function ensurePool() {
    const n = Math.max(1, Math.min(MAX_WORKERS, navigator.hardwareConcurrency || 4));
    while (app.pool.length < n) app.pool.push(new Worker("trace-worker.js"));
    return app.pool;
  }

  function traceAll(prep) {
    const pool = ensurePool();
    const { nAng, nv, nu, nGroups } = prep;
    const perAngle = nv * nu;
    const out = Array.from({ length: nGroups }, () => new Float32Array(nAng * perAngle));
    const geometry = {
      src: new Float64Array(prep.src), det0: new Float64Array(prep.det0),
      eu: new Float64Array(prep.eu), ev: new Float64Array(prep.ev),
    };
    const chunk = Math.max(1, Math.ceil(nAng / (pool.length * 6)));
    const jobs = [];
    for (let a = 0; a < nAng; a += chunk) jobs.push([a, Math.min(nAng, a + chunk)]);

    return new Promise((resolve, reject) => {
      let next = 0;
      let done = 0;
      let failed = false;
      const setup = {
        cmd: "setup", groups: prep.groups, density: prep.density,
        nz: prep.nz, ny: prep.ny, nx: prep.nx,
        nGroups, nv, nu, vox: prep.vox, accuracy: prep.accuracy,
      };
      const start = (worker) => {
        if (failed || next >= jobs.length) return;
        const [a0, a1] = jobs[next++];
        const msg = { cmd: "trace", nAng: a1 - a0 };
        for (const k of ["src", "det0", "eu", "ev"]) msg[k] = geometry[k].slice(3 * a0, 3 * a1).buffer;
        worker.onmessage = (event) => {
          const r = event.data;
          if (r.error) {
            failed = true;
            reject(new Error(r.error));
            return;
          }
          const result = new Float32Array(r.out);
          const n = (a1 - a0) * perAngle;
          for (let g = 0; g < nGroups; g++) {
            out[g].set(result.subarray(g * n, (g + 1) * n), a0 * perAngle);
          }
          done++;
          setProgress(done / jobs.length);
          setStatus(`Ray tracing… ${Math.round((100 * done) / jobs.length)} %`);
          if (done === jobs.length) resolve(out);
          else start(worker);
        };
        worker.postMessage(msg, [msg.src, msg.det0, msg.eu, msg.ev]);
      };
      pool.forEach((worker) => worker.postMessage(setup));
      pool.forEach(start);
    });
  }

  // --- Form ------------------------------------------------------------------------
  function fillSelect(select, items, selected) {
    select.innerHTML = "";
    for (const item of items) {
      const option = document.createElement("option");
      option.value = item.id;
      option.textContent = item.label;
      if (item.id === selected) option.selected = true;
      select.appendChild(option);
    }
  }

  function applyBeamDefaults(beam) {
    const m = app.manifest;
    for (const el of form.querySelectorAll("[data-beam]")) el.hidden = el.dataset.beam !== beam;
    const detectors = m.detectors.filter((d) => d.beam === beam);
    fillSelect(form.elements.detector, detectors, detectors[0].id);
    const kv = beam === "kV";
    form.elements.mgy.value = kv ? "0.04" : "0.4";
    form.elements.focal_spot.value = kv ? "1.2" : "0";
    form.elements.asg.checked = kv;
    form.elements.bowtie.value = kv ? "bowtie_asym" : "none";
  }

  function readParams() {
    const f = new FormData(form);
    const beam = f.get("beam");
    const num = (name) => Number(f.get(name)) || 0;
    return {
      beam,
      kvp: num("kvp"), al_mm: num("al_mm"), ti_mm: num("ti_mm"), cu_mm: num("cu_mm"),
      mv_spectrum: f.get("mv_spectrum"),
      detector: f.get("detector"), focal_spot: num("focal_spot"),
      phantom: f.get("phantom"), n_angles: num("n_angles"), rows: num("rows"),
      mgy: num("mgy"), scatter: f.get("scatter") === "on", asg: f.get("asg") === "on",
      bowtie: beam === "kV" ? f.get("bowtie") : "none",
      filter: f.get("filter"), accuracy: 0.5,
      ct_center: num("ct_center"),
    };
  }

  function onReady(info) {
    const m = (app.manifest = info.manifest);
    fillSelect(form.elements.kvp, m.kvps.map((k) => ({ id: String(k), label: `${k} kVp (anode ${m.anode_angle}°)` })), "100");
    fillSelect(form.elements.mv_spectrum, m.mv_spectra, m.mv_spectra[0].id);
    fillSelect(form.elements.phantom,
      m.phantoms.concat([{ id: "dicom", label: "Your CT scan (DICOM)…" }]), m.phantoms[0].id);
    fillSelect(form.elements.bowtie, [{ id: "none", label: "None" }].concat(m.bowties), "bowtie_asym");
    fillSelect(form.elements.filter, m.fdk_filters.map((f) => ({ id: f, label: f })), "hamming");
    applyBeamDefaults("kV");
    log(`fastcat ${info.fastcat}, numpy ${info.numpy}, scipy ${info.scipy}`);
    setBusy(false);
    setStatus("Ready. Running the default simulation…");
    form.requestSubmit();
  }

  form.addEventListener("change", (event) => {
    if (event.target.name === "beam") applyBeamDefaults(event.target.value);
    if (event.target.name === "phantom") {
      $("ct-panel").hidden = event.target.value !== "dicom";
      updateRunState();
    }
  });

  async function run(event) {
    event.preventDefault();
    if (app.pending || !app.manifest) return;
    const p = readParams();
    if (p.phantom === "dicom" && !app.ct) {
      showError("Choose your CT's DICOM files first.");
      return;
    }
    showError("");
    setBusy(true);
    const t0 = performance.now();
    try {
      setStatus("Calculating the spectrum…");
      const spec = await simCall({ cmd: "spectrum", params: p }, "spectrum");
      app.lastSpectrum = { spectrum: spec.spectrum, beam: p.beam };
      drawSpectrum();

      const ctKey = p.phantom === "dicom" ? [app.ct.id, p.ct_center] : null;
      const key = JSON.stringify([p.phantom, p.n_angles, p.rows, p.accuracy, ctKey]);
      let integrals = null;
      let traceText = "Reused the previous ray tracing";
      if (key !== app.geometryKey) {
        setStatus("Preparing the phantom…");
        const prep = await simCall({ cmd: "prepare", params: p }, "prepared");
        const t = performance.now();
        integrals = await traceAll(prep);
        traceText = `Ray tracing ${((performance.now() - t) / 1000).toFixed(1)} s ` +
          `(${prep.nGroups} materials, ${app.pool.length} workers)`;
      }
      setProgress(null);
      setStatus("fastcat is simulating…");
      const buffers = integrals ? integrals.map((a) => a.buffer) : null;
      const res = await simCall({ cmd: "simulate", params: p, integrals: buffers }, "result", buffers || []);
      app.geometryKey = key;
      render(res);
      const total = (performance.now() - t0) / 1000;
      $("timing").textContent = `${traceText} · fastcat simulation ${res.timing.simulate_s.toFixed(1)} s · ` +
        `FDK ${res.timing.reconstruct_s.toFixed(1)} s · total ${total.toFixed(1)} s`;
      setStatus("Done. Change any setting and run again.");
    } catch (err) {
      app.geometryKey = null;
      showError(err.message);
      setStatus("The simulation failed.");
    } finally {
      setProgress(null);
      setBusy(false);
    }
  }
  form.addEventListener("submit", run);

  // --- Drawing -----------------------------------------------------------------------
  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function percentiles(data, lo, hi) {
    const step = Math.max(1, Math.floor(data.length / 200000));
    const sample = [];
    for (let i = 0; i < data.length; i += step) if (Number.isFinite(data[i])) sample.push(data[i]);
    sample.sort((a, b) => a - b);
    const at = (q) => sample[Math.min(sample.length - 1, Math.max(0, Math.round(q * (sample.length - 1))))];
    return [at(lo), at(hi)];
  }

  function drawImage(canvas, data, w, h, vmin, vmax, displayHeight) {
    canvas.width = w;
    canvas.height = h;
    if (displayHeight) canvas.style.height = displayHeight + "px";
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(w, h);
    const scale = vmax > vmin ? 255 / (vmax - vmin) : 0;
    for (let i = 0; i < w * h; i++) {
      let g = (data[i] - vmin) * scale;
      g = g < 0 ? 0 : g > 255 ? 255 : g;
      img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = g;
      img.data[4 * i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  function niceStep(range, count) {
    const raw = range / Math.max(1, count);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    return (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  }

  function formatTick(v) {
    const a = Math.abs(v);
    if (a !== 0 && (a >= 1e4 || a < 1e-3)) return v.toExponential(0);
    return String(Number(v.toPrecision(6)));
  }

  function linePlot(canvas, series, opts) {
    const dpr = window.devicePixelRatio || 1;
    const cssW = canvas.clientWidth || 640;
    const cssH = Math.round(cssW * (opts.aspect || 0.38));
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.height = cssH + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    const m = { l: 58, r: 14, t: 10, b: 42 };
    const W = cssW - m.l - m.r;
    const H = cssH - m.t - m.b;
    const fx = opts.xlog ? Math.log10 : (v) => v;

    let xmin = Infinity, xmax = -Infinity, ymin = 0, ymax = -Infinity;
    for (const s of series) {
      for (let i = 0; i < s.x.length; i++) {
        if (opts.xlog && !(s.x[i] > 0)) continue;
        const x = fx(s.x[i]);
        xmin = Math.min(xmin, x); xmax = Math.max(xmax, x);
        ymin = Math.min(ymin, s.y[i]); ymax = Math.max(ymax, s.y[i]);
      }
    }
    if (!(xmax > xmin)) xmax = xmin + 1;
    if (!(ymax > ymin)) ymax = ymin + 1;
    ymax += 0.05 * (ymax - ymin);
    const px = (x) => m.l + ((fx(x) - xmin) / (xmax - xmin)) * W;
    const py = (y) => m.t + (1 - (y - ymin) / (ymax - ymin)) * H;

    ctx.font = "12px system-ui, sans-serif";
    ctx.fillStyle = cssVar("--muted");
    ctx.strokeStyle = cssVar("--plot-grid");
    ctx.lineWidth = 1;
    // y grid and labels
    const ys = niceStep(ymax - ymin, 4);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let y = Math.ceil(ymin / ys) * ys; y <= ymax; y += ys) {
      ctx.beginPath(); ctx.moveTo(m.l, py(y)); ctx.lineTo(m.l + W, py(y)); ctx.stroke();
      ctx.fillText(formatTick(y), m.l - 6, py(y));
    }
    // x grid and labels
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const xticks = [];
    if (opts.xlog) {
      for (let e = Math.ceil(xmin); e <= xmax; e++) xticks.push(Math.pow(10, e));
    } else {
      const xs = niceStep(xmax - xmin, 6);
      for (let x = Math.ceil(xmin / xs) * xs; x <= xmax + 1e-9; x += xs) xticks.push(x);
    }
    for (const x of xticks) {
      ctx.beginPath(); ctx.moveTo(px(x), m.t); ctx.lineTo(px(x), m.t + H); ctx.stroke();
      ctx.fillText(formatTick(x), px(x), m.t + H + 5);
    }
    ctx.fillText(opts.xlabel, m.l + W / 2, m.t + H + 22);
    ctx.save();
    ctx.translate(14, m.t + H / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = "middle";
    ctx.fillText(opts.ylabel, 0, 0);
    ctx.restore();
    // data
    const colours = [cssVar("--plot-line"), cssVar("--plot-line-2")];
    series.forEach((s, k) => {
      ctx.strokeStyle = colours[k % colours.length];
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < s.x.length; i++) {
        if (opts.xlog && !(s.x[i] > 0)) continue;
        const X = px(s.x[i]), Y = py(s.y[i]);
        if (started) ctx.lineTo(X, Y); else { ctx.moveTo(X, Y); started = true; }
      }
      ctx.stroke();
    });
  }

  function drawSpectrum() {
    if (!app.lastSpectrum) return;
    const { spectrum, beam } = app.lastSpectrum;
    linePlot($("spectrum-plot"), [{ x: spectrum.x, y: spectrum.y }],
      { xlabel: "Energy (keV)", ylabel: "Relative fluence", xlog: beam === "MV" });
    let text = `Mean energy ${spectrum.mean_keV.toFixed(1)} keV`;
    if (spectrum.hvl_mm_al !== undefined) text += ` · half-value layer ${spectrum.hvl_mm_al.toFixed(2)} mm Al`;
    $("spectrum-stats").textContent = text;
  }

  function render(res) {
    const [nAng, nv, nu] = res.projShape;
    const projection = new Float32Array(res.projection);
    const sinogram = new Float32Array(res.sinogram);
    const pr = percentiles(projection, 0.005, 0.995);
    drawImage($("projection"), projection, nu, nv, pr[0], pr[1], Math.max(64, Math.min(160, nv * 6)));
    const sr = percentiles(sinogram, 0.005, 0.995);
    drawImage($("sinogram"), sinogram, nu, nAng, sr[0], sr[1], Math.min(300, Math.max(160, nAng)));

    app.recon = { data: new Float32Array(res.recon), shape: res.reconShape, voxelMm: res.voxelMm };
    const slice = $("slice");
    slice.max = String(res.reconShape[0] - 1);
    slice.value = String(Math.floor(res.reconShape[0] / 2));
    for (const id of ["slice", "level", "width", "auto-window", "download"]) $(id).disabled = false;
    autoWindow();
  }

  function currentSlice() {
    const [nz, ny, nx] = app.recon.shape;
    const k = Math.min(nz - 1, Number($("slice").value));
    return { k, ny, nx, data: app.recon.data.subarray(k * ny * nx, (k + 1) * ny * nx) };
  }

  function autoWindow() {
    if (!app.recon) return;
    const { data } = currentSlice();
    // Window from half the median (the phantom body) to the brightest
    // inserts, so the air around the phantom does not compress the contrast.
    const [median, hi] = percentiles(data, 0.5, 0.995);
    const lo = Math.max(percentiles(data, 0.01, 0.01)[0], 0.5 * median);
    const top = Math.max(0.05, hi * 1.6);
    for (const id of ["level", "width"]) $(id).max = top.toFixed(3);
    $("level").value = ((lo + hi) / 2).toFixed(4);
    $("width").value = Math.max(0.005, hi - lo).toFixed(4);
    drawRecon();
  }

  function drawRecon() {
    if (!app.recon) return;
    const { k, ny, nx, data } = currentSlice();
    const level = Number($("level").value);
    const width = Number($("width").value);
    const vmin = level - width / 2;
    const vmax = level + width / 2;
    drawImage($("recon"), data, nx, ny, vmin, vmax);
    $("slice-out").textContent = `${k + 1} of ${app.recon.shape[0]}`;
    $("level-out").textContent = level.toFixed(3);
    $("width-out").textContent = width.toFixed(3);
    $("cb-min").textContent = vmin.toFixed(3);
    $("cb-max").textContent = `${vmax.toFixed(3)} 1/cm`;
    const row = Math.floor(ny / 2);
    const dx = app.recon.voxelMm[2];
    const x = Array.from({ length: nx }, (_, i) => (i - (nx - 1) / 2) * dx);
    const y = Array.from(data.subarray(row * nx, (row + 1) * nx));
    app.lastProfile = { x, y };
    drawProfile();
  }

  function drawProfile() {
    if (!app.lastProfile) return;
    linePlot($("profile-plot"), [app.lastProfile],
      { xlabel: "Position along the central row (mm)", ylabel: "μ (1/cm)", aspect: 0.3 });
  }

  function downloadNpy() {
    const { data, shape } = app.recon;
    let header = `{'descr': '<f4', 'fortran_order': False, 'shape': (${shape.join(", ")}), }`;
    const pad = (64 - ((10 + header.length + 1) % 64)) % 64;
    header += " ".repeat(pad) + "\n";
    const bytes = new Uint8Array(10 + header.length + data.byteLength);
    bytes.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, header.length & 0xff, header.length >> 8]);
    for (let i = 0; i < header.length; i++) bytes[10 + i] = header.charCodeAt(i);
    bytes.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), 10 + header.length);
    const url = URL.createObjectURL(new Blob([bytes], { type: "application/octet-stream" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "fastcat_reconstruction.npy";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // --- Uploaded CT -------------------------------------------------------------------
  const CT_WINDOW = [-400, 1200]; // HU window for the previews

  function flipRows(data, w, h) {
    const out = new Float32Array(data.length);
    for (let r = 0; r < h; r++) out.set(data.subarray(r * w, (r + 1) * w), (h - 1 - r) * w);
    return out;
  }

  // Draw an image scaled to the canvas width with the given height/width ratio
  function drawScaled(canvas, data, w, h, vmin, vmax, aspect) {
    const off = document.createElement("canvas");
    drawImage(off, data, w, h, vmin, vmax);
    const dpr = window.devicePixelRatio || 1;
    const cssW = canvas.clientWidth || 150;
    const cssH = Math.max(40, Math.round(cssW * aspect));
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.height = cssH + "px";
    const ctx = canvas.getContext("2d");
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
    return ctx;
  }

  function drawCtPreview() {
    const ct = app.ct;
    if (!ct) return;
    const [dz, dy, dx] = ct.spacing;
    const k = Number($("ct-center").value);
    // Sagittal view through the middle, head (higher z) at the top
    const canvas = $("ct-sagittal");
    const ctx = drawScaled(canvas, flipRows(ct.sagittal, ct.ny, ct.nz), ct.ny, ct.nz,
      CT_WINDOW[0], CT_WINDOW[1], (ct.nz * dz) / (ct.ny * dy));
    const y = ((ct.nz - 1 - k + 0.5) / ct.nz) * canvas.height;
    ctx.strokeStyle = cssVar("--accent");
    ctx.lineWidth = 2 * (window.devicePixelRatio || 1);
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke();
    if (ct.axial) {
      drawScaled($("ct-axial"), ct.axial, ct.nx, ct.ny, CT_WINDOW[0], CT_WINDOW[1], (ct.ny * dy) / (ct.nx * dx));
    }
    $("ct-center-out").textContent = `slice ${k + 1} of ${ct.nz}`;
  }

  async function loadCt(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length || app.busy) return;
    showError("");
    setBusy(true);
    $("ct-status").textContent = `Reading ${files.length} files…`;
    try {
      const buffers = await Promise.all(files.map((f) => f.arrayBuffer()));
      const r = await simCall({ cmd: "dicom", files: buffers }, "dicom_loaded", buffers);
      app.ct = {
        id: (app.ct ? app.ct.id : 0) + 1, nz: r.nz, ny: r.ny, nx: r.nx, spacing: r.spacing,
        sagittal: new Float32Array(r.sagittal), axial: new Float32Array(r.axial),
      };
      const slider = $("ct-center");
      slider.max = String(r.nz - 1);
      slider.value = String(Math.floor(r.nz / 2));
      $("ct-preview").hidden = false;
      const [dz, dy, dx] = r.spacing;
      $("ct-status").textContent = `${r.nz} slices of ${r.ny} × ${r.nx}, voxels ` +
        `${dz.toFixed(2)} × ${dy.toFixed(2)} × ${dx.toFixed(2)} mm. Choose the scan centre, then run.`;
      drawCtPreview();
    } catch (err) {
      $("ct-status").textContent = "Could not read these files as a CT series.";
      showError(err.message);
    } finally {
      setBusy(false);
    }
  }
  $("ct-files").addEventListener("change", (event) => loadCt(event.target.files));
  $("ct-folder").addEventListener("change", (event) => loadCt(event.target.files));

  let sliceTimer = null;
  async function requestAxial() {
    if (!app.ct) return;
    if (app.pending) {
      sliceTimer = setTimeout(requestAxial, 200);
      return;
    }
    const k = Number($("ct-center").value);
    try {
      const r = await simCall({ cmd: "ct_slice", k }, "ct_slice");
      if (app.ct && Number($("ct-center").value) === r.k) {
        app.ct.axial = new Float32Array(r.axial);
        drawCtPreview();
      }
    } catch (err) {
      showError(err.message);
    }
  }
  $("ct-center").addEventListener("input", () => {
    drawCtPreview();
    clearTimeout(sliceTimer);
    sliceTimer = setTimeout(requestAxial, 80);
  });

  $("slice").addEventListener("input", drawRecon);
  $("level").addEventListener("input", drawRecon);
  $("width").addEventListener("input", drawRecon);
  $("auto-window").addEventListener("click", autoWindow);
  $("download").addEventListener("click", downloadNpy);
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { drawSpectrum(); drawProfile(); drawCtPreview(); }, 150);
  });
})();
