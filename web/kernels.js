/*
 * Projection kernels for fastcat in the browser.
 *
 * These are JavaScript ports of the numba kernels in fastcat/projectors.py
 * and follow the same conventions (TIGRE's interpolated ray-marching
 * projector, voxel-driven backprojection). Ray geometry is computed in
 * Python by fastcat itself and passed in, already in voxel-index units.
 *
 * Loaded with importScripts() in the simulation and ray-tracing workers.
 */
(function (global) {
  "use strict";

  // Sample range of a ray inside the support of the interpolated volume,
  // [-1, n] on each axis. Returns null when the ray misses.
  function clipRay(sx, sy, sz, stx, sty, stz, nx, ny, nz, nsamp) {
    let tmin = 0;
    let tmax = nsamp;
    const s = [sx, sy, sz];
    const st = [stx, sty, stz];
    const up = [nx, ny, nz];
    for (let k = 0; k < 3; k++) {
      if (st[k] !== 0) {
        let t1 = (-1 - s[k]) / st[k];
        let t2 = (up[k] - s[k]) / st[k];
        if (t1 > t2) { const t = t1; t1 = t2; t2 = t; }
        if (t1 > tmin) tmin = t1;
        if (t2 < tmax) tmax = t2;
      } else if (s[k] <= -1 || s[k] >= up[k]) {
        return null;
      }
    }
    if (tmax < tmin) return null;
    return [Math.ceil(tmin), Math.floor(tmax)];
  }

  /*
   * Line integrals of every material at once.
   *
   * groups: Uint8Array (nz*ny*nx) with 0 for empty voxels and g+1 for
   *   material group g. Each group's indicator function is interpolated
   *   trilinearly, exactly as the float projector interpolates a volume.
   * src, det0, eu, ev: Float64Array(nAng*3) ray geometry in voxel units
   *   (x, y, z), from fastcat.projectors._CpuGeometry.ray_geometry().
   * vox: [dx, dy, dz] voxel size in mm.
   * density: optional Float32Array (nz*ny*nx). If given, each group's
   *   indicator is weighted by the voxel density (for CT phantoms, where
   *   mu = mu/rho of the material times the voxel density).
   * Returns Float32Array(nGroups * nAng * nv * nu), indexed [g][a][v][u].
   */
  function traceGroups(groups, nz, ny, nx, nGroups, src, det0, eu, ev,
                       nAng, nv, nu, vox, accuracy, density) {
    const D = density || null;
    const perGroup = nAng * nv * nu;
    const out = new Float32Array(nGroups * perGroup);
    const acc = new Float64Array(nGroups + 1);
    const plane = ny * nx;
    for (let a = 0; a < nAng; a++) {
      const a3 = 3 * a;
      const sx = src[a3], sy = src[a3 + 1], sz = src[a3 + 2];
      for (let v = 0; v < nv; v++) {
        for (let u = 0; u < nu; u++) {
          const px = det0[a3] + u * eu[a3] + v * ev[a3];
          const py = det0[a3 + 1] + u * eu[a3 + 1] + v * ev[a3 + 1];
          const pz = det0[a3 + 2] + u * eu[a3 + 2] + v * ev[a3 + 2];
          const dx = px - sx, dy = py - sy, dz = pz - sz;
          const nsamp = Math.ceil(Math.sqrt(dx * dx + dy * dy + dz * dz) / accuracy);
          if (nsamp < 1) continue;
          const stx = dx / nsamp, sty = dy / nsamp, stz = dz / nsamp;
          const range = clipRay(sx, sy, sz, stx, sty, stz, nx, ny, nz, nsamp);
          if (range === null) continue;
          acc.fill(0);
          for (let i = range[0]; i <= range[1]; i++) {
            const x = sx + i * stx, y = sy + i * sty, z = sz + i * stz;
            const xf = Math.floor(x), yf = Math.floor(y), zf = Math.floor(z);
            const fx = x - xf, fy = y - yf, fz = z - zf;
            const gx = 1 - fx, gy = 1 - fy, gz = 1 - fz;
            if (xf >= 0 && xf + 1 < nx && yf >= 0 && yf + 1 < ny && zf >= 0 && zf + 1 < nz) {
              const b = zf * plane + yf * nx + xf;
              let g;
              if (D === null) {
                g = groups[b];                  if (g) acc[g] += gz * gy * gx;
                g = groups[b + 1];              if (g) acc[g] += gz * gy * fx;
                g = groups[b + nx];             if (g) acc[g] += gz * fy * gx;
                g = groups[b + nx + 1];         if (g) acc[g] += gz * fy * fx;
                g = groups[b + plane];          if (g) acc[g] += fz * gy * gx;
                g = groups[b + plane + 1];      if (g) acc[g] += fz * gy * fx;
                g = groups[b + plane + nx];     if (g) acc[g] += fz * fy * gx;
                g = groups[b + plane + nx + 1]; if (g) acc[g] += fz * fy * fx;
              } else {
                let i;
                i = b;                  g = groups[i]; if (g) acc[g] += gz * gy * gx * D[i];
                i = b + 1;              g = groups[i]; if (g) acc[g] += gz * gy * fx * D[i];
                i = b + nx;             g = groups[i]; if (g) acc[g] += gz * fy * gx * D[i];
                i = b + nx + 1;         g = groups[i]; if (g) acc[g] += gz * fy * fx * D[i];
                i = b + plane;          g = groups[i]; if (g) acc[g] += fz * gy * gx * D[i];
                i = b + plane + 1;      g = groups[i]; if (g) acc[g] += fz * gy * fx * D[i];
                i = b + plane + nx;     g = groups[i]; if (g) acc[g] += fz * fy * gx * D[i];
                i = b + plane + nx + 1; g = groups[i]; if (g) acc[g] += fz * fy * fx * D[i];
              }
            } else {
              for (let kz = 0; kz < 2; kz++) {
                const zi = zf + kz;
                if (zi < 0 || zi >= nz) continue;
                const wz = kz ? fz : gz;
                for (let ky = 0; ky < 2; ky++) {
                  const yi = yf + ky;
                  if (yi < 0 || yi >= ny) continue;
                  const wy = ky ? fy : gy;
                  for (let kx = 0; kx < 2; kx++) {
                    const xi = xf + kx;
                    if (xi < 0 || xi >= nx) continue;
                    const i = zi * plane + yi * nx + xi;
                    const g = groups[i];
                    if (g) acc[g] += wz * wy * (kx ? fx : gx) * (D === null ? 1 : D[i]);
                  }
                }
              }
            }
          }
          const step = Math.sqrt((stx * vox[0]) ** 2 + (sty * vox[1]) ** 2 + (stz * vox[2]) ** 2);
          const ray = (a * nv + v) * nu + u;
          for (let g = 1; g <= nGroups; g++) {
            if (acc[g] !== 0) out[(g - 1) * perGroup + ray] = acc[g] * step;
          }
        }
      }
    }
    return out;
  }

  // Trilinear interpolation with zero outside the volume (CUDA border mode)
  function trilinear(vol, nz, ny, nx, x, y, z) {
    const xf = Math.floor(x), yf = Math.floor(y), zf = Math.floor(z);
    const fx = x - xf, fy = y - yf, fz = z - zf;
    const plane = ny * nx;
    if (xf >= 0 && xf + 1 < nx && yf >= 0 && yf + 1 < ny && zf >= 0 && zf + 1 < nz) {
      const b = zf * plane + yf * nx + xf;
      const c00 = vol[b] + fx * (vol[b + 1] - vol[b]);
      const c01 = vol[b + nx] + fx * (vol[b + nx + 1] - vol[b + nx]);
      const c10 = vol[b + plane] + fx * (vol[b + plane + 1] - vol[b + plane]);
      const c11 = vol[b + plane + nx] + fx * (vol[b + plane + nx + 1] - vol[b + plane + nx]);
      const c0 = c00 + fy * (c01 - c00);
      const c1 = c10 + fy * (c11 - c10);
      return c0 + fz * (c1 - c0);
    }
    let total = 0;
    for (let kz = 0; kz < 2; kz++) {
      const zi = zf + kz;
      if (zi < 0 || zi >= nz) continue;
      const wz = kz ? fz : 1 - fz;
      for (let ky = 0; ky < 2; ky++) {
        const yi = yf + ky;
        if (yi < 0 || yi >= ny) continue;
        const wy = ky ? fy : 1 - fy;
        for (let kx = 0; kx < 2; kx++) {
          const xi = xf + kx;
          if (xi < 0 || xi >= nx) continue;
          total += wz * wy * (kx ? fx : 1 - fx) * vol[zi * plane + yi * nx + xi];
        }
      }
    }
    return total;
  }

  // Forward projection of a float volume (port of _forward_numba)
  function forward(vol, nz, ny, nx, src, det0, eu, ev, vox, accuracy, out, nAng, nv, nu) {
    for (let a = 0; a < nAng; a++) {
      const a3 = 3 * a;
      const sx = src[a3], sy = src[a3 + 1], sz = src[a3 + 2];
      for (let v = 0; v < nv; v++) {
        for (let u = 0; u < nu; u++) {
          const dx = det0[a3] + u * eu[a3] + v * ev[a3] - sx;
          const dy = det0[a3 + 1] + u * eu[a3 + 1] + v * ev[a3 + 1] - sy;
          const dz = det0[a3 + 2] + u * eu[a3 + 2] + v * ev[a3 + 2] - sz;
          const nsamp = Math.ceil(Math.sqrt(dx * dx + dy * dy + dz * dz) / accuracy);
          const ray = (a * nv + v) * nu + u;
          out[ray] = 0;
          if (nsamp < 1) continue;
          const stx = dx / nsamp, sty = dy / nsamp, stz = dz / nsamp;
          const range = clipRay(sx, sy, sz, stx, sty, stz, nx, ny, nz, nsamp);
          if (range === null) continue;
          let total = 0;
          for (let i = range[0]; i <= range[1]; i++) {
            total += trilinear(vol, nz, ny, nx, sx + i * stx, sy + i * sty, sz + i * stz);
          }
          out[ray] = total * Math.sqrt((stx * vox[0]) ** 2 + (sty * vox[1]) ** 2 + (stz * vox[2]) ** 2);
        }
      }
    }
  }

  function bilinear(proj, a, nv, nu, r, c) {
    if (!(r > -1 && r < nv && c > -1 && c < nu)) return 0;
    const rf = Math.floor(r), cf = Math.floor(c);
    const fr = r - rf, fc = c - cf;
    const base = a * nv * nu;
    if (rf >= 0 && rf + 1 < nv && cf >= 0 && cf + 1 < nu) {
      const i = base + rf * nu + cf;
      const top = proj[i] + fc * (proj[i + 1] - proj[i]);
      const bot = proj[i + nu] + fc * (proj[i + nu + 1] - proj[i + nu]);
      return top + fr * (bot - top);
    }
    let total = 0;
    for (let kr = 0; kr < 2; kr++) {
      const ri = rf + kr;
      if (ri < 0 || ri >= nv) continue;
      for (let kc = 0; kc < 2; kc++) {
        const ci = cf + kc;
        if (ci < 0 || ci >= nu) continue;
        total += (kr ? fr : 1 - fr) * (kc ? fc : 1 - fc) * proj[base + ri * nu + ci];
      }
    }
    return total;
  }

  // Voxel-driven backprojection (port of _backproject_numba)
  function backproject(proj, nAng, nv, nu, xs, ys, zs, offO, cosa, sina, dso, dsd, cor,
                       offD, dv, du, wscale, obliquity, out) {
    const nz = zs.length, ny = ys.length, nx = xs.length;
    const halfU = nu * 0.5 - 0.5, halfV = nv * 0.5 - 0.5;
    for (let k = 0; k < nz; k++) {
      for (let j = 0; j < ny; j++) {
        const row = (k * ny + j) * nx;
        for (let a = 0; a < nAng; a++) {
          const z = zs[k] + offO[3 * a];
          const y = ys[j] + offO[3 * a + 1];
          const c = cosa[a], s = sina[a];
          for (let i = 0; i < nx; i++) {
            const x = xs[i] + offO[3 * a + 2];
            const xr = c * x + s * y;
            const yr = -s * x + c * y - cor[a];
            const dist = dso[a] - xr;
            if (dist <= 0) continue;
            const t = dsd[a] / dist;
            const ud = t * yr, vd = t * z;
            const fu = (ud - offD[2 * a + 1]) / du + halfU;
            const fv = halfV - (vd - offD[2 * a]) / dv;
            const val = bilinear(proj, a, nv, nu, fv, fu);
            if (val === 0) continue;
            let w = wscale[a] / (dist * dist);
            if (obliquity) w *= Math.sqrt(dsd[a] * dsd[a] + ud * ud + vd * vd);
            out[row + i] += val * w;
          }
        }
      }
    }
  }

  // --- Entry points called from Python (Pyodide) with numpy arrays ---------
  // Arguments are PyProxies of C-contiguous numpy arrays; getBuffer() gives
  // zero-copy views into the WebAssembly heap, so results land in `out`.
  function withBuffers(proxies, fn) {
    const bufs = proxies.map((p) => (p && typeof p.getBuffer === "function" ? p.getBuffer() : null));
    try {
      return fn(bufs);
    } finally {
      bufs.forEach((b) => b && b.release());
    }
  }

  function forwardPy(vol, src, det0, eu, ev, vox, accuracy, out) {
    withBuffers([vol, src, det0, eu, ev, vox, out], (b) => {
      const [nz, ny, nx] = b[0].shape;
      const [nAng, nv, nu] = b[6].shape;
      forward(b[0].data, nz, ny, nx, b[1].data, b[2].data, b[3].data, b[4].data,
              b[5].data, accuracy, b[6].data, nAng, nv, nu);
    });
  }

  function backprojectPy(proj, xs, ys, zs, offO, cosa, sina, dso, dsd, cor, offD, dv, du,
                         wscale, obliquity, out) {
    withBuffers([proj, xs, ys, zs, offO, cosa, sina, dso, dsd, cor, offD, wscale, out], (b) => {
      const [nAng, nv, nu] = b[0].shape;
      backproject(b[0].data, nAng, nv, nu, b[1].data, b[2].data, b[3].data, b[4].data,
                  b[5].data, b[6].data, b[7].data, b[8].data, b[9].data, b[10].data,
                  dv, du, b[11].data, obliquity, b[12].data);
    });
  }

  global.fastcatKernels = { traceGroups, forward, backproject, forwardPy, backprojectPy };
})(typeof self !== "undefined" ? self : globalThis);
