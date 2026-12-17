# Self-Consistent Schrödinger–Poisson Explorer (Web Demo)

An interactive, zero-dependency static web application for exploring the 1D/2D/3D Galerkin Finite Element Method (FEM) Schrödinger–Poisson solver from Feras Aldahlawi’s 2014 University of Chicago M.S. thesis.

## Features

- **1D Live Self-Consistent Solver (`demo/js/solver1d.js` + `demo/js/plot1d.js`)**: Runs an exact browser-native P1 Galerkin FEM Schrödinger–Poisson solver with Anderson DIIS mixing across four GaAs/AlGaAs heterostructure presets (`hemt`, `well`, `double-well`, `wafer`). Includes draggable Fermi level $E_F$, live self-consistent convergence playback, synchronized crosshairs, and exact BenDaniel–Duke analytical root comparison.
- **2D & 3D Nanostructures Explorer (`demo/js/viewer3d.js`)**: Interactive pure-Canvas 2D perspective 3D volumetric viewer and tri-planar orthogonal cross-section slicer (`XY`, `XZ`, `YZ`) for precomputed 3D Quantum Dot (`0D`), Quantum Wire (`1D`), Heterostructure Slab (`2DEG`), and 2D Periodic Heterostructure ($E_F$ sweep) FEM datasets.
- **Method & Benchmarks**: Mathematical formulation, Anderson DIIS summary, measured repository FEM benchmarks, and thesis citation.

---

## Local Preview

Because ES modules and `fetch('./data/datasets.json')` require HTTP (rather than `file://`), serve the `demo/` directory with any static web server:

```bash
python3 -m http.server -d demo 8000
```

Then open [http://localhost:8000](http://localhost:8000) in your browser.

---

## Regenerating Precomputed 2D/3D & Parity Datasets

To regenerate `demo/data/datasets.json` and `demo/data/parity_1d.json` from the repository's Python NumPy/SciPy FEM solvers:

```bash
python3 demo/scripts/generate_datasets.py
```

Run the JavaScript unit and Python-parity test suite with Node.js (v20+):

```bash
node --test demo/tests/test_solver1d.mjs
```

---

## Static Hosting

The `demo/` directory is 100% static HTML, CSS, ES Module JavaScript, and JSON—no bundler, Node runtime, or backend server is required in production. Deploy the contents of `demo/` directly to:

- **GitHub Pages** (deployed via `.github/workflows/pages.yml`; set **Settings → Pages → Source: GitHub Actions**)
- **Cloudflare Pages / Netlify / Vercel** (publish directory: `demo`, build command: none)
- **Any static file server / S3 bucket**

---

## Embedding in a Personal Website

Append `?embed=1` to hide the top navigation chrome and enable automatic height notifications via `window.parent.postMessage`.

### Supported Query Parameters

| Parameter | Values | Default |
| :--- | :--- | :--- |
| `embed` | `1` (hides header, breadcrumb, and footer chrome) | off |
| `view` | `1d`, `3d`, `method` | `1d` |
| `preset` | `hemt`, `well`, `double-well`, `wafer` | `hemt` |
| `theme` | `light`, `dark` | `light` (always `light` when `embed=1` unless `?theme=` is explicitly passed) |

### Example `<iframe>` with Auto-Resize

```html
<iframe
  id="sp-explorer"
  src="https://therealfrs.github.io/demos/schrodinger-poisson/?embed=1&view=1d&preset=hemt&theme=light"
  width="100%"
  height="760"
  style="border: 0; display: block;"
  loading="lazy"
  title="Self-Consistent Schrödinger–Poisson Explorer"
></iframe>

<script>
  window.addEventListener('message', function (event) {
    if (event.data && event.data.type === 'sp-demo-resize') {
      var frame = document.getElementById('sp-explorer');
      if (frame) frame.style.height = event.data.height + 'px';
    }
  });
</script>
```

You can also generate a customized embed snippet directly from the **Embed** button in the navigation bar of the web app.

---

## Deploying & Embedding in `therealfrs.github.io`

The `demo/` application shares the exact `#ebe8e1` warm-gray paper sheet, `#800000` deep maroon accents, zero-radius framing, and system typography of `therealfrs.github.io` and adapts cleanly to the `692px` inner width of blog posts when loaded with `?embed=1`.

1. **Copy the static `demo/` directory into `therealfrs.github.io`:**

   ```bash
   mkdir -p /path/to/therealfrs.github.io/demos/schrodinger-poisson
   cp -R demo/index.html demo/css demo/js demo/data /path/to/therealfrs.github.io/demos/schrodinger-poisson/
   ```

2. **Embed inside a Markdown blog post (`blog/posts/<slug>.md`):**

   Raw HTML passes straight through the Markdown pipeline in `therealfrs.github.io`. Paste a borderless iframe block directly into your post:

   ```html
   <iframe
     id="sp-explorer"
     src="/demos/schrodinger-poisson/?embed=1&view=1d&preset=hemt&theme=light"
     width="100%"
     height="760"
     style="border: 0; display: block;"
     loading="lazy"
     title="Self-Consistent Schrödinger–Poisson Explorer"
   ></iframe>
   <script>
     window.addEventListener('message', function (event) {
       if (event.data && event.data.type === 'sp-demo-resize') {
         var frame = document.getElementById('sp-explorer');
         if (frame) frame.style.height = event.data.height + 'px';
       }
     });
   </script>
   ```

3. **Rebuild the blog HTML and preview locally:**

   ```bash
   cd /path/to/therealfrs.github.io
   python3 scripts/build_blog.py
   python3 -m http.server 8000
   ```
