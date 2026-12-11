# Measuring parity with Roblox Studio

`r-object` derives its rendering and cost rules from controlled measurements against a dedicated Roblox Studio instance, comparing renders pixel by pixel and checking `r-object cost` against Studio's own counters.

Code lives in `crates/r-object/src/studio/`: `mod.rs` (capture Studio management), `place.rs` (capture place generation), `capture.rs` (Windows viewport capture), `compare.rs`, `export.rs`, `mcp.rs` (bridge client), and `calibrate.rs` + `calibrate/*` (calibration experiments).

`<state dir>` refers to the [state directory](building.md#standalone-commands-and-state) (`<checkout>/.cache` in a source checkout).

## Requirements

- **Live captures:** Roblox Studio on Windows (viewport capture reads pixels from the Studio window) plus a local Studio MCP bridge, a newline-delimited JSON-RPC TCP server that exposes `list_roblox_studios` and `execute_luau` (`studio_id`, `datamodel_type`, `code`). The bridge is not included in this repository; point `R_OBJECT_STUDIO_MCP` at `host:port` (or a port on `127.0.0.1`). Always keep the bridge bound to `localhost` ([SECURITY.md](../SECURITY.md)).
- **Offline reruns:** Replaying stored captures requires neither Studio nor a bridge.

## The capture Studio

`r-object studio open` generates a local place (`r-object-capture.rbxl`) and launches it in Studio. Captures only ever modify this dedicated place; all other open Studios receive read-only queries (`SerializationService` exports and property reads).

Each capture Studio is protected by a lock file in `<state dir>/studio/` so only one process drives it at a time. Run multiple capture Studios side by side by setting `R_OBJECT_CAPTURE_PLACE=<name>` (for example, keeping a separate `--pre2022` instance).

```sh
r-object studio open                                   # Open capture Studio (--pre2022 for legacy materials)
r-object studio open --technology Future --mesh-lods disabled   # Set place-level properties scripts cannot write
r-object studio status                                 # List open Studio windows and viewports
r-object studio luau -e "return workspace.CurrentCamera.ViewportSize"
r-object studio export "My Place" Workspace.Map --out map.rbxm  # Read-only export from any open Studio
r-object studio close
```

## Comparing scenes (`r-object compare`)

```sh
r-object compare Model.rbxm --views default,iso
r-object compare Model.rbxm --camera '{"mode":"orbit","yaw":25,"pitch":10,"fov":35}'
r-object compare Map.rbxm --camera-from out/map-cost --views path1-0-far --lod roblox
```

`r-object compare` loads the model into capture Studio with matching camera and lighting, captures Studio's viewport, renders `r-object` at the exact same resolution, and writes:
- `report.json`: percentage of pixels within `2/255` and `8/255` of Studio per view, with where each capture came from (see [Provenance](#provenance)).
- `studio.png`, `r-object.png`, `diff.png`, and `side-by-side.png`.

To keep comparisons deterministic, `r-object compare` freezes `Beam.TextureSpeed` to `0` and disables Terrain `Clouds` on both sides (Studio clouds drift continuously). Every capture also sets Studio's `Camera.Focus` 1 stud in front of the camera on its view line: Studio's edit camera turns to look at `Focus` before it draws, so one left elsewhere would turn the capture away from the view.

`r-object compare` and `r-object studio calibrate` set the capture Studio's `settings().Rendering.EditQualityLevel` to 21 (with `r-object compare --lod`, the level's quality) for their captures, read it back and fail if Studio reports another value, and put the previous value back when they finish, after an error too. Studio's default, `Automatic`, draws lower than `r-object` (no neon glow, for example).

**Batch comparison and caching:**
- Studio captures are cached in `<state dir>/captures` keyed by model, lighting, camera, resolution, Studio version, material generation, and the capture Studio's settings read back when the run starts (`EditQualityLevel`, `MeshPartDetailLevel`, `Lighting.Technology`, window DPI), so reruns only re-render `r-object` and a capture taken under other settings is never reused. Each cached `<key>.png` has a sidecar `<key>.capture.json` saying how it was taken.
- Set `R_OBJECT_RECAPTURE=1` to force fresh Studio captures.
- Set `R_OBJECT_CAPTURE_OFFLINE` to a report's `provenance.identity` (`<version>|<materials>|<quality>|<mesh detail>|<technology>|<dpi>`) to replay cached captures without Studio open; `"<version>|<materials>"` alone means edit quality 21, `Level00`, `Unified`, 144 DPI.
- `r-object`'s side draws GUIs (`BillboardGui` offsets, `SurfaceGui` layout) at the capture Studio's DPI scale, its window's DPI / 96, as Studio does; replayed offline, at `r-object`'s default (the image's height / 744).
- `tools/parity.py` runs a fixed benchmark (R15/R6 rigs and four classic catalog items by asset ID). `tools/survey.py` compares many instances from one place. Combine `r-object render --ids` with `tools/analysis/part_errors.py` to rank parts by pixel error.

Before and after each capture, `r-object compare` reads back the capture Studio's camera (`CFrame`, `FieldOfView`, `CameraType`) and fails the capture, without caching it, when Studio has moved it from the camera `r-object` set (more than 0.001 studs, about 0.01° of rotation or 0.001° of field of view): Studio's edit camera can turn the camera toward a stray `Camera.Focus` after the camera script returns. To keep it from doing so, the camera script returns only after Studio has drawn a frame with the camera set (`RunService.RenderStepped`, a second at most): Studio then keeps the camera and moves `Focus` onto its view line.

### The canary

The first time a run sets the capture quality (`r-object compare`, `r-object studio calibrate`, and so `tools/parity.py`), it checks the capture Studio first: Studio draws a small fixed scene of its own parts (SmoothPlastic blocks and a ball, a Neon bar, a `PointLight` with shadows, a `BillboardGui` sized in pixels) under `r-object`'s default lighting from a fixed camera, and the capture is compared with the golden kept for that Studio version in `<state dir>/canary/<version>/`. The scene hides what the capture place holds while it is up and puts it back after.

- No golden for the Studio version (or for a changed canary scene) yet: the capture becomes the golden, and the run says so (and how far it is from the previous version's golden).
- Within the tolerance (99% of pixels within `2/255` and 99.8% within `8/255`): the run goes on.
- Beyond it: the run fails before capturing, naming what likely changed: the settings Studio reads back otherwise than when the golden was taken (edit quality, DPI / GUI scale, `Lighting.Technology`, mesh detail), else what nothing reads back (Studio drawing below the quality it reports, a debug view left on, a turned camera, a GPU or driver change). The drifted capture is kept beside the golden as `.drift.png`. `--allow-canary-drift` warns and captures anyway; delete the golden to record a new one.

### Provenance

`report.json` has a `provenance` block: the date, the capture Studio's settings read back (Studio version, `EditQualityLevel`, `MeshPartDetailLevel`, `Lighting.Technology`, DPI), the capture identity (for `R_OBJECT_CAPTURE_OFFLINE`), the viewport, the GPU `r-object`'s side drew on, the `r-object` build (commit, whether the checkout was dirty, the executable's BLAKE3), the canary's result, and how many views were captured fresh or came from the cache. Each view's `capture` says whether it was fresh, the cached file, and how it was taken (its sidecar: date, settings, the camera read back after the capture, attempts, `r-object` build). The commit comes from `R_OBJECT_COMMIT` at build time when set, else from `git describe` when `crates/r-object/build.rs` last ran.

## Measured parity

Pixel agreement (percentage of pixels within `2/255` / `8/255` of Studio):
- **R15 rig:** 97.7% / 99.6%
- **R6 rig:** 98.3% / 99.7%
- **Catalog gear and hats:** 99.0–99.9% / 99.7–100.0%
- **Game characters, props, and places:** 98.0–99.99% / 99.4–100.0%


## Calibration experiments

`r-object studio calibrate <experiment>` builds a synthetic test scene in code (swatches, spheres, panels, emitters, lights), captures it in Studio, renders it in `r-object`, and outputs `out/calibrate/<experiment>/<run>/studio.png`, `r-object.png`, and `samples.json` (sampled pixel values at known world points for curve fitting). As in `r-object compare`, `r-object`'s side draws GUIs at the capture Studio's DPI scale (its window's DPI / 96); re-rendered offline (`R_OBJECT_RERENDER=1`), at `r-object`'s default (the image's height / 744).

Available experiment families are registered in `experiment()` in `crates/r-object/src/studio/calibrate.rs`, including `material-*`, `ibl-*`, `sky-*`, `atmosphere-*`, `fog*`, `post-*`, `bloom-*`, `neon-*`, `glass-*`, `light-*`, `lg-*` (light grid), `ao-*`, `shadow-*`, `particle-*`, `beam-*`, `trail-*`, `legacy-*`, `gui-*`, and `forcefield-*`.

**VFX and timeline calibration (`calibrate/timeline.rs`):**
- `vfx-attack:<bundle.rbxm>|auto:<effect path>`: plays an effect by its emit attributes frame by frame in Studio vs. `r-object`.
- `vfx-emitter:<bundle>|<emitter path>|<moment>|<variants>`: duplicates one emitter with a single property varied per copy.
- `exposure:<timeline experiment>`: averages many runs into a long exposure (useful when random particle placement makes single frames noisy).
- `vfx-sweep:<spec.json>`: runs batches of effects several per view.

Fitting scripts live in `tools/analysis/` (using `numpy` and `scipy`); each script's docstring notes which experiments it consumes and which constants it fits.

**Offline regression checks:**
1. Capture baseline `studio.png` runs once (`out/` and `.cache/` are git-ignored).
2. Re-render `r-object` offline against stored captures: `R_OBJECT_RERENDER=1 r-object studio calibrate <experiment>`.
3. Score regressions with `python tools/analysis/scorecard.py snapshot <before.json> <prefixes...>` and `compare <before.json> <after.json>`.

**Fuzz testing:**
```sh
cargo run -p r-object --release --example tools -- vfx_fuzz 500 1 out/vfx-fuzz extreme
```
The command generates randomized scenes across particle, beam, trail, light, decal, Glass, and Highlight properties (normal and edge values) and checks for panics, slow renders, non-determinism, blank effects (`sane`), and NaN/Inf radiance (`R_OBJECT_NAN_CHECK=1` highlights non-finite pixels in magenta in any render).

Maintainer experiments that depend on private/unpublished game assets are excluded from this repository, though the rules derived from them remain in code and documentation.

## Reporting a visual difference

Open an issue with the **"Looks different from Studio"** form and include your Studio version, graphics settings, a minimal self-contained scene, the `r-object` command, and side-by-side images. See [CONTRIBUTING.md](../CONTRIBUTING.md#measuring-against-studio).
