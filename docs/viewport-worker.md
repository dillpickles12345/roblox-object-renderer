# Viewport worker (`r-object viewport-worker`)

`r-object viewport-worker [--offline]` runs a persistent JSON worker over stdin/stdout that takes one request at a time and renders Roblox `ViewportFrame` snapshots with a GPU renderer it keeps warm.

[r-interface](https://github.com/Anime-Vanguards/r-interface) (`r-interface`) spawns this worker automatically to render 3D `ViewportFrame` contents inside UI previews and its desktop storybook. Build `r-object` beside an `r-interface` checkout, install `r-object` on your `PATH`, or point `R_INTERFACE_VIEWPORT_WORKER` at any `r-object` binary (see `r-interface`'s `docs/viewports.md`).

## Wire protocol

Send one JSON request per line on `stdin`; receive one JSON reply per line on `stdout`. A request that fails gets `{ "error": "..." }` as its reply, and the worker keeps running. The process exits cleanly when `stdin` closes. Pass `--offline` to restrict asset resolution to local caches and installs.

| Request | Reply |
|---|---|
| `{ "viewport": <snapshot>, "out": "<file.png>" }` | `{ "file", "warnings", "background" }` after writing the PNG |
| `{ "command": "asset", "uri": "<content id>", "out": "<file>" }` | `{ "file", "kind" }` after writing the asset bytes |

## Snapshot format

```json
{
  "version": 1,
  "width": 320,
  "height": 240,
  "camera": { "mode": "cFrame", "components": [0, 5, 10, 1, 0, 0, 0, 1, 0, 0, 0, 1], "fov": 70 },
  "background": { "color": [0.1, 0.1, 0.1], "transparency": 0 },
  "quality": 21,
  "deviceScale": 1,
  "instances": [
    { "id": 1, "parent": 0, "class": "ViewportFrame", "name": "Frame", "properties": { ... } },
    { "id": 2, "parent": 1, "class": "Part", "name": "Block", "properties": { ... }, "references": { ... } }
  ]
}
```

- **`width` / `height`:** Output size in logical GUI pixels (Studio always renders `ViewportFrame`s at logical size regardless of device DPI scale), capped at 2048 per axis.
- **`camera`:** Any `r-object` camera object (typically `cFrame` with 12 CFrame components and `fov`).
- **`background`:** Optional `BackgroundColor3` (`0..1`) and `BackgroundTransparency`. When provided, the render target clears to this color so anti-aliased geometry edges blend against the fill as they do in Studio, and the reply includes `"background": true`. When omitted, the background is transparent.
- **`quality` / `deviceScale`:** Optional. The graphics quality level the frame is seen at (a whole number, 1 to 21) and the device's GUI scale (above 0, at most 8; 1 when omitted). Send the facts and `r-object` picks the edge samples Roblox uses:

  | `deviceScale` | levels 1-16 | level 17 | levels 18-21 |
  |---|---|---|---|
  | below 2 | 1 (hard edges) | 2 | 4 |
  | 2 and up | 4 | 4 | 4 |

  With 2 or 4 samples an edge mixes in the `background` color at full strength, so a frame at `BackgroundTransparency` 1 gets a thin outline in its `BackgroundColor3`, as in Roblox. With 1 sample there is none. Without `quality`, the picture always has 4 samples, with or without `deviceScale`. A value out of range or of the wrong type fails the request. Versions that don't know these fields ignore them, so `version` stays 1.
- **`instances`:** Ordered parent-before-child. The `ViewportFrame` comes first (carrying its own `Ambient`, `LightColor`, and `LightDirection`; no shadows, fog, or post effects, though a child `Sky` supplies reflections), followed by its descendants. Additional roots (`parent: 0`) can follow, such as `MaterialService` with `MaterialVariant`s.
  - `properties` use `rbx-dom` JSON encodings.
  - `references` map `Ref` properties to another instance's `id` (unknown IDs resolve to `nil`).
  - `WorldModel` acts as a container like `Model`, and `MeshPart`s preserve `InitialSize` so meshes scale by `Size / InitialSize`.

## Assets, caching, and embedding

- Meshes and textures resolve through the same caches, local Roblox installation, and downloader as `r-object render` ([assets.md](assets.md)). A request whose required assets are missing fails with an error that names them.
- Built-in material textures (`Plastic`, `Wood`, etc.) require a local Roblox Studio or Player installation; without one, only textureless materials like `SmoothPlastic` can draw. A `ViewportFrame` without a child `Sky` needs no skybox textures.
- After 30 seconds idle, the worker releases transient renderer state and in-memory download buffers while keeping the GPU device and texture caches warm.
- **Rust library embedding:** Link the `r-object` crate and call `r_object::viewport::serve(assets, &mut commands)` with a custom `r_object::viewport::Commands` implementation (`handle` intercepts requests before built-in handlers; `release_idle` frees custom caches on idle).
- **Scene server:** `r-object scene` ([scene.md](scene.md)) is this worker with a `Commands` that takes every request holding an `"op"` key: a scene built and changed in code, drawn with kept frames. Lines without `"op"` still reach the worker's own handlers.
