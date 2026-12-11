# Scenes in code (`r-object scene`)

`r-object scene` holds a Roblox scene in memory and lets a program build it, change it and draw it, like a three.js scene with
Roblox's classes and property names. A program talks to it over JSON lines on stdin and stdout. Python and Node clients
are included, and any language that can start a process can drive it.

A scene built this way is an ordinary Roblox DataModel. Saved through the API, it is the same file Studio or `r-object render`
reads, and `r-object render` draws that file pixel for pixel as `r-object scene` drew it (see "Tests").

```
r-object scene [--offline] [--state-dir DIR]
```

- `--offline`: no downloads. Assets that are not on disk or in a Roblox install are drawn without their texture. Render
  replies list them under `stats.missing`.
- `--state-dir`: where caches and default render output go (as for every r-object command).

## Quick start

Python (standard library only, `clients/python/r_object_scene.py`):

```python
from r_object_scene import Scene, Instance, Vector3, Color3, CFrame, Enum

with Scene.open(offline=True) as game:
	part = Instance.new("Part", game.Workspace, Size=Vector3.new(4, 1, 2), Color=Color3.fromRGB(255, 0, 0))
	ball = Instance.new("Part", game.Workspace, Shape=Enum.PartType.Ball, Position=Vector3.new(3, 1, 0))
	game.Workspace.CurrentCamera.CFrame = CFrame.lookAt(Vector3.new(8, 6, 10), Vector3.new(0, 1, 0))
	game.render("a.png", 800, 600)
	ball.Position = Vector3.new(-3, 1, 0)      # only the ball is re-walked
	game.render("b.png", 800, 600)
	print(game.pick(400, 300).Instance.Name)  # what is at the centre pixel
	game.save("scene.rbxl")
```

Node (ESM, no dependencies, `clients/node/r-object-scene.mjs`):

```js
import { Scene, Instance, Vector3, Color3, CFrame } from "./clients/node/r-object-scene.mjs";
const game = await Scene.open({ offline: true });
const part = Instance.new("Part", game.Workspace, { Size: Vector3.new(4, 1, 2), Color: Color3.fromRGB(255, 0, 0) });
game.camera.lookAt(Vector3.new(8, 6, 10), Vector3.new(0, 1, 0));
await game.render({ out: "a.png", width: 800, height: 600 });
await game.close();
```

Both clients queue writes. Property sets, creates, destroys and clones are sent as one `batch` just before the next call
that needs an answer (render, pick, save, load, a property read, `flush()`). A loop that moves a thousand parts costs one
round trip. A property the client set or was told reads from its own copy. Any other property is read from r-object: in
Python, attribute access does this; in Node it is `await inst.get("Name")`, and a synchronous read of an unknown property
throws an error that names it.

Each client finds r-object through `$R_OBJECT_BIN`, then the checkout's `target/release/r-object`, then `r-object` on the PATH. See
`clients/python/README.md` and `clients/node/README.md`.

## Wire protocol

There is one JSON object per line each way. Every request may carry an `"id"`, and its reply carries the same id.
Replies come in request order.

```json
{"id": 7, "op": "set", "ref": "ball", "props": {"Position": [3, 1, 0]}}
{"id": 7, "ok": true}
{"id": 8, "op": "set", "ref": "ball", "props": {"Colour": [1, 0, 0]}}
{"id": 8, "ok": false, "error": {"code": "unknown_property", "message": "Part has no property \"Colour\"", "hint": "Color", "ref": "ball", "property": "Colour"}}
```

The process is the [viewport worker](viewport-worker.md) with a scene server in front: a line with an `"op"` key goes to
the scene server, and any other line goes to the worker's own handlers. After 30 seconds without requests, the GPU
renderer and the frame caches are released. The scene itself is kept, and the next render opens the renderer again.

An error reply has `code` and `message`, plus whichever of these apply:

- `hint`: the nearest valid name.
- `ref` and `property`: what the error is about.
- `expected`: the value form wanted.
- `index`: the failing op of a batch.

| Code | When |
| --- | --- |
| `bad_request` | Malformed JSON, a missing or mistyped field, or a nested batch |
| `unknown_op` | No such op |
| `unknown_scene` | No scene of that name |
| `unknown_ref` | No instance under that ref, or it was destroyed |
| `ref_taken` | `create`/`clone` named a ref already in use, or a reserved name |
| `unknown_class` | The class is not in r-object's reflection database |
| `unknown_property` | The class has no such property |
| `bad_value` | The value does not convert to the property's type |
| `read_only` | The property is computed or not saved (`Mass`, `ClassName`) |
| `cycle` | A parent would be its own descendant |
| `io` | A file could not be read or written |
| `load_failed` | The bytes are not a model or place file |
| `render_failed` | The GPU could not draw |
| `missing_assets` | A `strict` render had an asset it could not get |
| `internal` | A bug in r-object; the scene is unchanged as far as possible |

## Scenes and refs

A process can hold many scenes by name. Each request takes `"scene"` (default `"main"`). `main` is made on first use as
an empty place.

Instances are named by **refs**, which are strings:

- The client chooses a ref on `create` or `clone` (`"ref": "ball"`).
- An instance the client never named gets `"#n"` the first time a reply mentions it.
- A destroyed instance's ref is retired and never names anything again.
- Reserved refs: `game` (the root), and in a place `Workspace`, `Lighting`, `MaterialService` and `Camera` (the
  Workspace's CurrentCamera).

## Values

A property value is given in the canonical tagged form that `get` returns, or in a shorthand. Either way, the value is
stored the way a saved file stores it: Color as Color3uint8, MaterialService's `Use2022Materials` as
`Use2022MaterialsXml`, and BrickColor as the Color it names. As a result, a saved file reads back equal to the session.

| Type | Tagged | Shorthand |
| --- | --- | --- |
| Vector3 / Vector2 | `{"Vector3": [x, y, z]}` | `[x, y, z]` |
| Color3 | `{"Color3": [r, g, b]}` (0-1) | `[r, g, b]`, `"#rrggbb"` |
| CFrame | `{"CFrame": {"position": [..], "orientation": [[row0], [row1], [row2]]}}` | `[x, y, z]`, or 12 numbers `x y z R00 .. R22` |
| Enum | `{"Enum": 288}` | `"Neon"`, `"Enum.Material.Neon"`, `288` |
| BrickColor | `{"BrickColor": 23}` | `"Bright blue"` |
| UDim2 | `{"UDim2": [[xs, xo], [ys, yo]]}` | `[xs, xo, ys, yo]` |
| Ref | `{"Ref": "ball"}` | `"ball"`, `null` |
| Content | `{"Content": ..}` | `"rbxassetid://123"` |
| Bool, numbers, String | `{"Float32": 0.5}` | `0.5`, `true`, `"text"` |
| Sequences | `{"NumberSequence": ..}` | as playback JSON writes them ([playback.md](playback.md)) |

Some names are **derived**: they are not stored but converted on the way in and out, as Roblox does.

- On BaseParts, `Position`, `Orientation` (degrees, Y-X-Z order) and `Rotation` (degrees, X-Y-Z order) read and write
  the CFrame.
- `BrickColor` sets `Color`.
- `Parent` moves the instance; `null` takes it out of the world without destroying it.
- `Name` renames it.

## Ops

| Op | Request | Reply |
| --- | --- | --- |
| `hello` | `protocol` (1) | `protocol`, `r_object`, `adapter` (GPU name), `offline` |
| `new` | `kind`: `place` (Workspace, Camera, Lighting, MaterialService) or `model` (an empty root); `lighting`: `default` or `none`; `materials`: `2022` or `legacy` | `game`, `workspace` |
| `create` | `class`, `parent` (default the Workspace, or the root of a model), `ref`, `props`, `attributes` | `ref` |
| `set` | `ref`, `props`, `attributes` (`null` removes) | |
| `get` | `ref`, `props` (default: every stored one) | `props` (tagged), `defaulted` (those not set, read from class defaults) |
| `destroy` | `ref` | `destroyed`: the refs gone, descendants included |
| `clone` | `ref`, `as` (the copy's ref), `parent` | `ref`, `map` (original ref to copy ref) |
| `find` | `path` (`"Workspace.Model.Part"`), or `under` + `name` / `class` (IsA) + `recursive` | `refs` |
| `tree` | `ref` (default `game`), `depth` | `nodes`: `{ref, class, name, children \| childCount}` |
| `describe` | `class` | `class`, `superclass`, `props` (types and defaults), `derived` |
| `batch` | `ops`, `atomic` | `results`; on error, `index` |
| `load` | `path` or `bytes` (base64), `parent`, `mode`: `add` or `replace` | `refs` of what came in |
| `save` | `path` and/or `format` (`rbxm`, `rbxmx`, `rbxl`, `rbxlx`), `refs` (default the whole scene), `out: "base64"` | `path`, `bytes`, or `data` |
| `render` | `view`, `camera`, `stream`, `exact`, `strict`, `out` | `file` or `data`, `width`, `height`, `camera`, `generation`, `stats`, `warnings` |
| `pick` | `points` `[[x, y], ..]`, `stream` | `hits`: `{ref, name, class, path, position, distance}` or `null` (sky) |
| `stats` | | `instances`, `parts`, `generation`, `streams`, `frames`, `renderer` (memory) |
| `release` | | Frees the GPU renderer and frame caches now |
| `close` | | Drops the scene |

### batch

A batch runs its ops in order and stops at the first error. Earlier ops stay applied, and the error carries their
`index`. With `"atomic": true`, the batch is checked first (refs, classes, names and values, including refs created
earlier in the same batch) and applies nothing if any op fails. Batches cannot nest.

### render

- `view`: the same fields as a [render job's view](service.md), such as `width` and `height` (required), `msaa` (4),
  `bloom`, `background` and `ids`.
- `camera`:
  - omitted: the Workspace's CurrentCamera (its CFrame and FieldOfView), as Studio would show it.
  - `{"instance": ref}`: another Camera.
  - `"stream"`: the stream's last camera.
  - Any `CameraSpec` (`{"mode": "lookAt", "eye", "target", "fov"}`, `{"mode": "cFrame", "components": [12]}` or
    `{"mode": "orbit", ..}`). Orbit frames the scene's bounds.
- `out`:
  - `{"file": path}`
  - `{"base64": true}`: the PNG in `data`.
  - `{"none": true}`: timings and picking only.
  - Default: `<state dir>/scene/<pid>/frame-<n>.png`.
- `stream` (default `main`): an independent run of frames, each with its own last camera and kept GPU state, such as a
  main view and a thumbnail.
- `exact`: draw the scene from scratch, as `r-object render` does. By default the frame is **kept**: the scene is re-walked
  only where it changed (`stats.stepped` parts of `stats.parts`), and GPU buffers are reused. Kept frames are tested to
  match exact frames pixel for pixel.
- `strict`: fail with `missing_assets` instead of drawing without them.
- `stats.ms` splits the time into walk (scene to draw list), warm (asset loads), gpu, encode and total.

### pick

`pick` reads the ids pass of the stream's last frame. If the scene changed since then, it draws a new ids pass with the
same camera and size first, so a pick never names something that has moved away or been destroyed. `position` is the
world point on the surface under the pixel, and `distance` is its distance from the camera.

## Environment switches

- `R_OBJECT_SCENE_KEPT=0`: every frame re-extracts the scene from scratch (the walk is not kept between frames).
- `R_OBJECT_SCENE_CHECK=1`: every kept frame is also extracted fresh and compared. A difference is reported as a warning (a
  bug in the kept walk).

## Tests

- `scene::value`: value parsing in both forms, storage under file names and types, derived names, hints.
- `scene::edit`:
  - A kept scene equals a fresh extraction after 240 random edits.
  - A single edit steps one slot.
  - Every format round trips to an equal document.
  - Load, cycles and lighting changes.
- `scene_server`:
  - Every error code and the reply shapes.
  - Atomic and plain batches; refs never reused; save and load.
  - **Pixel identity**: an API-built place and model, drawn exactly and kept, before and after a move, equal pixel for
    pixel what `job::run` (the `r-object render` path) draws from the saved `.rbxl` / `.rbxm`.
  - Pick finds the ball's surface and never a stale hit.
- `crates/r-object/tests/scene_protocol.rs`: the binary over stdin, with the same scene saved and drawn by
  `r-object render --no-service`. The two PNGs are compared byte for byte, and lines without `"op"` still reach the worker.
- Clients: `python -I clients/python/test_r_object_scene.py` and `node --test clients/node/test.mjs` (the wire form against
  a fake r-object, then a real scene if an r-object binary is found).
