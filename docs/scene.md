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
- `--state-dir`: where caches go (as for every r-object command), and renders that name no file (`<state dir>/scene/<pid>/`).
  Without `--state-dir` or `R_OBJECT_STATE_DIR`, an r-object built in a checkout keeps its caches in the checkout's `.cache` but
  puts those renders in the OS temp dir (`<temp>/r-object-scene/<pid>/`); a standalone r-object uses its usual per-user state dir
  for both.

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

A write holding NaN or an infinity fails at once with `bad_value`, since JSON has no form for them. A reply without an id,
or with an id no request has, fails the oldest call still waiting, so no call waits for a reply that will not come. A call
can also give up after a `timeout` (`Scene.open(timeout=...)` in seconds in Python, `Scene.open({ timeout })` in
milliseconds in Node) with code `timeout`.

Each client finds r-object through `$R_OBJECT_BIN`, then the checkout's `target/release/r-object`, then `r-object` on the PATH. See
`clients/python/README.md` and `clients/node/README.md`.

## Wire protocol

There is one JSON object per line each way. Every request may carry an `"id"`, and its reply carries the same id.
Replies come in request order, and a number in a reply is never -0 (a rotation's zeros read `0`). A line that is not JSON has no id to answer under: its reply is
`{"id": null, "ok": false, "error": {"code": "bad_request", ..}}`. A key an op does not read (`"parnet"`) is refused with
`bad_request`, and the nearest key it reads is the `hint`.

```json
{"id": 7, "op": "set", "ref": "ball", "props": {"Position": [3, 1, 0]}}
{"id": 7, "ok": true}
{"id": 8, "op": "set", "ref": "ball", "props": {"Colour": [1, 0, 0]}}
{"id": 8, "ok": false, "error": {"code": "unknown_property", "message": "Part has no property \"Colour\"", "hint": "Color", "ref": "ball", "property": "Colour"}}
```

The process is the [viewport worker](viewport-worker.md) with a scene server in front: a line with an `"op"` key goes to
the scene server, and any other line goes to the worker's own handlers. After 30 seconds without requests, r-object lets go of
what it keeps for the next frames: the renderer's leftovers (prepared parts, unused materials, shadow maps, staging
buffers), each stream's kept GPU state and the last frame's ids and depth, and downloads held in memory. The GPU device,
loaded textures and the scenes stay. The next frame of a stream starts its kept state again, and the next `pick` draws
its ids again.

An error reply has `code` and `message`, plus whichever of these apply:

- `hint`: the nearest valid name.
- `ref` and `property`: what the error is about.
- `expected`: the value form wanted.
- `index`: the failing op of a batch.

| Code | When |
| --- | --- |
| `bad_request` | A line that is not JSON (the reply's `id` is `null`), a missing, mistyped or unknown field (`hint`: the nearest key), a nested batch, or an op an atomic batch cannot hold |
| `unknown_op` | No such op (`hint`: the nearest op) |
| `unknown_scene` | No scene of that name |
| `unknown_ref` | No instance under that ref, or it was destroyed |
| `ref_taken` | `create`/`clone` named a ref already in use, or a reserved name |
| `unknown_class` | The class is not in r-object's reflection database |
| `unknown_property` | The class has no such property |
| `bad_value` | The value does not convert to the property's type |
| `read_only` | The property is computed or not saved (`Mass`, `ClassName`), or a `destroy` or `Parent` of the root or a service (Workspace, Lighting, MaterialService, ..) |
| `cycle` | A parent would be its own descendant |
| `io` | A file could not be read or written, or ffmpeg is missing or stopped (`record_start`: the `hint` says how to get it) |
| `load_failed` | The bytes are not a model or place file |
| `render_failed` | The GPU could not draw |
| `missing_assets` | A `strict` render had an asset it could not get |
| `internal` | A bug in r-object; the scene is unchanged as far as possible, and every scene's next frame is walked and drawn anew |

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
| CFrame | `{"CFrame": {"position": [..], "orientation": [[row0], [row1], [row2]]}}` | `[x, y, z]`, 12 numbers `x y z R00 .. R22`, or `{"lookAt": {"eye": [x, y, z], "target": [x, y, z]}}` |
| Enum | `{"Enum": 288, "name": "Neon"}` (`get` adds the item's name; `set` takes it with or without) | `"Neon"`, `"Enum.Material.Neon"`, `288` |
| BrickColor | `{"BrickColor": 23}` | `"Bright blue"` |
| UDim2 | `{"UDim2": [[xs, xo], [ys, yo]]}` | `[xs, xo, ys, yo]` |
| Ref | `{"Ref": "ball"}` | `"ball"`, `null` |
| Content | `{"Content": ..}` | `"rbxassetid://123"` |
| Bool, numbers, String | `{"Float32": 0.5}` | `0.5`, `true`, `"text"` |
| Sequences | `{"NumberSequence": ..}` | as playback JSON writes them ([playback.md](playback.md)) |

`{"lookAt": ..}` is `CFrame.lookAt(eye, target)`, as a Roblox client places it, for any CFrame property: an AI can aim
`Camera` (the CurrentCamera) with `{"op": "set", "ref": "Camera", "props": {"CFrame": {"lookAt": {"eye": [8, 6, 10],
"target": [0, 1, 0]}}}}` without building a matrix. A render's `lookAt` camera is placed the same way.

Relative local content (`file://textures/brick.png`, or a bare file name in the working directory) is drawn from the
working directory of the `r-object scene` process, as `r-object render` draws a file's, including the content of loaded files. A
save writes such a value as it was given, and `get` returns it so, so no local path ends up in a saved file.

Some names are **derived**: they are not stored but converted on the way in and out, as Roblox does.

- On BaseParts, `Position`, `Orientation` (degrees, Y-X-Z order) and `Rotation` (degrees, X-Y-Z order) read and write
  the CFrame.
- `BrickColor` sets `Color`.
- `Parent` moves the instance; `null` takes it out of the world without destroying it. It stays until it is put back
  or destroyed. The root and the services cannot be moved.
- `Name` renames it.

## Ops

| Op | Request | Reply |
| --- | --- | --- |
| `hello` | `protocol` (1) | `protocol`, `r_object`, `adapter` (GPU name), `offline` |
| `new` | `kind`: `place` (Workspace, Camera, Lighting, MaterialService) or `model` (an empty root); `lighting`: `default` or `none`; `materials`: `2022` or `legacy` | `game`, `workspace` |
| `create` | `class`, `parent` (default the Workspace, or the root of a model), `ref`, `props`, `attributes` | `ref` |
| `set` | `ref`, `props`, `attributes` (`null` removes) | |
| `get` | `ref`, `props` (default: every stored one, and one r-object's reflection database does not know as it is stored), or `all: true` (every property `describe` lists and every derived name, defaults filled in) | `props` (tagged), `defaulted` (those not set, read from class defaults) |
| `destroy` | `ref` (not the root or a service) | `destroyed`: the refs gone, descendants included |
| `clone` | `ref`, `as` (the copy's ref), `parent` | `ref`, `map` (original ref to copy ref) |
| `find` | `path` (`"Workspace.Model.Part"`), or `under` + `name` / `class` (IsA) + `recursive` | `refs`, `items`: `{ref, name, class}` |
| `tree` | `ref` (default `game`), `depth` | `nodes`: `{ref, class, name, children \| childCount}` |
| `describe` | `class`, `brief` | `class`, `superclass`, `props` (types, defaults, enum items), `derived`; `omitted` when brief |
| `batch` | `ops`, `atomic` | `results`; on error, `index` |
| `load` | `path` or `bytes` (base64), `parent`, `mode`: `add` or `replace` | `refs` of what came in, `items`: `{ref, name, class}` |
| `save` | `path` and/or `format` (`rbxm`, `rbxmx`, `rbxl`, `rbxlx`), `refs` (default the whole scene), `out: "base64"` | `path`, `bytes`, or `data` |
| `render` | `view`, `camera`, `stream`, `exact`, `strict`, `out` | `file` or `data` and `format`, `width`, `height`, `camera`, `generation`, `stats`, `warnings`; `time` once stepped, `recording` while the stream records |
| `pick` | `points` `[[x, y], ..]`, `stream` | `hits`: `{ref, name, class, path, position, distance}` or `null` (sky) |
| `record_start` | `out` (a `.mp4`, `.webm` or `.gif` path), `view` (as `render`'s), `fps` (30), `camera`, `stream` | `file`, `fps`, `width`, `height`, `encoder` |
| `record_frame` | `camera`, `stream`, `exact`, `strict` | as `render`, without an image |
| `record_stop` | `stream` | `file`, `frames`, `duration` (seconds), `fps`, `width`, `height`, `encoder` |
| `step` | `dt` (seconds on) or `time` (the moment) | `time` |
| `stats` | | `instances`, `parts`, `generation`, `streams`, `frames`, `renderer` (memory) |
| `release` | | Lets go now of what a quiet process lets go of (see "Wire protocol") |
| `close` | | Drops the scene, and its renders in the default place |

### describe

`props` lists every property the API gets and sets on the class by its own name, each with:

- `name`, `type` (`Enum`, `Vector3`, `CFrame`, ..), `from` (the class that has it).
- `enum` and `items`: for an Enum, its name and its items' names in the order of their numbers.
- `default`: the class's default, as `get` returns it.
- `stored`: the name a file stores it under, when another (`BrickColor` is stored as `Color`).
- `read` and `write`: whether a Roblox **script** may read or set it. They say nothing of the API: `get` and `set` take
  every listed property. `read: false` marks what only files hold (`Capabilities`, `HistoryId`, `UniqueId`).

`derived` names the names converted on the way in and out (Position, Orientation, ..; see "Values").

With `"brief": true`, only what is drawn or commonly scripted is listed: it leaves out what scripts cannot read, what
is deprecated or hidden (`brickColor`, `FormFactor`, `Velocity`, the surface inputs and their params), Instance's own
bookkeeping (`Archivable`, `Tags`, `Attributes`, `Capabilities`, ..), and a few switches (`Locked`, `PivotOffset`,
`RootPriority`, `AudioCanCollide`, `EnableFluidForces`, a Camera's VR ones). `omitted` says how many it left out. A
Part's 61 become 23. The full list stays the default.

### batch

A batch runs its ops in order and stops at the first error. Earlier ops stay applied, and the error carries the failing
op's `index`. Batches cannot nest.

With `"atomic": true`, every op is checked before any is applied, against the scene as the ops before it would leave it:
its keys, refs, classes, names and values, refs created earlier in the batch, refs destroyed earlier in the batch (an
error), parents (no cycle, no service moved, a clone's parent in the world) and refs taken by an earlier create or clone.
If any op would fail, nothing is applied. An atomic batch holds only `create`, `set`, `get`, `destroy`, `clone`, `find`,
`tree`, `describe` and `stats`. Ops whose effects cannot be checked or undone (`load`, `save`, `render`, `pick`, `new`,
`close`, `release`, `hello`) are refused with `bad_request`.

### render

- `view`: the same fields as a [render job's view](service.md), such as `width` and `height` (required), `msaa` (4),
  `bloom`, `background` and `ids`.
- `camera`:
  - omitted: the Workspace's CurrentCamera (its CFrame and FieldOfView), as Studio would show it. A FieldOfView is
    kept in Roblox's 1–120°, as `r-object render`'s playback writes it; a `CameraSpec`'s `fov` is
    drawn as given. Without a usable one
    (a model scene, a CurrentCamera that is nil or destroyed, or one whose CFrame is not set), the frame is drawn from
    the default orbit, which frames the scene's bounds, and the reply's `warnings` say so.
  - `{"instance": ref}`: another Camera. One without a CFrame set is drawn from the default orbit with a warning, and
    `{"instance": "Camera"}` is the same as no camera (the default orbit and the warning without a usable one).
  - `"stream"`: the stream's last camera.
  - Any `CameraSpec` (`{"mode": "lookAt", "eye", "target", "fov"}`, `{"mode": "cFrame", "components": [12]}` or
    `{"mode": "orbit", ..}`). Orbit frames the scene's bounds. Without `mode`, one with `eye` and `target` is a lookAt
    and one with `components` a cFrame.
- `out`:
  - `{"file": path}`
  - `{"base64": true}`: the PNG in `data` (base64), and `"format": "png"`: the same bytes `{"file": ..}` writes. A
    client or an AI gets the image without a file.
  - `{"base64": true, "format": "rgba"}`: the raw pixels in `data`, `width` x `height` x 4 bytes (R, G, B, A), rows top
    first, and `"format": "rgba"`.
  - An image in `data` is at most 64 MiB before base64 (`MAX_INLINE`, a 4096 x 4096 RGBA frame), and a third more on the
    line. An RGBA frame over it is refused with `bad_request` before it is drawn, a PNG over it after; write those to a
    file. A 1920 x 1080 RGBA frame is 8.3 MB (11 MB on the line); its PNG is usually far smaller.
  - `{"none": true}`: timings and picking only.
  - Default: `<state dir>/scene/<pid>/frame-<n>.png` (or `<temp>/r-object-scene/<pid>/`, see `--state-dir`). Only the newest 8 are kept. A scene's are deleted when it is
    closed, and the folder when the process ends.
- `stream` (default `main`): an independent run of frames, each with its own last camera and kept GPU state, such as a
  main view and a thumbnail.
- `exact`: draw the scene from scratch, as `r-object render` does. By default the frame is **kept**: the scene is re-walked
  only where it changed (`stats.stepped` parts of `stats.parts`), and GPU buffers are reused. Kept frames are tested to
  match exact frames pixel for pixel.
- `strict`: fail with `missing_assets` instead of drawing without them.
- `stats.missing`: the assets the frame is drawn without. A kept frame names the same ones as an exact frame of the
  scene would, frame after frame. `warnings` then holds one short line about them too:
  `2 assets missing offline: rbxassetid://1, rbxassetid://2 (see stats.missing)`.
- `stats.ms` splits the time into walk (scene to draw list), warm (asset loads), gpu, encode and total.

### record_start, record_frame, record_stop

A recording turns a stream's frames into a video, as `r-object video` encodes its clips: each frame's pixels go into
ffmpeg's stdin while the next one is drawn, with `r-object video`'s encoder and arguments (libx264 for an MP4, VP9 with alpha
for a WebM, one palette for a GIF). ffmpeg is found as `r-object video` finds it (`R_OBJECT_FFMPEG`, the PATH, winget's
Gyan.FFmpeg); without it `record_start` fails with `io` and a `hint`.

- `record_start` takes `out`, the video's path (its extension names the format: `.mp4`, `.webm`, `.gif`), the `view`
  (`width` and `height` required; even for an MP4 or a WebM), `fps` (30; at most 240), the `stream` (default `main`) and
  a `camera` (any form `render` takes).
- From then on, **every frame the stream draws** goes in: each `render` on it, whatever its `out`, and each
  `record_frame`, which is a render without an image (`out: {"none": true}`). A frame names no `view` (the recording's is
  used) or one of the same size; another size is refused with `bad_request`. A frame naming no `camera` uses the
  recording's, else the CurrentCamera. The reply says `recording: {file, frames}`.
- `record_stop` closes ffmpeg's input, waits for it and puts the video in place (written beside it as a temporary
  until then). `duration` is `frames / fps`. A recording stopped without frames is discarded with `bad_request`.
- Each stream records on its own, so a scene can record a main view and a thumbnail at once; one stream holds one
  recording. A recording not stopped (its scene closed, the process ended) is discarded and leaves no file.
- A frame is put in the video as it is drawn: a client that wants motion moves things (and the clock: `step`) between
  frames. The video's time is the frame count over `fps`, whatever time the frames took to draw.

```json
{"id": 1, "op": "record_start", "out": "spin.mp4", "fps": 30, "view": {"width": 640, "height": 360}}
{"id": 2, "op": "set", "ref": "Camera", "props": {"CFrame": {"lookAt": {"eye": [10, 4, 0], "target": [0, 1, 0]}}}}
{"id": 3, "op": "record_frame"}
{"id": 4, "op": "record_stop"}
{"id": 4, "ok": true, "file": "/work/spin.mp4", "frames": 1, "duration": 0.033333, "fps": 30.0, "width": 640, "height": 360, "encoder": "libx264"}
```

### step

A scene starts as a **still**: it is drawn as `r-object render` draws its saved file, its emitters showing no particles.
`step` starts its clock: `{"dt": s}` moves it on, `{"time": s}` sets it. From then on every frame is drawn as
`r-object render --time <time>` draws the saved file ([playback.md](playback.md)): a playback that changes nothing, at the
scene's moment, from the frame's camera. What moves with the clock:

- ParticleEmitters, and the Fire, Smoke and Sparkles r-object draws as emitters: what each enabled one has emitted since time 0 (its Rate, Lifetime, Speed, Acceleration, Drag,
  flipbooks, size and colour over life). An emitter made later, or set Enabled later, is drawn as having run since 0:
  the scene keeps no record of when it changed.
- Beams: TextureSpeed scrolls their texture.
- The sky's stars twinkle.

What does not: parts (no physics; move them with `set`), tweens and animations (the API has none; set the values), and a
Trail (it draws the path its attachments took, and the scene keeps no record of how they moved: it is drawn as one that
has not moved). A stepped scene's frames are drawn exactly (as with
`exact`: its history changes every frame) and the reply carries `time`.

### pick

`pick` reads the ids pass of the stream's last frame. If the scene changed since then, it draws a new ids pass with the
same camera and size first, so a pick never names something that has moved away or been destroyed. `position` is the
world point on the surface under the pixel, and `distance` is its distance from the camera.

## Environment switches

- `R_OBJECT_SCENE_KEPT=0`: every frame re-extracts the scene from scratch (the walk is not kept between frames).
- `R_OBJECT_SCENE_CHECK=1`: every kept frame is also extracted fresh and compared. A difference is reported as a warning (a
  bug in the kept walk).

## Tests

- `scene::value`: value parsing in both forms, storage under file names and types, derived names, hints; an enum
  item's name read back; a CFrame's `lookAt` placed as a render's lookAt; what a brief `describe` keeps.
- `scene::edit`:
  - A kept scene equals a fresh extraction after 240 random edits.
  - A single edit steps one slot.
  - Every format round trips to an equal document.
  - Load, cycles and lighting changes.
  - An instance out of the world outlasts the destroyed ones; relative content is saved as given.
- `scene_server`:
  - Every error code and the reply shapes; unknown keys and ops named with a hint; services kept.
  - Atomic and plain batches, an atomic batch checked against what its earlier ops do; refs never reused; save and
    load; `get` of properties the database does not know; a panic making the walk anew.
  - **Pixel identity**: an API-built place and model, drawn exactly and kept, before and after a move, equal pixel for
    pixel what `job::run` (the `r-object render` path) draws from the saved `.rbxl` / `.rbxm`.
  - Pick finds the ball's surface and never a stale hit, also after a quiet process let go of the last ids.
  - Default renders keep the newest and go with the scene and the process, and stay out of a checkout; a render
    without a usable camera warns, `{"instance": "Camera"}` too; a camera without a mode; kept frames name their
    missing assets as exact frames do, with one line in `warnings`.
  - `get` of `all` with defaults; enum names and a brief `describe`; `items` of `load` and `find`; no -0 in replies.
- `scene_server`, images, recordings and time:
  - A frame in the reply (`base64`) is the file render's PNG byte for byte, its RGBA the file's pixels; an RGBA frame
    over the limit is refused before it is drawn.
  - A recording takes ten frames of a moving ball, renders and record_frames alike; ffprobe reads the MP4 as ten
    frames at the recording's size, and nothing else is left beside it. Recording errors: no ffmpeg (`io` and a hint),
    a bad extension, odd size, fps or no `out`, stopping or framing a stream that is not recording, a recording stopped
    without frames (nothing left).
  - `step` moves the clock; a stepped scene with a ParticleEmitter draws, at 0.5 s and 1 s, what `job::run` draws of
    its saved file with a playback at that time, pixel for pixel, and its particles move between the two.
- `crates/r-object/tests/scene_protocol.rs`: the binary over stdin, with the same scene saved and drawn by
  `r-object render --no-service`. The two PNGs are compared byte for byte, lines without `"op"` still reach the worker, and a
  line that is not JSON gets the scene protocol's reply.
- Clients: `python -I clients/python/test_r_object_scene.py` and `node --test clients/node/test.mjs` (the wire form against
  a fake r-object, then a real scene if an r-object binary is found).
