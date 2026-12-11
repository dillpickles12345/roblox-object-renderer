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
| `load` | `path` or `bytes` (base64), `parent`, `mode`: `add` or `replace`; `scale` for a glTF ([glTF](#gltf)) | `refs` of what came in, `items`: `{ref, name, class}`; for a glTF `parts` and `warnings` |
| `save` | `path` and/or `format` (`rbxm`, `rbxmx`, `rbxl`, `rbxlx`, `glb`), `refs` (default the whole scene), `out: "base64"`; `scale` for a `.glb` | `path`, `bytes`, or `data`; for a `.glb` `nodes` and `warnings` |
| `render` | `view`, `camera`, `stream`, `exact`, `strict`, `out` | `file` or `data` and `format`, `width`, `height`, `camera`, `generation`, `stats`, `warnings`; `time` once stepped, `recording` while the stream records |
| `pick` | `points` `[[x, y], ..]`, `stream` | `hits`: `{ref, name, class, path, position, distance}` or `null` (sky) |
| `record_start` | `out` (a `.mp4`, `.webm` or `.gif` path), `view` (as `render`'s), `fps` (30), `camera`, `stream` | `file`, `fps`, `width`, `height`, `encoder` |
| `record_frame` | `camera`, `stream`, `exact`, `strict` | as `render`, without an image |
| `record_stop` | `stream` | `file`, `frames`, `duration` (seconds), `fps`, `width`, `height`, `encoder` |
| `step` | `dt` (seconds on) or `time` (the moment) | `time` |
| `tween` | `ref`, `props` (each property's end value), `time` (1), `style` (`Quad`), `direction` (`Out`), `repeat` (0; -1 for ever), `reverses`, `delay` (0) | `tween` (its name: `"tween:1"`) |
| `tween_cancel` | `tween` | `state`: `Cancelled`, or `Completed` for one that had finished |
| `animate` | `ref` (a Model, or its Humanoid, AnimationController or Animator), `animation` (a KeyframeSequence's ref, or a .rbxm / .rbxmx path), `looped` (the sequence's Loop), `speed` (1), `weight` (1), `fade` (0.1) | `track` (`"track:2"`), `length` (seconds), `looped` |
| `animate_stop` | `track`, `fade` (0.1) | `state`: `Stopping` while it fades out, else `Stopped` |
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

- Tweens (`tween`) and animation tracks (`animate`) write their properties and joints at the new moment.

What does not: parts (no physics; move them with `set`, a tween or an animation), and a Trail (it draws the path its
attachments took, and the scene keeps no record of how they moved: it is drawn as one that has not moved). A stepped
scene's frames are drawn exactly (as with `exact`: its history changes every frame) and the reply carries `time`.

### tween, tween_cancel

`tween` is `TweenService:Create(ref, TweenInfo.new(time, style, direction, repeat, reverses, delay), props):Play()` at the
scene's clock (0 for a still scene). `style` is an `Enum.EasingStyle` item (`"Bounce"`, `"Enum.EasingStyle.Bounce"` or its
number), `direction` an `Enum.EasingDirection` one. Each property goes from its value when the tween's first step comes
(after the delay) to the value given, in any form `set` takes:

- It is stepped as `r-object render --time` steps a playback's `to` tween ([playback.md](playback.md), `tweens`): on the
  1/60 s frames, the frame it is played in drawn one frame's step in (as a Roblox client draws it), an iteration
  ending on the first frame that reaches its length, a delay before every iteration. A scene saved before a tween and
  drawn by `r-object render --time t` with the same tween in its playback is the scene stepped to `t`, pixel for pixel
  (see "Tests").
- The values are written to the scene as the clock moves, as TweenService writes them: `get` and `save` see them, and a
  `set` of a tweened property is overwritten at the next step.
- A part's `Position`, `Orientation` and `Rotation` tween as Vector3s, written through its CFrame (the rest of it kept);
  numbers, bools, Vector3s, Vector2s, Color3s, CFrames (position lerped, rotation slerped), UDims, UDim2s, Rects and
  enums tween; bools and enums change at the end. Text, content, sequences and `BrickColor` are refused with
  `bad_value`, as TweenService refuses them.
- A tween of a property another tween is moving cancels the older tween (TweenService's rule). A tween of an instance
  that is destroyed is cancelled.
- `tween_cancel` stops a tween where it is: its properties keep the values it last wrote.

```json
{"id": 1, "op": "tween", "ref": "ball", "props": {"Position": [0, 6, 0], "Transparency": 0.5}, "time": 0.8, "style": "Bounce"}
{"id": 1, "ok": true, "tween": "tween:1"}
{"id": 2, "op": "step", "dt": 0.25}
```

### animate, animate_stop

`animate` plays a KeyframeSequence onto a rig's joints from the scene's clock, as
`Animator:LoadAnimation(animation):Play(fade, weight, speed)` does. The sequence is an instance in the scene (built with
`create`: a KeyframeSequence, its Keyframes with their `Time`, Poses under them named for the joints), or the first
KeyframeSequence in a .rbxm / .rbxmx file. As the clock moves:

- Each joint's offset (a Motor6D's or a Bone's `Transform`) is its Poses' CFrames interpolated at the track's time
  (`(clock - start) * speed`; looped, it wraps): position lerped, rotation slerped, eased by the earlier Pose's
  `EasingStyle` and `EasingDirection`. A joint is a Motor6D found by its Part1's name, or a Bone by its own.
- A track played at the same clock as a `tween` is drawn a frame's step behind it, as Studio draws them: TweenService
  steps a frame's tweens before the frame is drawn (just after `PreRender`), the Animator its tracks after it
  (`PreAnimation`), so a scene stepped 0.5 s holds the track at 0.5 s and the tween at 0.5 s and a frame. Measured in
  Studio 0.750 (a play-mode client): a part tweened and a rig animated 60 studs a second from one `PreRender`
  callback, the tween ahead in 42 captures of the viewport by 1.14 studs (median; 0.85 to 2.3), while
  `AnimationTrack.TimePosition` and the tween's own time, read by a script, agree within a millisecond.
- The rig's parts are placed from its root part (the HumanoidRootPart, else the PrimaryPart, else a part no Motor6D
  places), which stays where it is (move it with `set` and the rig follows): a Motor6D's Part1 at
  `Part0.CFrame * C0 * Transform * C1:Inverse()`, a Weld's at `C0 * C1:Inverse()`, a WeldConstraint's where it was
  against the other part when the rig was first animated. A Bone's CFrame is written as its rest CFrame times
  `Transform` (files hold no Transform; r-object draws a Bone from its CFrame).
- A track fades in over `fade` seconds. An unlooped track holds its last pose at its end and fades out over 0.1 s, as
  `AnimationTrack:Stop()` fades; `animate_stop` fades it out over its `fade`. With its weight under 1 the pose is
  that share of the way from rest. Tracks of a rig blend: per joint, the highest `Priority` keying it wins, and
  tracks of one priority are weighted. When a rig's last track has faded out, its joints go back to rest.
- Pose easings as Studio 0.750 plays them (measured on a two-part rig): `Cubic` takes `In` and `Out` the other way
  round from TweenService (`In` eases as `Enum.EasingDirection.Out`), `CubicV2` the same way; `Bounce` In and Out are
  TweenService's, its InOut is Bounce In in both halves; `Elastic` is Penner's elastic (period 0.3, 0.45 for InOut),
  not TweenService's; `Constant` In is the next Pose at once, Out holds the Pose until the next one, InOut changes
  halfway. `Pose.Weight` (deprecated) is not read. `CurveAnimation`s are not played.

```json
{"id": 1, "op": "animate", "ref": "controller", "animation": "wave", "looped": true}
{"id": 1, "ok": true, "track": "track:2", "length": 1.0, "looped": true}
{"id": 2, "op": "step", "dt": 0.5}
{"id": 3, "op": "animate_stop", "track": "track:2"}
```

### pick

`pick` reads the ids pass of the stream's last frame. If the scene changed since then, it draws a new ids pass with the
same camera and size first, so a pick never names something that has moved away or been destroyed. `position` is the
world point on the surface under the pixel, and `distance` is its distance from the camera.

### glTF

`save` to a `.glb` path (or `"format": "glb"`) writes the scene as binary glTF 2.0, which three.js (`GLTFLoader`),
Blender and other engines read. `load` of a `.gltf` or `.glb` path (or of the bytes of either) reads one back.

- **Units and axes.** Roblox and glTF are both right-handed with +Y up, so axes are copied as they are. Lengths are
  scaled by `scale`, in metres a stud. The default is 0.28, Roblox's own figure (its
  [units page](https://create.roblox.com/docs/physics/units) gives a stud as 28 cm); `"scale": 1` writes studs as metres.
  A Roblox model faces -Z and a glTF asset faces +Z, so a model's front faces away from a glTF viewer's default camera.
- **Export.** Each drawn part is a node (its CFrame as a translation and a rotation) with a mesh of one primitive: the
  part's shape in its own space at its size, with positions, normals, texture coordinates and indices. The shapes are
  those r-object draws: block, ball, cylinder, wedge, corner wedge, and the file mesh of a MeshPart or SpecialMesh, or a union's
  mesh. A material carries the part's Color and Transparency (base colour alpha, `BLEND` when it is not opaque), Neon as an
  emissive colour, DoubleSided, and the Roblox material's name in `extras.robloxMaterial`. Roblox's material textures
  are not written, since they are Roblox's. Images are embedded only when they are local PNG or JPEG files: a MeshPart's
  TextureID, and Decals and Textures on a block (each a quad on its face). Anything else is left out and named in
  `warnings`, such as a mesh that cannot be read offline. With `refs`, only the parts at or under those instances are
  written.
- **Import.** The default scene's nodes are read with their transforms. Each triangle primitive becomes a MeshPart in a
  Model named after the file's scene (or the file), under `parent`; with `mode: "replace"`, it goes in a new place's
  Workspace. A part takes its node's rotation, its vertices are baked into a `version 2.00` mesh about the middle of
  their box, and its Size and InitialSize are that box. The meshes, and base colour images (embedded, `data:` or beside
  the `.gltf`), are written under the state dir (`<state dir>/gltf`, named by their content) and named by `file://`
  content. The material gives Color (base colour), Transparency (`BLEND` alpha), Neon (an emissive colour, or
  `extras.robloxMaterial`) and DoubleSided. Triangle strips and fans are unrolled; points and lines are left out.
- **Not read.** A file whose meshes or buffers are Draco- or meshopt-compressed (`KHR_draco_mesh_compression`,
  `EXT_meshopt_compression`) is refused with `load_failed`, because its geometry cannot be read without them. Write it
  without compression (three.js `GLTFExporter` does; `gltf-transform copy` or Blender can undo it). Skins, morph targets
  and animations are left out and named in `warnings`, so a skinned mesh comes in its bind pose. A file that requires
  another extension is refused. A primitive with a sparse accessor is left out, and an image that is not PNG or JPEG
  is dropped; each is named in `warnings`.

```json
{"id": 1, "op": "save", "path": "out/scene.glb"}
{"id": 2, "op": "load", "path": "models/robot.glb", "parent": "Workspace", "scale": 0.28}
```

## Live view and orbit controls

r-object has no window of its own, so the clients use the browser as one. `game.view()` serves a page on 127.0.0.1 that
shows the scene as it is now and lets you turn the camera with the mouse, as three.js's OrbitControls do. Nothing is
added to r-object: the page's frames are ordinary `render` and `pick` requests, and both clients do it with their standard
library alone.

```python
import time
from r_object_scene import Scene, Instance, Vector3, TweenInfo, Enum

with Scene.open(offline=True) as game:
	ball = Instance.new("Part", game.Workspace, Shape=Enum.PartType.Ball, Position=Vector3.new(0, 1, 0))
	viewer = game.view()          # opens http://127.0.0.1:<port>/ in the default browser
	game.tween(ball, TweenInfo.new(1, Enum.EasingStyle.Bounce, Enum.EasingDirection.Out, -1, True), {"Position": Vector3.new(0, 6, 0)}).Play()
	while True:
		game.step(1 / 30)         # each step draws a new frame in the page
		time.sleep(1 / 30)
```

```js
const viewer = await game.view({ port: 0, open: true }); // Node: keeps the process running until closed
```

`python -I clients/python/examples/live_view.py` opens one with a small animated scene.

- **The page.** Drag orbits about the target, right-, middle- or shift-drag pans, the wheel zooms, a double-click picks
  (the part's name, class, ref and path in the bottom left corner), and R goes back to the first view. The top left
  corner shows the frame's size, its time (the whole round trip, and r-object's `stats.ms.total` in brackets), the frames a
  second and, once stepped, the scene's clock. The page is one file with its script inline; it loads nothing else.
- **Frames.** Each is a `render` on a stream of the viewer's own (`view1`, ..) with the controls' lookAt camera and
  `out: {"base64": true}`, sent to the page as a Server-Sent Event (`GET /events`). The CurrentCamera, the main stream
  and its recordings are never touched, so a program can record or render its own frames while the view is open. A
  frame is drawn when the page moves the camera and after every call that changes the scene: queued writes (set,
  create, destroy, clone), tween, step, animate, load and the rest. Reads (get, find, render, pick, save, ..) draw
  nothing. Frames are drawn one at a time, at most `max_fps` (60) a second, so a fast drag or a fast loop sends the
  newest state rather than a backlog.
- **Size.** The frame follows the browser window's size (at most 4096 a side) unless `width` and `height` are given.
- **First view.** Without `controls`, the viewer looks as the CurrentCamera looks (or, without a usable one, from the
  default orbit that frames the scene) and orbits about what is under the frame's centre: the first `render` gives the
  camera's CFrame and a `pick` at the centre gives the target's distance (nothing there: where the view meets the
  ground, Y = 0).
- **Threads and order.** One caller is on the wire at a time. In Python the viewer draws from threads of its own and
  the client's calls take turns with it (a fair lock); in Node the frames are awaited one at a time. The program's
  queued writes go with the next frame, after a short pause while it is still writing (30 ms, at most 0.2 s), so a loop
  building many instances still sends one batch. If those writes fail, the error is raised at the program's next call,
  not in the viewer.
- **Requests.** `GET /` (the page), `GET /events`, `GET /frame.png` (the newest frame), `GET /state` (its numbers);
  `POST /input` with `{"events": [{"type": "rotate" | "pan", "dx", "dy"}, {"type": "zoom", "factor"}, {"type":
  "resize", "width", "height"}, {"type": "reset"}]}` (pixels; a zoom factor over 1 comes closer) and `POST /pick` with
  `{"x", "y"}` in frame pixels, which answers `{"hit": {ref, name, class, path, position, distance} | null}`. The
  server listens on 127.0.0.1 only and answers only requests whose Host is `127.0.0.1` or `localhost`.
- **From the program.** `viewer.url`; `viewer.frame` (the newest: `gen`, `png` as base64, `ms`, `r_object_ms`, `fps`,
  `width`, `height`, `time`, `camera`, `error`); `viewer.wait_frame(after)` / `await viewer.waitFrame(after)`;
  `viewer.look_at(eye, target)` / `lookAt`; `viewer.controls`; `viewer.close()` (the scene's `close` closes it too).
  Python's `viewer.wait()` blocks until Ctrl+C, for a script that builds a scene and then only shows it.

`OrbitControls` is the camera math alone, usable without a viewer (`game.render(camera=controls.camera())`):

| Python / Node | |
| --- | --- |
| `OrbitControls(eye, target, fov=70, ..)` / `new OrbitControls({ eye, target, fov, .. })` | the eye circles `target`, Y up |
| `rotate(dx, dy)` | turns as a drag by these angles (radians) does in three.js: `dx` right takes the eye the other way round (azimuth - dx), `dy` down raises it (polar - dy) |
| `drag(dx, dy)` | `rotate` for a drag in pixels: the viewport's `height` is a full turn |
| `pan(dx, dy)` | slides eye and target so the target's point follows a drag of that many pixels |
| `zoom(factor)` | divides the distance by `factor` |
| `update()` | applies what is gathered; returns whether the camera moved |
| `camera()` | `{"mode": "lookAt", "eye", "target", "fov"}`, a render camera |
| `set(eye, target)`, `apply(game)`, `from_cframe` / `fromCFrame` | place it; aim the CurrentCamera as it looks; start from a camera CFrame |

The angles are three.js's: `azimuth` about Y (0 on +Z, pi/2 on +X), `polar` down from +Y. The limits are three.js's
too: `min_distance` / `max_distance`, `min_polar_angle` / `max_polar_angle` (the polar angle also stays a millionth
of a radian off straight up and down), `min_azimuth_angle` / `max_azimuth_angle` (wrapped as three.js wraps them);
`rotate_speed`, `pan_speed`, `zoom_speed` (camelCase in Node). With `enable_damping`, `rotate` and `pan` only gather
movement and each `update()` applies `damping_factor` (0.05) of what is left, so the view glides to a stop (call it once
a frame while `moving`; the viewer does); a zoom is applied whole at the next update, as in three.js.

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
- `scene_server`, tweens and animations:
  - Tweens against TweenService's formulas at sample times (Linear, Quad Out, Sine InOut, Bounce Out), a frame's step
    in from the frame they are played in; a part's Position with its rotation kept; completing, reversing and
    repeating; a newer tween cancelling the older; a delayed tween going from the value at its delay's end; a
    destroyed instance's tween cancelled; errors (an unknown style with a hint, text and BrickColor refused).
  - **Pixel identity**: a scene with tweens (Size, Color and CFrame Quad Out; Transparency Sine InOut reversing,
    repeating and delayed), stepped to 0.5 s and 1.25 s, draws what `job::run` draws of the scene saved before them
    with the same tweens in its playback.
  - A rig built in code (two parts, a Motor6D, an AnimationController) and a two-keyframe KeyframeSequence: the arm at
    `Part0 * C0 * Transform * C1:Inverse()` with Transform halfway between the keys at 0.5 s; fading in and out;
    following its root; back at rest after its end; a looped track at speed 2; `animate_stop`; errors.
- `scene_server`, glTF:
  - A place of a block, a ball, a cylinder, a turned wedge, a Neon part and a transparent part saved as a `.glb`: the
    header and chunks add up to the file, a node a part at its position in metres, each POSITION's bounds the part's
    box and the data's, accessors inside their views, Neon emissive, BLEND alpha, the wedge's rotation; `scale` and
    `refs`; a `.gltf`, a scale for a `.rbxm` and a scale of 0 refused.
  - **Round trip**: that `.glb` loaded back (MeshParts of written meshes) and drawn from the same camera covers the
    same pixels with the same parts as the original frame (over 99%; shading may differ).
- `scene::gltf`: a `.gltf` triangle under a scaled, turned and moved node read as a part (metres to studs, normals made,
  colour and alpha); Draco and meshopt refused, skins and animations warned about, a glow read as Neon; strips and fans.
- `r-object-mesh` `writer`: a mesh written as `version 2.00` reads back as it was.
- `scene::keyframes`: Poses eased as their style says (Linear, Constant, Cubic, CubicV2); every Pose style and direction
  against Studio 0.750's measured joint at seven times; a rig placing its parts along a Motor6D and a Weld.
- `crates/r-object/tests/scene_protocol.rs`: the binary over stdin, with the same scene saved and drawn by
  `r-object render --no-service`. The two PNGs are compared byte for byte, lines without `"op"` still reach the worker, and a
  line that is not JSON gets the scene protocol's reply.
- Clients: `python -I clients/python/test_r_object_scene.py` and `node --test clients/node/test.mjs` (the wire form against
  a fake r-object, then a real scene if an r-object binary is found).
  - OrbitControls: a quarter turn takes the eye from +Z to -X, a drag down raises it, a drag the viewport's height
    long is a full turn; polar, azimuth and distance limits; zoom and pan by the pixel; damping glides to the same
    place; controls from a camera CFrame.
  - The viewer against the fake: the first frame aimed from the CurrentCamera's view and a pick at its centre; a drag
    and a zoom over `POST /input` draw a frame from the new camera; a set draws one with its batch sent first, a read
    draws none; a write failing in a frame raised at the next call; pick, the page (no external script), the frame,
    the state, the events, and a foreign Host refused; a fixed size kept and a following one resized. Node also checks
    that both clients serve the same page.
  - The viewer against r-object: the frame aimed at the ball under the centre, a drag changing the camera and the pixels,
    a pick of the ball, and a move of the ball redrawing the frame by itself.
