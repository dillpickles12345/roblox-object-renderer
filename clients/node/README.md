# r-object-scene.mjs (Node)

Build a Roblox scene in code and draw it with r-object. This is a client for `r-object scene` ([docs/scene.md](../../docs/scene.md)).
It is a single ES module with no dependencies (Node 18+).

```js
import { Scene, Instance, Vector3, Color3, Enum } from "./r-object-scene.mjs";

const game = await Scene.open({ offline: true });
const ball = Instance.new("Part", game.Workspace, { Shape: Enum.PartType.Ball, Size: Vector3.new(4, 4, 4), Color: Color3.fromRGB(0, 120, 255) });
game.camera.lookAt(Vector3.new(0, 4, 12), Vector3.new(0, 0, 0));
await game.render({ out: "ball.png", width: 800, height: 600 });
ball.Position = Vector3.new(3, 0, 0);
await game.render({ out: "moved.png", width: 800, height: 600 });
const hit = await game.pick(400, 300); // { Instance, Position, Distance, Path, ClassName } or null
await game.save("ball.rbxl"); // .rbxm, .rbxmx, .rbxl, .rbxlx, or .glb for three.js
await game.close();
```

- `Scene.open({ rObject, offline, kind, lighting, materials, timeout })` starts `r-object scene`. The binary is the `rObject` argument, else
  `$R_OBJECT_BIN`, else this checkout's `target/release/r-object`, else `r-object` on the PATH. `timeout` (milliseconds) makes a call
  that gets no reply in time reject with code `timeout`; by default a call waits as long as r-object runs.
- Instances are Proxies with Roblox's names:
  - Writes (`inst.Prop = value`) are synchronous and queued.
  - Reads are synchronous for what the client set or was told. Any other read throws an error that tells you to use
    `await inst.get("Prop")`.
  - Methods: `Destroy()`, `Clone()`, `FindFirstChild()`, `GetChildren()`, `GetDescendants()` and `SetAttribute()`.
- `Vector3`, `Vector2`, `Color3`, `CFrame` (`new`, `lookAt`, `Angles`, `fromOrientation`, `mul`, `Inverse`), `UDim2`,
  `Enum.X.Y` and `BrickColor.new(name)`.
- Reads for programs and AIs:
  - `await inst.get({ all: true })`: an object of every property the class has, defaults filled in (`get()`: what is
    stored).
  - An enum property reads as an `EnumItem` with its `Name` and `Value` (`shape == 0` holds; set it back as it came).
  - `game.describe("Part", { brief: true })`: only what is drawn or commonly scripted, enums with their `items`.
  - `game.find()` and `game.load()` return instances that know their Name and ClassName.
- `game.camera.lookAt(eye, target)` aims the CurrentCamera as `CFrame.lookAt` does, placed by r-object; `lookAt(eye, target)`
  is that value for any CFrame property. `render({ camera: { eye, target } })` draws from a look-at without touching the
  scene.
- Images in memory: `(await game.render({ width: 640, height: 360, bytes: true })).bytes` is the PNG as a Buffer (no
  file is written); `format: "rgba"` gives the raw pixels (width * height * 4 bytes, rows top first). At most 64 MiB a
  frame.
- Video: `const clip = await game.record("spin.mp4", { fps: 30, width: 640, height: 360 })` records every frame the
  stream draws (each `game.render()`, and `await clip.frame()`, which writes no image) into an MP4, WebM or GIF through
  ffmpeg; `await clip.stop()` finishes it and gives `{ file, frames, duration, .. }`. `await using clip = ..` stops it
  at the end of the block where Node has `Symbol.asyncDispose`.
- Time: `await game.step(1 / 30)` moves the scene's clock on (`game.step({ time: 2 })` sets it): particles, beam
  textures and stars are drawn at that moment from then on, and tweens and animations move to it. Parts move only when
  you set them, tween them or animate them.
- Tweens, as TweenService: `const tween = game.tween(part, TweenInfo.new(1, Enum.EasingStyle.Bounce), { Position:
  Vector3.new(0, 6, 0) })`, then `await tween.play()` starts it at the scene's clock and `await tween.cancel()` stops it
  where it is (`TweenInfo.new(time, easingStyle, easingDirection, repeatCount, reverses, delayTime)`; a number alone is
  a time).
- Animations: `const track = await humanoid.animate(sequence, { looped, speed, weight, fade })` plays a
  KeyframeSequence (an instance in the scene, or a .rbxm path) on a rig (a Model, or its Humanoid or
  AnimationController); `await track.stop({ fade })`. What a tween or an animation moves is dropped from the client's
  copy at each step: read it with `await inst.get(..)`.
- glTF, for three.js and other engines: `await game.save("scene.glb")` writes the scene as binary glTF 2.0 (shapes,
  MeshParts' meshes, Color, Transparency, Neon as emissive; local PNG/JPEG images only, never Roblox's textures), and
  `await game.load("robot.glb")` (or `.gltf`) puts it in as a Model of MeshParts. Both take `{ scale }`, metres a stud
  (default 0.28, Roblox's): `game.save(file, null, null, { scale: 1 })`. Draco- or meshopt-compressed files are
  refused; skins and animations are left out (the reply's `warnings`). See [docs/scene.md](../../docs/scene.md#gltf).
- Live view in the browser: `const viewer = await game.view({ port: 0, open: true })` serves a page on 127.0.0.1
  (`viewer.url`) that shows the scene as it is now. Drag orbits, right- or shift-drag pans, the wheel zooms, a
  double-click picks; every set, create, tween or step draws a new frame, with frame time and fps in the corner. It
  draws on a stream of its own and never moves the CurrentCamera. It keeps Node running until `await viewer.close()`
  or `await game.close()`. node:http only. See [docs/scene.md](../../docs/scene.md#live-view-and-orbit-controls).
- `new OrbitControls({ eye, target })`: three.js's orbit math alone. `rotate(dx, dy)` (radians), `drag(dx, dy)` and
  `pan(dx, dy)` (pixels), `zoom(factor)`, limits and damping as three.js has them; `camera()` is a render camera:
  `game.render({ camera: controls.camera() })`.
- Errors reject with `RObjectError` (`code`, `hint`, `ref`, `property`, `index`). A write holding `NaN` or an infinity throws
  `bad_value` at once (JSON has no form for them), and a reply that names no waiting request fails the oldest one.

Run:

```
node clients/node/example.mjs OUT_DIR   # a small scene, drawn twice, picked and saved
node --test clients/node/test.mjs       # the tests (a real scene too when an r-object binary is found)
```
