# r_object_scene (Python)

Build a Roblox scene in code and draw it with r-object. This is a client for `r-object scene` ([docs/scene.md](../../docs/scene.md)).
It is a single file that uses only the standard library (Python 3.8+).

```python
from r_object_scene import Scene, Instance, Vector3, Color3, CFrame, Enum

with Scene.open(offline=True) as game:
	ball = Instance.new("Part", game.Workspace, Shape=Enum.PartType.Ball, Size=Vector3.new(4, 4, 4), Color=Color3.fromRGB(0, 120, 255))
	game.camera.lookAt(Vector3.new(0, 4, 12), Vector3.new(0, 0, 0))
	game.render("ball.png", 800, 600)
	ball.Position = Vector3.new(3, 0, 0)
	game.render("moved.png", 800, 600)
	hit = game.pick(400, 300)   # a Hit (Instance, Position, Distance, Path) or None
	game.save("ball.rbxl")      # .rbxm, .rbxmx, .rbxl, .rbxlx, or .glb for three.js
```

- `Scene.open(r_object=None, offline=True, kind="place"|"model", lighting="default"|"none", materials="2022"|"legacy", timeout=None)`
  starts `r-object scene`. The binary is the `r_object` argument, else `$R_OBJECT_BIN`, else this checkout's `target/release/r-object`, else `r-object` on
  the PATH. `timeout` (seconds) makes a call that gets no reply in time raise `RObjectError` code `timeout`; by default a call
  waits as long as r-object runs.
- `Instance.new(class, parent, **props)`, plus `inst.Prop = value`, `inst.Prop`, `Destroy()`, `Clone()`,
  `FindFirstChild()`, `GetChildren()`, `GetDescendants()` and `SetAttribute()`, use Roblox's names.
- `Vector3`, `Vector2`, `Color3`, `CFrame` (`new`, `lookAt`, `Angles`, `fromOrientation`, `*`, `Inverse`), `UDim2`,
  `Enum.X.Y` and `BrickColor.new(name)`.
- Reads for programs and AIs:
  - `inst.get(all=True)`: a dict of every property the class has, defaults filled in (`inst.get()`: what is stored).
  - An enum property reads as an `EnumValue`: an int with the item's `Name`, equal to `Enum.PartType.Ball` too.
  - `game.describe("Part", brief=True)`: only what is drawn or commonly scripted, enums with their `items`.
  - `game.find()` and `game.load()` return instances that know their Name and ClassName.
- `game.camera.lookAt(eye, target)` aims the CurrentCamera as `CFrame.lookAt` does, placed by r-object; `look_at(eye, target)`
  is that value for any CFrame property. `render(camera={"eye": .., "target": ..})` draws from a look-at without touching
  the scene.
- Images in memory: `game.render(None, 640, 360, as_bytes=True)["bytes"]` is the PNG (no file is written);
  `format="rgba"` gives the raw pixels (width * height * 4 bytes, rows top first). At most 64 MiB a frame.
- Video: `with game.record("spin.mp4", fps=30, width=640, height=360) as clip:` records every frame the stream draws
  (each `game.render(...)`, and `clip.frame()`, which writes no image) into an MP4, WebM or GIF through ffmpeg, and
  finishes it when the block ends; `clip.result` holds `frames` and `duration`. `game.record(...)` and `clip.stop()`
  do the same without `with`.
- Time: `game.step(1 / 30)` moves the scene's clock on (`game.step(time=2)` sets it): particles, beam textures and
  stars are drawn at that moment from then on, and tweens and animations move to it. Parts move only when you set
  them, tween them or animate them.
- Tweens, as TweenService: `tween = game.tween(part, TweenInfo.new(1, Enum.EasingStyle.Bounce), {"Position":
  Vector3.new(0, 6, 0)})`, then `tween.Play()` starts it at the scene's clock and `tween.Cancel()` stops it where it is
  (`TweenInfo.new(time, easingStyle, easingDirection, repeatCount, reverses, delayTime)`; a number alone is a time).
- Animations: `track = humanoid.animate(sequence)` plays a KeyframeSequence (an instance in the scene, or a .rbxm path)
  on a rig (a Model, or its Humanoid or AnimationController), with `looped`, `speed`, `weight` and `fade`;
  `track.Stop(fade=0.1)`. What a tween or an animation moves is read from r-object again after each step.
- glTF, for three.js and other engines: `game.save("scene.glb")` writes the scene as binary glTF 2.0 (shapes,
  MeshParts' meshes, Color, Transparency, Neon as emissive; local PNG/JPEG images only, never Roblox's textures), and
  `game.load("robot.glb")` (or `.gltf`) puts it in as a Model of MeshParts. Both take `scale`, metres a stud (default
  0.28, Roblox's). Draco- or meshopt-compressed files are refused; skins and animations are left out (the reply's
  `warnings`). See [docs/scene.md](../../docs/scene.md#gltf).
- Live view in the browser: `viewer = game.view()` serves a page on 127.0.0.1 (`viewer.url`, opened unless
  `open_browser=False`) that shows the scene as it is now. Drag orbits, right- or shift-drag pans, the wheel zooms, a
  double-click picks; every set, create, tween or step draws a new frame, with frame time and fps in the corner. It
  draws on a stream of its own and never moves the CurrentCamera; `viewer.close()` or the scene's close stops it, and
  `viewer.wait()` blocks until Ctrl+C. Standard library only (http.server, threads); the client's calls are safe
  from several threads. See [docs/scene.md](../../docs/scene.md#live-view-and-orbit-controls).
- `OrbitControls(eye=.., target=..)`: three.js's orbit math alone. `rotate(dx, dy)` (radians), `drag(dx, dy)` and
  `pan(dx, dy)` (pixels), `zoom(factor)`, limits and damping as three.js has them; `camera()` is a render camera:
  `game.render("a.png", camera=controls.camera())`.
- Writes are queued and sent as one batch before the next call that needs an answer. `game.flush()` sends them now.
- Errors raise `RObjectError` with `code`, `message`, `hint` (nearest valid name), `ref`, `property` and `index`. A write holding
  `nan` or an infinity raises `bad_value` at once (JSON has no form for them), and a reply that names no waiting request
  fails the oldest one.

Run:

```
python -I clients/python/example.py OUT_DIR   # a small scene, drawn twice, picked and saved
python -I clients/python/examples/orbit_video.py OUT_DIR   # a camera circling a small scene, as an MP4
python -I clients/python/examples/tween_video.py OUT_DIR   # a tweened bouncing ball and a waving arm, as an MP4
python -I clients/python/examples/live_view.py   # a small animated scene in the browser, to orbit with the mouse
python -I clients/python/test_r_object_scene.py    # the tests (a real scene too when an r-object binary is found)
```
