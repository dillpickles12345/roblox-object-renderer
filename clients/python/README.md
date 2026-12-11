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
	game.save("ball.rbxl")      # .rbxm, .rbxmx, .rbxl, .rbxlx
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
- Writes are queued and sent as one batch before the next call that needs an answer. `game.flush()` sends them now.
- Errors raise `RObjectError` with `code`, `message`, `hint` (nearest valid name), `ref`, `property` and `index`. A write holding
  `nan` or an infinity raises `bad_value` at once (JSON has no form for them), and a reply that names no waiting request
  fails the oldest one.

Run:

```
python -I clients/python/example.py OUT_DIR   # a small scene, drawn twice, picked and saved
python -I clients/python/test_r_object_scene.py    # the tests (a real scene too when an r-object binary is found)
```
