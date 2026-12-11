"""Build and change a Roblox scene in code and render it with r-object (`r-object scene`, docs/scene.md).

Standard library only. Instances use Roblox's class and property names; writes are queued and sent as one batch at the
next call that needs the scene (render, pick, save, load, a property read the client has not seen, or flush()), so a
program sends many edits in one round trip.

	from r_object_scene import Scene, Instance, Vector3, Color3, CFrame, Enum
	with Scene.open(offline=True) as game:
		part = Instance.new("Part", game.Workspace, Size=Vector3.new(4, 1, 2), Color=Color3.fromRGB(255, 0, 0))
		game.Workspace.CurrentCamera.CFrame = CFrame.lookAt(Vector3.new(8, 6, 10), Vector3.new(0, 0, 0))
		game.render("a.png", 800, 600)
"""

import base64
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import OrderedDict, deque

PROTOCOL = 1

__all__ = ["Scene", "Instance", "Vector3", "Vector2", "Color3", "CFrame", "UDim2", "Enum", "EnumItem", "EnumValue", "BrickColor", "TweenInfo", "Tween", "AnimationTrack", "RObjectError", "Hit", "Recording", "StdioTransport", "find_r_object", "look_at"]


class RObjectError(Exception):
	"""A request r-object refused: its error code (docs/scene.md), message, and what it was about."""

	def __init__(self, code, message, ref=None, property=None, hint=None, expected=None, index=None):
		text = f"{code}: {message}"
		if hint:
			text += f" (did you mean {hint!r}?)"
		super().__init__(text)
		self.code, self.message, self.ref, self.property, self.hint, self.expected, self.index = code, message, ref, property, hint, expected, index

	@classmethod
	def of(cls, error):
		return cls(error.get("code", "internal"), error.get("message", ""), error.get("ref"), error.get("property"), error.get("hint"), error.get("expected"), error.get("index"))


# ---------------------------------------------------------------------------------------------------- value types


class Vector3:
	__slots__ = ("X", "Y", "Z")

	def __init__(self, x=0.0, y=0.0, z=0.0):
		self.X, self.Y, self.Z = float(x), float(y), float(z)

	@classmethod
	def new(cls, x=0.0, y=0.0, z=0.0):
		return cls(x, y, z)

	x = property(lambda self: self.X)
	y = property(lambda self: self.Y)
	z = property(lambda self: self.Z)

	def __add__(self, other):
		return Vector3(self.X + other.X, self.Y + other.Y, self.Z + other.Z)

	def __sub__(self, other):
		return Vector3(self.X - other.X, self.Y - other.Y, self.Z - other.Z)

	def __mul__(self, other):
		if isinstance(other, Vector3):
			return Vector3(self.X * other.X, self.Y * other.Y, self.Z * other.Z)
		return Vector3(self.X * other, self.Y * other, self.Z * other)

	__rmul__ = __mul__

	def __truediv__(self, other):
		return self * (1.0 / other)

	def __neg__(self):
		return Vector3(-self.X, -self.Y, -self.Z)

	def __eq__(self, other):
		return isinstance(other, Vector3) and (self.X, self.Y, self.Z) == (other.X, other.Y, other.Z)

	def __hash__(self):
		return hash((self.X, self.Y, self.Z))

	def __iter__(self):
		return iter((self.X, self.Y, self.Z))

	def __repr__(self):
		return f"Vector3({self.X:g}, {self.Y:g}, {self.Z:g})"

	@property
	def Magnitude(self):
		return math.sqrt(self.Dot(self))

	@property
	def Unit(self):
		length = self.Magnitude
		return self / length if length else Vector3()

	def Dot(self, other):
		return self.X * other.X + self.Y * other.Y + self.Z * other.Z

	def Cross(self, other):
		return Vector3(self.Y * other.Z - self.Z * other.Y, self.Z * other.X - self.X * other.Z, self.X * other.Y - self.Y * other.X)

	def Lerp(self, goal, alpha):
		return self + (goal - self) * alpha

	def _json(self):
		return {"Vector3": [self.X, self.Y, self.Z]}


class Vector2:
	__slots__ = ("X", "Y")

	def __init__(self, x=0.0, y=0.0):
		self.X, self.Y = float(x), float(y)

	@classmethod
	def new(cls, x=0.0, y=0.0):
		return cls(x, y)

	def __add__(self, other):
		return Vector2(self.X + other.X, self.Y + other.Y)

	def __sub__(self, other):
		return Vector2(self.X - other.X, self.Y - other.Y)

	def __mul__(self, other):
		return Vector2(self.X * other, self.Y * other)

	def __eq__(self, other):
		return isinstance(other, Vector2) and (self.X, self.Y) == (other.X, other.Y)

	def __repr__(self):
		return f"Vector2({self.X:g}, {self.Y:g})"

	def _json(self):
		return {"Vector2": [self.X, self.Y]}


class Color3:
	__slots__ = ("R", "G", "B")

	def __init__(self, r=0.0, g=0.0, b=0.0):
		self.R, self.G, self.B = float(r), float(g), float(b)

	@classmethod
	def new(cls, r=0.0, g=0.0, b=0.0):
		return cls(r, g, b)

	@classmethod
	def fromRGB(cls, r, g, b):
		return cls(r / 255.0, g / 255.0, b / 255.0)

	@classmethod
	def fromHex(cls, text):
		text = text.lstrip("#")
		return cls.fromRGB(int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))

	def ToHex(self):
		return "".join(f"{max(0, min(255, round(channel * 255))):02x}" for channel in (self.R, self.G, self.B))

	def Lerp(self, goal, alpha):
		return Color3(self.R + (goal.R - self.R) * alpha, self.G + (goal.G - self.G) * alpha, self.B + (goal.B - self.B) * alpha)

	def __eq__(self, other):
		return isinstance(other, Color3) and (self.R, self.G, self.B) == (other.R, other.G, other.B)

	def __repr__(self):
		return f"Color3({self.R:g}, {self.G:g}, {self.B:g})"

	def _json(self):
		return {"Color3": [self.R, self.G, self.B]}


class CFrame:
	"""A position and a rotation; `rows` are the rotation matrix's rows (R00 R01 R02, ...), as Roblox lists them."""

	__slots__ = ("Position", "rows")

	def __init__(self, position=None, rows=None):
		self.Position = position or Vector3()
		self.rows = rows or ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

	@classmethod
	def new(cls, *args):
		"""CFrame.new(), CFrame.new(pos), CFrame.new(x, y, z), CFrame.new(x, y, z, R00, R01, ..., R22) or CFrame.new(pos, lookAt)."""
		if not args:
			return cls()
		if len(args) == 1 and isinstance(args[0], Vector3):
			return cls(args[0])
		if len(args) == 2 and all(isinstance(arg, Vector3) for arg in args):
			return cls.lookAt(args[0], args[1])
		if len(args) == 3:
			return cls(Vector3(*args))
		if len(args) == 12:
			r = [float(value) for value in args[3:]]
			return cls(Vector3(*args[:3]), (tuple(r[0:3]), tuple(r[3:6]), tuple(r[6:9])))
		raise TypeError("CFrame.new takes (), (Vector3), (x, y, z), 12 numbers or (eye, target)")

	@classmethod
	def fromMatrix(cls, position, right, up, back=None):
		back = back or right.Cross(up).Unit
		return cls(position, ((right.X, up.X, back.X), (right.Y, up.Y, back.Y), (right.Z, up.Z, back.Z)))

	@classmethod
	def lookAt(cls, eye, target, up=None):
		"""At `eye` looking at `target`, as Roblox's CFrame.lookAt places it (right = look x up, up = right x look)."""
		up = up or Vector3(0, 1, 0)
		look = (target - eye).Unit
		right = look.Cross(up)
		if right.Magnitude < 1e-6:
			right = look.Cross(Vector3(1, 0, 0))
		right = right.Unit
		return cls.fromMatrix(eye, right, right.Cross(look), -look)

	@classmethod
	def Angles(cls, rx, ry, rz):
		"""Radians about X, then Y, then Z (Roblox's CFrame.Angles = fromEulerAnglesXYZ): Rx * Ry * Rz."""
		return cls._rx(rx) * cls._ry(ry) * cls._rz(rz)

	fromEulerAnglesXYZ = Angles

	@classmethod
	def fromOrientation(cls, rx, ry, rz):
		"""Radians, applied Y, X, Z (fromEulerAnglesYXZ): Ry * Rx * Rz."""
		return cls._ry(ry) * cls._rx(rx) * cls._rz(rz)

	fromEulerAnglesYXZ = fromOrientation

	@classmethod
	def _rx(cls, a):
		c, s = math.cos(a), math.sin(a)
		return cls(rows=((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)))

	@classmethod
	def _ry(cls, a):
		c, s = math.cos(a), math.sin(a)
		return cls(rows=((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)))

	@classmethod
	def _rz(cls, a):
		c, s = math.cos(a), math.sin(a)
		return cls(rows=((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))

	def _rotate(self, v):
		r = self.rows
		return Vector3(r[0][0] * v.X + r[0][1] * v.Y + r[0][2] * v.Z, r[1][0] * v.X + r[1][1] * v.Y + r[1][2] * v.Z, r[2][0] * v.X + r[2][1] * v.Y + r[2][2] * v.Z)

	def __mul__(self, other):
		if isinstance(other, CFrame):
			a, b = self.rows, other.rows
			rows = tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))
			return CFrame(self.Position + self._rotate(other.Position), rows)
		if isinstance(other, Vector3):
			return self.Position + self._rotate(other)
		return NotImplemented

	def __add__(self, offset):
		return CFrame(self.Position + offset, self.rows)

	def __sub__(self, offset):
		return CFrame(self.Position - offset, self.rows)

	def Inverse(self):
		transposed = tuple(tuple(self.rows[j][i] for j in range(3)) for i in range(3))
		inverse = CFrame(Vector3(), transposed)
		return CFrame(-inverse._rotate(self.Position), transposed)

	def _column(self, index):
		return Vector3(self.rows[0][index], self.rows[1][index], self.rows[2][index])

	RightVector = property(lambda self: self._column(0))
	UpVector = property(lambda self: self._column(1))
	LookVector = property(lambda self: -self._column(2))
	X = property(lambda self: self.Position.X)
	Y = property(lambda self: self.Position.Y)
	Z = property(lambda self: self.Position.Z)

	def GetComponents(self):
		return (self.Position.X, self.Position.Y, self.Position.Z, *self.rows[0], *self.rows[1], *self.rows[2])

	def __eq__(self, other):
		return isinstance(other, CFrame) and self.GetComponents() == other.GetComponents()

	def __repr__(self):
		return "CFrame(" + ", ".join(f"{value:g}" for value in self.GetComponents()) + ")"

	def _json(self):
		return {"CFrame": {"position": list(self.Position), "orientation": [list(row) for row in self.rows]}}


class UDim2:
	__slots__ = ("xs", "xo", "ys", "yo")

	def __init__(self, xs=0.0, xo=0, ys=0.0, yo=0):
		self.xs, self.xo, self.ys, self.yo = float(xs), int(xo), float(ys), int(yo)

	@classmethod
	def new(cls, xs=0.0, xo=0, ys=0.0, yo=0):
		return cls(xs, xo, ys, yo)

	@classmethod
	def fromScale(cls, xs, ys):
		return cls(xs, 0, ys, 0)

	@classmethod
	def fromOffset(cls, xo, yo):
		return cls(0, xo, 0, yo)

	def __eq__(self, other):
		return isinstance(other, UDim2) and (self.xs, self.xo, self.ys, self.yo) == (other.xs, other.xo, other.ys, other.yo)

	def __repr__(self):
		return f"UDim2({self.xs:g}, {self.xo}, {self.ys:g}, {self.yo})"

	def _json(self):
		return {"UDim2": [[self.xs, self.xo], [self.ys, self.yo]]}


class EnumItem:
	"""An enum item by name (`Enum.Material.Neon`); r-object looks its number up in its reflection database."""

	__slots__ = ("EnumType", "Name", "Value")

	def __init__(self, enum_type, name, value=None):
		self.EnumType, self.Name, self.Value = enum_type, name, value

	def __eq__(self, other):
		if isinstance(other, EnumItem):
			return self.EnumType == other.EnumType and (self.Name == other.Name if self.Name and other.Name else self.Value == other.Value)
		if isinstance(other, EnumValue):
			return other == self
		return False

	def __hash__(self):
		return hash((self.EnumType, self.Name))

	def __repr__(self):
		return f"Enum.{self.EnumType}.{self.Name}" if self.Name else f"Enum.{self.EnumType}({self.Value})"

	def _json(self):
		return f"Enum.{self.EnumType}.{self.Name}" if self.Name else {"Enum": self.Value}


class EnumValue(int):
	"""An enum property's value as r-object returns it (`{"Enum": 0, "name": "Ball"}`): its number, which it equals, with the
	item's `Name`; it also equals the EnumItem of that name (`part.Shape == Enum.PartType.Ball`)."""

	def __new__(cls, value, name=None):
		item = super().__new__(cls, value)
		item.Name = name
		return item

	@property
	def Value(self):
		return int(self)

	def __eq__(self, other):
		if isinstance(other, EnumItem):
			return other.Name == self.Name if other.Name and self.Name else other.Value == int(self)
		return int(self) == other

	def __ne__(self, other):
		return not self == other

	__hash__ = int.__hash__

	def __repr__(self):
		return f"{self.Name}({int(self)})" if self.Name else str(int(self))

	def _json(self):
		return {"Enum": int(self)}


class _EnumType:
	def __init__(self, name):
		self._name = name

	def __getattr__(self, item):
		if item.startswith("_"):
			raise AttributeError(item)
		return EnumItem(self._name, item)


class _Enums:
	def __getattr__(self, name):
		if name.startswith("_"):
			raise AttributeError(name)
		return _EnumType(name)


Enum = _Enums()


class BrickColor:
	"""A BrickColor by name (`BrickColor.new("Bright blue")`); on a part it sets the Color it names."""

	__slots__ = ("Name",)

	def __init__(self, name):
		self.Name = name

	@classmethod
	def new(cls, name):
		return cls(name)

	def __repr__(self):
		return f"BrickColor({self.Name!r})"

	def _json(self):
		return self.Name


def encode(value):
	"""A Python value as the protocol's JSON (docs/scene.md "Values")."""
	if hasattr(value, "_json"):
		return value._json()
	if isinstance(value, Instance):
		return {"Ref": value._ref}
	if value is None:
		return None
	if isinstance(value, (list, tuple)):
		return [encode(item) for item in value]
	return value


def decode(value, scene):
	"""The protocol's tagged JSON as Python values."""
	if isinstance(value, dict) and set(value) == {"Enum", "name"}:
		return EnumValue(value["Enum"], value["name"])
	if not isinstance(value, dict) or len(value) != 1:
		return value
	(tag, inner), = value.items()
	if tag == "Vector3":
		return Vector3(*inner)
	if tag == "Vector2":
		return Vector2(*inner)
	if tag in ("Color3", "Color3uint8"):
		return Color3(*inner) if tag == "Color3" else Color3.fromRGB(*inner)
	if tag in ("CFrame", "OptionalCFrame"):
		if inner is None:
			return None
		return CFrame(Vector3(*inner["position"]), tuple(tuple(row) for row in inner["orientation"]))
	if tag == "UDim2":
		return UDim2(inner[0][0], inner[0][1], inner[1][0], inner[1][1])
	if tag == "Ref":
		return None if inner is None else scene._instance(inner)
	if tag in ("String", "Bool", "Float32", "Float64", "Int32", "Int64", "Content", "ContentId", "BrickColor"):
		return inner
	if tag == "Enum":
		return EnumValue(inner)
	return value


def look_at(eye, target):
	"""A CFrame value r-object makes as CFrame.lookAt(eye, target) does, for any CFrame property: `{"lookAt": {"eye": ..,
	"target": ..}}` (Vector3s or [x, y, z])."""
	return {"lookAt": {"eye": [float(x) for x in eye], "target": [float(x) for x in target]}}


def _line(request):
	"""A request as its JSON line. NaN and infinities have no JSON form (Python would write `NaN`, which no JSON reader
	takes): refused here, before anything is sent, as r-object refuses a value it cannot take."""
	try:
		return json.dumps(request, allow_nan=False)
	except ValueError:
		props = request.get("props") or request.get("attributes") or {}
		property = next(iter(props)) if isinstance(props, dict) and len(props) == 1 else None
		raise RObjectError("bad_value", "NaN and infinite numbers cannot be sent (JSON has no form for them)", ref=request.get("ref"), property=property) from None


def _unmatched(message, id):
	"""A reply that answers no waiting request by its id, as the error of the oldest one waiting."""
	error = message.get("error")
	if isinstance(error, dict):
		code, text = error.get("code") or "io", error.get("message", "")
	else:
		code, text = "io", str(error) if error is not None else json.dumps(message)[:200]
	what = "with no id" if id is None else f"with the id {id!r}, which no waiting request has"
	return {"ok": False, "error": {"code": code, "message": f"r-object sent a reply {what}, taken as the answer to the oldest waiting request: {text}"}}


# ---------------------------------------------------------------------------------------------------- transport


def find_r_object():
	"""The r-object binary: $R_OBJECT_BIN, else this checkout's target/release build, else `r-object` on the PATH."""
	if os.environ.get("R_OBJECT_BIN"):
		return os.environ["R_OBJECT_BIN"]
	exe = "r-object.exe" if os.name == "nt" else "r-object"
	built = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "target", "release", exe))
	if os.path.isfile(built):
		return built
	return shutil.which("r-object")


class StdioTransport:
	"""`r-object scene` as a child process: request lines to its stdin, reply lines from its stdout. Its stderr is read on a
	thread of its own (kept: the last lines go with an error), so a chatty r-object never blocks."""

	def __init__(self, r_object=None, offline=True, state_dir=None, args=(), env=None):
		r_object = r_object or find_r_object()
		if not r_object:
			raise RObjectError("io", "no r-object binary: set R_OBJECT_BIN, build target/release/r-object, or put r-object on the PATH")
		command = [r_object, "scene"] + (["--offline"] if offline else []) + (["--state-dir", state_dir] if state_dir else []) + list(args)
		flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
		self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, creationflags=flags)
		self.stderr = deque(maxlen=200)
		threading.Thread(target=self._drain, daemon=True).start()

	def _drain(self):
		for line in self.process.stderr:
			self.stderr.append(line.decode("utf-8", "replace").rstrip())

	def send(self, line):
		self.process.stdin.write(line.encode("utf-8") + b"\n")
		self.process.stdin.flush()

	def lines(self):
		for line in self.process.stdout:
			yield line.decode("utf-8")

	def tail(self):
		return "\n".join(self.stderr)

	def close(self, timeout=30):
		try:
			self.process.stdin.close()
		except OSError:
			pass
		try:
			self.process.wait(timeout)
		except subprocess.TimeoutExpired:
			self.process.kill()
			self.process.wait()
		for pipe in (self.process.stdout, self.process.stderr):
			try:
				pipe.close()
			except (OSError, ValueError):
				pass


# ---------------------------------------------------------------------------------------------------- scene


def _camera(camera):
	"""A render's camera on the wire: a Camera Instance by its ref, a CameraSpec dict with Vector3s as [x, y, z] (a lookAt
	or cFrame needs no "mode", docs/scene.md "render"), or "stream"."""
	if isinstance(camera, Instance):
		return {"instance": camera._ref}
	if isinstance(camera, dict):
		return {key: list(value) if isinstance(value, Vector3) else value for key, value in camera.items()}
	return camera


class Recording:
	"""A stream's recording (Scene.record): `frame()` draws a frame into it, `stop()` finishes the video. As a context
	manager it stops when the block ends (after an error too, keeping what was recorded)."""

	def __init__(self, scene, stream, started):
		self._scene = scene
		self._stream = stream
		#: record_start's reply: file, fps, width, height, encoder
		self.started = started
		self.file = started.get("file")
		#: record_stop's reply once stopped: file, frames, duration, fps, width, height, encoder
		self.result = None

	def frame(self, camera=None, exact=False):
		"""Draws one frame into the video (no image written). Returns r-object's reply, whose `recording` counts the frames so far."""
		request = {"op": "record_frame"}
		if self._stream:
			request["stream"] = self._stream
		if camera is not None:
			request["camera"] = _camera(camera)
		if exact:
			request["exact"] = True
		return self._scene._call(request)

	def stop(self):
		"""Finishes the video and returns record_stop's reply (file, frames, duration, ...). Stopping again returns it again."""
		if self.result is None:
			request = {"op": "record_stop"}
			if self._stream:
				request["stream"] = self._stream
			self.result = self._scene._call(request)
		return self.result

	def __enter__(self):
		return self

	def __exit__(self, kind, error, trace):
		if kind is None:
			self.stop()
			return
		# the block's error is the one to see: a recording that cannot finish (no frames) goes quietly
		try:
			self.stop()
		except RObjectError:
			pass


def _enum_name(item):
	"""An enum item's name for the wire: an EnumItem's or EnumValue's Name, or a string as given."""
	if isinstance(item, (EnumItem, EnumValue)):
		return item.Name if item.Name else int(item.Value)
	return item


class TweenInfo:
	"""Roblox's TweenInfo: TweenInfo.new(time, easingStyle, easingDirection, repeatCount, reverses, delayTime), with
	TweenInfo's defaults (1 s, Quad, Out). Styles and directions are Enum items or their names."""

	__slots__ = ("Time", "EasingStyle", "EasingDirection", "RepeatCount", "Reverses", "DelayTime")

	def __init__(self, time=1.0, easingStyle=None, easingDirection=None, repeatCount=0, reverses=False, delayTime=0.0):
		self.Time = time
		self.EasingStyle = easingStyle if easingStyle is not None else Enum.EasingStyle.Quad
		self.EasingDirection = easingDirection if easingDirection is not None else Enum.EasingDirection.Out
		self.RepeatCount, self.Reverses, self.DelayTime = repeatCount, reverses, delayTime

	@classmethod
	def new(cls, *args, **kwargs):
		return cls(*args, **kwargs)

	def __repr__(self):
		return f"TweenInfo({self.Time}, {self.EasingStyle}, {self.EasingDirection}, {self.RepeatCount}, {self.Reverses}, {self.DelayTime})"

	def _json(self):
		return {"time": self.Time, "style": _enum_name(self.EasingStyle), "direction": _enum_name(self.EasingDirection), "repeat": self.RepeatCount, "reverses": bool(self.Reverses), "delay": self.DelayTime}


class Tween:
	"""A tween (Scene.tween, as TweenService:Create): `Play()` starts it at the scene's clock and r-object moves its properties
	as `step` moves the clock; `Cancel()` stops it where it is. `PlaybackState`: "Begin", "Playing", "Completed" or
	"Cancelled" (as last told: Play, Cancel)."""

	def __init__(self, scene, instance, info, props):
		self._scene, self.Instance, self.TweenInfo, self._props = scene, instance, info, dict(props)
		self.PlaybackState = "Begin"
		self._id = None

	def Play(self):
		request = dict(self.TweenInfo._json(), op="tween", ref=self.Instance._ref, props={name: encode(value) for name, value in self._props.items()})
		self._id = self._scene._call(request)["tween"]
		self.PlaybackState = "Playing"
		self._scene._moving(self.Instance, self._props)
		return self

	def Cancel(self):
		if self._id is not None:
			self.PlaybackState = self._scene._call({"op": "tween_cancel", "tween": self._id})["state"]
		return self

	play, cancel = Play, Cancel

	def __repr__(self):
		return f"Tween({self.Instance!r}, {self.TweenInfo!r}, {self.PlaybackState})"


class AnimationTrack:
	"""A KeyframeSequence playing on a rig (Instance.animate): r-object poses the rig's joints as `step` moves the clock.
	`Stop(fade)` fades it out (0.1 s, as AnimationTrack:Stop). `Length`, `Looped` as r-object read them."""

	def __init__(self, scene, reply):
		self._scene = scene
		self._id = reply["track"]
		self.Length, self.Looped = reply.get("length"), reply.get("looped")
		self.IsPlaying = True

	def Stop(self, fade=None):
		request = {"op": "animate_stop", "track": self._id}
		if fade is not None:
			request["fade"] = fade
		self.IsPlaying = self._scene._call(request)["state"] != "Stopped"
		self._scene._forget()
		return self

	stop = Stop

	def __repr__(self):
		return f"AnimationTrack({self._id}, {self.Length} s{', looped' if self.Looped else ''})"


class Hit:
	"""What `pick` found at a pixel: the Instance, the world point on its surface, its distance from the camera."""

	def __init__(self, instance, position, distance, path, class_name):
		self.Instance, self.Position, self.Distance, self.Path, self.ClassName = instance, position, distance, path, class_name

	def __repr__(self):
		return f"Hit({self.Path}, {self.Position}, {self.Distance:.3f})"


class _Camera:
	"""three.js-style handle on the Workspace's CurrentCamera."""

	def __init__(self, scene):
		self._scene = scene

	def lookAt(self, eye, target):
		"""Aims the CurrentCamera from `eye` at `target` (Vector3s or [x, y, z]): r-object places it as CFrame.lookAt does, as
		its render's lookAt camera is placed (docs/scene.md "Values")."""
		camera = self._scene.Workspace.CurrentCamera
		camera._scene._enqueue({"op": "set", "ref": camera._ref, "props": {"CFrame": look_at(eye, target)}})
		for name in ("CFrame", "Position", "Orientation"):
			camera._props.pop(name, None)

	@property
	def fov(self):
		return self._scene.Workspace.CurrentCamera.FieldOfView

	@fov.setter
	def fov(self, degrees):
		self._scene.Workspace.CurrentCamera.FieldOfView = degrees


class Scene:
	"""One scene in an `r-object scene` process (docs/scene.md)."""

	_current = None

	def __init__(self, transport, name="main", timeout=None):
		self._transport = transport
		self._name = name
		#: Seconds a call waits for its reply before it raises RObjectError("timeout"); None waits as long as r-object runs
		self.timeout = timeout
		self._next_id = 0
		self._next_ref = 0
		self._queue = []
		self._replies = {}
		# the requests sent and not answered yet, oldest first: True while a call waits, False once it gave up
		self._pending = OrderedDict()
		self._done = threading.Condition()
		self._closed = False
		self._instances = {}
		# what tweens and animations move, whose copies go stale as the clock moves: properties by instance ref, and
		# whether a rig is animated (every part's CFrame then)
		self._tweened = {}
		self._animated = False
		self.warnings = []
		self.adapter = None
		threading.Thread(target=self._read, daemon=True).start()
		Scene._current = self

	@classmethod
	def open(cls, r_object=None, offline=True, kind="place", lighting="default", materials="2022", state_dir=None, transport=None, timeout=None):
		"""Starts `r-object scene` and makes a new scene in it. `timeout`: seconds a call waits for its reply (default: as
		long as r-object runs). `transport` replaces the child process (tests)."""
		scene = cls(transport or StdioTransport(r_object, offline, state_dir), timeout=timeout)
		hello = scene._call({"op": "hello", "protocol": PROTOCOL})
		scene.adapter = hello.get("adapter")
		scene._call({"op": "new", "kind": kind, "lighting": lighting, "materials": materials})
		if kind == "place":
			# a new place's CurrentCamera is the reserved "Camera": no round trip to read it
			scene.Workspace._props["CurrentCamera"] = scene._instance("Camera", "Camera")
		return scene

	def __enter__(self):
		return self

	def __exit__(self, *exc):
		self.close()

	# -- the wire

	def _read(self):
		try:
			for line in self._transport.lines():
				line = line.strip()
				if not line:
					continue
				try:
					message = json.loads(line)
				except ValueError:
					continue
				if not isinstance(message, dict):
					message = {"error": {"code": "io", "message": "a line that is not a reply: " + line[:200]}}
				if "event" in message and "id" not in message:
					if message.get("event") == "warning":
						self.warnings.append(message.get("message", ""))
					continue
				with self._done:
					self._file(message)
					self._done.notify_all()
		finally:
			with self._done:
				self._closed = True
				self._done.notify_all()

	def _file(self, message):
		"""Files a reply under the request it answers. Replies come in request order, so one without an id, or with an id
		no request has, answers the oldest request still waiting: that call fails with what the reply says rather than
		wait for a reply that will not come."""
		id = message.get("id")
		key = id if isinstance(id, (int, str)) and not isinstance(id, bool) else None
		if key is None or key not in self._pending:
			if not self._pending:
				return
			key = next(iter(self._pending))
			message = _unmatched(message, id)
		waiting = self._pending.pop(key)
		if waiting:
			self._replies[key] = message

	def _send(self, request):
		id = self._next_id + 1
		request = dict(request, id=id)
		if self._name != "main":
			request.setdefault("scene", self._name)
		line = _line(request)
		self._next_id = id
		with self._done:
			self._pending[id] = True
		try:
			self._transport.send(line)
		except OSError as error:
			with self._done:
				self._pending.pop(id, None)
			raise RObjectError("io", f"r-object is gone: {error}\n{self._tail()}")
		return id

	def _tail(self):
		tail = getattr(self._transport, "tail", None)
		return tail() if tail else ""

	def _wait(self, id):
		deadline = None if self.timeout is None else time.monotonic() + self.timeout
		with self._done:
			while id not in self._replies:
				if self._closed:
					self._pending.pop(id, None)
					raise RObjectError("io", "r-object closed its output\n" + self._tail())
				left = 1.0 if deadline is None else deadline - time.monotonic()
				if left <= 0:
					# its reply, should it come, is dropped
					if id in self._pending:
						self._pending[id] = False
					raise RObjectError("timeout", f"no reply from r-object in {self.timeout:g} s\n" + self._tail())
				self._done.wait(min(left, 1.0))
			reply = self._replies.pop(id)
		if not reply.get("ok", False):
			error = reply.get("error")
			raise RObjectError.of(error) if isinstance(error, dict) else RObjectError("internal", str(error))
		return reply

	def _call(self, request):
		"""Sends the queued writes and `request` together and waits for both: an error in the writes raises first."""
		_line(request)
		pending = self._send_queue()
		id = self._send(request)
		if pending is not None:
			try:
				self._wait(pending)
			except RObjectError:
				try:
					self._wait(id)
				except RObjectError:
					pass
				raise
		return self._wait(id)

	def _send_queue(self):
		if not self._queue:
			return None
		ops, self._queue = self._queue, []
		return self._send({"op": "batch", "ops": ops})

	def _enqueue(self, op):
		_line(op)
		self._queue.append(op)

	def flush(self):
		"""Sends the queued writes and waits for them; raises RObjectError at the first that failed."""
		pending = self._send_queue()
		if pending is not None:
			self._wait(pending)

	def _new_ref(self):
		self._next_ref += 1
		return f"i{self._next_ref}"

	def _instance(self, ref, class_name=None):
		instance = self._instances.get(ref)
		if instance is None:
			instance = Instance._wrap(self, ref, class_name)
			self._instances[ref] = instance
		return instance

	# -- the scene

	@property
	def game(self):
		return self._instance("game", "DataModel")

	@property
	def Workspace(self):
		return self._instance("Workspace", "Workspace")

	@property
	def Lighting(self):
		return self._instance("Lighting", "Lighting")

	@property
	def MaterialService(self):
		return self._instance("MaterialService", "MaterialService")

	@property
	def camera(self):
		return _Camera(self)

	def GetService(self, name):
		return self._instance(name, name)

	def add(self, instance, parent=None):
		"""three.js's scene.add: puts `instance` in the Workspace (or `parent`)."""
		instance.Parent = parent or self.Workspace
		return instance

	def render(self, out=None, width=800, height=600, ids=False, camera=None, exact=False, stream=None, msaa=None, base64_png=False, as_bytes=False, format="png", **view):
		"""Draws the scene. `out` is a PNG path (default: r-object's state dir); `camera` a CameraSpec dict or a Camera
		Instance (default: Workspace.CurrentCamera). Returns r-object's reply (file, stats, warnings, ...).

		`as_bytes=True`: no file; the image comes back in the reply's `bytes`, the PNG (also under `png`) or, with
		`format="rgba"`, the raw pixels (width * height * 4 bytes, rows top first). At most 64 MiB (docs/scene.md)."""
		view = dict(view, width=width, height=height)
		if ids:
			view["ids"] = True
		if msaa:
			view["msaa"] = msaa
		request = {"op": "render", "view": view, "exact": exact}
		if stream:
			request["stream"] = stream
		if camera is not None:
			request["camera"] = _camera(camera)
		inline = as_bytes or base64_png
		if inline:
			request["out"] = {"base64": True}
			if format != "png":
				request["out"]["format"] = format
		elif out:
			request["out"] = {"file": os.path.abspath(out)}
		reply = self._call(request)
		if inline:
			reply["bytes"] = base64.b64decode(reply.pop("data"))
			if reply.get("format", "png") == "png":
				reply["png"] = reply["bytes"]
		return reply

	def record(self, path, fps=30, width=800, height=600, camera=None, stream=None, **view):
		"""Starts recording the stream's frames into a video (`path`: .mp4, .webm or .gif, through ffmpeg) and returns the
		Recording. Every render of the stream goes in, and `recording.frame()` draws one for it alone. As a context
		manager it stops at the end of the block:

			with game.record("spin.mp4", fps=30, width=640, height=360) as clip:
				for i in range(60):
					game.camera.lookAt(...)
					clip.frame()
			print(clip.result["frames"], clip.result["duration"])
		"""
		request = {"op": "record_start", "out": os.path.abspath(path), "fps": fps, "view": dict(view, width=width, height=height)}
		if stream:
			request["stream"] = stream
		if camera is not None:
			request["camera"] = _camera(camera)
		return Recording(self, stream, self._call(request))

	def step(self, dt=None, time=None):
		"""Moves the scene's clock by `dt` seconds (or to `time`): its emitters, beams and stars are drawn at that moment
		from then on, and its tweens and animations move to it (docs/scene.md "step"). Returns the new time."""
		request = {"op": "step"}
		if time is not None:
			request["time"] = time
		else:
			request["dt"] = dt
		reply = self._call(request)
		self._forget()
		return reply["time"]

	def tween(self, instance, info, props):
		"""TweenService:Create(instance, info, props): a Tween to `Play()` (`info`: a TweenInfo, or its time in seconds).

			tween = game.tween(part, TweenInfo.new(1, Enum.EasingStyle.Bounce), {"Position": Vector3.new(0, 1, 0)})
			tween.Play()
			game.step(0.5)
		"""
		if not isinstance(info, TweenInfo):
			info = TweenInfo(info)
		return Tween(self, instance, info, props)

	def _moving(self, instance, names):
		"""Notes properties a tween moves: their copies are dropped now and at each step."""
		moved = self._tweened.setdefault(instance._ref, set())
		for name in names:
			moved.update(("CFrame", "Position", "Orientation", "Rotation") if name in ("CFrame", "Position", "Orientation", "Rotation") else (name,))
		self._forget()

	def _forget(self):
		"""Drops the copies of what tweens and animations move, so they are read from r-object again."""
		for ref, names in self._tweened.items():
			instance = self._instances.get(ref)
			if instance is not None:
				for name in names:
					instance._props.pop(name, None)
		if self._animated:
			for instance in self._instances.values():
				for name in ("CFrame", "Position", "Orientation", "Rotation"):
					instance._props.pop(name, None)

	def pick(self, x, y, stream=None):
		"""What is drawn at pixel (x, y) of the last frame: a Hit, or None for the sky."""
		request = {"op": "pick", "points": [[x, y]]}
		if stream:
			request["stream"] = stream
		hit = self._call(request)["hits"][0]
		if hit is None:
			return None
		instance = self._instance(hit["ref"], hit.get("class")) if hit.get("ref") else None
		if instance is not None and hit.get("name") is not None:
			instance._props.setdefault("Name", hit["name"])
		position = Vector3(*hit["position"]) if hit.get("position") else None
		return Hit(instance, position, hit.get("distance"), hit.get("path"), hit.get("class"))

	def save(self, path, instances=None, format=None, scale=None):
		"""Saves the scene (or `instances`) as .rbxm, .rbxmx, .rbxl, .rbxlx or .glb (by the extension, or `format`).
		A .glb is binary glTF for three.js and other engines, `scale` metres a stud (default 0.28, Roblox's)."""
		request = {"op": "save", "path": os.path.abspath(path)}
		if instances:
			request["refs"] = [instance._ref for instance in instances]
		if format:
			request["format"] = format
		if scale is not None:
			request["scale"] = scale
		return self._call(request)

	def load(self, path, parent=None, mode="add", scale=None):
		"""Puts a model or place file in under `parent` (default the Workspace), or with mode="replace" in place of the
		scene. A .gltf or .glb comes in as a Model of MeshParts, `scale` metres a stud (default 0.28). Returns its
		top-level Instances."""
		request = {"op": "load", "path": os.path.abspath(path), "mode": mode}
		if scale is not None:
			request["scale"] = scale
		if parent is not None:
			request["parent"] = parent._ref
		if mode == "replace":
			self._instances.clear()
		return self._items(self._call(request))

	def find(self, path):
		"""The instance at a dotted path (`Workspace.Model.Part`), or None."""
		found = self._items(self._call({"op": "find", "path": path}))
		return found[0] if found else None

	def _items(self, reply):
		"""The Instances a load or find reply names, each told its Name and ClassName (`items`)."""
		instances = []
		for item in reply.get("items") or [{"ref": ref} for ref in reply["refs"]]:
			instance = self._instance(item["ref"], item.get("class"))
			if instance._class is None and item.get("class"):
				object.__setattr__(instance, "_class", item["class"])
			if item.get("name") is not None:
				instance._props.setdefault("Name", item["name"])
			instances.append(instance)
		return instances

	def describe(self, class_name, brief=False):
		"""The properties of a class (types, defaults, enum items); `brief`: only those drawn or commonly scripted."""
		request = {"op": "describe", "class": class_name}
		if brief:
			request["brief"] = True
		return self._call(request)

	def stats(self):
		return self._call({"op": "stats"})

	def close(self):
		"""Sends what is queued and ends the process."""
		try:
			if not self._closed:
				self.flush()
		finally:
			self._transport.close()
			if Scene._current is self:
				Scene._current = None


class Instance:
	"""A Roblox instance in a scene: its properties by their Roblox names. Writes are queued (Scene docs); a property
	this client set or was told is read from its copy, any other costs a round trip."""

	__slots__ = ("_scene", "_ref", "_class", "_props")

	@classmethod
	def _wrap(cls, scene, ref, class_name=None):
		instance = object.__new__(cls)
		object.__setattr__(instance, "_scene", scene)
		object.__setattr__(instance, "_ref", ref)
		object.__setattr__(instance, "_class", class_name)
		object.__setattr__(instance, "_props", {})
		return instance

	@classmethod
	def new(cls, class_name, parent=None, **props):
		"""Instance.new("Part", parent, Name="Ball", Size=Vector3.new(2, 2, 2)): made in `parent`'s scene (or the
		latest opened). Without a parent it is made in the Workspace, as three.js adds to its scene."""
		scene = parent._scene if isinstance(parent, Instance) else Scene._current
		if scene is None:
			raise RObjectError("bad_request", "no scene: open one with Scene.open() first")
		ref = scene._new_ref()
		request = {"op": "create", "class": class_name, "ref": ref}
		if parent is not None:
			request["parent"] = parent._ref
		if props:
			request["props"] = {name: encode(value) for name, value in props.items()}
		scene._enqueue(request)
		instance = scene._instance(ref, class_name)
		instance._props.update(props)
		instance._props.setdefault("Name", props.get("Name", class_name))
		if parent is not None:
			instance._props["Parent"] = parent
		return instance

	@property
	def ClassName(self):
		if self._class is None:
			object.__setattr__(self, "_class", self.get("ClassName"))
		return self._class

	@property
	def Ref(self):
		return self._ref

	def __getattr__(self, name):
		if name.startswith("_"):
			raise AttributeError(name)
		props = object.__getattribute__(self, "_props")
		if name in props:
			return props[name]
		return self.get(name)

	def __setattr__(self, name, value):
		if name.startswith("_"):
			object.__setattr__(self, name, value)
			return
		self._scene._enqueue({"op": "set", "ref": self._ref, "props": {name: encode(value)}})
		self._props[name] = value
		if name in ("Position", "Orientation", "Rotation"):
			self._props.pop("CFrame", None)
		if name == "CFrame":
			self._props.pop("Position", None)
			self._props.pop("Orientation", None)

	def get(self, name=None, all=False):
		"""A property read from r-object (the queued writes sent first). Without a name, a dict of every stored property; with
		`all=True`, of every property the class has, defaults filled in."""
		if name is None:
			request = {"op": "get", "ref": self._ref}
			if all:
				request["all"] = True
			props = self._scene._call(request)["props"]
			return {key: decode(value, self._scene) for key, value in props.items()}
		reply = self._scene._call({"op": "get", "ref": self._ref, "props": [name]})
		value = decode(reply["props"].get(name), self._scene)
		self._props[name] = value
		return value

	def SetAttribute(self, name, value):
		self._scene._enqueue({"op": "set", "ref": self._ref, "attributes": {name: encode(value)}})

	def animate(self, animation, looped=None, speed=None, weight=None, fade=None):
		"""Plays a KeyframeSequence on this rig (a Model, or its Humanoid, AnimationController or Animator) from the
		scene's clock, as Animator:LoadAnimation(..):Play(fade, weight, speed) does: `animation` is a KeyframeSequence
		Instance or a .rbxm / .rbxmx path. Returns its AnimationTrack."""
		request = {"op": "animate", "ref": self._ref, "animation": animation._ref if isinstance(animation, Instance) else os.path.abspath(animation)}
		for key, value in (("looped", looped), ("speed", speed), ("weight", weight), ("fade", fade)):
			if value is not None:
				request[key] = value
		track = AnimationTrack(self._scene, self._scene._call(request))
		self._scene._animated = True
		self._scene._forget()
		return track

	def Destroy(self):
		self._scene._enqueue({"op": "destroy", "ref": self._ref})
		self._scene._instances.pop(self._ref, None)

	def Clone(self, parent=None):
		"""A copy of the instance and its descendants, in the same parent (or `parent`)."""
		ref = self._scene._new_ref()
		copy = self._scene._instance(ref, self._class)
		copy._props.update({name: value for name, value in self._props.items() if name != "Parent"})
		request = {"op": "clone", "ref": self._ref, "as": ref}
		if parent is not None:
			request["parent"] = parent._ref
			copy._props["Parent"] = parent
		elif "Parent" in self._props:
			copy._props["Parent"] = self._props["Parent"]
		self._scene._enqueue(request)
		return copy

	def FindFirstChild(self, name, recursive=False):
		refs = self._scene._call({"op": "find", "under": self._ref, "name": name, "recursive": recursive})["refs"]
		return self._scene._instance(refs[0]) if refs else None

	def FindFirstChildOfClass(self, class_name):
		refs = self._scene._call({"op": "find", "under": self._ref, "class": class_name})["refs"]
		return self._scene._instance(refs[0]) if refs else None

	def GetChildren(self):
		nodes = self._scene._call({"op": "tree", "ref": self._ref, "depth": 1})["nodes"]
		children = []
		for node in nodes:
			child = self._scene._instance(node["ref"], node["class"])
			child._props.setdefault("Name", node["name"])
			children.append(child)
		return children

	def GetDescendants(self):
		refs = self._scene._call({"op": "find", "under": self._ref, "recursive": True})["refs"]
		return [self._scene._instance(ref) for ref in refs]

	def IsA(self, class_name):
		return self._scene._call({"op": "find", "under": "game", "class": class_name, "recursive": True})["refs"].count(self._ref) > 0

	def __eq__(self, other):
		return isinstance(other, Instance) and other._scene is self._scene and other._ref == self._ref

	def __hash__(self):
		return hash((id(self._scene), self._ref))

	def __repr__(self):
		name = self._props.get("Name")
		return f"<{self._class or 'Instance'} {name!r} ({self._ref})>" if name else f"<{self._class or 'Instance'} ({self._ref})>"
