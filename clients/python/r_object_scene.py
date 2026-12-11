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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROTOCOL = 1

__all__ = ["Scene", "Instance", "Vector3", "Vector2", "Color3", "CFrame", "UDim2", "Enum", "EnumItem", "EnumValue", "BrickColor", "TweenInfo", "Tween", "AnimationTrack", "RObjectError", "Hit", "Recording", "StdioTransport", "OrbitControls", "Viewer", "find_r_object", "look_at"]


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


# ops that change nothing a frame shows: a live viewer does not draw again after them
_READ_OPS = frozenset(("render", "pick", "get", "find", "tree", "describe", "stats", "hello", "save", "record_start", "record_frame", "record_stop", "release"))


class _FairLock:
	"""A reentrant lock taken in the order it was asked for, so a viewer's frame gets its turn between the calls of a
	program that calls in a tight loop (threading.RLock lets the thread that let go take it straight back)."""

	def __init__(self):
		self._cond = threading.Condition(threading.Lock())
		self._owner = None
		self._depth = 0
		self._turns = deque()

	def __enter__(self):
		me = threading.get_ident()
		with self._cond:
			if self._owner == me:
				self._depth += 1
				return self
			turn = object()
			self._turns.append(turn)
			while self._owner is not None or self._turns[0] is not turn:
				self._cond.wait()
			self._turns.popleft()
			self._owner, self._depth = me, 1
		return self

	def __exit__(self, *exc):
		with self._cond:
			self._depth -= 1
			if self._depth == 0:
				self._owner = None
				self._cond.notify_all()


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
		# one caller on the wire at a time (a live viewer renders from threads of its own), taken in turn
		self._lock = _FairLock()
		self._viewers = []
		# a queued write that failed when a viewer's frame sent it: raised at the program's next call
		self._write_error = None
		self._last_write = 0.0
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

	def _call(self, request, quiet_writes=False):
		"""Sends the queued writes and `request` together and waits for both: an error in the writes raises first.
		`quiet_writes` (a viewer's frame): an error in the writes is kept for the program's next call instead."""
		_line(request)
		with self._lock:
			if not quiet_writes:
				self._raise_write_error()
			try:
				pending = self._send_queue()
				id = self._send(request)
				if pending is not None:
					try:
						self._wait(pending)
					except RObjectError as error:
						if not quiet_writes:
							try:
								self._wait(id)
							except RObjectError:
								pass
							raise
						self._write_error = error
				return self._wait(id)
			finally:
				if request.get("op") not in _READ_OPS:
					self._touch()

	def _raise_write_error(self):
		error, self._write_error = self._write_error, None
		if error is not None:
			raise error

	def _send_queue(self):
		if not self._queue:
			return None
		ops, self._queue = self._queue, []
		return self._send({"op": "batch", "ops": ops})

	def _enqueue(self, op):
		_line(op)
		with self._lock:
			self._queue.append(op)
			self._last_write = time.monotonic()
			self._touch()

	def _touch(self):
		"""The scene changed (or will once the queue is sent): its viewers draw a new frame."""
		for viewer in self._viewers:
			viewer._touch()

	def flush(self):
		"""Sends the queued writes and waits for them; raises RObjectError at the first that failed."""
		with self._lock:
			self._raise_write_error()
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

	def view(self, port=0, open_browser=True, width=None, height=None, controls=None, max_fps=60):
		"""A live view of the scene in a browser: a Viewer serving one page on http://127.0.0.1:`port`/ (0: a free port;
		`viewer.url`), opened in the default browser unless `open_browser=False`. Drag orbits, right- or shift-drag pans,
		the wheel zooms, a double-click picks; every change the program makes (set, create, tween, step, ..) draws a new
		frame. The frame follows the window's size unless `width` and `height` are given. `controls`: an OrbitControls
		(default: from the CurrentCamera's view, aimed at what is under its centre). The view draws on a stream of its
		own and never moves the CurrentCamera. `viewer.close()` (or the scene's close) stops it."""
		viewer = Viewer(self, port=port, width=width, height=height, controls=controls, max_fps=max_fps)
		if open_browser:
			import webbrowser

			webbrowser.open(viewer.url)
		return viewer

	def close(self):
		"""Sends what is queued and ends the process."""
		for viewer in list(self._viewers):
			viewer.close()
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


# ---------------------------------------------------------------------------------------------------- orbit controls


class OrbitControls:
	"""three.js's OrbitControls as pure math: an eye circling a `target` (Y up), turned by angles, panned across the
	screen and zoomed toward the target. `camera()` is the render camera ({"mode": "lookAt", "eye", "target", "fov"}),
	so `game.render(camera=controls.camera())` draws the view without moving the scene's CurrentCamera.

		controls = OrbitControls(eye=(10, 8, 10), target=(0, 1, 0))
		controls.rotate(math.radians(90), 0)   # as a drag to the right: the eye goes a quarter turn round
		controls.zoom(2)                       # half as far from the target
		game.render("a.png", camera=controls.camera())

	Angles are three.js's spherical ones about the target: `azimuth` round the Y axis (0 on +Z, +pi/2 on +X) and
	`polar` down from +Y (pi/2 level with the target). Limits: `min_distance` / `max_distance`, `min_polar_angle` /
	`max_polar_angle`, `min_azimuth_angle` / `max_azimuth_angle` (radians, as three.js wraps them). With
	`enable_damping`, rotate and pan only gather movement and each `update()` (once a frame) applies `damping_factor` of
	what is left, so the view glides to a stop; without it each call moves the camera at once."""

	EPS = 1e-6

	def __init__(self, eye=(10.0, 8.0, 10.0), target=(0.0, 0.0, 0.0), fov=70.0, min_distance=0.0, max_distance=math.inf, min_polar_angle=0.0, max_polar_angle=math.pi, min_azimuth_angle=-math.inf, max_azimuth_angle=math.inf, enable_damping=False, damping_factor=0.05, rotate_speed=1.0, pan_speed=1.0, zoom_speed=1.0, height=600):
		self.eye = Vector3(*eye)
		self.target = Vector3(*target)
		#: vertical field of view, degrees (as a Camera's FieldOfView)
		self.fov = float(fov)
		self.min_distance, self.max_distance = float(min_distance), float(max_distance)
		self.min_polar_angle, self.max_polar_angle = float(min_polar_angle), float(max_polar_angle)
		self.min_azimuth_angle, self.max_azimuth_angle = float(min_azimuth_angle), float(max_azimuth_angle)
		self.enable_damping, self.damping_factor = bool(enable_damping), float(damping_factor)
		self.rotate_speed, self.pan_speed, self.zoom_speed = float(rotate_speed), float(pan_speed), float(zoom_speed)
		#: the viewport's height in pixels: what drag() and pan() measure pixels against
		self.height = height
		self._delta_azimuth = 0.0
		self._delta_polar = 0.0
		self._pan = Vector3()
		self._scale = 1.0
		self.update()

	@classmethod
	def from_cframe(cls, components, fov=70.0, distance=None, **options):
		"""Controls looking as a camera CFrame (12 components, as a render reply's `camera` gives them) looks, the target
		`distance` studs in front (default: where the view meets the ground plane Y = 0, else 20 studs)."""
		eye = Vector3(*components[:3])
		look = Vector3(-components[5], -components[8], -components[11]).Unit
		if distance is None or not distance > 0:
			distance = -eye.Y / look.Y if look.Y < -0.05 and eye.Y > 0 else 20.0
			distance = min(max(distance, 1.0), 1000.0)
		return cls(eye=eye, target=eye + look * distance, fov=fov, **options)

	def set(self, eye, target=None):
		"""Places the eye (and the target), within the limits; movement still gliding is dropped."""
		self.eye = Vector3(*eye)
		if target is not None:
			self.target = Vector3(*target)
		self._delta_azimuth = self._delta_polar = 0.0
		self._pan = Vector3()
		self._scale = 1.0
		self.update()
		return self

	@property
	def distance(self):
		return (self.eye - self.target).Magnitude

	@property
	def azimuth(self):
		return self._spherical(self.eye - self.target)[1]

	@property
	def polar(self):
		return self._spherical(self.eye - self.target)[2]

	@staticmethod
	def _spherical(offset):
		radius = offset.Magnitude
		if radius == 0:
			return 0.0, 0.0, 0.0
		return radius, math.atan2(offset.X, offset.Z), math.acos(max(-1.0, min(1.0, offset.Y / radius)))

	def _changed(self):
		return self.update() if not self.enable_damping else False

	def rotate(self, dx, dy):
		"""Turns the view as a drag by these angles (radians) does in three.js: `dx` to the right takes the eye the other
		way round the target (azimuth - dx), `dy` down raises it (polar - dy)."""
		self._delta_azimuth -= dx
		self._delta_polar -= dy
		return self._changed()

	def drag(self, dx, dy):
		"""rotate() for a mouse drag of `dx`, `dy` pixels: the viewport's height is a full turn (three.js's rule)."""
		turn = 2 * math.pi * self.rotate_speed / max(1, self.height)
		return self.rotate(dx * turn, dy * turn)

	def pan(self, dx, dy):
		"""Slides the eye and the target across the screen so the point at the target follows a drag of `dx`, `dy` pixels
		(right and down) in a viewport `height` pixels tall."""
		look = (self.target - self.eye).Unit
		right = look.Cross(Vector3(0, 1, 0))
		if right.Magnitude < 1e-9:
			right = look.Cross(Vector3(1, 0, 0))
		right = right.Unit
		up = right.Cross(look)
		per_pixel = 2 * self.distance * math.tan(math.radians(self.fov) / 2) / max(1, self.height) * self.pan_speed
		self._pan = self._pan + right * (-dx * per_pixel) + up * (dy * per_pixel)
		return self._changed()

	def zoom(self, factor):
		"""Moves the eye toward the target: the distance is divided by `factor` (2: half as far; 0.5: twice as far)."""
		if factor > 0 and math.isfinite(factor):
			self._scale /= factor ** self.zoom_speed
		# with damping too, the next update() applies a zoom whole, as three.js does
		return self._changed()

	def update(self):
		"""Applies the gathered movement within the limits and places the eye. Returns whether the camera moved. With
		damping, call it once a frame while it returns True."""
		radius, azimuth, polar = self._spherical(self.eye - self.target)
		share = self.damping_factor if self.enable_damping else 1.0
		azimuth += self._delta_azimuth * share
		polar += self._delta_polar * share
		low, high = self.min_azimuth_angle, self.max_azimuth_angle
		if math.isfinite(low) and math.isfinite(high):
			low = low + 2 * math.pi if low < -math.pi else low - 2 * math.pi if low > math.pi else low
			high = high + 2 * math.pi if high < -math.pi else high - 2 * math.pi if high > math.pi else high
			if low <= high:
				azimuth = max(low, min(high, azimuth))
			else:
				azimuth = max(low, azimuth) if azimuth > (low + high) / 2 else min(high, azimuth)
		polar = max(self.min_polar_angle, min(self.max_polar_angle, polar))
		polar = max(self.EPS, min(math.pi - self.EPS, polar))
		target = self.target + self._pan * share
		radius = max(self.min_distance, min(self.max_distance, radius * self._scale))
		sin_polar = math.sin(polar)
		eye = target + Vector3(radius * sin_polar * math.sin(azimuth), radius * math.cos(polar), radius * sin_polar * math.cos(azimuth))
		moved = (eye - self.eye).Dot(eye - self.eye) > self.EPS or (target - self.target).Dot(target - self.target) > self.EPS
		self.eye, self.target = eye, target
		self._scale = 1.0
		if self.enable_damping:
			keep = 1.0 - self.damping_factor
			self._delta_azimuth *= keep
			self._delta_polar *= keep
			self._pan = self._pan * keep
			if abs(self._delta_azimuth) < 1e-7 and abs(self._delta_polar) < 1e-7 and self._pan.Magnitude < 1e-7:
				self._delta_azimuth = self._delta_polar = 0.0
				self._pan = Vector3()
		else:
			self._delta_azimuth = self._delta_polar = 0.0
			self._pan = Vector3()
		return moved

	@property
	def moving(self):
		"""Whether damped movement is still to come (call update() again)."""
		return bool(self._delta_azimuth or self._delta_polar or self._pan.Magnitude)

	def camera(self):
		"""The render camera: {"mode": "lookAt", "eye": [x, y, z], "target": [x, y, z], "fov": degrees}."""
		return {"mode": "lookAt", "eye": list(self.eye), "target": list(self.target), "fov": self.fov}

	def apply(self, scene):
		"""Aims the scene's CurrentCamera as these controls look (its CFrame and FieldOfView)."""
		scene.camera.lookAt(self.eye, self.target)
		scene.Workspace.CurrentCamera.FieldOfView = self.fov

	def __repr__(self):
		return f"OrbitControls(eye={self.eye}, target={self.target}, distance={self.distance:.3f}, azimuth={math.degrees(self.azimuth):.2f} deg, polar={math.degrees(self.polar):.2f} deg)"


# ---------------------------------------------------------------------------------------------------- live viewer

_view_streams = iter(range(1, 1 << 30))


def _number(value, low=-1e5, high=1e5):
	"""A number from the page, finite and within bounds (0 when it is not one)."""
	try:
		value = float(value)
	except (TypeError, ValueError):
		return 0.0
	return max(low, min(high, value)) if math.isfinite(value) else 0.0


class _ViewHandler(BaseHTTPRequestHandler):
	"""The viewer's HTTP side: GET / (the page), /events (frames as Server-Sent Events), /frame.png, /state; POST /input
	(orbit, pan, zoom, resize, reset) and /pick."""

	viewer = None
	server_version = "r-object-scene-view"

	def log_message(self, *args):
		pass

	def _local(self):
		# a page on another site cannot drive the view through a name that points here (DNS rebinding)
		host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
		if host in ("127.0.0.1", "localhost"):
			return True
		self._send(403, b"forbidden", "text/plain")
		return False

	def _send(self, status, body, kind):
		self.send_response(status)
		self.send_header("Content-Type", kind)
		self.send_header("Content-Length", str(len(body)))
		self.send_header("Cache-Control", "no-store")
		self.end_headers()
		self.wfile.write(body)

	def _json(self, value, status=200):
		self._send(status, json.dumps(value, allow_nan=False).encode("utf-8"), "application/json")

	def do_GET(self):
		if not self._local():
			return
		path = self.path.split("?", 1)[0]
		viewer = self.viewer
		try:
			if path == "/":
				self._send(200, _VIEWER_PAGE.encode("utf-8"), "text/html; charset=utf-8")
			elif path == "/events":
				viewer._events(self)
			elif path == "/frame.png":
				frame = viewer.frame
				if frame is None or not frame.get("png"):
					self._send(404, b"no frame yet", "text/plain")
				else:
					self._send(200, base64.b64decode(frame["png"]), "image/png")
			elif path == "/state":
				frame = viewer.frame
				self._json(dict({key: value for key, value in (frame or {}).items() if key != "png"}, url=viewer.url, frames=viewer.frames))
			else:
				self._send(404, b"not found", "text/plain")
		except (ConnectionError, OSError):
			pass

	def do_POST(self):
		if not self._local():
			return
		try:
			length = int(self.headers.get("Content-Length") or 0)
			if not 0 <= length <= 65536:
				return self._send(413, b"too large", "text/plain")
			try:
				body = json.loads(self.rfile.read(length) or b"{}")
			except ValueError:
				return self._json({"error": "not JSON"}, 400)
			if not isinstance(body, dict):
				return self._json({"error": "not a JSON object"}, 400)
			path = self.path.split("?", 1)[0]
			if path == "/input":
				events = body.get("events")
				self._json({"camera": self.viewer._input(events if isinstance(events, list) else [body])})
			elif path == "/pick":
				self._json(self.viewer._pick(_number(body.get("x"), 0, 8192), _number(body.get("y"), 0, 8192)))
			else:
				self._send(404, b"not found", "text/plain")
		except (ConnectionError, OSError):
			pass


class Viewer:
	"""A live view of a scene in a browser (Scene.view): one page on 127.0.0.1 showing the newest frame, drawn again
	whenever the program changes the scene or the page turns the camera.

	- The page: drag orbits, right-, middle- or shift-drag pans, the wheel zooms, a double-click picks (the part's name,
	  class, ref and path); frame time and fps in the top left corner.
	- Frames are drawn on a stream of the viewer's own (`stream`) from `controls` (an OrbitControls), so the
	  CurrentCamera, the main stream and its recordings are untouched. They come as PNGs from r-object's memory
	  (`out: {"base64": true}`) and go to the page as Server-Sent Events.
	- One caller is on the wire at a time: the viewer's frames and the program's calls take turns. The queued writes go
	  with the next frame (a short pause first while the program is still writing); an error in them is raised at the
	  program's next call.
	- `frame` is the newest frame (gen, png as base64, ms, r_object_ms, fps, width, height, time, camera, error);
	  `wait_frame(after)` waits for a newer one. `wait()` blocks until the viewer is closed (or Ctrl+C)."""

	def __init__(self, scene, port=0, width=None, height=None, controls=None, max_fps=60, stream=None):
		self.scene = scene
		self.stream = stream or f"view{next(_view_streams)}"
		self._follow = not (width and height)
		self.width, self.height = int(width or 800), int(height or 600)
		self.max_fps = max_fps
		#: the OrbitControls frames are drawn from (None until the first frame aims them at the CurrentCamera's view)
		self.controls = controls
		self._home = (Vector3(*controls.eye), Vector3(*controls.target)) if controls else None
		self._cond = threading.Condition()
		self._dirty = True
		self._closed = False
		self._frame = None
		#: frames drawn so far
		self.frames = 0
		self._times = deque(maxlen=240)
		#: the last error drawing a frame (None after a good one)
		self.error = None
		handler = type("ViewHandler", (_ViewHandler,), {"viewer": self})
		self._server = ThreadingHTTPServer(("127.0.0.1", port), handler)
		self._server.daemon_threads = True
		self._server.block_on_close = False
		self.port = self._server.server_address[1]
		self.url = f"http://127.0.0.1:{self.port}/"
		scene._viewers.append(self)
		threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.25}, daemon=True).start()
		self._thread = threading.Thread(target=self._run, daemon=True)
		self._thread.start()

	def __enter__(self):
		return self

	def __exit__(self, *exc):
		self.close()

	def __repr__(self):
		return f"Viewer({self.url}, {self.width} x {self.height}, {self.frames} frames)"

	@property
	def frame(self):
		with self._cond:
			return self._frame

	def png(self):
		"""The newest frame's PNG bytes (None before the first)."""
		frame = self.frame
		return base64.b64decode(frame["png"]) if frame and frame.get("png") else None

	def wait_frame(self, after=None, timeout=30):
		"""Waits for a frame newer than generation `after` (default: the newest now) and returns it, or None on timeout."""
		with self._cond:
			if after is None:
				after = self._frame["gen"] if self._frame else 0
			self._cond.wait_for(lambda: self._closed or (self._frame is not None and self._frame["gen"] > after), timeout)
			frame = self._frame
		return frame if frame is not None and frame["gen"] > after else None

	def wait(self, timeout=None):
		"""Blocks until the viewer is closed, `timeout` seconds pass, or Ctrl+C (which closes it)."""
		deadline = None if timeout is None else time.monotonic() + timeout
		try:
			while not self._closed and (deadline is None or time.monotonic() < deadline):
				with self._cond:
					self._cond.wait(0.25)
		except KeyboardInterrupt:
			self.close()

	def look_at(self, eye, target):
		"""Moves the view (the controls' eye and target) and draws it."""
		with self._cond:
			if self.controls is None:
				self.controls = OrbitControls(eye=eye, target=target, height=self.height)
				self._home = (Vector3(*eye), Vector3(*target))
			else:
				self.controls.set(eye, target)
		self._touch()

	def redraw(self):
		"""Draws a new frame now (the scene's changes are noticed by themselves)."""
		self._touch()

	def close(self):
		"""Stops drawing, closes the page's connections and the server."""
		with self._cond:
			if self._closed:
				return
			self._closed = True
			self._cond.notify_all()
		self._server.shutdown()
		self._server.server_close()
		if self in self.scene._viewers:
			self.scene._viewers.remove(self)
		if threading.current_thread() is not self._thread:
			self._thread.join(10)

	# -- drawing

	def _touch(self):
		with self._cond:
			self._dirty = True
			self._cond.notify_all()

	def _settle(self):
		"""While the program is still queueing writes, waits for a 30 ms pause (at most 0.2 s), so a loop building many
		instances goes out in one batch rather than a frame's worth at a time."""
		deadline = time.monotonic() + 0.2
		while self.scene._queue and not self._closed:
			now = time.monotonic()
			quiet = now - self.scene._last_write
			if quiet >= 0.03 or now >= deadline:
				return
			time.sleep(min(0.03 - quiet, deadline - now))

	def _aim(self):
		"""Controls looking as the CurrentCamera looks (or the default orbit, which frames the scene), aimed at what is under
		the frame's centre."""
		scene = self.scene
		reply = scene._call({"op": "render", "view": {"width": self.width, "height": self.height}, "stream": self.stream, "out": {"none": True}}, quiet_writes=True)
		camera = reply["camera"]
		hit = scene._call({"op": "pick", "points": [[self.width // 2, self.height // 2]], "stream": self.stream}, quiet_writes=True)["hits"][0]
		controls = OrbitControls.from_cframe(camera["components"], camera.get("fov", 70), hit["distance"] if hit else None, height=self.height)
		with self._cond:
			if self.controls is None:
				self.controls = controls
				self._home = (Vector3(*controls.eye), Vector3(*controls.target))

	def _run(self):
		while True:
			with self._cond:
				while not self._dirty and not self._closed:
					self._cond.wait()
				if self._closed:
					return
				self._dirty = False
			self._settle()
			started = time.perf_counter()
			try:
				if self.controls is None:
					self._aim()
				with self._cond:
					width, height = self.width, self.height
					self.controls.height = height
					gliding = self.controls.update() if self.controls.enable_damping else False
					camera = self.controls.camera()
				request = {"op": "render", "view": {"width": width, "height": height}, "camera": camera, "stream": self.stream, "out": {"base64": True}}
				reply = self.scene._call(request, quiet_writes=True)
			except Exception as error:  # a frame that fails is shown on the page; the viewer goes on
				self.error = str(error) if isinstance(error, RObjectError) else f"{type(error).__name__}: {error}"
				self._publish(None, None, None, None)
				if self.scene._closed:
					return
				time.sleep(0.25)
				continue
			ms = (time.perf_counter() - started) * 1000
			self.error = None
			self._publish(reply, camera, ms, (width, height))
			if gliding or (self.controls.enable_damping and self.controls.moving):
				self._touch()
			if self.max_fps:
				left = 1.0 / self.max_fps - (time.perf_counter() - started)
				if left > 0:
					time.sleep(left)

	def _publish(self, reply, camera, ms, size):
		now = time.monotonic()
		with self._cond:
			previous = self._frame or {}
			if reply is None:
				# an error: the last picture stays, the page shows the error
				blank = {"png": None, "ms": None, "r_object_ms": None, "fps": 0.0, "width": self.width, "height": self.height, "time": None, "camera": None}
				frame = dict(blank, **previous)
				frame.update(gen=previous.get("gen", 0) + 1, error=self.error)
			else:
				self.frames += 1
				self._times.append(now)
				recent = [moment for moment in self._times if now - moment <= 1.0]
				span = recent[-1] - recent[0] if len(recent) > 1 else 0
				r_object_ms = ((reply.get("stats") or {}).get("ms") or {}).get("total")
				frame = {"gen": previous.get("gen", 0) + 1, "png": reply.get("data"), "ms": round(ms, 2), "r_object_ms": r_object_ms, "fps": round((len(recent) - 1) / span, 1) if span > 0 else 0.0, "width": size[0], "height": size[1], "time": reply.get("time"), "camera": camera, "error": None}
			self._frame = frame
			self._cond.notify_all()

	# -- the page's requests

	def _events(self, handler):
		handler.send_response(200)
		handler.send_header("Content-Type", "text/event-stream")
		handler.send_header("Cache-Control", "no-store")
		handler.end_headers()
		last = None
		while True:
			with self._cond:
				self._cond.wait_for(lambda: self._closed or (self._frame is not None and self._frame["gen"] != last), 15)
				if self._closed:
					return
				frame = self._frame
			if frame is None or frame["gen"] == last:
				handler.wfile.write(b": ping\n\n")
			else:
				handler.wfile.write(b"data: " + json.dumps(frame).encode("utf-8") + b"\n\n")
				last = frame["gen"]
			handler.wfile.flush()

	def _input(self, events):
		with self._cond:
			controls = self.controls
			for event in events[:64]:
				if not isinstance(event, dict):
					continue
				kind = event.get("type")
				if kind == "resize":
					if self._follow:
						self.width = int(_number(event.get("width"), 16, 4096)) or self.width
						self.height = int(_number(event.get("height"), 16, 4096)) or self.height
						if controls is not None:
							controls.height = self.height
				elif controls is None:
					continue
				elif kind == "rotate":
					controls.drag(_number(event.get("dx")), _number(event.get("dy")))
				elif kind == "pan":
					controls.pan(_number(event.get("dx")), _number(event.get("dy")))
				elif kind == "zoom":
					factor = _number(event.get("factor"), 1e-3, 1e3)
					if factor > 0:
						controls.zoom(factor)
				elif kind == "reset" and self._home:
					controls.set(*self._home)
			self._dirty = True
			self._cond.notify_all()
			return controls.camera() if controls is not None else None

	def _pick(self, x, y):
		if self.frame is None or self.frames == 0:
			return {"hit": None, "error": "no frame yet"}
		try:
			reply = self.scene._call({"op": "pick", "points": [[int(x), int(y)]], "stream": self.stream}, quiet_writes=True)
		except RObjectError as error:
			return {"hit": None, "error": str(error)}
		return {"hit": reply["hits"][0], "x": int(x), "y": int(y)}


# the viewer's page: self-contained (no CDN), the same in the Node client (r-object-scene.mjs)
_VIEWER_PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>r-object scene</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
html,body{margin:0;height:100%;overflow:hidden;background:#1d1f21;color:#e8e8e8;font:12px/1.45 system-ui,sans-serif}
#frame{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;cursor:grab;touch-action:none;user-select:none;-webkit-user-drag:none}
#frame.dragging{cursor:grabbing}
.box{position:absolute;padding:4px 8px;border-radius:4px;background:rgba(0,0,0,.55);white-space:pre;pointer-events:none}
#stats{top:8px;left:8px;font-variant-numeric:tabular-nums}
#pick{left:8px;bottom:8px;display:none}
#help{right:8px;bottom:8px;opacity:.75}
.error{color:#ff8a80}
</style></head><body>
<img id="frame" alt="" draggable="false">
<div id="stats" class="box">waiting for the first frame</div>
<div id="pick" class="box"></div>
<div id="help" class="box">drag: orbit · right/shift-drag: pan · wheel: zoom · double-click: pick · R: reset</div>
<script>
"use strict";
const img = document.getElementById("frame"), statsBox = document.getElementById("stats"), pickBox = document.getElementById("pick");
let meta = null, lastAt = 0;
function show() {
	if (!meta) return;
	const idle = performance.now() - lastAt > 1000;
	const rObject = meta.r_object_ms != null ? " (r-object " + meta.r_object_ms.toFixed(1) + " ms)" : "";
	let text = meta.width + " \u00d7 " + meta.height + "  frame " + (meta.ms != null ? meta.ms.toFixed(1) : "-") + " ms" + rObject + "\n" + (idle ? "idle" : meta.fps.toFixed(0) + " fps");
	if (meta.time != null) text += "  t " + meta.time.toFixed(2) + " s";
	statsBox.textContent = text;
	if (meta.error) {
		const line = document.createElement("div");
		line.className = "error";
		line.textContent = meta.error;
		statsBox.appendChild(line);
	}
}
setInterval(show, 500);
const events = new EventSource("events");
events.onmessage = (event) => {
	const frame = JSON.parse(event.data);
	if (frame.png && (!meta || frame.png !== meta.png)) img.src = "data:image/png;base64," + frame.png;
	meta = frame;
	lastAt = performance.now();
	show();
};
// where the picture is drawn in the element (object-fit: contain), and its scale from render pixels to CSS pixels
function geometry() {
	const box = img.getBoundingClientRect();
	const width = (meta && meta.width) || img.naturalWidth || box.width, height = (meta && meta.height) || img.naturalHeight || box.height;
	const scale = Math.min(box.width / width, box.height / height) || 1;
	return { scale, left: box.left + (box.width - width * scale) / 2, top: box.top + (box.height - height * scale) / 2, width, height };
}
// input is gathered and sent one request at a time, so a fast drag never piles up requests
const gathered = { rotate: [0, 0], pan: [0, 0], zoom: 1, resize: null, reset: false };
let sending = false;
function send() {
	if (sending) return;
	const list = [];
	if (gathered.resize) { list.push(Object.assign({ type: "resize" }, gathered.resize)); gathered.resize = null; }
	if (gathered.reset) { list.push({ type: "reset" }); gathered.reset = false; }
	for (const kind of ["rotate", "pan"]) {
		const [dx, dy] = gathered[kind];
		if (dx || dy) list.push({ type: kind, dx, dy });
		gathered[kind] = [0, 0];
	}
	if (gathered.zoom !== 1) { list.push({ type: "zoom", factor: gathered.zoom }); gathered.zoom = 1; }
	if (!list.length) return;
	sending = true;
	fetch("input", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ events: list }) }).catch(() => {}).finally(() => { sending = false; send(); });
}
let drag = null;
img.addEventListener("pointerdown", (event) => {
	const pan = event.button === 1 || event.button === 2 || event.shiftKey || event.ctrlKey || event.metaKey;
	drag = { kind: pan ? "pan" : "rotate", x: event.clientX, y: event.clientY };
	img.setPointerCapture(event.pointerId);
	img.classList.add("dragging");
	event.preventDefault();
});
img.addEventListener("pointermove", (event) => {
	if (!drag) return;
	const { scale } = geometry();
	gathered[drag.kind][0] += (event.clientX - drag.x) / scale;
	gathered[drag.kind][1] += (event.clientY - drag.y) / scale;
	drag.x = event.clientX;
	drag.y = event.clientY;
	send();
});
function release() { drag = null; img.classList.remove("dragging"); }
img.addEventListener("pointerup", release);
img.addEventListener("pointercancel", release);
img.addEventListener("contextmenu", (event) => event.preventDefault());
img.addEventListener("wheel", (event) => {
	event.preventDefault();
	const lines = event.deltaMode === 1 ? 33 : event.deltaMode === 2 ? 400 : 1;
	// up (deltaY < 0) comes closer: a factor over 1
	gathered.zoom *= Math.pow(0.95, (event.deltaY * lines) / 100);
	send();
}, { passive: false });
img.addEventListener("dblclick", (event) => {
	const g = geometry();
	const x = Math.floor((event.clientX - g.left) / g.scale), y = Math.floor((event.clientY - g.top) / g.scale);
	if (x < 0 || y < 0 || x >= g.width || y >= g.height) return;
	fetch("pick", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ x, y }) }).then((reply) => reply.json()).then((reply) => {
		const hit = reply.hit;
		pickBox.style.display = "block";
		pickBox.textContent = reply.error ? reply.error : hit ? hit.name + "  " + hit["class"] + "  ref " + hit.ref + "\n" + (hit.path || "") + (hit.distance != null ? "\n" + hit.distance.toFixed(2) + " studs away" : "") : "sky (" + x + ", " + y + ")";
	}).catch(() => {});
});
window.addEventListener("keydown", (event) => { if (event.key === "r" || event.key === "R") { gathered.reset = true; send(); } });
let resizeTimer = 0;
function resized() {
	gathered.resize = { width: Math.round(window.innerWidth), height: Math.round(window.innerHeight) };
	send();
}
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(resized, 150); });
resized();
</script>
</body></html>
"""
