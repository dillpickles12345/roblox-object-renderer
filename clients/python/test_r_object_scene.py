"""Tests for r_object_scene: the wire form against a fake r-object, then (when an r-object binary is found) a scene drawn for real.

	python -I clients/python/test_r_object_scene.py
"""

import base64
import json
import math
import os
import queue
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import r_object_scene
from r_object_scene import CFrame, Color3, Enum, Instance, OrbitControls, RObjectError, Scene, TweenInfo, Vector3


class FakeRObject:
	"""A transport that records requests and answers them from `answer(request) -> fields | RObjectError | Raw | None`
	(None: no reply)."""

	def __init__(self, answer=None):
		self.sent = []
		self.replies = queue.Queue()
		self.answer = answer or (lambda request: {})

	def send(self, line):
		request = json.loads(line)
		self.sent.append(request)
		fields = self.answer(request)
		if fields is None:
			return
		if isinstance(fields, Raw):
			self.replies.put(json.dumps(fields.reply))
			return
		if isinstance(fields, RObjectError):
			reply = {"id": request["id"], "ok": False, "error": {"code": fields.code, "message": fields.message, "hint": fields.hint, "index": fields.index}}
		else:
			reply = dict(fields, id=request["id"], ok=True)
		self.replies.put(json.dumps(reply))

	def lines(self):
		while True:
			line = self.replies.get()
			if line is None:
				return
			yield line

	def close(self):
		self.replies.put(None)

	def ops(self):
		return [request["op"] for request in self.sent]


class Raw:
	"""A reply line sent as it is (no id added)."""

	def __init__(self, reply):
		self.reply = reply


def opened(answer=None, timeout=10):
	fake = FakeRObject(answer)
	return Scene.open(transport=fake, timeout=timeout), fake


class WireTests(unittest.TestCase):
	def test_writes_are_queued_and_sent_as_one_batch_before_the_next_read(self):
		game, fake = opened()
		part = Instance.new("Part", game.Workspace, Name="Block", Size=Vector3.new(4, 1, 2), Color=Color3.fromRGB(255, 0, 0))
		part.Position = Vector3.new(0, 5, 0)
		part.Material = Enum.Material.Neon
		self.assertEqual(fake.ops(), ["hello", "new"])
		game.render(os.path.join(tempfile.gettempdir(), "x.png"), 64, 48)
		self.assertEqual(fake.ops(), ["hello", "new", "batch", "render"])
		batch = fake.sent[2]["ops"]
		self.assertEqual(batch[0], {"op": "create", "class": "Part", "ref": part.Ref, "parent": "Workspace", "props": {"Name": "Block", "Size": {"Vector3": [4.0, 1.0, 2.0]}, "Color": {"Color3": [1.0, 0.0, 0.0]}}})
		self.assertEqual(batch[1], {"op": "set", "ref": part.Ref, "props": {"Position": {"Vector3": [0.0, 5.0, 0.0]}}})
		self.assertEqual(batch[2]["props"], {"Material": "Enum.Material.Neon"})
		self.assertEqual(fake.sent[3]["view"], {"width": 64, "height": 48})
		game.close()

	def test_values_set_or_told_read_without_a_round_trip(self):
		game, fake = opened(lambda request: {"props": {"Transparency": {"Float32": 0.25}}, "defaulted": []} if request["op"] == "get" else {})
		part = Instance.new("Part", game.Workspace, Name="P")
		self.assertEqual(part.Name, "P")
		self.assertEqual(part.Parent, game.Workspace)
		self.assertIs(game.Workspace.CurrentCamera, game.Workspace.CurrentCamera)
		self.assertEqual(game.Workspace.CurrentCamera.Ref, "Camera")
		self.assertEqual(fake.ops(), ["hello", "new"])
		self.assertEqual(part.Transparency, 0.25)
		self.assertEqual(fake.ops(), ["hello", "new", "batch", "get"])
		game.close()

	def test_errors_name_the_failing_write(self):
		def answer(request):
			if request["op"] == "batch":
				return RObjectError("unknown_property", 'Part has no property "Colour"', hint="Color", index=1)
			return {}

		game, fake = opened(answer)
		part = Instance.new("Part")
		part.Colour = Color3.new(1, 0, 0)
		with self.assertRaises(RObjectError) as caught:
			game.flush()
		self.assertEqual((caught.exception.code, caught.exception.hint, caught.exception.index), ("unknown_property", "Color", 1))
		self.assertIn("did you mean 'Color'", str(caught.exception))
		game.close()

	def test_nan_and_infinity_are_refused_before_anything_is_sent(self):
		game, fake = opened()
		part = Instance.new("Part", game.Workspace)
		with self.assertRaises(RObjectError) as caught:
			part.Position = Vector3.new(float("nan"), 0, 0)
		self.assertEqual((caught.exception.code, caught.exception.ref, caught.exception.property), ("bad_value", part.Ref, "Position"))
		self.assertNotIn("Position", part._props)
		with self.assertRaises(RObjectError) as caught:
			Instance.new("Part", game.Workspace, Size=Vector3.new(1, float("inf"), 1))
		self.assertEqual(caught.exception.code, "bad_value")
		with self.assertRaises(RObjectError):
			game.render(None, 64, 48, fov=float("nan"))
		# only the good create went out
		game.flush()
		self.assertEqual(fake.ops(), ["hello", "new", "batch"])
		self.assertEqual([op["op"] for op in fake.sent[2]["ops"]], ["create"])
		game.close()

	def test_a_reply_without_an_id_fails_the_oldest_call(self):
		def answer(request):
			if request["op"] == "get":
				return Raw({"id": None, "ok": False, "error": {"code": "bad_request", "message": "a request is one JSON object a line"}})
			if request["op"] == "find":
				return Raw({"error": "this worker has no find command"})
			return {}

		game, _ = opened(answer)
		part = Instance.new("Part")
		with self.assertRaises(RObjectError) as caught:
			part.get("Transparency")
		self.assertEqual(caught.exception.code, "bad_request")
		self.assertIn("no id", str(caught.exception))
		with self.assertRaises(RObjectError) as caught:
			game.find("Workspace.Part")
		self.assertIn("no find command", str(caught.exception))
		# a reply under an id no request has
		with self.assertRaises(RObjectError) as caught:
			game._transport.answer = lambda request: Raw({"id": 999, "ok": True})
			game.stats()
		self.assertIn("999", str(caught.exception))
		game.close()

	def test_a_call_gives_up_after_its_timeout_and_its_late_reply_is_dropped(self):
		held = []

		def answer(request):
			if request["op"] == "get":
				held.append(request)
				return None
			return {"value": request["op"]}

		game, fake = opened(answer, timeout=0.2)
		part = Instance.new("Part")
		with self.assertRaises(RObjectError) as caught:
			part.get("Transparency")
		self.assertEqual(caught.exception.code, "timeout")
		# the late reply comes, then the next call's own: each goes where it belongs
		fake.replies.put(json.dumps({"id": held[0]["id"], "ok": True, "props": {}, "defaulted": []}))
		self.assertEqual(game.stats()["value"], "stats")
		game.close()

	def test_enums_describe_get_all_and_look_at(self):
		def answer(request):
			if request["op"] == "get" and request.get("all"):
				return {"props": {"Shape": {"Enum": 0, "name": "Ball"}, "CastShadow": {"Bool": True}}, "defaulted": ["CastShadow"]}
			if request["op"] == "get":
				return {"props": {"Shape": {"Enum": 0, "name": "Ball"}}, "defaulted": []}
			if request["op"] in ("find", "load"):
				return {"refs": ["#3"], "items": [{"ref": "#3", "name": "Floor", "class": "Part"}]}
			return {}

		game, fake = opened(answer)
		part = Instance.new("Part")
		shape = part.get("Shape")
		self.assertEqual((shape, shape.Name, shape.Value), (0, "Ball", 0))
		self.assertEqual(shape, Enum.PartType.Ball)
		self.assertEqual(Enum.PartType.Ball, shape)
		self.assertNotEqual(shape, Enum.PartType.Block)
		# set back as it came
		part.Shape = shape
		every = part.get(all=True)
		self.assertEqual(every["CastShadow"], True)
		self.assertEqual(fake.sent[-1], {"op": "get", "ref": part.Ref, "all": True, "id": fake.sent[-1]["id"]})
		self.assertEqual(fake.sent[-2]["ops"][-1]["props"], {"Shape": {"Enum": 0}})
		game.describe("Part", brief=True)
		self.assertEqual(fake.sent[-1]["brief"], True)
		# found instances know their name and class without another round trip
		floor = game.find("Workspace.Floor")
		self.assertEqual((floor.Name, floor.ClassName, floor.Ref), ("Floor", "Part", "#3"))
		count = len(fake.sent)
		game.camera.lookAt(Vector3.new(8, 6, 10), [0, 1, 0])
		game.render(None, 8, 8, camera={"eye": Vector3.new(1, 2, 3), "target": [0, 0, 0]})
		self.assertEqual(fake.sent[count]["ops"], [{"op": "set", "ref": "Camera", "props": {"CFrame": {"lookAt": {"eye": [8.0, 6.0, 10.0], "target": [0.0, 1.0, 0.0]}}}}])
		self.assertEqual(fake.sent[count + 1]["camera"], {"eye": [1.0, 2.0, 3.0], "target": [0, 0, 0]})
		game.close()

	def test_refs_decode_to_the_same_instance(self):
		game, _ = opened(lambda request: {"props": {"Parent": {"Ref": "Workspace"}}, "defaulted": []} if request["op"] == "get" else {})
		part = Instance.new("Part")
		self.assertIs(part.get("Parent"), game.Workspace)
		game.close()


	def test_images_in_memory_recordings_and_steps_on_the_wire(self):
		def answer(request):
			if request["op"] == "render":
				return {"data": base64.b64encode(b"image bytes").decode(), "format": request["out"].get("format", "png"), "width": 4, "height": 2}
			if request["op"] == "record_start":
				return {"file": request["out"], "fps": request["fps"], "width": 64, "height": 48, "encoder": "libx264"}
			if request["op"] == "record_frame":
				return {"recording": {"file": "clip.mp4", "frames": 1}}
			if request["op"] == "record_stop":
				return {"file": "clip.mp4", "frames": 1, "duration": 0.1}
			if request["op"] == "step":
				return {"time": request.get("time", request.get("dt"))}
			return {}

		game, fake = opened(answer)
		png = game.render(None, 4, 2, as_bytes=True)
		self.assertEqual((fake.sent[-1]["out"], png["bytes"], png["png"]), ({"base64": True}, b"image bytes", b"image bytes"))
		self.assertNotIn("data", png)
		rgba = game.render(None, 4, 2, as_bytes=True, format="rgba")
		self.assertEqual((fake.sent[-1]["out"], rgba["bytes"]), ({"base64": True, "format": "rgba"}, b"image bytes"))
		self.assertNotIn("png", rgba)
		with game.record("clip.mp4", fps=10, width=64, height=48, camera={"eye": Vector3.new(1, 2, 3), "target": [0, 0, 0]}) as clip:
			self.assertEqual(clip.frame()["recording"]["frames"], 1)
		self.assertEqual(fake.ops()[-3:], ["record_start", "record_frame", "record_stop"])
		start = fake.sent[-3]
		self.assertEqual((start["out"], start["fps"], start["view"], start["camera"]), (os.path.abspath("clip.mp4"), 10, {"width": 64, "height": 48}, {"eye": [1.0, 2.0, 3.0], "target": [0, 0, 0]}))
		self.assertEqual((clip.result["frames"], clip.stop()["duration"]), (1, 0.1))
		self.assertEqual(fake.ops()[-1], "record_stop", "stopping again sends nothing")
		self.assertEqual(game.step(0.5), 0.5)
		self.assertEqual(fake.sent[-1], {"op": "step", "dt": 0.5, "id": fake.sent[-1]["id"]})
		self.assertEqual(game.step(time=2), 2)
		self.assertEqual(fake.sent[-1]["time"], 2)
		game.close()


	def test_tweens_and_animations_on_the_wire(self):
		def answer(request):
			if request["op"] == "tween":
				return {"tween": "tween:1"}
			if request["op"] == "tween_cancel":
				return {"state": "Cancelled"}
			if request["op"] == "animate":
				return {"track": "track:2", "length": 1.0, "looped": True}
			if request["op"] == "animate_stop":
				return {"state": "Stopped"}
			if request["op"] == "step":
				return {"time": request.get("time", request.get("dt"))}
			if request["op"] == "get":
				return {"props": {"Position": {"Vector3": [0, 3, 0]}}, "defaulted": []}
			return {}

		game, fake = opened(answer)
		part = Instance.new("Part", game.Workspace, Position=Vector3.new(0, 1, 0))
		info = TweenInfo.new(2, Enum.EasingStyle.Sine, Enum.EasingDirection.InOut, 1, True, 0.5)
		tween = game.tween(part, info, {"Position": Vector3.new(0, 5, 0), "Transparency": 0.5})
		self.assertEqual((fake.ops(), tween.PlaybackState), (["hello", "new"], "Begin"), "made, not played")
		tween.Play()
		self.assertEqual(fake.ops()[-2:], ["batch", "tween"])
		sent = fake.sent[-1]
		self.assertEqual({key: sent[key] for key in ("ref", "time", "style", "direction", "repeat", "reverses", "delay")}, {"ref": part.Ref, "time": 2, "style": "Sine", "direction": "InOut", "repeat": 1, "reverses": True, "delay": 0.5})
		self.assertEqual(sent["props"], {"Position": {"Vector3": [0.0, 5.0, 0.0]}, "Transparency": 0.5})
		self.assertEqual(tween.PlaybackState, "Playing")
		# what the tween moves is read from r-object again, after each step too
		game.step(0.5)
		self.assertEqual(part.Position, Vector3.new(0, 3, 0))
		self.assertEqual(fake.ops()[-1], "get")
		game.step(0.5)
		part.Position
		self.assertEqual(fake.ops()[-2:], ["step", "get"])
		self.assertEqual(tween.Cancel().PlaybackState, "Cancelled")
		self.assertEqual(fake.sent[-1]["tween"], "tween:1")
		# a time alone is a TweenInfo of that time, Quad Out
		game.tween(part, 0.25, {"Transparency": 1}).play()
		self.assertEqual({key: fake.sent[-1][key] for key in ("time", "style", "direction", "repeat", "reverses", "delay")}, {"time": 0.25, "style": "Quad", "direction": "Out", "repeat": 0, "reverses": False, "delay": 0})
		# an animation: a KeyframeSequence instance or a file
		rig = Instance.new("Model", game.Workspace)
		sequence = Instance.new("KeyframeSequence", rig)
		track = rig.animate(sequence, looped=True, speed=2)
		self.assertEqual({key: fake.sent[-1][key] for key in ("op", "ref", "animation", "looped", "speed")}, {"op": "animate", "ref": rig.Ref, "animation": sequence.Ref, "looped": True, "speed": 2})
		self.assertNotIn("weight", fake.sent[-1])
		self.assertEqual((track.Length, track.Looped, track.IsPlaying), (1.0, True, True))
		self.assertFalse(track.Stop(fade=0).IsPlaying)
		self.assertEqual(fake.sent[-1], {"op": "animate_stop", "track": "track:2", "fade": 0, "id": fake.sent[-1]["id"]})
		rig.animate("wave.rbxm")
		self.assertEqual(fake.sent[-1]["animation"], os.path.abspath("wave.rbxm"))
		game.close()


class ValueTests(unittest.TestCase):
	def close(self, a, b):
		for x, y in zip(a, b):
			self.assertAlmostEqual(x, y, places=6)

	def test_look_at_points_the_look_vector_at_the_target(self):
		frame = CFrame.lookAt(Vector3.new(8, 6, 10), Vector3.new(0, 1, 0))
		look = (Vector3.new(0, 1, 0) - Vector3.new(8, 6, 10)).Unit
		self.close(frame.LookVector, look)
		self.assertAlmostEqual(frame.RightVector.Y, 0.0)
		self.assertAlmostEqual(frame.UpVector.Dot(look), 0.0)

	def test_angles_compose_x_then_y_then_z(self):
		turn = CFrame.Angles(0, math.pi / 2, 0)
		self.close(turn * Vector3.new(1, 0, 0), (0, 0, -1))
		both = CFrame.Angles(math.pi / 2, math.pi / 2, 0)
		self.close(both.GetComponents(), (CFrame.Angles(math.pi / 2, 0, 0) * CFrame.Angles(0, math.pi / 2, 0)).GetComponents())
		self.close((turn * turn.Inverse()).GetComponents(), CFrame().GetComponents())

	def test_json_forms(self):
		self.assertEqual(CFrame.new(1, 2, 3)._json(), {"CFrame": {"position": [1.0, 2.0, 3.0], "orientation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}})
		self.assertEqual(Color3.fromHex("#ff8000").ToHex(), "ff8000")
		self.assertEqual(r_object_scene.decode({"Color3uint8": [255, 0, 0]}, None), Color3.new(1, 0, 0))
		self.assertEqual(r_object_scene.decode({"CFrame": CFrame.new(1, 2, 3)._json()["CFrame"]}, None), CFrame.new(1, 2, 3))


class OrbitControlsTests(unittest.TestCase):
	def close(self, a, b, places=6):
		for x, y in zip(a, b):
			self.assertAlmostEqual(x, y, places=places)

	def test_rotating_moves_the_eye_round_the_target(self):
		controls = OrbitControls(eye=(0, 0, 10), target=(0, 0, 0))
		# a quarter turn as a drag to the right: the eye goes from +Z to -X (three.js: azimuth - angle)
		self.assertTrue(controls.rotate(math.pi / 2, 0))
		self.close(controls.eye, (-10, 0, 0))
		self.assertAlmostEqual(math.degrees(controls.azimuth), -90)
		# 45 degrees as a drag down: the eye rises, the distance kept
		controls = OrbitControls(eye=(0, 1, 10), target=(0, 1, 0))
		controls.rotate(0, math.pi / 4)
		self.close(controls.eye, (0, 1 + 10 / math.sqrt(2), 10 / math.sqrt(2)))
		self.assertAlmostEqual(controls.distance, 10)
		# a drag the viewport's height long is a full turn
		controls = OrbitControls(eye=(3, 4, 5), height=480)
		controls.drag(480, 0)
		self.close(controls.eye, (3, 4, 5))

	def test_limits(self):
		controls = OrbitControls(eye=(0, 0, 10), max_polar_angle=math.pi / 2, min_distance=2, max_distance=20)
		controls.rotate(0, -math.pi)  # dragged far up: stops level with the target
		self.assertAlmostEqual(controls.polar, math.pi / 2)
		controls.rotate(0, math.pi)  # dragged far down: straight above, never over the top
		self.assertAlmostEqual(controls.polar, OrbitControls.EPS)
		controls.zoom(100)
		self.assertAlmostEqual(controls.distance, 2)
		controls.zoom(0.01)
		self.assertAlmostEqual(controls.distance, 20)
		controls = OrbitControls(eye=(0, 0, 10), min_azimuth_angle=-math.pi / 4, max_azimuth_angle=math.pi / 4)
		controls.rotate(math.pi, 0)
		self.assertAlmostEqual(controls.azimuth, -math.pi / 4)

	def test_zoom_and_pan(self):
		controls = OrbitControls(eye=(0, 0, 10), target=(0, 0, 0), fov=90, height=100)
		controls.zoom(2)
		self.close(controls.eye, (0, 0, 5))
		# fov 90 at distance 5: the viewport is 10 studs tall, 0.1 a pixel; a drag right slides the view left
		controls.pan(10, 0)
		self.close(controls.target, (-1, 0, 0))
		self.close(controls.eye, (-1, 0, 5))
		controls.pan(0, 10)  # a drag down moves the target up
		self.close(controls.target, (-1, 1, 0))
		self.assertEqual(controls.camera(), {"mode": "lookAt", "eye": list(controls.eye), "target": list(controls.target), "fov": 90.0})

	def test_damping_glides_to_the_same_place(self):
		controls = OrbitControls(eye=(0, 0, 10), enable_damping=True, damping_factor=0.25)
		self.assertFalse(controls.rotate(math.pi / 2, 0))  # only gathered
		self.close(controls.eye, (0, 0, 10))
		steps = 0
		# once a frame while movement is left (update() says whether the camera moved more than a hair)
		while controls.moving:
			controls.update()
			steps += 1
			self.assertLess(steps, 500)
		self.assertGreater(steps, 5)
		self.close(controls.eye, (-10, 0, 0), places=4)
		self.assertFalse(controls.update())

	def test_from_a_camera_cframe(self):
		frame = CFrame.lookAt(Vector3.new(8, 6, 10), Vector3.new(0, 1, 0))
		controls = OrbitControls.from_cframe(frame.GetComponents(), 50, distance=(Vector3.new(8, 6, 10) - Vector3.new(0, 1, 0)).Magnitude)
		self.close(controls.eye, (8, 6, 10))
		self.close(controls.target, (0, 1, 0))
		self.assertEqual(controls.fov, 50)
		# no distance: where the view meets the ground
		self.close(OrbitControls.from_cframe(CFrame.lookAt(Vector3.new(0, 10, 10), Vector3.new(0, 0, 0)).GetComponents()).target, (0, 0, 0))


def http(url, body=None, host=None):
	"""A GET (or a POST of `body` as JSON) to the viewer: (status, bytes)."""
	request = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
	if host:
		request.add_header("Host", host)
	try:
		with urllib.request.urlopen(request, timeout=20) as reply:
			return reply.status, reply.read()
	except urllib.error.HTTPError as error:
		return error.code, error.read()


class ViewerTests(unittest.TestCase):
	"""The live viewer against a fake r-object: frames on input and on changes, pick, the page and its events."""

	def answer(self, request):
		if request["op"] == "render":
			self.renders.append(request)
			eye, target = (request["camera"]["eye"], request["camera"]["target"]) if "camera" in request else ([0, 5, 10], [0, 0, 0])
			return {"data": base64.b64encode(json.dumps(request.get("camera")).encode()).decode(), "format": "png", "width": request["view"]["width"], "height": request["view"]["height"], "camera": {"mode": "cFrame", "components": list(CFrame.lookAt(Vector3.new(*eye), Vector3.new(*target)).GetComponents()), "fov": 70}, "stats": {"ms": {"total": 1.5}}}
		if request["op"] == "pick":
			return {"hits": [{"ref": "i1", "name": "Ball", "class": "Part", "path": "Workspace.Ball", "position": [0, 0, 0], "distance": math.sqrt(125)}]}
		if request["op"] == "batch" and self.fail_batch:
			return RObjectError("unknown_property", 'Part has no property "Colour"', hint="Color", index=0)
		return {}

	def setUp(self):
		self.renders = []
		self.fail_batch = False
		self.game, self.fake = opened(self.answer)
		self.viewer = self.game.view(open_browser=False, width=64, height=48)
		self.first = self.viewer.wait_frame(0)

	def tearDown(self):
		self.game.close()

	def test_the_first_frame_is_aimed_at_what_the_current_camera_looks_at(self):
		self.assertIsNotNone(self.first)
		# aimed: a frame without a camera (the CurrentCamera's view), a pick at its centre for the target's distance
		self.assertNotIn("camera", self.renders[0])
		self.assertEqual(self.renders[0]["out"], {"none": True})
		self.assertEqual(self.renders[1]["stream"], self.viewer.stream)
		self.close(self.viewer.controls.eye, (0, 5, 10))
		self.close(self.viewer.controls.target, (0, 0, 0))
		self.assertEqual((self.first["width"], self.first["height"], self.first["r_object_ms"]), (64, 48, 1.5))

	def close(self, a, b):
		for x, y in zip(a, b):
			self.assertAlmostEqual(x, y, places=4)

	def test_a_drag_turns_the_camera_and_draws_a_frame(self):
		status, body = http(self.viewer.url + "input", {"events": [{"type": "rotate", "dx": 12, "dy": 0}, {"type": "zoom", "factor": 2}]})
		self.assertEqual(status, 200)
		frame = self.viewer.wait_frame(self.first["gen"])
		self.assertNotEqual(frame["camera"]["eye"], self.first["camera"]["eye"])
		self.assertAlmostEqual(self.viewer.controls.distance, math.sqrt(125) / 2, places=4)
		self.assertEqual(json.loads(body)["camera"], frame["camera"])
		# the frame's PNG is r-object's (the fake's: its camera)
		self.assertEqual(json.loads(self.viewer.png()), frame["camera"])
		status, _ = http(self.viewer.url + "input", {"events": [{"type": "reset"}]})
		self.close(self.viewer.wait_frame(frame["gen"])["camera"]["eye"], (0, 5, 10))

	def test_a_change_in_the_scene_draws_a_frame_with_the_writes_sent_first(self):
		ball = Instance.new("Part", self.game.Workspace, Name="Ball")
		frame = self.viewer.wait_frame(self.first["gen"])
		self.assertIsNotNone(frame)
		ops = self.fake.ops()
		self.assertEqual(ops[-2:], ["batch", "render"])
		ball.Position = Vector3.new(1, 2, 3)
		self.assertIsNotNone(self.viewer.wait_frame(frame["gen"]))
		self.assertEqual(self.fake.sent[-2]["ops"][0]["props"], {"Position": {"Vector3": [1.0, 2.0, 3.0]}})
		# a read changes nothing: no frame after it
		count = self.viewer.frames
		self.game.stats()
		self.assertIsNone(self.viewer.wait_frame(timeout=0.3))
		self.assertEqual(self.viewer.frames, count)

	def test_a_write_that_fails_in_a_frame_is_raised_at_the_next_call(self):
		self.fail_batch = True
		self.game.Workspace.Colour = Color3.new(1, 0, 0)
		self.assertIsNotNone(self.viewer.wait_frame(self.first["gen"]))
		with self.assertRaises(RObjectError) as caught:
			self.game.stats()
		self.assertEqual(caught.exception.hint, "Color")
		self.fail_batch = False
		self.game.stats()

	def test_pick_the_page_events_and_the_host_check(self):
		status, body = http(self.viewer.url + "pick", {"x": 32, "y": 24})
		self.assertEqual(status, 200)
		self.assertEqual(json.loads(body)["hit"]["name"], "Ball")
		self.assertEqual(self.fake.sent[-1]["points"], [[32, 24]])
		self.assertEqual(self.fake.sent[-1]["stream"], self.viewer.stream)
		status, page = http(self.viewer.url)
		self.assertEqual(status, 200)
		self.assertIn(b"EventSource", page)
		self.assertNotIn(b"<script src", page)
		status, png = http(self.viewer.url + "frame.png")
		self.assertEqual((status, png), (200, self.viewer.png()))
		status, state = http(self.viewer.url + "state")
		self.assertEqual(json.loads(state)["gen"], self.viewer.frame["gen"])
		self.assertEqual(http(self.viewer.url + "state", host="evil.example:80")[0], 403)
		with urllib.request.urlopen(self.viewer.url + "events", timeout=20) as events:
			line = events.readline()
			self.assertTrue(line.startswith(b"data: "), line)
			self.assertEqual(json.loads(line[6:])["gen"], self.viewer.frame["gen"])

	def test_the_window_size_is_followed_unless_fixed(self):
		http(self.viewer.url + "input", {"events": [{"type": "resize", "width": 300, "height": 200}]})
		self.assertEqual(self.viewer.wait_frame(self.first["gen"])["width"], 64)
		follow = self.game.view(open_browser=False)
		# the generation before the input: the viewer draws on a thread of its own, so the resized frame can be out
		# before the reply to the input is read
		before = follow.wait_frame(0)["gen"]
		http(follow.url + "input", {"events": [{"type": "resize", "width": 300, "height": 200}]})
		frame = follow.wait_frame(before)
		self.assertIsNotNone(frame, "no frame after the resize")
		self.assertEqual((frame["width"], frame["height"]), (300, 200))
		self.assertEqual(follow.controls.height, 200)
		follow.close()
		self.assertNotIn(follow, self.game._viewers)


@unittest.skipUnless(r_object_scene.find_r_object() and os.path.isfile(r_object_scene.find_r_object() or ""), "no r-object binary (set R_OBJECT_BIN)")
class RObjectTests(unittest.TestCase):
	def test_a_live_view_orbits_picks_and_follows_changes(self):
		with Scene.open(offline=True) as game:
			Instance.new("Part", game.Workspace, Name="Floor", Size=Vector3.new(20, 1, 20), Position=Vector3.new(0, -0.5, 0), Color=Color3.fromRGB(90, 90, 90))
			ball = Instance.new("Part", game.Workspace, Name="Ball", Shape=Enum.PartType.Ball, Size=Vector3.new(4, 4, 4), Position=Vector3.new(0, 2, 0), Color=Color3.fromRGB(230, 60, 50))
			game.camera.lookAt(Vector3.new(0, 6, 14), Vector3.new(0, 2, 0))
			with game.view(open_browser=False, width=160, height=120) as viewer:
				first = viewer.wait_frame(0)
				self.assertIsNone(first["error"])
				self.assertEqual(base64.b64decode(first["png"])[:8], b"\x89PNG\r\n\x1a\n")
				# aimed at the ball under the centre
				self.assertAlmostEqual(viewer.controls.distance, (Vector3.new(0, 6, 14) - Vector3.new(0, 2, 0)).Magnitude - 2, delta=0.3)
				status, _ = http(viewer.url + "input", {"events": [{"type": "rotate", "dx": 40, "dy": 0}]})
				turned = viewer.wait_frame(first["gen"])
				self.assertNotEqual(turned["png"], first["png"])
				self.assertNotEqual(turned["camera"]["eye"], first["camera"]["eye"])
				status, body = http(viewer.url + "pick", {"x": 80, "y": 60})
				self.assertEqual(json.loads(body)["hit"]["name"], "Ball")
				ball.Position = Vector3.new(30, 2, 0)
				moved = viewer.wait_frame(turned["gen"])
				self.assertNotEqual(moved["png"], turned["png"])
				self.assertEqual(json.loads(http(viewer.url + "pick", {"x": 80, "y": 60})[1])["hit"]["name"], "Floor")


	def test_a_scene_draws_and_picks(self):
		with tempfile.TemporaryDirectory() as folder, Scene.open(offline=True) as game:
			Instance.new("Part", game.Workspace, Name="Floor", Size=Vector3.new(20, 1, 20), Color=Color3.fromRGB(90, 90, 90))
			ball = Instance.new("Part", game.Workspace, Name="Ball", Shape=Enum.PartType.Ball, Size=Vector3.new(4, 4, 4), Position=Vector3.new(0, 2.5, 0))
			game.camera.lookAt(Vector3.new(0, 4, 12), Vector3.new(0, 2.5, 0))
			reply = game.render(os.path.join(folder, "a.png"), 96, 72, ids=True)
			self.assertTrue(os.path.getsize(reply["file"]) > 0)
			hit = game.pick(48, 36)
			self.assertIs(hit.Instance, ball)
			self.assertEqual(hit.Instance.Name, "Ball")
			ball.Position = Vector3.new(30, 2.5, 0)
			self.assertEqual(ball.get("Position"), Vector3.new(30, 2.5, 0))
			with self.assertRaises(RObjectError) as caught:
				ball.Colour = Color3.new(1, 0, 0)
				game.flush()
			self.assertEqual(caught.exception.hint, "Color")
			saved = game.save(os.path.join(folder, "scene.rbxl"))
			self.assertGreater(saved["bytes"], 0)

	def test_a_scene_saved_as_glb_loads_back(self):
		with tempfile.TemporaryDirectory() as folder, Scene.open(offline=True) as game:
			Instance.new("Part", game.Workspace, Name="Block", Size=Vector3.new(4, 1, 2), Color=Color3.fromRGB(255, 0, 0))
			Instance.new("Part", game.Workspace, Name="Ball", Shape=Enum.PartType.Ball, Size=Vector3.new(2, 2, 2), Position=Vector3.new(3, 1, 0), Material=Enum.Material.Neon)
			path = os.path.join(folder, "scene.glb")
			saved = game.save(path, scale=1)
			self.assertEqual(saved["nodes"], 2)
			with open(path, "rb") as file:
				data = file.read()
			magic, version, length = struct.unpack_from("<4sII", data, 0)
			self.assertEqual((magic, version, length), (b"glTF", 2, len(data)))
			json_length, kind = struct.unpack_from("<II", data, 12)
			self.assertEqual(kind, 0x4E4F534A)
			document = json.loads(data[20:20 + json_length])
			self.assertEqual(sorted(node["name"] for node in document["nodes"]), ["Workspace.Ball", "Workspace.Block"])
			(model,) = game.load(path, mode="replace", scale=1)
			self.assertEqual((model.ClassName, model.Name), ("Model", "scene"))
			# drawn: its meshes are read back from the state dir
			game.camera.lookAt([0, 4, 12], [0, 0, 0])
			game.render(None, 96, 72, ids=True)
			self.assertEqual(game.pick(48, 36).Instance.Name, "Workspace.Block")
			parts = model.GetChildren()
			self.assertEqual(sorted(part.Name for part in parts), ["Workspace.Ball", "Workspace.Block"])
			block = next(part for part in parts if part.Name == "Workspace.Block")
			size = block.get("Size")
			self.assertTrue(abs(size.X - 4) < 1e-4 and abs(size.Y - 1) < 1e-4 and abs(size.Z - 2) < 1e-4, size)
			ball = next(part for part in parts if part.Name == "Workspace.Ball")
			self.assertEqual(ball.get("Material").Name, "Neon")
			with self.assertRaises(RObjectError) as caught:
				game.save(os.path.join(folder, "scene.gltf"))
			self.assertEqual(caught.exception.code, "bad_request")

	def test_names_defaults_and_a_camera_without_a_matrix(self):
		with Scene.open(offline=True) as game:
			ball = Instance.new("Part", game.Workspace, Name="Ball", Shape=Enum.PartType.Ball, Size=Vector3.new(4, 4, 4), Position=Vector3.new(0, 2.5, 0))
			shape = ball.get("Shape")
			self.assertEqual((shape.Name, shape), ("Ball", Enum.PartType.Ball))
			every = ball.get(all=True)
			self.assertEqual(every["CastShadow"], True)
			self.assertEqual(every["Material"].Name, "Plastic")
			brief = game.describe("Part", brief=True)
			self.assertLess(len(brief["props"]), len(game.describe("Part")["props"]))
			self.assertEqual(game.find("Workspace.Ball"), ball)
			game.camera.lookAt([0, 4, 12], [0, 2.5, 0])
			camera = game.render(None, 96, 72, ids=True)["camera"]
			look = game.render(None, 96, 72, camera={"eye": [0, 4, 12], "target": [0, 2.5, 0]})["camera"]
			self.assertEqual(camera["components"], look["components"])
			self.assertIs(game.pick(48, 36).Instance, ball)

	def test_images_in_memory_a_recording_and_time(self):
		with tempfile.TemporaryDirectory() as folder, Scene.open(offline=True) as game:
			Instance.new("Part", game.Workspace, Name="Floor", Size=Vector3.new(20, 1, 20), Color=Color3.fromRGB(90, 90, 90))
			ball = Instance.new("Part", game.Workspace, Name="Ball", Shape=Enum.PartType.Ball, Size=Vector3.new(4, 4, 4), Position=Vector3.new(0, 2.5, 0))
			game.camera.lookAt(Vector3.new(0, 4, 12), Vector3.new(0, 2.5, 0))
			# the image in the reply is the file's, byte for byte
			written = game.render(os.path.join(folder, "a.png"), 64, 48, exact=True)
			with open(written["file"], "rb") as file:
				self.assertEqual(game.render(None, 64, 48, exact=True, as_bytes=True)["png"], file.read())
			self.assertEqual(len(game.render(None, 64, 48, as_bytes=True, format="rgba")["bytes"]), 64 * 48 * 4)
			self.assertEqual(game.step(0.5), 0.5)
			self.assertEqual(game.render(None, 32, 24, as_bytes=True)["time"], 0.5)
			ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
			if not (ffmpeg and ffprobe):
				return
			video = os.path.join(folder, "moving.mp4")
			with game.record(video, fps=10, width=64, height=48) as clip:
				for frame in range(10):
					ball.Position = Vector3.new(-5 + frame, 2.5, 0)
					clip.frame()
			self.assertEqual((clip.result["frames"], clip.result["duration"]), (10, 1.0))
			probed = subprocess.run([ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames,width,height", "-of", "json", video], capture_output=True, text=True, check=True)
			stream = json.loads(probed.stdout)["streams"][0]
			self.assertEqual((int(stream["nb_read_frames"]), stream["width"], stream["height"]), (10, 64, 48))

	def test_a_tween_and_an_animation(self):
		with Scene.open(offline=True) as game:
			block = Instance.new("Part", game.Workspace, Name="Block", Position=Vector3.new(0, 1, 0))
			tween = game.tween(block, TweenInfo.new(1, Enum.EasingStyle.Linear), {"Transparency": 1, "Position": Vector3.new(0, 5, 0)}).Play()
			game.step(0.5)
			# played at 0, drawn a frame's step (1/60 s) in, as a Roblox client draws the frame it is played in
			self.assertAlmostEqual(block.Transparency, 0.5 + 1 / 60, places=4)
			self.assertAlmostEqual(block.Position.Y, 1 + 4 * (0.5 + 1 / 60), places=4)
			self.assertEqual(tween.Cancel().PlaybackState, "Cancelled")
			game.step(1)
			self.assertAlmostEqual(block.Transparency, 0.5 + 1 / 60, places=4)
			# a two-part rig and a two-keyframe sequence: the arm a quarter turn about Z at 1 s, half of it at 0.5 s
			rig = Instance.new("Model", game.Workspace, Name="Rig")
			root = Instance.new("Part", rig, Name="Root", Anchored=True, Position=Vector3.new(0, 5, 0))
			arm = Instance.new("Part", rig, Name="Arm", Size=Vector3.new(1, 3, 1))
			Instance.new("Motor6D", root, Part0=root, Part1=arm, C0=CFrame.new(1, 0, 0), C1=CFrame.new(0, 1.5, 0))
			controller = Instance.new("AnimationController", rig)
			wave = Instance.new("KeyframeSequence", rig, Loop=False)
			for time, pose in ((0, CFrame.new()), (1, CFrame.Angles(0, 0, math.pi / 2))):
				keyframe = Instance.new("Keyframe", wave, Time=time)
				Instance.new("Pose", Instance.new("Pose", keyframe, Name="Root"), Name="Arm", CFrame=pose, EasingStyle=Enum.PoseEasingStyle.Linear)
			track = controller.animate(wave)
			self.assertEqual((track.Length, track.Looped), (1.0, False))
			game.step(0.5)
			expected = CFrame.new(0, 5, 0) * CFrame.new(1, 0, 0) * CFrame.Angles(0, 0, math.pi / 4) * CFrame.new(0, 1.5, 0).Inverse()
			for got, want in zip(arm.CFrame.GetComponents(), expected.GetComponents()):
				self.assertAlmostEqual(got, want, places=4)
			track.Stop(fade=0)
			for got, want in zip(arm.Position, (1, 3.5, 0)):
				self.assertAlmostEqual(got, want, places=4)


if __name__ == "__main__":
	unittest.main()
