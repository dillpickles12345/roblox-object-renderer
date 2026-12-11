"""A camera circling a small scene, recorded as an MP4: each frame moves the camera and the scene's clock, so the
sparks rise while the camera turns.

	python -I clients/python/examples/orbit_video.py [OUT_DIR]

Writes orbit.mp4 (and spark.png, the sparks' texture) to OUT_DIR (default: ./out/scene-api/video). Needs ffmpeg on the
PATH (or R_OBJECT_FFMPEG). Offline: nothing is downloaded.
"""

import math
import os
import struct
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from r_object_scene import CFrame, Color3, Enum, Instance, Scene, Vector2, Vector3

FPS = 30
SECONDS = 4
WIDTH, HEIGHT = 640, 360


def write_spark(path, size=32):
	"""A soft white dot as a PNG: the sparks' own texture (the default one is Studio's)."""
	rows = b""
	for y in range(size):
		rows += b"\0"
		for x in range(size):
			d = math.hypot(x + 0.5 - size / 2, y + 0.5 - size / 2) / (size / 2)
			rows += bytes((255, 255, 255, int(255 * max(0.0, 1.0 - d) ** 1.5)))
	chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
	with open(path, "wb") as file:
		file.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def main(out):
	os.makedirs(out, exist_ok=True)
	spark = os.path.abspath(os.path.join(out, "spark.png"))
	write_spark(spark)
	started = time.perf_counter()
	with Scene.open(offline=True) as game:
		Instance.new("Part", game.Workspace, Name="Floor", Size=Vector3.new(40, 1, 40), Position=Vector3.new(0, -0.5, 0), Color=Color3.fromRGB(110, 120, 110), Material=Enum.Material.SmoothPlastic)
		tower = Instance.new("Model", game.Workspace, Name="Tower")
		for level in range(6):
			Instance.new("Part", tower, Name=f"Block{level}", Size=Vector3.new(4, 2, 4), CFrame=CFrame.new(0, 1 + 2 * level, 0) * CFrame.Angles(0, math.radians(15 * level), 0), Color=Color3.fromHex("#d9822b").Lerp(Color3.fromHex("#2b7bd9"), level / 5))
		ball = Instance.new("Part", game.Workspace, Name="Ball", Shape=Enum.PartType.Ball, Size=Vector3.new(3, 3, 3), Position=Vector3.new(6, 1.5, 2), BrickColor="Bright red", Material=Enum.Material.Neon)
		Instance.new("PointLight", ball, Range=14, Brightness=3, Color=Color3.fromRGB(255, 80, 60))
		# sparks rising off the top of the tower: they move as the clock is stepped
		top = Instance.new("Attachment", tower.FindFirstChild("Block5"), CFrame=CFrame.new(0, 1, 0))
		# sequences as [[time, value, envelope], ..] and [[time, r, g, b], ..]
		Instance.new("ParticleEmitter", top, Texture="file://" + spark.replace("\\", "/"), Rate=30, Lifetime=[1.5, 2.5], Speed=[4, 6], SpreadAngle=Vector2.new(25, 25), Color=[[0, 1, 0.8, 0.4], [1, 1, 0.35, 0.1]], Size=[[0, 0.6, 0], [1, 0.1, 0]], LightEmission=1)
		game.Lighting.ClockTime = 17.2
		target = Vector3.new(0, 5, 0)

		frames = FPS * SECONDS
		with game.record(os.path.join(out, "orbit.mp4"), fps=FPS, width=WIDTH, height=HEIGHT) as clip:
			for frame in range(frames):
				angle = 2 * math.pi * frame / frames
				game.camera.lookAt(Vector3.new(26 * math.cos(angle), 12, 26 * math.sin(angle)), target)
				game.step(1 / FPS)
				clip.frame()
	took = time.perf_counter() - started
	result = clip.result
	print(f"wrote {result['file']}: {result['frames']} frames, {result['duration']:g} s at {result['width']} x {result['height']} ({result['encoder']}) in {took:.1f} s")


if __name__ == "__main__":
	main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("out", "scene-api", "video"))
