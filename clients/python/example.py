"""A small scene built in code, drawn, changed and drawn again; then picked and saved.

	python -I clients/python/example.py [OUT_DIR]

Writes example-*.png and example.rbxl to OUT_DIR (default: ./out/scene-api). Offline: nothing is downloaded.
"""

import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from r_object_scene import CFrame, Color3, Enum, Instance, Scene, Vector3


def main(out):
	os.makedirs(out, exist_ok=True)
	started = time.perf_counter()
	with Scene.open(offline=True) as game:
		opened = time.perf_counter()
		Instance.new("Part", game.Workspace, Name="Floor", Size=Vector3.new(40, 1, 40), Position=Vector3.new(0, -0.5, 0), Color=Color3.fromRGB(110, 120, 110), Material=Enum.Material.SmoothPlastic)
		tower = Instance.new("Model", game.Workspace, Name="Tower")
		for level in range(6):
			Instance.new("Part", tower, Name=f"Block{level}", Size=Vector3.new(4, 2, 4), CFrame=CFrame.new(0, 1 + 2 * level, 0) * CFrame.Angles(0, math.radians(15 * level), 0), Color=Color3.fromHex("#d9822b").Lerp(Color3.fromHex("#2b7bd9"), level / 5))
		ball = Instance.new("Part", game.Workspace, Name="Ball", Shape=Enum.PartType.Ball, Size=Vector3.new(3, 3, 3), Position=Vector3.new(6, 1.5, 2), BrickColor="Bright red", Material=Enum.Material.Neon)
		Instance.new("PointLight", ball, Range=14, Brightness=3, Color=Color3.fromRGB(255, 80, 60))
		game.Lighting.ClockTime = 17.2
		game.camera.lookAt(Vector3.new(18, 12, 22), Vector3.new(0, 5, 0))

		first = game.render(os.path.join(out, "example-first.png"), 800, 600, ids=True)
		ball.Position = Vector3.new(-6, 1.5, 4)
		second = game.render(os.path.join(out, "example-moved.png"), 800, 600, ids=True)

		hit = game.pick(400, 300)
		game.save(os.path.join(out, "example.rbxl"))
	print(f"startup {1000 * (opened - started):.0f} ms; first render {first['stats']['ms']['total']:.1f} ms; after one change {second['stats']['ms']['total']:.1f} ms")
	print(f"centre pixel: {hit.Path if hit else 'sky'}")
	print(f"wrote {first['file']}, {second['file']}")


if __name__ == "__main__":
	main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("out", "scene-api"))
