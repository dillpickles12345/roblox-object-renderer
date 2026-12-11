"""A live view of a small animated scene in the browser: a bouncing ball, a spinning block and a pulsing light moved by
tweens as the scene's clock is stepped in real time, and a row of crates the program builds one by one.
Drag to orbit, right- or shift-drag to pan, wheel to zoom, double-click a part to pick it.

	python -I clients/python/examples/live_view.py [--seconds N] [--port P] [--no-browser]

Runs until Ctrl+C (or for N seconds). Offline: nothing is downloaded.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from r_object_scene import Color3, Enum, Instance, Scene, TweenInfo, Vector3

STEP = 1 / 30


def build(game):
	Instance.new("Part", game.Workspace, Name="Floor", Anchored=True, Size=Vector3.new(40, 1, 40), Position=Vector3.new(0, -0.5, 0), Color=Color3.fromRGB(110, 120, 110), Material=Enum.Material.SmoothPlastic)
	ball = Instance.new("Part", game.Workspace, Name="Ball", Shape=Enum.PartType.Ball, Size=Vector3.new(2, 2, 2), Position=Vector3.new(-5, 1, 0), Color=Color3.fromRGB(230, 60, 50), Material=Enum.Material.SmoothPlastic)
	block = Instance.new("Part", game.Workspace, Name="Spinner", Size=Vector3.new(3, 3, 3), Position=Vector3.new(0, 2.5, 0), Color=Color3.fromHex("#3d7bd9"))
	lamp = Instance.new("Part", game.Workspace, Name="Lamp", Shape=Enum.PartType.Ball, Size=Vector3.new(1.5, 1.5, 1.5), Position=Vector3.new(5, 1.5, 0), Color=Color3.fromRGB(255, 200, 60), Material=Enum.Material.Neon)
	game.Lighting.ClockTime = 14
	game.camera.lookAt(Vector3.new(0, 8, 18), Vector3.new(0, 2, 0))
	# the bounce (up Quad Out, back down the same curve, for ever), the spin, the lamp's pulse
	game.tween(ball, TweenInfo.new(0.6, Enum.EasingStyle.Quad, Enum.EasingDirection.Out, -1, True), {"Position": Vector3.new(-5, 7, 0)}).Play()
	game.tween(block, TweenInfo.new(4, Enum.EasingStyle.Linear, Enum.EasingDirection.InOut, -1), {"Orientation": Vector3.new(0, 360, 0)}).Play()
	game.tween(lamp, TweenInfo.new(1.2, Enum.EasingStyle.Sine, Enum.EasingDirection.InOut, -1, True), {"Color": Color3.fromRGB(255, 80, 200), "Size": Vector3.new(2.5, 2.5, 2.5)}).Play()


def main():
	parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	parser.add_argument("--seconds", type=float, default=None, help="stop after this many seconds (default: run until Ctrl+C)")
	parser.add_argument("--port", type=int, default=0, help="the viewer's port (default: a free one)")
	parser.add_argument("--no-browser", action="store_true", help="do not open the browser; print the URL only")
	args = parser.parse_args()

	with Scene.open(offline=True) as game:
		build(game)
		viewer = game.view(port=args.port, open_browser=not args.no_browser)
		print(f"live view: {viewer.url}  (Ctrl+C to stop)", flush=True)
		started = time.monotonic()
		crates = []
		next_crate = started + 1.5
		try:
			while args.seconds is None or time.monotonic() - started < args.seconds:
				tick = time.monotonic()
				game.step(STEP)
				# every 1.5 seconds a crate is added with a plain create (up to 8, then the row is cleared)
				if tick >= next_crate:
					next_crate = tick + 1.5
					if len(crates) < 8:
						crates.append(Instance.new("Part", game.Workspace, Name=f"Crate{len(crates) + 1}", Size=Vector3.new(1.5, 1.5, 1.5), Position=Vector3.new(-7 + 2 * len(crates), 0.75, 6), Color=Color3.fromRGB(170, 120, 70), Material=Enum.Material.Wood))
					else:
						for crate in crates:
							crate.Destroy()
						crates.clear()
				time.sleep(max(0.0, STEP - (time.monotonic() - tick)))
		except KeyboardInterrupt:
			pass
		frame = viewer.frame or {}
		print(f"{viewer.frames} frames drawn; last {frame.get('ms')} ms ({frame.get('fps')} fps)")


if __name__ == "__main__":
	main()
