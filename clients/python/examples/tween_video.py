"""A tweened bouncing ball and a waving two-part arm, recorded as an MP4: the ball is moved by tweens (as TweenService
moves it) and the arm by a KeyframeSequence built in code (as an AnimationTrack plays it), both as the scene's clock is
stepped each frame.

	python -I clients/python/examples/tween_video.py [OUT_DIR]

Writes tween_wave.mp4 to OUT_DIR (default: ./out/scene-api/video). Needs ffmpeg on the PATH (or R_OBJECT_FFMPEG). Offline:
nothing is downloaded.
"""

import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from r_object_scene import CFrame, Color3, Enum, Instance, Scene, TweenInfo, Vector3

FPS = 30
SECONDS = 4
WIDTH, HEIGHT = 640, 360


def arm(game):
	"""A body with a two-part arm (upper arm and forearm on Motor6Ds) and an AnimationController: the rig to wave."""
	rig = Instance.new("Model", game.Workspace, Name="Waver")
	body = Instance.new("Part", rig, Name="Body", Anchored=True, Size=Vector3.new(2, 4, 1), Position=Vector3.new(3, 2, 0), Color=Color3.fromHex("#3d7bd9"))
	upper = Instance.new("Part", rig, Name="UpperArm", Size=Vector3.new(0.8, 2.4, 0.8), Color=Color3.fromHex("#f2c08a"))
	fore = Instance.new("Part", rig, Name="Forearm", Size=Vector3.new(0.7, 2.2, 0.7), Color=Color3.fromHex("#f2c08a"))
	Instance.new("Part", rig, Name="Head", Anchored=True, Shape=Enum.PartType.Ball, Size=Vector3.new(1.6, 1.6, 1.6), Position=Vector3.new(3, 4.9, 0), Color=Color3.fromHex("#f2c08a"))
	# the shoulder at the body's top right, the arm standing up from it; the elbow at the upper arm's top
	Instance.new("Motor6D", body, Name="Shoulder", Part0=body, Part1=upper, C0=CFrame.new(1.45, 1.6, 0), C1=CFrame.new(0, -1.2, 0))
	Instance.new("Motor6D", upper, Name="Elbow", Part0=upper, Part1=fore, C0=CFrame.new(0, 1.2, 0), C1=CFrame.new(0, -1.1, 0))
	controller = Instance.new("AnimationController", rig)
	# a looped wave: the upper arm held out a little, the forearm swinging from side to side
	wave = Instance.new("KeyframeSequence", rig, Name="Wave", Loop=True)
	for time_, swing in ((0.0, 35), (0.45, -35), (0.9, 35)):
		keyframe = Instance.new("Keyframe", wave, Time=time_)
		root = Instance.new("Pose", keyframe, Name="Body")
		shoulder = Instance.new("Pose", root, Name="UpperArm", CFrame=CFrame.Angles(0, 0, math.radians(-25)), EasingStyle=Enum.PoseEasingStyle.CubicV2, EasingDirection=Enum.PoseEasingDirection.InOut)
		Instance.new("Pose", shoulder, Name="Forearm", CFrame=CFrame.Angles(0, 0, math.radians(swing)), EasingStyle=Enum.PoseEasingStyle.CubicV2, EasingDirection=Enum.PoseEasingDirection.InOut)
	return controller, wave


def main(out):
	os.makedirs(out, exist_ok=True)
	started = time.perf_counter()
	with Scene.open(offline=True) as game:
		Instance.new("Part", game.Workspace, Name="Floor", Size=Vector3.new(40, 1, 40), Position=Vector3.new(0, -0.5, 0), Color=Color3.fromRGB(110, 120, 110), Material=Enum.Material.SmoothPlastic)
		ball = Instance.new("Part", game.Workspace, Name="Ball", Shape=Enum.PartType.Ball, Size=Vector3.new(2, 2, 2), Position=Vector3.new(-4, 1, 0), Color=Color3.fromRGB(230, 60, 50), Material=Enum.Material.SmoothPlastic)
		game.Lighting.ClockTime = 15
		game.camera.lookAt(Vector3.new(0, 6, 17), Vector3.new(0, 3, 0))
		# the bounce: up Quad Out and back down the same curve (reverses), for ever; the colour pulses on its own tween
		game.tween(ball, TweenInfo.new(0.5, Enum.EasingStyle.Quad, Enum.EasingDirection.Out, -1, True), {"Position": Vector3.new(-4, 6, 0)}).Play()
		game.tween(ball, TweenInfo.new(1, Enum.EasingStyle.Sine, Enum.EasingDirection.InOut, -1, True), {"Color": Color3.fromRGB(255, 210, 40)}).Play()
		controller, wave = arm(game)
		track = controller.animate(wave)

		frames = FPS * SECONDS
		with game.record(os.path.join(out, "tween_wave.mp4"), fps=FPS, width=WIDTH, height=HEIGHT) as clip:
			for _ in range(frames):
				clip.frame()
				game.step(1 / FPS)
		track.Stop()
	took = time.perf_counter() - started
	result = clip.result
	print(f"wrote {result['file']}: {result['frames']} frames, {result['duration']:g} s at {result['width']} x {result['height']} ({result['encoder']}) in {took:.1f} s")


if __name__ == "__main__":
	main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("out", "scene-api", "video"))
