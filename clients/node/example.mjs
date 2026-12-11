// A small scene built in code, drawn, changed and drawn again; then picked and saved.
//
//   node clients/node/example.mjs [OUT_DIR]
//
// Writes example-*.png and example.rbxl to OUT_DIR (default: ./out/scene-api). Offline: nothing is downloaded.

import { mkdirSync } from "node:fs";
import path from "node:path";
import { CFrame, Color3, Enum, Instance, Scene, Vector3 } from "./r-object-scene.mjs";

const out = process.argv[2] ?? path.join("out", "scene-api");
mkdirSync(out, { recursive: true });

const started = performance.now();
const game = await Scene.open({ offline: true });
const opened = performance.now();
try {
	Instance.new("Part", game.Workspace, { Name: "Floor", Size: Vector3.new(40, 1, 40), Position: Vector3.new(0, -0.5, 0), Color: Color3.fromRGB(110, 120, 110), Material: Enum.Material.SmoothPlastic });
	// a ring of pillars, each turned to face the centre
	const ring = Instance.new("Model", game.Workspace, { Name: "Ring" });
	for (let index = 0; index < 8; index++) {
		const angle = (index / 8) * Math.PI * 2;
		const at = CFrame.new(Math.cos(angle) * 9, 3, Math.sin(angle) * 9).mul(CFrame.Angles(0, -angle, 0));
		Instance.new("Part", ring, { Name: `Pillar${index}`, Size: Vector3.new(1.5, 6, 1.5), CFrame: at, Color: Color3.fromHex("#4a6fa5").lerp(Color3.fromHex("#e0a458"), index / 7) });
	}
	const orb = Instance.new("Part", game.Workspace, { Name: "Orb", Shape: Enum.PartType.Ball, Size: Vector3.new(3, 3, 3), Position: Vector3.new(0, 2, 0), Color: Color3.fromRGB(120, 220, 255), Material: Enum.Material.Neon });
	Instance.new("PointLight", orb, { Range: 16, Brightness: 2, Color: Color3.fromRGB(120, 220, 255) });
	game.camera.lookAt(Vector3.new(16, 11, 18), Vector3.new(0, 2, 0));

	const first = await game.render({ out: path.join(out, "example-first.png"), width: 800, height: 600, ids: true });
	orb.Position = Vector3.new(0, 6, 0);
	const second = await game.render({ out: path.join(out, "example-moved.png"), width: 800, height: 600, ids: true });

	const hit = await game.pick(400, 300);
	await game.save(path.join(out, "example.rbxl"));
	console.log(`startup ${(opened - started).toFixed(0)} ms; first render ${first.stats.ms.total.toFixed(1)} ms; after one change ${second.stats.ms.total.toFixed(1)} ms`);
	console.log(`centre pixel: ${hit ? hit.Path : "sky"}`);
	console.log(`wrote ${first.file}, ${second.file}`);
} finally {
	await game.close();
}
