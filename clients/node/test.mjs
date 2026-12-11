// Tests for r-object-scene.mjs: the wire form against a fake r-object, then (when an r-object binary is found) a scene drawn for real.
//
//   node --test clients/node/test.mjs

import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { CFrame, Color3, Enum, EnumItem, Instance, RObjectError, Scene, Vector3, findRObject, lookAt } from "./r-object-scene.mjs";

/** A reply line sent as it is (no id added). */
class Raw {
	constructor(reply) {
		this.reply = reply;
	}
}

/** A transport that records requests and answers them from `answer(request) -> fields | RObjectError | Raw | null` (null: no
 * reply). `push(reply)` sends a line of its own. */
function fakeRObject(answer = () => ({})) {
	const sent = [];
	let listener;
	return {
		sent,
		ops: () => sent.map((request) => request.op),
		push: (reply) => queueMicrotask(() => listener(JSON.stringify(reply))),
		setAnswer(next) {
			answer = next;
		},
		send(line) {
			const request = JSON.parse(line);
			sent.push(request);
			const fields = answer(request);
			if (fields === null) return;
			if (fields instanceof Raw) return queueMicrotask(() => listener(JSON.stringify(fields.reply)));
			const reply = fields instanceof RObjectError ? { id: request.id, ok: false, error: { code: fields.code, message: fields.detail, hint: fields.hint, index: fields.index } } : { ...fields, id: request.id, ok: true };
			queueMicrotask(() => listener(JSON.stringify(reply)));
		},
		onLine(callback) {
			listener = callback;
		},
		async close() {},
	};
}

test("writes are queued and sent as one batch before the next call", async () => {
	const fake = fakeRObject();
	const game = await Scene.open({ transport: fake });
	const part = Instance.new("Part", game.Workspace, { Name: "Block", Size: Vector3.new(4, 1, 2), Color: Color3.fromRGB(255, 0, 0) });
	part.Position = Vector3.new(0, 5, 0);
	part.Material = Enum.Material.Neon;
	assert.deepEqual(fake.ops(), ["hello", "new"]);
	await game.render({ out: path.join(os.tmpdir(), "x.png"), width: 64, height: 48 });
	assert.deepEqual(fake.ops(), ["hello", "new", "batch", "render"]);
	const ops = JSON.parse(JSON.stringify(fake.sent[2].ops));
	assert.deepEqual(ops[0], { op: "create", class: "Part", ref: part.$ref, parent: "Workspace", props: { Name: "Block", Size: { Vector3: [4, 1, 2] }, Color: { Color3: [1, 0, 0] } } });
	assert.deepEqual(ops[1], { op: "set", ref: part.$ref, props: { Position: { Vector3: [0, 5, 0] } } });
	assert.deepEqual(ops[2].props, { Material: "Enum.Material.Neon" });
	await game.close();
});

test("values set or told read synchronously; others need get", async () => {
	const fake = fakeRObject((request) => (request.op === "get" ? { props: { Transparency: { Float32: 0.25 }, Parent: { Ref: "Workspace" } }, defaulted: [] } : {}));
	const game = await Scene.open({ transport: fake });
	const part = Instance.new("Part", game.Workspace, { Name: "P" });
	assert.equal(part.Name, "P");
	assert.equal(part.Parent, game.Workspace);
	assert.equal(game.Workspace.CurrentCamera.$ref, "Camera");
	assert.throws(() => part.Transparency, /await inst.get\("Transparency"\)/);
	assert.equal(await part.get("Transparency"), 0.25);
	assert.equal(part.Transparency, 0.25);
	assert.equal(await part.get("Parent"), game.Workspace);
	await game.close();
});

test("errors name the failing write", async () => {
	const fake = fakeRObject((request) => (request.op === "batch" ? new RObjectError("unknown_property", 'Part has no property "Colour"', { hint: "Color", index: 1 }) : {}));
	const game = await Scene.open({ transport: fake });
	const part = Instance.new("Part");
	part.Colour = Color3.new(1, 0, 0);
	await assert.rejects(game.flush(), (error) => error.code === "unknown_property" && error.hint === "Color" && error.index === 1);
	await game.close();
});

test("NaN and infinities are refused before anything is sent", async () => {
	const fake = fakeRObject();
	const game = await Scene.open({ transport: fake, timeout: 10000 });
	const part = Instance.new("Part", game.Workspace);
	assert.throws(
		() => {
			part.Position = Vector3.new(NaN, 0, 0);
		},
		(error) => error.code === "bad_value" && error.ref === part.$ref && error.property === "Position",
	);
	assert.ok(!("Position" in part.$props));
	assert.throws(() => Instance.new("Part", game.Workspace, { Size: Vector3.new(1, Infinity, 1) }), (error) => error.code === "bad_value");
	await assert.rejects(game.render({ width: 64, height: 48, fov: NaN }), (error) => error.code === "bad_value");
	await game.flush();
	assert.deepEqual(fake.ops(), ["hello", "new", "batch"]);
	assert.deepEqual(
		fake.sent[2].ops.map((op) => op.op),
		["create"],
	);
	await game.close();
});

test("a reply without an id fails the oldest call instead of leaving it waiting", async () => {
	const fake = fakeRObject((request) => {
		if (request.op === "get") return new Raw({ id: null, ok: false, error: { code: "bad_request", message: "a request is one JSON object a line" } });
		if (request.op === "find") return new Raw({ error: "this worker has no find command" });
		return {};
	});
	const game = await Scene.open({ transport: fake, timeout: 10000 });
	const part = Instance.new("Part");
	await assert.rejects(part.get("Transparency"), (error) => error.code === "bad_request" && /no id/.test(error.message));
	await assert.rejects(game.find("Workspace.Part"), (error) => /no find command/.test(error.message));
	fake.setAnswer(() => new Raw({ id: 999, ok: true }));
	await assert.rejects(game.stats(), (error) => /999/.test(error.message));
	await game.close();
});

test("a call gives up after its timeout and its late reply is dropped", async () => {
	const held = [];
	const fake = fakeRObject((request) => {
		if (request.op === "get") {
			held.push(request);
			return null;
		}
		return { value: request.op };
	});
	const game = await Scene.open({ transport: fake, timeout: 200 });
	const part = Instance.new("Part");
	await assert.rejects(part.get("Transparency"), (error) => error.code === "timeout");
	// the late reply comes first, then the next call's own: each goes where it belongs
	fake.push({ id: held[0].id, ok: true, props: {}, defaulted: [] });
	assert.equal((await game.stats()).value, "stats");
	await game.close();
});

test("the camera handle reads and writes the field of view", async () => {
	const fake = fakeRObject();
	const game = await Scene.open({ transport: fake });
	assert.equal(game.camera.fov, 70);
	game.camera.fov = 50;
	assert.equal(game.camera.fov, 50);
	await game.flush();
	assert.deepEqual(fake.sent.at(-1).ops, [{ op: "set", ref: "Camera", props: { FieldOfView: 50 } }]);
	await game.close();
});

test("enums come with their names; describe brief, get all, look-at and found items", async () => {
	const fake = fakeRObject((request) => {
		if (request.op === "get" && request.all) return { props: { Shape: { Enum: 0, name: "Ball" }, CastShadow: { Bool: true } }, defaulted: ["CastShadow"] };
		if (request.op === "get") return { props: { Shape: { Enum: 0, name: "Ball" } }, defaulted: [] };
		if (request.op === "find" || request.op === "load") return { refs: ["#3"], items: [{ ref: "#3", name: "Floor", class: "Part" }] };
		return {};
	});
	const game = await Scene.open({ transport: fake });
	const part = Instance.new("Part");
	const shape = await part.get("Shape");
	assert.ok(shape instanceof EnumItem);
	assert.equal(shape.Name, "Ball");
	assert.ok(shape == 0);
	// set back as it came: by its name
	part.Shape = shape;
	const every = await part.get({ all: true });
	assert.equal(every.CastShadow, true);
	assert.deepEqual(fake.sent.at(-1), { op: "get", ref: part.$ref, all: true, id: fake.sent.at(-1).id });
	assert.deepEqual(JSON.parse(JSON.stringify(fake.sent.at(-2).ops.at(-1).props)), { Shape: "Ball" });
	await game.describe("Part", { brief: true });
	assert.equal(fake.sent.at(-1).brief, true);
	const floor = await game.find("Workspace.Floor");
	assert.deepEqual([floor.Name, floor.ClassName, floor.$ref], ["Floor", "Part", "#3"]);
	const count = fake.sent.length;
	game.camera.lookAt(Vector3.new(8, 6, 10), [0, 1, 0]);
	await game.render({ width: 8, height: 8, camera: { eye: Vector3.new(1, 2, 3), target: [0, 0, 0] } });
	assert.deepEqual(fake.sent[count].ops, [{ op: "set", ref: "Camera", props: { CFrame: { lookAt: { eye: [8, 6, 10], target: [0, 1, 0] } } } }]);
	assert.deepEqual(fake.sent[count + 1].camera, { eye: [1, 2, 3], target: [0, 0, 0] });
	assert.deepEqual(lookAt([1, 2, 3], Vector3.new(0, 0, 0)), { lookAt: { eye: [1, 2, 3], target: [0, 0, 0] } });
	await game.close();
});

test("images in memory, recordings and steps on the wire", async () => {
	const fake = fakeRObject((request) => {
		if (request.op === "render") return { data: Buffer.from("image bytes").toString("base64"), format: request.out.format ?? "png", width: 4, height: 2 };
		if (request.op === "record_start") return { file: request.out, fps: request.fps, width: 64, height: 48, encoder: "libx264" };
		if (request.op === "record_frame") return { recording: { file: "clip.mp4", frames: 1 } };
		if (request.op === "record_stop") return { file: "clip.mp4", frames: 1, duration: 0.1 };
		if (request.op === "step") return { time: request.time ?? request.dt };
		return {};
	});
	const game = await Scene.open({ transport: fake });
	const png = await game.render({ width: 4, height: 2, bytes: true });
	assert.deepEqual(fake.sent.at(-1).out, { base64: true });
	assert.equal(png.bytes.toString(), "image bytes");
	assert.equal(png.png, png.bytes);
	assert.ok(!("data" in png));
	const rgba = await game.render({ width: 4, height: 2, bytes: true, format: "rgba" });
	assert.deepEqual(fake.sent.at(-1).out, { base64: true, format: "rgba" });
	assert.ok(!("png" in rgba));
	const clip = await game.record("clip.mp4", { fps: 10, width: 64, height: 48, camera: { eye: Vector3.new(1, 2, 3), target: [0, 0, 0] } });
	assert.deepEqual(fake.sent.at(-1), { op: "record_start", out: path.resolve("clip.mp4"), fps: 10, view: { width: 64, height: 48 }, camera: { eye: [1, 2, 3], target: [0, 0, 0] }, id: fake.sent.at(-1).id });
	assert.equal((await clip.frame()).recording.frames, 1);
	assert.equal((await clip.stop()).duration, 0.1);
	await clip.stop();
	assert.deepEqual(fake.ops().slice(-3), ["record_start", "record_frame", "record_stop"]);
	assert.equal(await game.step(0.5), 0.5);
	assert.deepEqual(fake.sent.at(-1), { op: "step", dt: 0.5, id: fake.sent.at(-1).id });
	assert.equal(await game.step({ time: 2 }), 2);
	await game.close();
});

test("CFrame helpers follow Roblox's conventions", () => {
	const eye = Vector3.new(8, 6, 10);
	const target = Vector3.new(0, 1, 0);
	const frame = CFrame.lookAt(eye, target);
	const look = target.sub(eye).Unit;
	for (const [a, b] of [
		[frame.LookVector.X, look.X],
		[frame.LookVector.Y, look.Y],
		[frame.LookVector.Z, look.Z],
		[frame.RightVector.Y, 0],
	])
		assert.ok(Math.abs(a - b) < 1e-9);
	const turned = CFrame.Angles(0, Math.PI / 2, 0).mul(Vector3.new(1, 0, 0));
	assert.ok(Math.abs(turned.Z + 1) < 1e-9 && Math.abs(turned.X) < 1e-9);
	assert.deepEqual(JSON.parse(JSON.stringify(CFrame.new(1, 2, 3))), { CFrame: { position: [1, 2, 3], orientation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] } });
});

const rObject = findRObject();
test("a scene draws and picks", { skip: !existsSync(rObject) && "no r-object binary (set R_OBJECT_BIN)" }, async () => {
	const folder = mkdtempSync(path.join(os.tmpdir(), "r-object-scene-node-"));
	const game = await Scene.open({ offline: true });
	try {
		Instance.new("Part", game.Workspace, { Name: "Floor", Size: Vector3.new(20, 1, 20), Color: Color3.fromRGB(90, 90, 90) });
		const ball = Instance.new("Part", game.Workspace, { Name: "Ball", Shape: Enum.PartType.Ball, Size: Vector3.new(4, 4, 4), Position: Vector3.new(0, 2.5, 0) });
		game.camera.lookAt(Vector3.new(0, 4, 12), Vector3.new(0, 2.5, 0));
		const reply = await game.render({ out: path.join(folder, "a.png"), width: 96, height: 72, ids: true });
		assert.ok(statSync(reply.file).size > 0);
		const hit = await game.pick(48, 36);
		assert.equal(hit.Instance, ball);
		ball.Position = Vector3.new(30, 2.5, 0);
		assert.deepEqual((await ball.get("Position")).toArray(), [30, 2.5, 0]);
		ball.Colour = Color3.new(1, 0, 0);
		await assert.rejects(game.flush(), (error) => error.hint === "Color");
		const saved = await game.save(path.join(folder, "scene.rbxl"));
		assert.ok(saved.bytes > 0);
		// enum names, every property with its default, a brief describe, a camera aimed without a matrix
		assert.equal((await ball.get("Shape")).Name, "Ball");
		const every = await ball.get({ all: true });
		assert.equal(every.CastShadow, true);
		assert.equal(every.Material.Name, "Plastic");
		assert.ok((await game.describe("Part", { brief: true })).props.length < (await game.describe("Part")).props.length);
		assert.equal(await game.find("Workspace.Ball"), ball);
		ball.Position = Vector3.new(0, 2.5, 0);
		game.camera.lookAt([0, 4, 12], [0, 2.5, 0]);
		const current = await game.render({ width: 96, height: 72, ids: true });
		const look = await game.render({ width: 96, height: 72, camera: { eye: [0, 4, 12], target: [0, 2.5, 0] } });
		assert.deepEqual(current.camera.components, look.camera.components);
		assert.equal((await game.pick(48, 36)).Instance, ball);
	} finally {
		await game.close();
		rmSync(folder, { recursive: true, force: true });
	}
});

/** A program on the PATH, or null. */
function onPath(name) {
	try {
		execFileSync(name, ["-version"], { stdio: "ignore" });
		return name;
	} catch {
		return null;
	}
}

test("images in memory, a recording and time", { skip: !existsSync(rObject) && "no r-object binary (set R_OBJECT_BIN)" }, async () => {
	const folder = mkdtempSync(path.join(os.tmpdir(), "r-object-scene-node-"));
	const game = await Scene.open({ offline: true });
	try {
		Instance.new("Part", game.Workspace, { Name: "Floor", Size: Vector3.new(20, 1, 20), Color: Color3.fromRGB(90, 90, 90) });
		const ball = Instance.new("Part", game.Workspace, { Name: "Ball", Shape: Enum.PartType.Ball, Size: Vector3.new(4, 4, 4), Position: Vector3.new(0, 2.5, 0) });
		game.camera.lookAt(Vector3.new(0, 4, 12), Vector3.new(0, 2.5, 0));
		// the image in the reply is the file's, byte for byte
		const written = await game.render({ out: path.join(folder, "a.png"), width: 64, height: 48, exact: true });
		const inline = await game.render({ width: 64, height: 48, exact: true, bytes: true });
		assert.ok(inline.png.equals(readFileSync(written.file)));
		assert.equal((await game.render({ width: 64, height: 48, bytes: true, format: "rgba" })).bytes.length, 64 * 48 * 4);
		assert.equal(await game.step(0.5), 0.5);
		assert.equal((await game.render({ width: 32, height: 24, bytes: true })).time, 0.5);
		const ffprobe = onPath("ffmpeg") && onPath("ffprobe");
		if (!ffprobe) return;
		const video = path.join(folder, "moving.mp4");
		const clip = await game.record(video, { fps: 10, width: 64, height: 48 });
		for (let frame = 0; frame < 10; frame++) {
			ball.Position = Vector3.new(-5 + frame, 2.5, 0);
			await clip.frame();
		}
		const stopped = await clip.stop();
		assert.deepEqual([stopped.frames, stopped.duration], [10, 1]);
		const probed = JSON.parse(execFileSync(ffprobe, ["-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames,width,height", "-of", "json", video], { encoding: "utf8" }));
		const stream = probed.streams[0];
		assert.deepEqual([Number(stream.nb_read_frames), stream.width, stream.height], [10, 64, 48]);
	} finally {
		await game.close();
		rmSync(folder, { recursive: true, force: true });
	}
});
