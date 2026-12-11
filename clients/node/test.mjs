// Tests for r-object-scene.mjs: the wire form against a fake r-object, then (when an r-object binary is found) a scene drawn for real.
//
//   node --test clients/node/test.mjs

import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import http from "node:http";
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { CFrame, Color3, Enum, EnumItem, Instance, OrbitControls, RObjectError, Scene, TweenInfo, Vector3, findRObject, lookAt } from "./r-object-scene.mjs";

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

test("tweens and animations on the wire", async () => {
	const fake = fakeRObject((request) => {
		if (request.op === "tween") return { tween: "tween:1" };
		if (request.op === "tween_cancel") return { state: "Cancelled" };
		if (request.op === "animate") return { track: "track:2", length: 1, looped: true };
		if (request.op === "animate_stop") return { state: "Stopped" };
		if (request.op === "step") return { time: request.time ?? request.dt };
		return {};
	});
	const game = await Scene.open({ transport: fake });
	const part = Instance.new("Part", game.Workspace, { Position: Vector3.new(0, 1, 0) });
	const tween = game.tween(part, TweenInfo.new(2, Enum.EasingStyle.Sine, Enum.EasingDirection.InOut, 1, true, 0.5), { Position: Vector3.new(0, 5, 0), Transparency: 0.5 });
	assert.deepEqual([fake.ops(), tween.PlaybackState], [["hello", "new"], "Begin"]);
	await tween.play();
	assert.deepEqual(fake.ops().slice(-2), ["batch", "tween"]);
	const sent = JSON.parse(JSON.stringify(fake.sent.at(-1)));
	assert.deepEqual(sent, { op: "tween", ref: part.$ref, props: { Position: { Vector3: [0, 5, 0] }, Transparency: 0.5 }, time: 2, style: "Sine", direction: "InOut", repeat: 1, reverses: true, delay: 0.5, id: sent.id });
	assert.equal(tween.PlaybackState, "Playing");
	// what the tween moves is read from r-object again
	assert.throws(() => part.Position, /has not been read/);
	assert.equal(await game.step(0.5), 0.5);
	assert.equal((await tween.cancel()).PlaybackState, "Cancelled");
	assert.equal(fake.sent.at(-1).tween, "tween:1");
	// a time alone is a TweenInfo of that time, Quad Out
	await game.tween(part, 0.25, { Transparency: 1 }).Play();
	const { time, style, direction, repeat, reverses, delay } = fake.sent.at(-1);
	assert.deepEqual({ time, style, direction, repeat, reverses, delay }, { time: 0.25, style: "Quad", direction: "Out", repeat: 0, reverses: false, delay: 0 });
	// an animation: a KeyframeSequence instance or a file
	const rig = Instance.new("Model", game.Workspace);
	const sequence = Instance.new("KeyframeSequence", rig);
	const track = await rig.animate(sequence, { looped: true, speed: 2 });
	const animate = fake.sent.at(-1);
	assert.deepEqual([animate.op, animate.ref, animate.animation, animate.looped, animate.speed, "weight" in animate], ["animate", rig.$ref, sequence.$ref, true, 2, false]);
	assert.deepEqual([track.Length, track.Looped, track.IsPlaying], [1, true, true]);
	assert.equal((await track.stop({ fade: 0 })).IsPlaying, false);
	assert.deepEqual([fake.sent.at(-1).track, fake.sent.at(-1).fade], ["track:2", 0]);
	await rig.animate("wave.rbxm");
	assert.equal(fake.sent.at(-1).animation, path.resolve("wave.rbxm"));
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

function near(got, want, places = 6) {
	const values = got instanceof Vector3 ? got.toArray() : got;
	values.forEach((value, index) => assert.ok(Math.abs(value - want[index]) < 10 ** -places, `${values} != ${want}`));
}

test("orbit controls turn, limit, zoom, pan and glide as three.js's do", () => {
	let controls = new OrbitControls({ eye: [0, 0, 10], target: [0, 0, 0] });
	// a quarter turn as a drag to the right: the eye goes from +Z to -X
	assert.equal(controls.rotate(Math.PI / 2, 0), true);
	near(controls.eye, [-10, 0, 0]);
	controls = new OrbitControls({ eye: [0, 1, 10], target: [0, 1, 0] });
	controls.rotate(0, Math.PI / 4); // a drag down raises the eye
	near(controls.eye, [0, 1 + 10 / Math.SQRT2, 10 / Math.SQRT2]);
	controls = new OrbitControls({ eye: [3, 4, 5], height: 480 });
	controls.drag(480, 0); // the viewport's height is a full turn
	near(controls.eye, [3, 4, 5]);
	controls = new OrbitControls({ eye: [0, 0, 10], maxPolarAngle: Math.PI / 2, minDistance: 2, maxDistance: 20 });
	controls.rotate(0, -Math.PI);
	assert.ok(Math.abs(controls.polar - Math.PI / 2) < 1e-9);
	controls.zoom(100);
	assert.ok(Math.abs(controls.distance - 2) < 1e-9);
	controls.zoom(0.01);
	assert.ok(Math.abs(controls.distance - 20) < 1e-9);
	controls = new OrbitControls({ eye: [0, 0, 10], minAzimuthAngle: -Math.PI / 4, maxAzimuthAngle: Math.PI / 4 });
	controls.rotate(Math.PI, 0);
	assert.ok(Math.abs(controls.azimuth + Math.PI / 4) < 1e-9);
	// fov 90 at distance 5: 10 studs over 100 pixels; a drag right slides the view left, down moves the target up
	controls = new OrbitControls({ eye: [0, 0, 10], fov: 90, height: 100 });
	controls.zoom(2);
	near(controls.eye, [0, 0, 5]);
	controls.pan(10, 10);
	near(controls.target, [-1, 1, 0]);
	near(controls.eye, [-1, 1, 5]);
	assert.deepEqual(controls.camera(), { mode: "lookAt", eye: controls.eye.toArray(), target: controls.target.toArray(), fov: 90 });
	// damped: gathered, then glided to the same place
	controls = new OrbitControls({ eye: [0, 0, 10], enableDamping: true, dampingFactor: 0.25 });
	assert.equal(controls.rotate(Math.PI / 2, 0), false);
	let steps = 0;
	while (controls.moving) {
		controls.update();
		assert.ok(++steps < 500);
	}
	near(controls.eye, [-10, 0, 0], 4);
	const frame = CFrame.lookAt(Vector3.new(8, 6, 10), Vector3.new(0, 1, 0));
	controls = OrbitControls.fromCFrame(frame.GetComponents(), 50, Vector3.new(8, 5, 10).Magnitude);
	near(controls.target, [0, 1, 0]);
	near(OrbitControls.fromCFrame(CFrame.lookAt(Vector3.new(0, 10, 10), Vector3.new(0, 0, 0)).GetComponents()).target, [0, 0, 0]);
});

/** A GET (or a POST of `body` as JSON) to a viewer: { status, body (a Buffer) }; `host` replaces the Host header. */
function request(url, body, host) {
	return new Promise((resolve, reject) => {
		const data = body === undefined ? null : JSON.stringify(body);
		const call = http.request(url, { method: data ? "POST" : "GET", headers: { "Content-Type": "application/json", ...(host ? { Host: host } : {}) } }, (reply) => {
			const chunks = [];
			reply.on("data", (chunk) => chunks.push(chunk));
			reply.on("end", () => resolve({ status: reply.statusCode, body: Buffer.concat(chunks) }));
		});
		call.on("error", reject);
		call.end(data ?? undefined);
	});
}

/** The first `data:` event of a viewer's /events. */
function firstEvent(url) {
	return new Promise((resolve, reject) => {
		const call = http.get(url + "events", (reply) => {
			let text = "";
			reply.on("data", (chunk) => {
				text += chunk;
				const end = text.indexOf("\n\n");
				if (end >= 0 && text.startsWith("data: ")) {
					call.destroy();
					resolve(JSON.parse(text.slice(6, end)));
				}
			});
		});
		call.on("error", (error) => error.code !== "ECONNRESET" && reject(error));
	});
}

test("a live viewer draws on input and on changes, picks, and serves its page", async () => {
	const renders = [];
	let failBatch = false;
	const fake = fakeRObject((request) => {
		if (request.op === "render") {
			renders.push(request);
			const [eye, target] = request.camera ? [request.camera.eye, request.camera.target] : [[0, 5, 10], [0, 0, 0]];
			return { data: Buffer.from(JSON.stringify(request.camera ?? null)).toString("base64"), format: "png", width: request.view.width, height: request.view.height, camera: { mode: "cFrame", components: CFrame.lookAt(new Vector3(...eye), new Vector3(...target)).GetComponents(), fov: 70 }, stats: { ms: { total: 1.5 } } };
		}
		if (request.op === "pick") return { hits: [{ ref: "i1", name: "Ball", class: "Part", path: "Workspace.Ball", position: [0, 0, 0], distance: Math.sqrt(125) }] };
		if (request.op === "batch" && failBatch) return new RObjectError("unknown_property", 'Part has no property "Colour"', { hint: "Color", index: 0 });
		return {};
	});
	const game = await Scene.open({ transport: fake });
	const viewer = await game.view({ open: false, width: 64, height: 48 });
	try {
		const first = await viewer.waitFrame(0);
		// aimed: a frame without a camera (the CurrentCamera's view), a pick at its centre for the target's distance
		assert.equal(renders[0].camera, undefined);
		assert.deepEqual(renders[0].out, { none: true });
		near(viewer.controls.eye, [0, 5, 10], 4);
		near(viewer.controls.target, [0, 0, 0], 4);
		assert.deepEqual([first.width, first.height, first.r_object_ms], [64, 48, 1.5]);
		// a drag of a quarter of the height and a zoom
		let reply = await request(viewer.url + "input", { events: [{ type: "rotate", dx: 12, dy: 0 }, { type: "zoom", factor: 2 }] });
		assert.equal(reply.status, 200);
		const turned = await viewer.waitFrame(first.gen);
		assert.notDeepEqual(turned.camera.eye, first.camera.eye);
		assert.ok(Math.abs(viewer.controls.distance - Math.sqrt(125) / 2) < 1e-4);
		assert.deepEqual(JSON.parse(reply.body).camera, turned.camera);
		assert.deepEqual(JSON.parse(viewer.png()), turned.camera);
		// a change in the scene: a frame, its writes sent first
		const ball = Instance.new("Part", game.Workspace, { Name: "Ball" });
		ball.Position = Vector3.new(1, 2, 3);
		const changed = await viewer.waitFrame(turned.gen);
		assert.ok(changed);
		assert.deepEqual(fake.ops().slice(-2), ["batch", "render"]);
		assert.deepEqual(fake.sent.at(-2).ops.at(-1).props, { Position: { Vector3: [1, 2, 3] } });
		// a read changes nothing
		const count = viewer.frames;
		await game.stats();
		assert.equal(await viewer.waitFrame(changed.gen, 300), null);
		assert.equal(viewer.frames, count);
		// pick, the page, the frame, the state, events, and no other host
		reply = await request(viewer.url + "pick", { x: 32, y: 24 });
		assert.equal(JSON.parse(reply.body).hit.name, "Ball");
		assert.deepEqual([fake.sent.at(-1).points, fake.sent.at(-1).stream], [[[32, 24]], viewer.stream]);
		const page = (await request(viewer.url)).body.toString();
		assert.ok(page.includes("EventSource") && !page.includes("<script src"));
		assert.deepEqual((await request(viewer.url + "frame.png")).body, viewer.png());
		assert.equal(JSON.parse((await request(viewer.url + "state")).body).gen, viewer.frame.gen);
		assert.equal((await request(viewer.url + "state", undefined, "evil.example")).status, 403);
		assert.equal((await firstEvent(viewer.url)).gen, viewer.frame.gen);
		// a write that fails in a frame is thrown at the next call
		failBatch = true;
		game.Workspace.Colour = Color3.new(1, 0, 0);
		await viewer.waitFrame(viewer.frame.gen);
		await assert.rejects(game.stats(), (error) => error.hint === "Color");
		failBatch = false;
		await game.stats();
		// a fixed size ignores the window's; a following one takes it
		const follow = await game.view({ open: false });
		// the generation before the input: the resized frame can be out before the reply to the input is read
		const before = (await follow.waitFrame(0)).gen;
		await request(follow.url + "input", { events: [{ type: "resize", width: 300, height: 200 }] });
		const resized = await follow.waitFrame(before);
		assert.ok(resized, "no frame after the resize");
		assert.deepEqual([resized.width, resized.height, follow.controls.height], [300, 200, 200]);
		await follow.close();
		assert.ok(!game.viewers.includes(follow));
	} finally {
		await game.close();
	}
	assert.equal(viewer.closed, true);
});

test("the Node and Python viewers serve the same page", { skip: !existsSync(new URL("../python/r_object_scene.py", import.meta.url)) && "no Python client beside" }, async () => {
	const python = readFileSync(new URL("../python/r_object_scene.py", import.meta.url), "utf8").split('_VIEWER_PAGE = r"""')[1].split('"""')[0];
	const game = await Scene.open({ transport: fakeRObject() });
	const viewer = new (await import("./r-object-scene.mjs")).Viewer(game, { width: 8, height: 8 });
	await viewer.listen(0);
	try {
		assert.equal((await request(viewer.url)).body.toString(), python);
	} finally {
		await game.close();
	}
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

/** A binary glTF read as three.js's GLTFLoader reads one, in a few lines: the header, the JSON chunk and the BIN chunk,
 * and each accessor's floats from its view. Throws on anything malformed. */
function parseGlb(buffer) {
	const view = new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
	assert.equal(view.getUint32(0, true), 0x46546c67, "magic glTF");
	assert.equal(view.getUint32(4, true), 2, "version 2");
	assert.equal(view.getUint32(8, true), buffer.byteLength, "length is the file's");
	const chunks = [];
	for (let at = 12; at < buffer.byteLength; ) {
		const length = view.getUint32(at, true);
		const type = view.getUint32(at + 4, true);
		assert.equal(length % 4, 0, "chunks are 4-byte aligned");
		assert.ok(at + 8 + length <= buffer.byteLength, "a chunk inside the file");
		chunks.push({ type, data: buffer.subarray(at + 8, at + 8 + length) });
		at += 8 + length;
	}
	assert.equal(chunks[0].type, 0x4e4f534a, "the JSON chunk first");
	assert.equal(chunks[1].type, 0x004e4942, "then the BIN chunk");
	const json = JSON.parse(new TextDecoder().decode(chunks[0].data));
	const bin = chunks[1].data;
	assert.equal(json.buffers[0].byteLength, bin.byteLength);
	const floats = (index) => {
		const accessor = json.accessors[index];
		const bufferView = json.bufferViews[accessor.bufferView];
		const width = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }[accessor.type];
		assert.equal(accessor.componentType, 5126);
		assert.ok(bufferView.byteOffset + bufferView.byteLength <= bin.byteLength && bufferView.byteOffset % 4 === 0);
		const values = new Float32Array(bin.buffer.slice(bin.byteOffset + bufferView.byteOffset, bin.byteOffset + bufferView.byteOffset + bufferView.byteLength));
		assert.equal(values.length, accessor.count * width);
		return { accessor, values, width };
	};
	return { json, bin, floats };
}

test("a scene saved as .glb parses as glTF and loads back", { skip: !existsSync(rObject) && "no r-object binary (set R_OBJECT_BIN)" }, async () => {
	const folder = mkdtempSync(path.join(os.tmpdir(), "r-object-scene-node-"));
	const game = await Scene.open({ offline: true });
	try {
		Instance.new("Part", game.Workspace, { Name: "Block", Size: Vector3.new(4, 1, 2), Color: Color3.fromRGB(255, 0, 0) });
		Instance.new("Part", game.Workspace, { Name: "Ball", Shape: Enum.PartType.Ball, Size: Vector3.new(2, 2, 2), Position: Vector3.new(3, 1, 0), Material: Enum.Material.Neon });
		Instance.new("Part", game.Workspace, { Name: "Glass", Size: Vector3.new(2, 2, 0.5), Position: Vector3.new(-3, 1, 0), Transparency: 0.5 });
		const file = path.join(folder, "scene.glb");
		const saved = await game.save(file);
		assert.equal(saved.nodes, 3);
		const { json, floats } = parseGlb(readFileSync(file));
		assert.equal(json.asset.version, "2.0");
		const byName = (name) => json.nodes.find((node) => node.name === `Workspace.${name}`);
		for (const [name, half] of [["Block", [2, 0.5, 1]], ["Ball", [1, 1, 1]], ["Glass", [1, 1, 0.25]]]) {
			const primitive = json.meshes[byName(name).mesh].primitives[0];
			const { accessor, values } = floats(primitive.attributes.POSITION);
			for (let axis = 0; axis < 3; axis++) {
				const column = values.filter((_, index) => index % 3 === axis);
				assert.ok(Math.abs(Math.max(...column) - half[axis] * 0.28) < 1e-5 && Math.abs(accessor.max[axis] - Math.max(...column)) < 1e-6, `${name} axis ${axis}`);
				assert.ok(Math.abs(Math.min(...column) + half[axis] * 0.28) < 1e-5 && Math.abs(accessor.min[axis] - Math.min(...column)) < 1e-6, `${name} axis ${axis}`);
			}
			assert.equal(floats(primitive.attributes.NORMAL).accessor.count, accessor.count);
			assert.equal(json.accessors[primitive.indices].count % 3, 0);
		}
		const material = (name) => json.materials[json.meshes[byName(name).mesh].primitives[0].material];
		assert.deepEqual(material("Ball").emissiveFactor.length, 3);
		assert.equal(material("Glass").alphaMode, "BLEND");
		assert.ok(Math.abs(byName("Ball").translation[0] - 3 * 0.28) < 1e-6);
		const [model] = await game.load(file, { mode: "replace", scale: 0.28 });
		assert.equal(model.ClassName, "Model");
		// drawn: its meshes are read back from the state dir
		await game.render({ width: 96, height: 72, ids: true, camera: { eye: [0, 4, 12], target: [0, 0, 0] } });
		assert.equal((await game.pick(48, 36)).Instance.Name, "Workspace.Block");
		const parts = await model.GetChildren();
		assert.deepEqual(parts.map((part) => part.Name).sort(), ["Workspace.Ball", "Workspace.Block", "Workspace.Glass"]);
		const block = parts.find((part) => part.Name === "Workspace.Block");
		const size = await block.get("Size");
		assert.ok(Math.abs(size.X - 4) < 1e-4 && Math.abs(size.Y - 1) < 1e-4 && Math.abs(size.Z - 2) < 1e-4);
		await assert.rejects(game.save(path.join(folder, "scene.gltf")), (error) => error.code === "bad_request");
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

test("a tween and an animation", { skip: !existsSync(rObject) && "no r-object binary (set R_OBJECT_BIN)" }, async () => {
	const game = await Scene.open({ offline: true });
	try {
		const block = Instance.new("Part", game.Workspace, { Name: "Block", Position: Vector3.new(0, 1, 0) });
		const tween = await game.tween(block, TweenInfo.new(1, Enum.EasingStyle.Linear), { Transparency: 1 }).play();
		await game.step(0.5);
		// played at 0, drawn a frame's step (1/60 s) in, as a Roblox client draws the frame it is played in
		assert.ok(Math.abs((await block.get("Transparency")) - (0.5 + 1 / 60)) < 1e-4);
		assert.equal((await tween.cancel()).PlaybackState, "Cancelled");
		// a two-part rig and a two-keyframe sequence: the arm a quarter turn about Z at 1 s, half of it at 0.5 s
		const rig = Instance.new("Model", game.Workspace, { Name: "Rig" });
		const root = Instance.new("Part", rig, { Name: "Root", Anchored: true, Position: Vector3.new(0, 5, 0) });
		const arm = Instance.new("Part", rig, { Name: "Arm", Size: Vector3.new(1, 3, 1) });
		Instance.new("Motor6D", root, { Part0: root, Part1: arm, C0: CFrame.new(1, 0, 0), C1: CFrame.new(0, 1.5, 0) });
		const controller = Instance.new("AnimationController", rig);
		const wave = Instance.new("KeyframeSequence", rig, { Loop: false });
		for (const [time, pose] of [[0, CFrame.new()], [1, CFrame.Angles(0, 0, Math.PI / 2)]]) {
			const keyframe = Instance.new("Keyframe", wave, { Time: time });
			Instance.new("Pose", Instance.new("Pose", keyframe, { Name: "Root" }), { Name: "Arm", CFrame: pose, EasingStyle: Enum.PoseEasingStyle.Linear });
		}
		const track = await controller.animate(wave);
		assert.deepEqual([track.Length, track.Looped], [1, false]);
		await game.step(0.5);
		const expected = CFrame.new(0, 5, 0).mul(CFrame.new(1, 0, 0)).mul(CFrame.Angles(0, 0, Math.PI / 4)).mul(CFrame.new(0, 1.5, 0).Inverse());
		const got = (await arm.get("CFrame")).GetComponents();
		expected.GetComponents().forEach((want, index) => assert.ok(Math.abs(got[index] - want) < 1e-4, `${index}: ${got[index]} is not ${want}`));
		await track.stop({ fade: 0 });
		(await arm.get("Position")).toArray().forEach((value, index) => assert.ok(Math.abs(value - [1, 3.5, 0][index]) < 1e-4));
	} finally {
		await game.close();
	}
});

test("a live view orbits, picks and follows changes", { skip: !existsSync(rObject) && "no r-object binary (set R_OBJECT_BIN)" }, async () => {
	const game = await Scene.open({ offline: true });
	try {
		Instance.new("Part", game.Workspace, { Name: "Floor", Size: Vector3.new(20, 1, 20), Position: Vector3.new(0, -0.5, 0), Color: Color3.fromRGB(90, 90, 90) });
		const ball = Instance.new("Part", game.Workspace, { Name: "Ball", Shape: Enum.PartType.Ball, Size: Vector3.new(4, 4, 4), Position: Vector3.new(0, 2, 0) });
		game.camera.lookAt(Vector3.new(0, 6, 14), Vector3.new(0, 2, 0));
		const viewer = await game.view({ open: false, width: 160, height: 120 });
		const first = await viewer.waitFrame(0);
		assert.equal(first.error, null);
		assert.deepEqual([...Buffer.from(first.png, "base64").subarray(0, 4)], [0x89, 0x50, 0x4e, 0x47]);
		// aimed at the ball's surface under the centre
		assert.ok(Math.abs(viewer.controls.distance - (Math.hypot(4, 14) - 2)) < 0.3, String(viewer.controls.distance));
		await request(viewer.url + "input", { events: [{ type: "rotate", dx: 40, dy: 0 }] });
		const turned = await viewer.waitFrame(first.gen);
		assert.notEqual(turned.png, first.png);
		assert.notDeepEqual(turned.camera.eye, first.camera.eye);
		assert.equal(JSON.parse((await request(viewer.url + "pick", { x: 80, y: 60 })).body).hit.name, "Ball");
		ball.Position = Vector3.new(30, 2, 0);
		const moved = await viewer.waitFrame(turned.gen);
		assert.notEqual(moved.png, turned.png);
		assert.equal(JSON.parse((await request(viewer.url + "pick", { x: 80, y: 60 })).body).hit.name, "Floor");
	} finally {
		await game.close();
	}
});
