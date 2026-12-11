// Build and change a Roblox scene in code and render it with r-object (`r-object scene`, docs/scene.md). ESM, no dependencies.
//
// Instances are Proxies with Roblox's class and property names. Writes are synchronous and queued; the next awaited
// call (render, pick, save, load, get, flush) sends them as one batch before itself, so many edits cost one round
// trip. A property this client set or was told reads synchronously; any other throws, naming `await inst.get("X")`.
//
//   import { Scene, Instance, Vector3, Color3, CFrame } from "./r-object-scene.mjs";
//   const game = await Scene.open({ offline: true });
//   Instance.new("Part", game.Workspace, { Size: Vector3.new(4, 1, 2), Color: Color3.fromRGB(255, 0, 0) });
//   game.Workspace.CurrentCamera.CFrame = CFrame.lookAt(Vector3.new(8, 6, 10), Vector3.new(0, 0, 0));
//   await game.render({ out: "a.png", width: 800, height: 600 });
//   await game.close();

import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createInterface } from "node:readline";

export const PROTOCOL = 1;

export class RObjectError extends Error {
	constructor(code, message, { ref, property, hint, expected, index } = {}) {
		super(`${code}: ${message}${hint ? ` (did you mean ${JSON.stringify(hint)}?)` : ""}`);
		Object.assign(this, { code, detail: message, ref, property, hint, expected, index });
	}
	static of(error) {
		return new RObjectError(error?.code ?? "internal", error?.message ?? String(error), error ?? {});
	}
}

// ------------------------------------------------------------------------------------------------ value types

export class Vector3 {
	constructor(x = 0, y = 0, z = 0) {
		this.X = +x;
		this.Y = +y;
		this.Z = +z;
	}
	static new(x, y, z) {
		return new Vector3(x, y, z);
	}
	get Magnitude() {
		return Math.hypot(this.X, this.Y, this.Z);
	}
	get Unit() {
		const length = this.Magnitude;
		return length ? this.mul(1 / length) : new Vector3();
	}
	add(o) {
		return new Vector3(this.X + o.X, this.Y + o.Y, this.Z + o.Z);
	}
	sub(o) {
		return new Vector3(this.X - o.X, this.Y - o.Y, this.Z - o.Z);
	}
	mul(o) {
		return o instanceof Vector3 ? new Vector3(this.X * o.X, this.Y * o.Y, this.Z * o.Z) : new Vector3(this.X * o, this.Y * o, this.Z * o);
	}
	neg() {
		return new Vector3(-this.X, -this.Y, -this.Z);
	}
	Dot(o) {
		return this.X * o.X + this.Y * o.Y + this.Z * o.Z;
	}
	Cross(o) {
		return new Vector3(this.Y * o.Z - this.Z * o.Y, this.Z * o.X - this.X * o.Z, this.X * o.Y - this.Y * o.X);
	}
	lerp(goal, alpha) {
		return this.add(goal.sub(this).mul(alpha));
	}
	Lerp(goal, alpha) {
		return this.lerp(goal, alpha);
	}
	toArray() {
		return [this.X, this.Y, this.Z];
	}
	toJSON() {
		return { Vector3: this.toArray() };
	}
	toString() {
		return `Vector3(${this.X}, ${this.Y}, ${this.Z})`;
	}
}

export class Vector2 {
	constructor(x = 0, y = 0) {
		this.X = +x;
		this.Y = +y;
	}
	static new(x, y) {
		return new Vector2(x, y);
	}
	add(o) {
		return new Vector2(this.X + o.X, this.Y + o.Y);
	}
	sub(o) {
		return new Vector2(this.X - o.X, this.Y - o.Y);
	}
	mul(k) {
		return new Vector2(this.X * k, this.Y * k);
	}
	lerp(goal, alpha) {
		return this.add(goal.sub(this).mul(alpha));
	}
	toJSON() {
		return { Vector2: [this.X, this.Y] };
	}
}

export class Color3 {
	constructor(r = 0, g = 0, b = 0) {
		this.R = +r;
		this.G = +g;
		this.B = +b;
	}
	static new(r, g, b) {
		return new Color3(r, g, b);
	}
	static fromRGB(r, g, b) {
		return new Color3(r / 255, g / 255, b / 255);
	}
	static fromHex(text) {
		const hex = text.replace(/^#/, "");
		return Color3.fromRGB(parseInt(hex.slice(0, 2), 16), parseInt(hex.slice(2, 4), 16), parseInt(hex.slice(4, 6), 16));
	}
	ToHex() {
		return [this.R, this.G, this.B].map((c) => Math.max(0, Math.min(255, Math.round(c * 255))).toString(16).padStart(2, "0")).join("");
	}
	lerp(goal, alpha) {
		return new Color3(this.R + (goal.R - this.R) * alpha, this.G + (goal.G - this.G) * alpha, this.B + (goal.B - this.B) * alpha);
	}
	Lerp(goal, alpha) {
		return this.lerp(goal, alpha);
	}
	toJSON() {
		return { Color3: [this.R, this.G, this.B] };
	}
}

const IDENTITY = [
	[1, 0, 0],
	[0, 1, 0],
	[0, 0, 1],
];

/** A position and a rotation; `rows` are the rotation matrix's rows (R00 R01 R02, ...), as Roblox lists them. */
export class CFrame {
	constructor(position = new Vector3(), rows = IDENTITY) {
		this.Position = position;
		this.rows = rows.map((row) => row.slice());
	}
	/** CFrame.new(), (Vector3), (x, y, z), (x, y, z, R00 .. R22) or (eye, target). */
	static new(...args) {
		if (args.length === 0) return new CFrame();
		if (args.length === 1 && args[0] instanceof Vector3) return new CFrame(args[0]);
		if (args.length === 2 && args[0] instanceof Vector3) return CFrame.lookAt(args[0], args[1]);
		if (args.length === 3) return new CFrame(new Vector3(...args));
		if (args.length === 12) {
			const r = args.slice(3).map(Number);
			return new CFrame(new Vector3(args[0], args[1], args[2]), [r.slice(0, 3), r.slice(3, 6), r.slice(6, 9)]);
		}
		throw new TypeError("CFrame.new takes (), (Vector3), (x, y, z), 12 numbers or (eye, target)");
	}
	static fromMatrix(position, right, up, back = right.Cross(up).Unit) {
		return new CFrame(position, [
			[right.X, up.X, back.X],
			[right.Y, up.Y, back.Y],
			[right.Z, up.Z, back.Z],
		]);
	}
	/** At `eye` looking at `target`, as Roblox's CFrame.lookAt places it (right = look x up, up = right x look). */
	static lookAt(eye, target, up = new Vector3(0, 1, 0)) {
		const look = target.sub(eye).Unit;
		let right = look.Cross(up);
		if (right.Magnitude < 1e-6) right = look.Cross(new Vector3(1, 0, 0));
		right = right.Unit;
		return CFrame.fromMatrix(eye, right, right.Cross(look), look.neg());
	}
	/** Radians about X, then Y, then Z (Roblox's CFrame.Angles): Rx * Ry * Rz. */
	static Angles(rx, ry, rz) {
		return rotX(rx).mul(rotY(ry)).mul(rotZ(rz));
	}
	/** Radians, Y then X then Z (fromOrientation, fromEulerAnglesYXZ): Ry * Rx * Rz. */
	static fromOrientation(rx, ry, rz) {
		return rotY(ry).mul(rotX(rx)).mul(rotZ(rz));
	}
	rotate(v) {
		const r = this.rows;
		return new Vector3(r[0][0] * v.X + r[0][1] * v.Y + r[0][2] * v.Z, r[1][0] * v.X + r[1][1] * v.Y + r[1][2] * v.Z, r[2][0] * v.X + r[2][1] * v.Y + r[2][2] * v.Z);
	}
	/** A CFrame composed after this one, or a point taken from this one's space to the world. */
	mul(other) {
		if (other instanceof Vector3) return this.Position.add(this.rotate(other));
		const a = this.rows;
		const b = other.rows;
		const rows = [0, 1, 2].map((i) => [0, 1, 2].map((j) => a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]));
		return new CFrame(this.Position.add(this.rotate(other.Position)), rows);
	}
	add(offset) {
		return new CFrame(this.Position.add(offset), this.rows);
	}
	sub(offset) {
		return new CFrame(this.Position.sub(offset), this.rows);
	}
	lerp(goal, alpha) {
		// position lerped, rotation taken from the nearer end (a slerp is out of scope here)
		return new CFrame(this.Position.lerp(goal.Position, alpha), alpha < 0.5 ? this.rows : goal.rows);
	}
	Inverse() {
		const t = [0, 1, 2].map((i) => [0, 1, 2].map((j) => this.rows[j][i]));
		return new CFrame(new CFrame(new Vector3(), t).rotate(this.Position).neg(), t);
	}
	column(index) {
		return new Vector3(this.rows[0][index], this.rows[1][index], this.rows[2][index]);
	}
	get RightVector() {
		return this.column(0);
	}
	get UpVector() {
		return this.column(1);
	}
	get LookVector() {
		return this.column(2).neg();
	}
	GetComponents() {
		return [...this.Position.toArray(), ...this.rows[0], ...this.rows[1], ...this.rows[2]];
	}
	toJSON() {
		return { CFrame: { position: this.Position.toArray(), orientation: this.rows } };
	}
}

function rotX(a) {
	const [c, s] = [Math.cos(a), Math.sin(a)];
	return new CFrame(new Vector3(), [
		[1, 0, 0],
		[0, c, -s],
		[0, s, c],
	]);
}
function rotY(a) {
	const [c, s] = [Math.cos(a), Math.sin(a)];
	return new CFrame(new Vector3(), [
		[c, 0, s],
		[0, 1, 0],
		[-s, 0, c],
	]);
}
function rotZ(a) {
	const [c, s] = [Math.cos(a), Math.sin(a)];
	return new CFrame(new Vector3(), [
		[c, -s, 0],
		[s, c, 0],
		[0, 0, 1],
	]);
}

export class UDim2 {
	constructor(xs = 0, xo = 0, ys = 0, yo = 0) {
		Object.assign(this, { xs: +xs, xo: Math.round(xo), ys: +ys, yo: Math.round(yo) });
	}
	static new(xs, xo, ys, yo) {
		return new UDim2(xs, xo, ys, yo);
	}
	static fromScale(xs, ys) {
		return new UDim2(xs, 0, ys, 0);
	}
	static fromOffset(xo, yo) {
		return new UDim2(0, xo, 0, yo);
	}
	toJSON() {
		return {
			UDim2: [
				[this.xs, this.xo],
				[this.ys, this.yo],
			],
		};
	}
}

/** An enum item by name (`Enum.Material.Neon`); r-object looks its number up in its reflection database. An enum property
 * read from r-object (`{"Enum": 0, "name": "Ball"}`) is one too, with its `Name` and `Value` (no EnumType): `valueOf()` is
 * the number, so `shape == 0` holds. */
export class EnumItem {
	constructor(enumType, name, value) {
		Object.assign(this, { EnumType: enumType, Name: name, Value: value });
	}
	toJSON() {
		if (this.Name) return this.EnumType ? `Enum.${this.EnumType}.${this.Name}` : this.Name;
		return { Enum: this.Value };
	}
	toString() {
		return this.EnumType ? `Enum.${this.EnumType}.${this.Name}` : String(this.Name ?? this.Value);
	}
	valueOf() {
		return this.Value;
	}
}

export const Enum = new Proxy({}, { get: (_, type) => (typeof type === "string" ? new Proxy({}, { get: (_, item) => (typeof item === "string" ? new EnumItem(type, item) : undefined) }) : undefined) });

/** A BrickColor by name; on a part it sets the Color it names. */
export class BrickColor {
	constructor(name) {
		this.Name = name;
	}
	static new(name) {
		return new BrickColor(name);
	}
	toJSON() {
		return this.Name;
	}
}

/** The protocol's tagged JSON as JS values. */
export function decode(value, scene) {
	if (value === null || typeof value !== "object" || Array.isArray(value)) return value;
	const keys = Object.keys(value);
	if (keys.length === 2 && "Enum" in value && "name" in value) return new EnumItem(undefined, value.name, value.Enum);
	if (keys.length !== 1) return value;
	const tag = keys[0];
	const inner = value[tag];
	switch (tag) {
		case "Vector3":
			return new Vector3(...inner);
		case "Vector2":
			return new Vector2(...inner);
		case "Color3":
			return new Color3(...inner);
		case "Color3uint8":
			return Color3.fromRGB(...inner);
		case "CFrame":
		case "OptionalCFrame":
			return inner && new CFrame(new Vector3(...inner.position), inner.orientation);
		case "UDim2":
			return new UDim2(inner[0][0], inner[0][1], inner[1][0], inner[1][1]);
		case "Ref":
			return inner === null ? null : scene.instance(inner);
		case "String":
		case "Bool":
		case "Float32":
		case "Float64":
		case "Int32":
		case "Int64":
		case "Content":
		case "ContentId":
		case "BrickColor":
		case "Enum":
			return inner;
		default:
			return value;
	}
}

/** A CFrame value r-object makes as CFrame.lookAt(eye, target) does, for any CFrame property (Vector3s or [x, y, z]). */
export function lookAt(eye, target) {
	return { lookAt: { eye: toPoint(eye), target: toPoint(target) } };
}

/** A render's camera on the wire: a Camera instance by its ref, a CameraSpec with Vector3s as [x, y, z] (a lookAt or
 * cFrame needs no "mode", docs/scene.md "render"), or "stream". */
function toCamera(camera) {
	if (camera?.$ref) return { instance: camera.$ref };
	if (typeof camera === "object") return Object.fromEntries(Object.entries(camera).map(([key, value]) => [key, toPoint(value)]));
	return camera;
}

/** A stream's recording (Scene.record): `frame()` draws a frame into it, `stop()` finishes the video. */
export class Recording {
	constructor(scene, stream, started) {
		this.scene = scene;
		this.stream = stream;
		/** record_start's reply: file, fps, width, height, encoder */
		this.started = started;
		this.file = started.file;
		/** record_stop's reply once stopped: file, frames, duration, fps, width, height, encoder */
		this.result = null;
	}
	/** Draws one frame into the video (no image written); the reply's `recording` counts the frames so far. */
	frame({ camera, exact = false } = {}) {
		return this.scene.call({ op: "record_frame", ...(this.stream ? { stream: this.stream } : {}), ...(camera ? { camera: toCamera(camera) } : {}), ...(exact ? { exact: true } : {}) });
	}
	/** Finishes the video: { file, frames, duration, fps, width, height, encoder }. Stopping again gives the same. */
	async stop() {
		this.result ??= await this.scene.call({ op: "record_stop", ...(this.stream ? { stream: this.stream } : {}) });
		return this.result;
	}
}
if (Symbol.asyncDispose) Recording.prototype[Symbol.asyncDispose] = function () {
	return this.stop();
};

/** An enum item's name for the wire: an EnumItem's Name, or a string as given. */
function enumName(item) {
	return item instanceof EnumItem ? (item.Name ?? item.Value) : item;
}

/** Roblox's TweenInfo: `TweenInfo.new(time, easingStyle, easingDirection, repeatCount, reverses, delayTime)`, with
 * TweenInfo's defaults (1 s, Quad, Out). Styles and directions are Enum items or their names. */
export class TweenInfo {
	constructor(time = 1, easingStyle = Enum.EasingStyle.Quad, easingDirection = Enum.EasingDirection.Out, repeatCount = 0, reverses = false, delayTime = 0) {
		Object.assign(this, { Time: time, EasingStyle: easingStyle, EasingDirection: easingDirection, RepeatCount: repeatCount, Reverses: reverses, DelayTime: delayTime });
	}
	static new(...args) {
		return new TweenInfo(...args);
	}
	toJSON() {
		return { time: this.Time, style: enumName(this.EasingStyle), direction: enumName(this.EasingDirection), repeat: this.RepeatCount, reverses: Boolean(this.Reverses), delay: this.DelayTime };
	}
}

/** A tween (Scene.tween, as TweenService:Create): `await tween.play()` starts it at the scene's clock and r-object moves its
 * properties as `step` moves the clock; `await tween.cancel()` stops it where it is. `PlaybackState`: "Begin",
 * "Playing", "Completed" or "Cancelled" (as last told: play, cancel). */
export class Tween {
	constructor(scene, instance, info, props) {
		Object.assign(this, { scene, Instance: instance, TweenInfo: info, props: { ...props }, PlaybackState: "Begin", id: null });
	}
	async play() {
		const reply = await this.scene.call({ op: "tween", ref: this.Instance.$ref, props: this.props, ...this.TweenInfo.toJSON() });
		this.id = reply.tween;
		this.PlaybackState = "Playing";
		this.scene.moving(this.Instance, Object.keys(this.props));
		return this;
	}
	async cancel() {
		if (this.id !== null) this.PlaybackState = (await this.scene.call({ op: "tween_cancel", tween: this.id })).state;
		return this;
	}
	Play() {
		return this.play();
	}
	Cancel() {
		return this.cancel();
	}
}

/** A KeyframeSequence playing on a rig (inst.animate): r-object poses the rig's joints as `step` moves the clock.
 * `await track.stop({ fade })` fades it out (0.1 s, as AnimationTrack:Stop). `Length`, `Looped` as r-object read them. */
export class AnimationTrack {
	constructor(scene, reply) {
		Object.assign(this, { scene, id: reply.track, Length: reply.length, Looped: reply.looped, IsPlaying: true });
	}
	async stop({ fade } = {}) {
		const reply = await this.scene.call({ op: "animate_stop", track: this.id, ...(fade != null ? { fade } : {}) });
		this.IsPlaying = reply.state !== "Stopped";
		this.scene.forget();
		return this;
	}
	Stop(fade) {
		return this.stop({ fade });
	}
}

function toPoint(point) {
	return point instanceof Vector3 ? point.toArray() : point;
}

/** A request as its JSON line. NaN and infinities have no JSON form (JSON.stringify would write null, which r-object reads as
 * another value or refuses with an unclear error): refused here with `bad_value`, before anything is sent. */
function toLine(request) {
	return JSON.stringify(request, (key, value) => {
		if (typeof value === "number" && !Number.isFinite(value)) {
			const props = request.props ?? request.attributes;
			const names = props && typeof props === "object" ? Object.keys(props) : [];
			throw new RObjectError("bad_value", `${value} cannot be sent: NaN and infinite numbers have no JSON form`, { ref: request.ref, property: names.length === 1 ? names[0] : undefined });
		}
		return value;
	});
}

/** A reply that answers no waiting request by its id, as the error of the oldest one waiting. */
function unmatched(message) {
	const error = message.error;
	const [code, text] = error && typeof error === "object" ? [error.code ?? "io", error.message ?? ""] : ["io", error != null ? String(error) : JSON.stringify(message).slice(0, 200)];
	const what = message.id == null ? "with no id" : `with the id ${JSON.stringify(message.id)}, which no waiting request has`;
	return { ok: false, error: { code, message: `r-object sent a reply ${what}, taken as the answer to the oldest waiting request: ${text}` } };
}

// ------------------------------------------------------------------------------------------------ transport

/** The r-object binary: $R_OBJECT_BIN, else this checkout's target/release build, else `r-object` on the PATH. */
export function findRObject() {
	if (process.env.R_OBJECT_BIN) return process.env.R_OBJECT_BIN;
	const exe = process.platform === "win32" ? "r-object.exe" : "r-object";
	const built = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "target", "release", exe);
	return existsSync(built) ? built : "r-object";
}

/** `r-object scene` as a child process. A Transport is { send(line), onLine(callback), onClose(callback), close(), tail() }. */
export class StdioTransport {
	constructor({ rObject = findRObject(), offline = true, stateDir, args = [], env } = {}) {
		const argv = ["scene", ...(offline ? ["--offline"] : []), ...(stateDir ? ["--state-dir", stateDir] : []), ...args];
		this.child = spawn(rObject, argv, { stdio: ["pipe", "pipe", "pipe"], windowsHide: true, env: env ?? process.env });
		this.stderr = [];
		// stderr read as it comes (the last lines kept for errors), so a chatty r-object never blocks
		createInterface({ input: this.child.stderr }).on("line", (line) => {
			this.stderr.push(line);
			if (this.stderr.length > 200) this.stderr.shift();
		});
		this.exited = new Promise((resolve) => this.child.on("close", resolve));
		this.child.on("error", (error) => this.stderr.push(String(error)));
	}
	send(line) {
		this.child.stdin.write(line + "\n");
	}
	onLine(callback) {
		createInterface({ input: this.child.stdout }).on("line", callback);
	}
	onClose(callback) {
		this.child.on("close", callback);
	}
	tail() {
		return this.stderr.join("\n");
	}
	async close() {
		this.child.stdin.end();
		await this.exited;
	}
}

// ------------------------------------------------------------------------------------------------ scene

let current = null;

export class Scene {
	/** `timeout`: milliseconds a call waits for its reply before it rejects with RObjectError "timeout" (default: as long as
	 * r-object runs). */
	constructor(transport, name = "main", { timeout } = {}) {
		this.transport = transport;
		this.name = name;
		this.timeout = timeout;
		this.nextId = 0;
		this.nextRef = 0;
		this.queue = [];
		// the requests sent and not answered yet, oldest first (a Map keeps its order)
		this.waiting = new Map();
		this.instances = new Map();
		// what tweens and animations move, whose copies go stale as the clock moves: property names by instance ref, and
		// whether a rig is animated (every part's CFrame then)
		this.tweened = new Map();
		this.animated = false;
		this.warnings = [];
		this.closed = false;
		transport.onLine((line) => this.#receive(line));
		transport.onClose?.(() => {
			this.closed = true;
			for (const [, { reject, timer }] of this.waiting) {
				clearTimeout(timer);
				reject(new RObjectError("io", "r-object closed its output\n" + (transport.tail?.() ?? "")));
			}
			this.waiting.clear();
		});
		current = this;
	}

	/** Starts `r-object scene` and makes a new scene in it; `transport` replaces the child process (tests). */
	static async open({ rObject, offline = true, kind = "place", lighting = "default", materials = "2022", stateDir, transport, timeout } = {}) {
		const scene = new Scene(transport ?? new StdioTransport({ rObject, offline, stateDir }), "main", { timeout });
		const hello = await scene.call({ op: "hello", protocol: PROTOCOL });
		scene.adapter = hello.adapter;
		await scene.call({ op: "new", kind, lighting, materials });
		if (kind === "place") {
			// a new place's CurrentCamera is the reserved "Camera", made with a FieldOfView of 70: no round trip to read them
			const camera = scene.instance("Camera", "Camera");
			camera.$props.FieldOfView = 70;
			scene.Workspace.$props.CurrentCamera = camera;
		}
		return scene;
	}

	#receive(line) {
		if (!line.trim()) return;
		let message;
		try {
			message = JSON.parse(line);
		} catch {
			return;
		}
		if (message === null || typeof message !== "object" || Array.isArray(message)) message = { error: { code: "io", message: `a line that is not a reply: ${line.slice(0, 200)}` } };
		if ("event" in message && !("id" in message)) {
			if (message.event === "warning") this.warnings.push(message.message);
			return;
		}
		// replies come in request order: one without an id, or with an id no request has, answers the oldest request still
		// waiting, which fails with what it says rather than wait for a reply that will not come
		let id = message.id;
		if (!this.waiting.has(id)) {
			const oldest = this.waiting.keys().next();
			if (oldest.done) return;
			id = oldest.value;
			message = unmatched(message);
		}
		const pending = this.waiting.get(id);
		this.waiting.delete(id);
		clearTimeout(pending.timer);
		if (pending.abandoned) return;
		if (message.ok) pending.resolve(message);
		else pending.reject(typeof message.error === "object" ? RObjectError.of(message.error) : new RObjectError("internal", String(message.error)));
	}

	#send(request) {
		if (this.closed) throw new RObjectError("io", "r-object is gone\n" + (this.transport.tail?.() ?? ""));
		const id = this.nextId + 1;
		const message = { ...request, id };
		if (this.name !== "main" && !message.scene) message.scene = this.name;
		const line = toLine(message);
		this.nextId = id;
		const reply = new Promise((resolve, reject) => {
			const pending = { resolve, reject, abandoned: false, timer: undefined };
			if (this.timeout != null) {
				pending.timer = setTimeout(() => {
					// kept in its place among the waiting, so the replies after it still go where they belong; its own is dropped
					pending.abandoned = true;
					reject(new RObjectError("timeout", `no reply from r-object in ${this.timeout} ms\n` + (this.transport.tail?.() ?? "")));
				}, this.timeout);
			}
			this.waiting.set(id, pending);
		});
		// (a write's rejection is awaited by `call`; keep an unawaited one from being reported as unhandled)
		reply.catch(() => {});
		this.transport.send(line);
		return reply;
	}

	#sendQueue() {
		if (!this.queue.length) return null;
		const ops = this.queue;
		this.queue = [];
		return this.#send({ op: "batch", ops });
	}

	enqueue(op) {
		toLine(op);
		this.queue.push(op);
	}

	/** Sends the queued writes and `request` together; an error in the writes throws first. */
	async call(request) {
		toLine(request);
		const writes = this.#sendQueue();
		const reply = this.#send(request);
		if (writes) await writes;
		return reply;
	}

	/** Sends the queued writes and waits for them. */
	async flush() {
		const writes = this.#sendQueue();
		if (writes) await writes;
	}

	newRef() {
		return `i${++this.nextRef}`;
	}

	instance(ref, className) {
		let instance = this.instances.get(ref);
		if (!instance) {
			instance = makeInstance(this, ref, className);
			this.instances.set(ref, instance);
		}
		return instance;
	}

	get game() {
		return this.instance("game", "DataModel");
	}
	get Workspace() {
		return this.instance("Workspace", "Workspace");
	}
	get Lighting() {
		return this.instance("Lighting", "Lighting");
	}
	get MaterialService() {
		return this.instance("MaterialService", "MaterialService");
	}
	GetService(name) {
		return this.instance(name, name);
	}
	/** three.js-style handle on the Workspace's CurrentCamera. */
	get camera() {
		const scene = this;
		return {
			/** Aims the CurrentCamera from `eye` at `target`: r-object places it as CFrame.lookAt does, as its render's lookAt
			 * camera is placed. */
			lookAt(eye, target) {
				const camera = scene.Workspace.CurrentCamera;
				scene.enqueue({ op: "set", ref: camera.$ref, props: { CFrame: lookAt(eye, target) } });
				for (const name of ["CFrame", "Position", "Orientation"]) delete camera.$props[name];
			},
			get fov() {
				return scene.Workspace.CurrentCamera.FieldOfView;
			},
			set fov(degrees) {
				scene.Workspace.CurrentCamera.FieldOfView = degrees;
			},
		};
	}
	/** three.js's scene.add: puts `instance` in the Workspace (or `parent`). */
	add(instance, parent = this.Workspace) {
		instance.Parent = parent;
		return instance;
	}

	/** Draws the scene: { out, width, height, ids, camera (a CameraSpec or a Camera instance), exact, stream, bytes, format }.
	 * `bytes: true`: no file; the image comes back in the reply's `bytes` (a Buffer), the PNG (also `png`) or, with
	 * `format: "rgba"`, the raw pixels (width * height * 4, rows top first). At most 64 MiB (docs/scene.md). */
	async render({ out, width = 800, height = 600, ids = false, camera, exact = false, stream, msaa, base64 = false, bytes = false, format = "png", ...view } = {}) {
		const request = { op: "render", view: { ...view, width, height, ...(ids ? { ids: true } : {}), ...(msaa ? { msaa } : {}) }, exact };
		if (stream) request.stream = stream;
		if (camera) request.camera = toCamera(camera);
		const inline = bytes || base64;
		if (inline) request.out = { base64: true, ...(format !== "png" ? { format } : {}) };
		else if (out) request.out = { file: path.resolve(out) };
		const reply = await this.call(request);
		if (inline) {
			reply.bytes = Buffer.from(reply.data, "base64");
			delete reply.data;
			if ((reply.format ?? "png") === "png") reply.png = reply.bytes;
		}
		return reply;
	}

	/** Starts recording the stream's frames into a video (`file`: .mp4, .webm or .gif, through ffmpeg): every render of the
	 * stream goes in, and `clip.frame()` draws one for it alone; `await clip.stop()` finishes it ({ file, frames,
	 * duration, .. }). With `await using clip = await game.record(..)` it stops at the end of the block.
	 * { fps = 30, width, height, camera, stream, ...view } */
	async record(file, { fps = 30, width = 800, height = 600, camera, stream, ...view } = {}) {
		const request = { op: "record_start", out: path.resolve(file), fps, view: { ...view, width, height } };
		if (stream) request.stream = stream;
		if (camera) request.camera = toCamera(camera);
		return new Recording(this, stream, await this.call(request));
	}

	/** Moves the scene's clock by `dt` seconds, or to `{ time }`: its emitters, beams and stars are drawn at that moment from
	 * then on (docs/scene.md "step"). Resolves to the new time. */
	async step(dt) {
		const request = typeof dt === "object" && dt !== null ? { op: "step", ...dt } : { op: "step", dt };
		const { time } = await this.call(request);
		this.forget();
		return time;
	}

	/** TweenService:Create(instance, info, props): a Tween to `await tween.play()` (`info`: a TweenInfo, or its time in
	 * seconds). */
	tween(instance, info, props) {
		return new Tween(this, instance, info instanceof TweenInfo ? info : new TweenInfo(info), props);
	}

	/** Notes properties a tween moves: their copies are dropped now and at each step. */
	moving(instance, names) {
		const moved = this.tweened.get(instance.$ref) ?? new Set();
		const placed = ["CFrame", "Position", "Orientation", "Rotation"];
		for (const name of names) for (const each of placed.includes(name) ? placed : [name]) moved.add(each);
		this.tweened.set(instance.$ref, moved);
		this.forget();
	}

	/** Drops the copies of what tweens and animations move, so they are read from r-object again. */
	forget() {
		for (const [ref, names] of this.tweened) {
			const instance = this.instances.get(ref);
			if (instance) for (const name of names) delete instance.$props[name];
		}
		if (this.animated) for (const instance of this.instances.values()) for (const name of ["CFrame", "Position", "Orientation", "Rotation"]) delete instance.$props[name];
	}

	/** What is drawn at pixel (x, y) of the last frame: { Instance, Position, Distance, Path, ClassName }, or null. */
	async pick(x, y, { stream } = {}) {
		const { hits } = await this.call({ op: "pick", points: [[x, y]], ...(stream ? { stream } : {}) });
		const hit = hits[0];
		if (!hit) return null;
		const instance = hit.ref ? this.instance(hit.ref, hit.class) : null;
		if (instance && hit.name != null && !("Name" in instance.$props)) instance.$props.Name = hit.name;
		return { Instance: instance, Position: hit.position ? new Vector3(...hit.position) : null, Distance: hit.distance, Path: hit.path, ClassName: hit.class };
	}

	/** Saves the scene (or `instances`) as .rbxm, .rbxmx, .rbxl, .rbxlx or .glb (binary glTF for three.js; `scale` metres
	 * a stud, default 0.28, Roblox's). */
	async save(file, instances, format, { scale } = {}) {
		return this.call({ op: "save", path: path.resolve(file), ...(instances ? { refs: instances.map((i) => i.$ref) } : {}), ...(format ? { format } : {}), ...(scale != null ? { scale } : {}) });
	}

	/** Puts a model or place file in under `parent` (default the Workspace), or with mode "replace" in place of the scene.
	 * A .gltf or .glb comes in as a Model of MeshParts (`scale` metres a stud, default 0.28). */
	async load(file, { parent, mode = "add", scale } = {}) {
		if (mode === "replace") this.instances.clear();
		return this.items(await this.call({ op: "load", path: path.resolve(file), mode, ...(parent ? { parent: parent.$ref } : {}), ...(scale != null ? { scale } : {}) }));
	}

	async find(dotted) {
		const found = this.items(await this.call({ op: "find", path: dotted }));
		return found[0] ?? null;
	}
	/** The instances a load or find reply names, each told its Name and ClassName (`items`). */
	items({ refs, items }) {
		return (items ?? refs.map((ref) => ({ ref }))).map(({ ref, name, class: className }) => {
			const instance = this.instance(ref, className);
			if (name != null && !("Name" in instance.$props)) instance.$props.Name = name;
			return instance;
		});
	}
	/** The properties of a class (types, defaults, enum items); `brief`: only those drawn or commonly scripted. */
	describe(className, { brief = false } = {}) {
		return this.call({ op: "describe", class: className, ...(brief ? { brief: true } : {}) });
	}
	stats() {
		return this.call({ op: "stats" });
	}

	/** Sends what is queued and ends the process. */
	async close() {
		try {
			if (!this.closed) await this.flush();
		} finally {
			await this.transport.close();
			if (current === this) current = null;
		}
	}
}

const METHODS = new Set(["get", "Destroy", "Clone", "FindFirstChild", "FindFirstChildOfClass", "GetChildren", "GetDescendants", "SetAttribute", "animate"]);

function makeInstance(scene, ref, className) {
	const state = { scene, ref, className, props: {} };
	const methods = {
		/** A property read from r-object (the queued writes sent first). `get()`: an object of every stored property;
		 * `get({ all: true })`: of every property the class has, defaults filled in. */
		async get(name) {
			if (name === undefined || (typeof name === "object" && name !== null)) {
				const reply = await scene.call({ op: "get", ref, ...(name?.all ? { all: true } : {}) });
				return Object.fromEntries(Object.entries(reply.props).map(([key, value]) => [key, decode(value, scene)]));
			}
			const reply = await scene.call({ op: "get", ref, props: [name] });
			const value = decode(reply.props[name], scene);
			state.props[name] = value;
			return value;
		},
		SetAttribute(name, value) {
			scene.enqueue({ op: "set", ref, attributes: { [name]: value ?? null } });
		},
		/** Plays a KeyframeSequence on this rig (a Model, or its Humanoid, AnimationController or Animator) from the
		 * scene's clock, as Animator:LoadAnimation(..):Play(fade, weight, speed) does: `animation` is a KeyframeSequence
		 * instance or a .rbxm / .rbxmx path. Resolves to its AnimationTrack. { looped, speed, weight, fade } */
		async animate(animation, { looped, speed, weight, fade } = {}) {
			const options = Object.fromEntries(Object.entries({ looped, speed, weight, fade }).filter(([, value]) => value != null));
			const reply = await scene.call({ op: "animate", ref, animation: animation?.$ref ?? path.resolve(animation), ...options });
			scene.animated = true;
			scene.forget();
			return new AnimationTrack(scene, reply);
		},
		Destroy() {
			scene.enqueue({ op: "destroy", ref });
			scene.instances.delete(ref);
		},
		Clone(parent) {
			const copyRef = scene.newRef();
			const copy = scene.instance(copyRef, state.className);
			for (const [name, value] of Object.entries(state.props)) if (name !== "Parent") copy.$props[name] = value;
			if (parent) copy.$props.Parent = parent;
			else if ("Parent" in state.props) copy.$props.Parent = state.props.Parent;
			scene.enqueue({ op: "clone", ref, as: copyRef, ...(parent ? { parent: parent.$ref } : {}) });
			return copy;
		},
		async FindFirstChild(name, recursive = false) {
			const { refs } = await scene.call({ op: "find", under: ref, name, recursive });
			return refs.length ? scene.instance(refs[0]) : null;
		},
		async FindFirstChildOfClass(cls) {
			const { refs } = await scene.call({ op: "find", under: ref, class: cls });
			return refs.length ? scene.instance(refs[0]) : null;
		},
		async GetChildren() {
			const { nodes } = await scene.call({ op: "tree", ref, depth: 1 });
			return nodes.map((node) => {
				const child = scene.instance(node.ref, node.class);
				if (!("Name" in child.$props)) child.$props.Name = node.name;
				return child;
			});
		},
		async GetDescendants() {
			const { refs } = await scene.call({ op: "find", under: ref, recursive: true });
			return refs.map((r) => scene.instance(r));
		},
	};
	return new Proxy(state, {
		get(target, name) {
			if (typeof name !== "string") return undefined;
			if (name === "$ref") return ref;
			if (name === "$props") return target.props;
			if (name === "$scene") return scene;
			if (name === "ClassName" && target.className) return target.className;
			if (name === "toJSON") return () => ({ Ref: ref });
			if (name === "then") return undefined; // not a thenable
			if (METHODS.has(name)) return methods[name];
			if (name in target.props) return target.props[name];
			throw new RObjectError("bad_request", `${target.className ?? "instance"} ${ref}: ${name} has not been read; use \`await inst.get(${JSON.stringify(name)})\``);
		},
		set(target, name, value) {
			scene.enqueue({ op: "set", ref, props: { [name]: value ?? null } });
			target.props[name] = value;
			if (["Position", "Orientation", "Rotation"].includes(name)) delete target.props.CFrame;
			if (name === "CFrame") {
				delete target.props.Position;
				delete target.props.Orientation;
			}
			return true;
		},
		has(target, name) {
			return name in target.props;
		},
	});
}

export const Instance = {
	/** Instance.new("Part", parent, { Name: "Ball" }): made in `parent`'s scene (or the latest opened); without a
	 * parent, in the Workspace. */
	new(className, parent, props = {}) {
		const scene = parent?.$scene ?? current;
		if (!scene) throw new RObjectError("bad_request", "no scene: open one with Scene.open() first");
		const ref = scene.newRef();
		scene.enqueue({ op: "create", class: className, ref, ...(parent ? { parent: parent.$ref } : {}), ...(Object.keys(props).length ? { props } : {}) });
		const instance = scene.instance(ref, className);
		Object.assign(instance.$props, { Name: className, ...props });
		if (parent) instance.$props.Parent = parent;
		return instance;
	},
};
