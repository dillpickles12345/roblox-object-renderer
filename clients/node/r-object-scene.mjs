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
import { createServer } from "node:http";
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

// ops that change nothing a frame shows: a live viewer does not draw again after them
const READ_OPS = new Set(["render", "pick", "get", "find", "tree", "describe", "stats", "hello", "save", "record_start", "record_frame", "record_stop", "release"]);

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
		// live viewers (game.view), told of every change; a queued write that failed when a viewer's frame sent it,
		// thrown at the program's next call
		this.viewers = [];
		this.writeError = null;
		this.lastWrite = 0;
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
		this.lastWrite = Date.now();
		this.touch();
	}

	/** The scene changed (or will once the queue is sent): its viewers draw a new frame. */
	touch() {
		for (const viewer of this.viewers) viewer.touch();
	}

	#throwWriteError() {
		const error = this.writeError;
		this.writeError = null;
		if (error) throw error;
	}

	/** Sends the queued writes and `request` together; an error in the writes throws first. `quietWrites` (a viewer's
	 * frame): an error in the writes is kept for the program's next call instead. */
	async call(request, { quietWrites = false } = {}) {
		toLine(request);
		if (!quietWrites) this.#throwWriteError();
		const writes = this.#sendQueue();
		const reply = this.#send(request);
		if (!READ_OPS.has(request.op)) this.touch();
		if (writes) {
			if (quietWrites) {
				try {
					await writes;
				} catch (error) {
					this.writeError = error;
				}
			} else await writes;
		}
		return reply;
	}

	/** Sends the queued writes and waits for them. */
	async flush() {
		this.#throwWriteError();
		const writes = this.#sendQueue();
		if (writes) await writes;
	}

	/** A live view of the scene in a browser: a Viewer serving one page on http://127.0.0.1:`port`/ (0: a free port;
	 * `viewer.url`), opened in the default browser unless `open: false`. Drag orbits, right- or shift-drag pans, the
	 * wheel zooms, a double-click picks; every change the program makes (set, create, tween, step, ..) draws a new frame.
	 * The frame follows the window's size unless `width` and `height` are given. `controls`: an OrbitControls (default:
	 * from the CurrentCamera's view, aimed at what is under its centre). It draws on a stream of its own and never moves
	 * the CurrentCamera. `await viewer.close()` (or the scene's close) stops it; until then it keeps Node running.
	 * { port = 0, open = true, width, height, controls, maxFps = 60 } */
	async view({ port = 0, open = true, width, height, controls, maxFps = 60 } = {}) {
		const viewer = new Viewer(this, { width, height, controls, maxFps });
		await viewer.listen(port);
		if (open) openBrowser(viewer.url);
		return viewer;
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
		for (const viewer of [...this.viewers]) await viewer.close();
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

// ------------------------------------------------------------------------------------------------ orbit controls

const EPS = 1e-6;

function toVector(point) {
	return point instanceof Vector3 ? new Vector3(point.X, point.Y, point.Z) : new Vector3(...point);
}

function spherical(offset) {
	const radius = offset.Magnitude;
	if (radius === 0) return [0, 0, 0];
	return [radius, Math.atan2(offset.X, offset.Z), Math.acos(Math.max(-1, Math.min(1, offset.Y / radius)))];
}

/** three.js's OrbitControls as pure math: an eye circling a `target` (Y up), turned by angles, panned across the screen
 * and zoomed toward the target. `camera()` is the render camera ({ mode: "lookAt", eye, target, fov }), so
 * `game.render({ camera: controls.camera() })` draws the view without moving the scene's CurrentCamera.
 *
 *   const controls = new OrbitControls({ eye: [10, 8, 10], target: [0, 1, 0] });
 *   controls.rotate(Math.PI / 2, 0); // as a drag to the right: the eye goes a quarter turn round
 *   controls.zoom(2);                // half as far from the target
 *
 * Angles are three.js's spherical ones about the target: `azimuth` round the Y axis (0 on +Z, +PI/2 on +X) and `polar`
 * down from +Y (PI/2 level with the target). Limits: minDistance / maxDistance, minPolarAngle / maxPolarAngle,
 * minAzimuthAngle / maxAzimuthAngle (radians, wrapped as three.js wraps them). With `enableDamping`, rotate and pan only
 * gather movement and each `update()` (once a frame, while `moving`) applies `dampingFactor` of what is left; without it
 * each call moves the camera at once. */
export class OrbitControls {
	constructor({ eye = [10, 8, 10], target = [0, 0, 0], fov = 70, minDistance = 0, maxDistance = Infinity, minPolarAngle = 0, maxPolarAngle = Math.PI, minAzimuthAngle = -Infinity, maxAzimuthAngle = Infinity, enableDamping = false, dampingFactor = 0.05, rotateSpeed = 1, panSpeed = 1, zoomSpeed = 1, height = 600 } = {}) {
		Object.assign(this, { eye: toVector(eye), target: toVector(target), fov, minDistance, maxDistance, minPolarAngle, maxPolarAngle, minAzimuthAngle, maxAzimuthAngle, enableDamping, dampingFactor, rotateSpeed, panSpeed, zoomSpeed, height });
		this.deltaAzimuth = 0;
		this.deltaPolar = 0;
		this.panOffset = new Vector3();
		this.scale = 1;
		this.update();
	}
	/** Controls looking as a camera CFrame (12 components, as a render reply's `camera` gives them) looks, the target
	 * `distance` studs in front (default: where the view meets the ground plane Y = 0, else 20 studs). */
	static fromCFrame(components, fov = 70, distance, options = {}) {
		const eye = new Vector3(components[0], components[1], components[2]);
		const look = new Vector3(-components[5], -components[8], -components[11]).Unit;
		if (!(distance > 0)) distance = Math.min(Math.max(look.Y < -0.05 && eye.Y > 0 ? -eye.Y / look.Y : 20, 1), 1000);
		return new OrbitControls({ ...options, eye, target: eye.add(look.mul(distance)), fov });
	}
	/** Places the eye (and the target), within the limits; movement still gliding is dropped. */
	set(eye, target) {
		this.eye = toVector(eye);
		if (target) this.target = toVector(target);
		this.deltaAzimuth = this.deltaPolar = 0;
		this.panOffset = new Vector3();
		this.scale = 1;
		this.update();
		return this;
	}
	get distance() {
		return this.eye.sub(this.target).Magnitude;
	}
	get azimuth() {
		return spherical(this.eye.sub(this.target))[1];
	}
	get polar() {
		return spherical(this.eye.sub(this.target))[2];
	}
	/** Whether damped movement is still to come (call update() again). */
	get moving() {
		return Boolean(this.deltaAzimuth || this.deltaPolar || this.panOffset.Magnitude);
	}
	#changed() {
		return this.enableDamping ? false : this.update();
	}
	/** Turns the view as a drag by these angles (radians) does in three.js: `dx` to the right takes the eye the other way
	 * round the target (azimuth - dx), `dy` down raises it (polar - dy). */
	rotate(dx, dy) {
		this.deltaAzimuth -= dx;
		this.deltaPolar -= dy;
		return this.#changed();
	}
	/** rotate() for a mouse drag of `dx`, `dy` pixels: the viewport's height is a full turn (three.js's rule). */
	drag(dx, dy) {
		const turn = (2 * Math.PI * this.rotateSpeed) / Math.max(1, this.height);
		return this.rotate(dx * turn, dy * turn);
	}
	/** Slides the eye and the target across the screen so the point at the target follows a drag of `dx`, `dy` pixels
	 * (right and down) in a viewport `height` pixels tall. */
	pan(dx, dy) {
		const look = this.target.sub(this.eye).Unit;
		let right = look.Cross(new Vector3(0, 1, 0));
		if (right.Magnitude < 1e-9) right = look.Cross(new Vector3(1, 0, 0));
		right = right.Unit;
		const up = right.Cross(look);
		const perPixel = ((2 * this.distance * Math.tan((this.fov * Math.PI) / 360)) / Math.max(1, this.height)) * this.panSpeed;
		this.panOffset = this.panOffset.add(right.mul(-dx * perPixel)).add(up.mul(dy * perPixel));
		return this.#changed();
	}
	/** Moves the eye toward the target: the distance is divided by `factor` (2: half as far; 0.5: twice as far). */
	zoom(factor) {
		if (factor > 0 && Number.isFinite(factor)) this.scale /= factor ** this.zoomSpeed;
		// with damping too, the next update() applies a zoom whole, as three.js does
		return this.#changed();
	}
	/** Applies the gathered movement within the limits and places the eye. Returns whether the camera moved. With damping,
	 * call it once a frame while `moving`. */
	update() {
		let [radius, azimuth, polar] = spherical(this.eye.sub(this.target));
		const share = this.enableDamping ? this.dampingFactor : 1;
		azimuth += this.deltaAzimuth * share;
		polar += this.deltaPolar * share;
		let [low, high] = [this.minAzimuthAngle, this.maxAzimuthAngle];
		if (Number.isFinite(low) && Number.isFinite(high)) {
			const wrap = (angle) => (angle < -Math.PI ? angle + 2 * Math.PI : angle > Math.PI ? angle - 2 * Math.PI : angle);
			[low, high] = [wrap(low), wrap(high)];
			if (low <= high) azimuth = Math.max(low, Math.min(high, azimuth));
			else azimuth = azimuth > (low + high) / 2 ? Math.max(low, azimuth) : Math.min(high, azimuth);
		}
		polar = Math.max(this.minPolarAngle, Math.min(this.maxPolarAngle, polar));
		polar = Math.max(EPS, Math.min(Math.PI - EPS, polar));
		const target = this.target.add(this.panOffset.mul(share));
		radius = Math.max(this.minDistance, Math.min(this.maxDistance, radius * this.scale));
		const eye = target.add(new Vector3(radius * Math.sin(polar) * Math.sin(azimuth), radius * Math.cos(polar), radius * Math.sin(polar) * Math.cos(azimuth)));
		const moved = eye.sub(this.eye).Dot(eye.sub(this.eye)) > EPS || target.sub(this.target).Dot(target.sub(this.target)) > EPS;
		this.eye = eye;
		this.target = target;
		this.scale = 1;
		if (this.enableDamping) {
			const keep = 1 - this.dampingFactor;
			this.deltaAzimuth *= keep;
			this.deltaPolar *= keep;
			this.panOffset = this.panOffset.mul(keep);
			if (Math.abs(this.deltaAzimuth) < 1e-7 && Math.abs(this.deltaPolar) < 1e-7 && this.panOffset.Magnitude < 1e-7) {
				this.deltaAzimuth = this.deltaPolar = 0;
				this.panOffset = new Vector3();
			}
		} else {
			this.deltaAzimuth = this.deltaPolar = 0;
			this.panOffset = new Vector3();
		}
		return moved;
	}
	/** The render camera: { mode: "lookAt", eye: [x, y, z], target: [x, y, z], fov: degrees }. */
	camera() {
		return { mode: "lookAt", eye: this.eye.toArray(), target: this.target.toArray(), fov: this.fov };
	}
	/** Aims the scene's CurrentCamera as these controls look (its CFrame and FieldOfView). */
	apply(scene) {
		scene.camera.lookAt(this.eye, this.target);
		scene.Workspace.CurrentCamera.FieldOfView = this.fov;
	}
}

// ------------------------------------------------------------------------------------------------ live viewer

let viewStreams = 0;

/** A number from the page, finite and within bounds (0 when it is not one). */
function pageNumber(value, low = -1e5, high = 1e5) {
	const number = Number(value);
	return Number.isFinite(number) ? Math.max(low, Math.min(high, number)) : 0;
}

/** Opens `url` in the default browser, without a console window. */
function openBrowser(url) {
	const [command, args] = process.platform === "win32" ? ["cmd", ["/c", "start", "", url]] : process.platform === "darwin" ? ["open", [url]] : ["xdg-open", [url]];
	try {
		spawn(command, args, { detached: true, stdio: "ignore", windowsHide: true }).on("error", () => {}).unref();
	} catch {
		// no browser to open: the URL is still printed by whoever asked
	}
}

/** A live view of a scene in a browser (game.view): one page on 127.0.0.1 showing the newest frame, drawn again whenever
 * the program changes the scene or the page turns the camera.
 *
 * - The page: drag orbits, right-, middle- or shift-drag pans, the wheel zooms, a double-click picks (the part's name,
 *   class, ref and path); frame time and fps in the top left corner.
 * - Frames are drawn on a stream of the viewer's own (`stream`) from `controls` (an OrbitControls), so the
 *   CurrentCamera, the main stream and its recordings are untouched. They come as PNGs from r-object's memory and go to the
 *   page as Server-Sent Events. One frame is drawn at a time.
 * - The queued writes go with the next frame; an error in them is thrown at the program's next call.
 * - `frame` is the newest frame ({ gen, png (base64), ms, r_object_ms, fps, width, height, time, camera, error });
 *   `await waitFrame(after)` waits for a newer one. */
export class Viewer {
	constructor(scene, { width, height, controls, maxFps = 60, stream } = {}) {
		this.scene = scene;
		this.stream = stream ?? `view${++viewStreams}`;
		this.follow = !(width && height);
		this.width = Math.round(width || 800);
		this.height = Math.round(height || 600);
		this.maxFps = maxFps;
		/** the OrbitControls frames are drawn from (null until the first frame aims them at the CurrentCamera's view) */
		this.controls = controls ?? null;
		this.home = controls ? [controls.eye, controls.target] : null;
		this.frame = null;
		this.frames = 0;
		this.error = null;
		this.closed = false;
		this.dirty = true;
		this.times = [];
		this.clients = new Set();
		this.waiters = new Set();
		this.wake = null;
	}

	async listen(port = 0) {
		this.server = createServer((request, response) => this.#handle(request, response));
		await new Promise((resolve, reject) => {
			this.server.once("error", reject);
			this.server.listen(port, "127.0.0.1", resolve);
		});
		this.port = this.server.address().port;
		this.url = `http://127.0.0.1:${this.port}/`;
		this.scene.viewers.push(this);
		this.done = this.#run();
		return this;
	}

	/** Draws a new frame (the scene's changes are noticed by themselves). */
	touch() {
		this.dirty = true;
		const wake = this.wake;
		this.wake = null;
		wake?.();
	}
	redraw() {
		this.touch();
	}

	/** Moves the view (the controls' eye and target) and draws it. */
	lookAt(eye, target) {
		if (this.controls) this.controls.set(eye, target);
		else {
			this.controls = new OrbitControls({ eye, target, height: this.height });
			this.home = [this.controls.eye, this.controls.target];
		}
		this.touch();
	}

	/** The newest frame's PNG as a Buffer (null before the first). */
	png() {
		return this.frame?.png ? Buffer.from(this.frame.png, "base64") : null;
	}

	/** Resolves to a frame newer than generation `after` (default: the newest now), or null after `timeout` ms. */
	waitFrame(after = this.frame?.gen ?? 0, timeout = 30000) {
		if (this.frame && this.frame.gen > after) return Promise.resolve(this.frame);
		return new Promise((resolve) => {
			const waiter = { after, resolve, timer: setTimeout(() => (this.waiters.delete(waiter), resolve(null)), timeout) };
			this.waiters.add(waiter);
		});
	}

	/** Stops drawing, closes the page's connections and the server. */
	async close() {
		if (this.closed) return;
		this.closed = true;
		this.touch();
		for (const response of this.clients) response.end();
		this.clients.clear();
		for (const waiter of this.waiters) clearTimeout(waiter.timer), waiter.resolve(null);
		this.waiters.clear();
		this.scene.viewers = this.scene.viewers.filter((viewer) => viewer !== this);
		this.server.closeAllConnections?.();
		await new Promise((resolve) => this.server.close(() => resolve()));
		await this.done;
	}

	async #settle() {
		// while the program is still queueing writes, wait for a 30 ms pause (at most 0.2 s)
		const deadline = Date.now() + 200;
		while (this.scene.queue.length && !this.closed) {
			const now = Date.now();
			const quiet = now - this.scene.lastWrite;
			if (quiet >= 30 || now >= deadline) return;
			await sleep(Math.min(30 - quiet, deadline - now));
		}
	}

	async #aim() {
		const scene = this.scene;
		const reply = await scene.call({ op: "render", view: { width: this.width, height: this.height }, stream: this.stream, out: { none: true } }, { quietWrites: true });
		const { hits } = await scene.call({ op: "pick", points: [[Math.floor(this.width / 2), Math.floor(this.height / 2)]], stream: this.stream }, { quietWrites: true });
		if (!this.controls) {
			this.controls = OrbitControls.fromCFrame(reply.camera.components, reply.camera.fov ?? 70, hits[0]?.distance, { height: this.height });
			this.home = [this.controls.eye, this.controls.target];
		}
	}

	async #run() {
		while (!this.closed) {
			if (!this.dirty) {
				await new Promise((resolve) => (this.wake = resolve));
				continue;
			}
			this.dirty = false;
			await this.#settle();
			if (this.closed) break;
			const started = performance.now();
			let reply, camera, gliding, size;
			try {
				if (!this.controls) await this.#aim();
				this.controls.height = this.height;
				gliding = this.controls.enableDamping ? this.controls.update() : false;
				camera = this.controls.camera();
				size = [this.width, this.height];
				reply = await this.scene.call({ op: "render", view: { width: size[0], height: size[1] }, camera, stream: this.stream, out: { base64: true } }, { quietWrites: true });
			} catch (error) {
				this.error = String(error.message ?? error);
				this.#publish(null);
				if (this.scene.closed) break;
				await sleep(250);
				continue;
			}
			this.error = null;
			this.#publish(reply, camera, performance.now() - started, size);
			if (gliding || (this.controls.enableDamping && this.controls.moving)) this.dirty = true;
			if (this.maxFps) {
				const left = 1000 / this.maxFps - (performance.now() - started);
				if (left > 0) await sleep(left);
			}
		}
	}

	#publish(reply, camera, ms, size) {
		const previous = this.frame ?? {};
		let frame;
		if (!reply) {
			// an error: the last picture stays, the page shows the error
			frame = { png: null, ms: null, r_object_ms: null, fps: 0, width: this.width, height: this.height, time: null, camera: null, ...previous, gen: (previous.gen ?? 0) + 1, error: this.error };
		} else {
			this.frames += 1;
			const now = performance.now();
			this.times = [...this.times.filter((moment) => now - moment <= 1000), now];
			const span = (this.times.at(-1) - this.times[0]) / 1000;
			frame = { gen: (previous.gen ?? 0) + 1, png: reply.data, ms: Math.round(ms * 100) / 100, r_object_ms: reply.stats?.ms?.total ?? null, fps: span > 0 ? Math.round(((this.times.length - 1) / span) * 10) / 10 : 0, width: size[0], height: size[1], time: reply.time ?? null, camera, error: null };
		}
		this.frame = frame;
		const line = `data: ${JSON.stringify(frame)}\n\n`;
		for (const response of this.clients) response.write(line);
		for (const waiter of [...this.waiters]) {
			if (frame.gen > waiter.after) {
				clearTimeout(waiter.timer);
				this.waiters.delete(waiter);
				waiter.resolve(frame);
			}
		}
	}

	#input(events) {
		const controls = this.controls;
		for (const event of events.slice(0, 64)) {
			if (!event || typeof event !== "object") continue;
			if (event.type === "resize") {
				if (this.follow) {
					this.width = Math.round(pageNumber(event.width, 16, 4096)) || this.width;
					this.height = Math.round(pageNumber(event.height, 16, 4096)) || this.height;
					if (controls) controls.height = this.height;
				}
			} else if (!controls) continue;
			else if (event.type === "rotate") controls.drag(pageNumber(event.dx), pageNumber(event.dy));
			else if (event.type === "pan") controls.pan(pageNumber(event.dx), pageNumber(event.dy));
			else if (event.type === "zoom") {
				const factor = pageNumber(event.factor, 1e-3, 1e3);
				if (factor > 0) controls.zoom(factor);
			} else if (event.type === "reset" && this.home) controls.set(...this.home);
		}
		this.touch();
		return controls ? controls.camera() : null;
	}

	async #pick(x, y) {
		if (!this.frames) return { hit: null, error: "no frame yet" };
		try {
			const { hits } = await this.scene.call({ op: "pick", points: [[x, y]], stream: this.stream }, { quietWrites: true });
			return { hit: hits[0], x, y };
		} catch (error) {
			return { hit: null, error: String(error.message ?? error) };
		}
	}

	#handle(request, response) {
		const send = (status, body, type) => {
			response.writeHead(status, { "Content-Type": type, "Content-Length": Buffer.byteLength(body), "Cache-Control": "no-store" });
			response.end(body);
		};
		const json = (value, status = 200) => send(status, JSON.stringify(value), "application/json");
		// a page on another site cannot drive the view through a name that points here (DNS rebinding)
		const host = (request.headers.host ?? "").replace(/:\d+$/, "");
		if (host !== "127.0.0.1" && host !== "localhost") return send(403, "forbidden", "text/plain");
		const route = (request.url ?? "/").split("?")[0];
		if (request.method === "GET") {
			if (route === "/") return send(200, VIEWER_PAGE, "text/html; charset=utf-8");
			if (route === "/events") {
				response.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-store" });
				if (this.frame) response.write(`data: ${JSON.stringify(this.frame)}\n\n`);
				this.clients.add(response);
				const ping = setInterval(() => response.write(": ping\n\n"), 15000);
				request.on("close", () => (clearInterval(ping), this.clients.delete(response)));
				return;
			}
			if (route === "/frame.png") {
				const png = this.png();
				if (!png) return send(404, "no frame yet", "text/plain");
				response.writeHead(200, { "Content-Type": "image/png", "Content-Length": png.length, "Cache-Control": "no-store" });
				return response.end(png);
			}
			if (route === "/state") {
				const { png, ...rest } = this.frame ?? {};
				return json({ ...rest, url: this.url, frames: this.frames });
			}
			return send(404, "not found", "text/plain");
		}
		if (request.method !== "POST") return send(405, "method not allowed", "text/plain");
		const chunks = [];
		let size = 0;
		request.on("data", (chunk) => {
			size += chunk.length;
			if (size <= 65536) chunks.push(chunk);
		});
		request.on("end", async () => {
			if (size > 65536) return send(413, "too large", "text/plain");
			let body;
			try {
				body = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
			} catch {
				return json({ error: "not JSON" }, 400);
			}
			if (!body || typeof body !== "object" || Array.isArray(body)) return json({ error: "not a JSON object" }, 400);
			if (route === "/input") return json({ camera: this.#input(Array.isArray(body.events) ? body.events : [body]) });
			if (route === "/pick") return json(await this.#pick(Math.floor(pageNumber(body.x, 0, 8192)), Math.floor(pageNumber(body.y, 0, 8192))));
			send(404, "not found", "text/plain");
		});
	}
}

function sleep(ms) {
	return new Promise((resolve) => setTimeout(resolve, ms));
}

// the viewer's page: self-contained (no CDN), the same in the Python client (r_object_scene.py)
const VIEWER_PAGE = String.raw`<!DOCTYPE html>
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
`;
