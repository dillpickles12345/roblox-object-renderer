//! `r-object scene` end to end, as a client drives it: JSON lines into the binary, a scene built and drawn, saved through
//! the API and drawn again by `r-object render --no-service`, the two PNGs compared pixel for pixel. The scene is built in
//! code (no Roblox content); offline, so nothing is downloaded.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{Value, json};

fn binary() -> PathBuf {
	PathBuf::from(env!("CARGO_BIN_EXE_r-object"))
}

/// A folder of its own under the system temp dir.
fn folder(name: &str) -> PathBuf {
	let dir = std::env::temp_dir().join(format!("r-object-scene-protocol-{name}-{}", std::process::id()));
	let _ = std::fs::remove_dir_all(&dir);
	std::fs::create_dir_all(&dir).unwrap();
	dir
}

fn command(state: &Path) -> Command {
	let mut command = Command::new(binary());
	command.env("R_OBJECT_STATE_DIR", state).env("R_OBJECT_STORE", "0").env_remove("R_OBJECT_R_INTERFACE").env_remove("R_OBJECT_R_ENGINE");
	command
}

fn pixels(path: &Path) -> (u32, u32, Vec<u8>) {
	let decoder = png::Decoder::new(BufReader::new(std::fs::File::open(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))));
	let mut reader = decoder.read_info().unwrap();
	let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
	let info = reader.next_frame(&mut buffer).unwrap();
	buffer.truncate(info.buffer_size());
	(info.width, info.height, buffer)
}

#[test]
fn a_scene_built_through_the_protocol_draws_what_r_object_render_draws_of_its_saved_file() {
	identity("identity", true, &[]);
}

/// The same with kept frames (`exact: false`) and the persistent GPU scene off (`R_OBJECT_GPU_SCENE=0`, read once a
/// process, hence a process of its own).
#[test]
fn kept_frames_without_the_gpu_scene_draw_the_same() {
	identity("no-gpu-scene", false, &[("R_OBJECT_GPU_SCENE", "0")]);
}

/// Builds the red block and blue ball through `r-object scene` (with `env`), draws them (`exact` or kept), saves the
/// place and draws it with `r-object render --no-service`: the PNGs must match byte for byte, before and after a move.
fn identity(name: &str, exact: bool, env: &[(&str, &str)]) {
	let dir = folder(name);
	let state = dir.join("state");
	let mut child = command(&state).envs(env.iter().copied()).args(["scene", "--offline"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
	let mut stdin = child.stdin.take().unwrap();
	let mut stdout = BufReader::new(child.stdout.take().unwrap());
	let mut ask = |request: Value| -> Value {
		writeln!(stdin, "{request}").unwrap();
		stdin.flush().unwrap();
		let mut line = String::new();
		stdout.read_line(&mut line).unwrap();
		let reply: Value = serde_json::from_str(&line).unwrap_or_else(|error| panic!("{line:?}: {error}"));
		assert_eq!(reply["id"], request["id"], "{reply}");
		assert_eq!(reply["ok"], json!(true), "{request} -> {reply}");
		reply
	};
	let camera = json!({"mode": "lookAt", "eye": [8, 6, 10], "target": [0, 1, 0], "fov": 70});
	let (width, height) = (128, 96);
	ask(json!({"id": 1, "op": "hello", "protocol": 1}));
	ask(json!({"id": 2, "op": "new", "kind": "place"}));
	ask(json!({"id": 3, "op": "batch", "atomic": true, "ops": [
		{"op": "create", "class": "Part", "ref": "red", "props": {"Name": "Red", "Size": [4, 1, 2], "Color": "#ff0000", "Position": [0, 0.5, 0]}},
		{"op": "create", "class": "Part", "ref": "ball", "props": {"Name": "Ball", "Shape": "Ball", "Size": [2, 2, 2], "BrickColor": "Bright blue", "Position": [3, 1, 0]}},
		{"op": "create", "class": "PointLight", "parent": "ball", "props": {"Range": 12, "Brightness": 2}},
	]}));
	for (step, id) in [("first", 10), ("moved", 30)] {
		if step == "moved" {
			ask(json!({"id": 20, "op": "set", "ref": "ball", "props": {"Position": [-3, 1, 0], "Material": "Neon"}}));
		}
		let api = dir.join(format!("{step}-api.png"));
		let reply = ask(json!({"id": id, "op": "render", "view": {"width": width, "height": height}, "camera": camera, "exact": exact, "out": {"file": api}}));
		assert_eq!(reply["width"], json!(width));
		let place = dir.join(format!("{step}.rbxl"));
		ask(json!({"id": id + 1, "op": "save", "path": place}));
		let out = dir.join(format!("{step}-render"));
		let status = command(&state)
			.args(["render", place.to_str().unwrap(), "--no-service", "--offline", "--size", &format!("{width}x{height}"), "--camera", &camera.to_string(), "--out", out.to_str().unwrap()])
			.stdout(Stdio::null())
			.stderr(Stdio::null())
			.status()
			.unwrap();
		assert!(status.success(), "r-object render {}", place.display());
		let (a, b) = (pixels(&api), pixels(&out.join("render.png")));
		assert_eq!((a.0, a.1), (b.0, b.1));
		let differing = a.2.iter().zip(&b.2).filter(|(x, y)| x != y).count();
		assert_eq!(differing, 0, "{step}: {differing} of {} bytes differ ({} vs {})", a.2.len(), api.display(), out.display());
	}
	drop(stdin);
	assert!(child.wait().unwrap().success());
	let _ = std::fs::remove_dir_all(&dir);
}

/// A line without "op" still reaches the viewport worker (its own protocol): an unknown command there is its own
/// error, not the scene server's.
#[test]
fn lines_without_an_op_go_to_the_viewport_worker() {
	let dir = folder("worker");
	let mut child = command(&dir).args(["scene", "--offline"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
	let mut stdin = child.stdin.take().unwrap();
	writeln!(stdin, "{}", json!({"id": 1, "op": "stats"})).unwrap();
	writeln!(stdin, "{}", json!({"id": 2, "cmd": "no-such-command"})).unwrap();
	writeln!(stdin, "not json").unwrap();
	drop(stdin);
	let lines: Vec<Value> = BufReader::new(child.stdout.take().unwrap()).lines().map(|line| serde_json::from_str(&line.unwrap()).unwrap()).collect();
	assert!(child.wait().unwrap().success());
	let stats = lines.iter().find(|line| line["id"] == json!(1)).expect("the stats reply");
	assert_eq!(stats["ok"], json!(true), "{stats}");
	assert!(stats.get("instances").is_some(), "{stats}");
	assert_eq!(lines.len(), 3, "{lines:?}");
	// the worker answers the line without an op in its own form: a string error, not the scene server's code
	assert!(lines[1]["error"].is_string(), "{}", lines[1]);
	// a line that is not JSON gets the scene protocol's reply, with no id to answer under
	assert_eq!((&lines[2]["id"], &lines[2]["ok"], &lines[2]["error"]["code"]), (&Value::Null, &json!(false), &json!("bad_request")), "{}", lines[2]);
	let _ = std::fs::remove_dir_all(&dir);
}
