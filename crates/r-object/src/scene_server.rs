//! `r-object scene`: a Roblox scene built and changed in code, drawn from a warm renderer (docs/scene.md). A program or an
//! AI sends one JSON request a line (`{"id": 7, "op": "set", "ref": "ball", "props": {"Position": [0, 1, 0]}}`) and
//! reads one reply a line (`{"id": 7, "ok": true}`), in order; it may send many lines before reading. The scenes are
//! documents of Roblox instances ([`crate::scene::edit::Editor`]) with Roblox's class and property names, each drawn
//! from a walk kept between frames so a frame after a few edits steps only what they reach.
//!
//! [`SceneServer::handle_op`] answers one request without a transport; `r-object scene` hosts it in the viewport worker's
//! loop ([`crate::viewport::serve`]), which routes every request with an `"op"` here and keeps the rest (ViewportFrame
//! snapshots, `{"command": "asset"}`) as they were.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use rbx_dom_weak::types::{Ref, Variant};
use rbx_dom_weak::{InstanceBuilder, WeakDom};
use serde_json::{Map, Value, json};

use crate::render::camera::{Camera, CameraSpec};
use crate::render::gpu::Gpu;
use crate::render::{ClipKept, Renderer, ViewRequest};
use crate::scene::edit::{Editor, Format, Kind};
use crate::scene::keyframes::{Rig, Sequence};
use crate::scene::playback::{LoneTween, Tween};
use crate::scene::props;
use crate::scene::value::{self, ValueError, Write};

/// The protocol version `hello` names.
pub const PROTOCOL: u64 = 1;

/// The largest image a render may ask for, per axis.
pub const MAX_SIZE: u32 = 8192;

/// The most bytes of image a reply carries in `data` (before base64, which makes them a third more): a 4096 x 4096
/// RGBA frame. A larger one is written to a file.
pub const MAX_INLINE: usize = 64 << 20;

/// The most frames a second a recording plays at.
pub const MAX_FPS: f64 = 240.0;

/// How many of the renders written to the default place (`<state dir>/scene/<pid>`) are kept: the newest.
pub const KEPT_FRAMES: usize = 8;

/// The keys each op reads, besides `id`, `op` and `scene`: any other is refused, naming the nearest.
fn keys_of(op: &str) -> Option<&'static [&'static str]> {
	Some(match op {
		"hello" => &["protocol"],
		"new" => &["kind", "lighting", "materials"],
		"describe" => &["class", "brief"],
		"batch" => &["ops", "atomic"],
		"close" | "stats" | "release" => &[],
		"render" => &["view", "camera", "stream", "exact", "strict", "out"],
		"pick" => &["points", "stream"],
		"record_start" => &["out", "fps", "view", "camera", "stream"],
		"record_frame" => &["camera", "stream", "exact", "strict"],
		"record_stop" => &["stream"],
		"step" => &["dt", "time"],
		"tween" => &["ref", "props", "time", "style", "direction", "repeat", "reverses", "delay"],
		"tween_cancel" => &["tween"],
		"animate" => &["ref", "animation", "looped", "speed", "weight", "fade"],
		"animate_stop" => &["track", "fade"],
		"create" => &["class", "parent", "ref", "props", "attributes"],
		"set" => &["ref", "props", "attributes"],
		"get" => &["ref", "props", "all"],
		"destroy" => &["ref"],
		"clone" => &["ref", "as", "parent"],
		"find" => &["path", "under", "name", "class", "recursive"],
		"tree" => &["ref", "depth"],
		"load" => &["path", "bytes", "mode", "parent", "scale"],
		"save" => &["path", "out", "format", "refs", "scale"],
		_ => return None,
	})
}

const OPS: [&str; 26] = ["hello", "new", "describe", "batch", "close", "stats", "release", "render", "pick", "record_start", "record_frame", "record_stop", "step", "tween", "tween_cancel", "animate", "animate_stop", "create", "set", "get", "destroy", "clone", "find", "tree", "load", "save"];

/// The ops an atomic batch may hold: edits it checks whole before applying any, and reads.
const ATOMIC_OPS: [&str; 9] = ["create", "set", "get", "destroy", "clone", "find", "tree", "describe", "stats"];

/// Refuses an op no one has, and a key `op` does not read (`"parnet"`), with the nearest as the hint.
fn check_keys(op: &str, request: &Value) -> Result<(), OpError> {
	let Some(keys) = keys_of(op) else {
		let mut error = OpError::new("unknown_op", format!("no op {op:?}"));
		error.hint = value::nearest(op, OPS.iter().copied()).map(String::into_boxed_str);
		return Err(error);
	};
	for key in request.as_object().into_iter().flat_map(|map| map.keys()) {
		if matches!(key.as_str(), "id" | "op" | "scene") || keys.contains(&key.as_str()) {
			continue;
		}
		let mut error = bad(format!("{op} has no key {key:?} (it reads {})", keys.iter().chain(&["id", "scene"]).map(|key| format!("{key:?}")).collect::<Vec<_>>().join(", ")));
		error.hint = value::nearest(key, keys.iter().copied().chain(["id", "op", "scene"])).map(String::into_boxed_str);
		return Err(error);
	}
	Ok(())
}

/// Whether `referent` is the root or a service (Workspace, Lighting, ..): neither is destroyed or moved.
fn is_service(editor: &Editor, referent: Ref) -> bool {
	let dom = &editor.document().dom;
	referent == dom.root_ref() || dom.get_by_ref(referent).is_some_and(|instance| props::database().classes.get(instance.class.as_str()).is_some_and(|class| class.tags.contains(&rbx_reflection::ClassTag::Service)))
}

fn fixed(editor: &Editor, referent: Ref, name: &str, what: &str) -> OpError {
	let class = editor.document().dom.get_by_ref(referent).map_or("DataModel", |instance| instance.class.as_str());
	OpError::new("read_only", format!("{name} is {}: it cannot be {what}", if referent == editor.document().dom.root_ref() { "the root".to_string() } else { format!("a service ({class})") })).on(name)
}

/// Where an `r-object scene` process puts renders naming no file (in a folder of its own, `<pid>`): `<state dir>/scene` when
/// the state dir was `chosen` (`--state-dir`, `R_OBJECT_STATE_DIR`) or lies outside the binary's `checkout`; else the OS
/// temp dir's `r-object-scene`, so frames do not pile up in a checkout's `.cache`, which keeps the caches.
pub fn frames_root(state_dir: &Path, chosen: bool, checkout: Option<&Path>) -> PathBuf {
	let plain = |path: &Path| crate::output::plain_path(path);
	match checkout {
		Some(checkout) if !chosen && plain(state_dir).starts_with(plain(checkout)) => std::env::temp_dir().join("r-object-scene"),
		_ => state_dir.join("scene"),
	}
}

/// A refused request: one of the protocol's error codes (docs/scene.md) and what it was about.
#[derive(Debug, Default)]
pub struct OpError {
	pub code: &'static str,
	pub message: String,
	pub hint: Option<Box<str>>,
	pub reference: Option<Box<str>>,
	pub property: Option<Box<str>>,
	pub expected: Option<Box<str>>,
	pub index: Option<usize>,
}

impl OpError {
	fn new(code: &'static str, message: impl Into<String>) -> Self {
		Self { code, message: message.into(), ..Default::default() }
	}

	fn on(mut self, reference: &str) -> Self {
		self.reference.get_or_insert_with(|| reference.into());
		self
	}

	fn property(mut self, name: &str) -> Self {
		self.property.get_or_insert_with(|| name.into());
		self
	}

	fn to_json(&self) -> Value {
		let mut error = json!({ "code": self.code, "message": self.message });
		for (key, value) in [("hint", &self.hint), ("ref", &self.reference), ("property", &self.property), ("expected", &self.expected)] {
			if let Some(value) = value {
				error[key] = json!(value);
			}
		}
		if let Some(index) = self.index {
			error["index"] = json!(index);
		}
		error
	}
}

impl From<ValueError> for OpError {
	fn from(error: ValueError) -> Self {
		Self { code: error.code, message: error.message, hint: error.hint.map(String::into_boxed_str), expected: error.expected.map(String::into_boxed_str), ..Default::default() }
	}
}

type OpResult = Result<Value, OpError>;

/// The writes to an instance's properties and its attributes (`None`: removed), in order.
type Plan = (Vec<Write>, Vec<(String, Option<Variant>)>);

fn bad(message: impl Into<String>) -> OpError {
	OpError::new("bad_request", message)
}

/// The protocol's names for instances: those the client gave (`"ball"`, `"i1"`), those given out (`"#7"`), and the
/// reserved ones looked up as the scene stands (`game`, `Workspace`, `Lighting`, `MaterialService`, `Camera`).
#[derive(Default)]
struct RefTable {
	by_name: HashMap<String, Ref>,
	by_ref: HashMap<Ref, String>,
	/// Names of destroyed instances: never given again
	retired: HashSet<String>,
	next: u64,
}

const RESERVED: [&str; 5] = ["game", "Workspace", "Lighting", "MaterialService", "Camera"];

impl RefTable {
	fn reserved(editor: &Editor, name: &str) -> Option<Ref> {
		match name {
			"game" => Some(editor.document().dom.root_ref()),
			"Workspace" | "Lighting" | "MaterialService" => editor.service(name),
			"Camera" => editor.current_camera(),
			_ => None,
		}
	}

	fn resolve(&self, editor: &Editor, name: &str) -> Option<Ref> {
		if RESERVED.contains(&name) {
			return Self::reserved(editor, name);
		}
		self.by_name.get(name).copied().filter(|&referent| editor.document().dom.get_by_ref(referent).is_some())
	}

	/// The name of `referent`: a reserved one, the one it has, else one given now.
	fn name_of(&mut self, editor: &Editor, referent: Ref) -> String {
		for name in RESERVED {
			if Self::reserved(editor, name) == Some(referent) {
				return name.to_string();
			}
		}
		if let Some(name) = self.by_ref.get(&referent) {
			return name.clone();
		}
		self.next += 1;
		let name = format!("#{}", self.next);
		self.bind(name.clone(), referent);
		name
	}

	/// Whether a client may name an instance `name`.
	fn check_new(&self, name: &str) -> Result<(), OpError> {
		if name.is_empty() || name.starts_with('#') {
			return Err(bad(format!("ref {name:?}: a ref is a non-empty string not starting with #")));
		}
		if RESERVED.contains(&name) || self.by_name.contains_key(name) || self.retired.contains(name) {
			return Err(OpError::new("ref_taken", format!("the ref {name:?} is taken")).on(name));
		}
		Ok(())
	}

	fn bind(&mut self, name: String, referent: Ref) {
		self.by_ref.insert(referent, name.clone());
		self.by_name.insert(name, referent);
	}

	fn retire(&mut self, referent: Ref) -> Option<String> {
		let name = self.by_ref.remove(&referent)?;
		self.by_name.remove(&name);
		self.retired.insert(name.clone());
		Some(name)
	}
}

/// What a stream keeps between its frames: the clip's history, its last camera and its last frame's camera, size and
/// ids (`pick` reads them), and the assets its frames are drawn without.
struct Stream {
	clip: ClipKept,
	camera: Option<CameraSpec>,
	last: Option<Last>,
	/// A kept frame says an asset is missing on the frame that first meets it alone: later ones draw on without it
	missing: Vec<String>,
	/// The video its frames go into, from `record_start` to `record_stop`
	recording: Option<Recording>,
}

/// A stream's recording: ffmpeg taking each frame the stream draws, at the size and with the view it started with,
/// and its camera when a frame names none.
struct Recording {
	recorder: crate::video::FrameRecorder,
	file: PathBuf,
	view: ViewRequest,
	camera: Option<Value>,
	fps: f64,
}

struct Last {
	generation: u64,
	view: ViewRequest,
	camera: Camera,
	ids: Option<Vec<u32>>,
	depth: Option<Vec<f32>>,
}

impl Stream {
	fn new() -> Self {
		Self { clip: ClipKept::live(), camera: None, last: None, missing: Vec::new(), recording: None }
	}

	/// Lets go of its GPU history and its last frame's ids and depth: the next frame starts its history again, a pick
	/// draws the ids anew.
	fn release(&mut self) {
		self.clip = ClipKept::live();
		self.missing.clear();
		if let Some(last) = &mut self.last {
			last.ids = None;
			last.depth = None;
		}
	}
}

struct SceneState {
	editor: Editor,
	refs: RefTable,
	streams: HashMap<String, Stream>,
	/// Its downloads are to be fetched before the next frame ([`r_object_assets::Assets::warm`])
	warm: bool,
	/// The scene's clock, seconds since its emitters, beams and stars started (`step`); none until it is first stepped:
	/// a still, as `r-object render` draws a file without `--time`
	time: Option<f64>,
	/// The tweens playing (`tween`), oldest first
	tweens: Vec<Tweening>,
	/// The animation tracks playing (`animate`), oldest first, and the rig of each model they play on
	tracks: Vec<Track>,
	rigs: HashMap<Ref, Rig>,
	/// Tweens and tracks that ended, and how: "Completed", "Cancelled" or "Stopped"
	ended: HashMap<String, &'static str>,
	/// The number of the last tween or track named
	named: u64,
}

impl SceneState {
	fn new(editor: Editor) -> Self {
		Self { editor, refs: RefTable::default(), streams: HashMap::new(), warm: true, time: None, tweens: Vec::new(), tracks: Vec::new(), rigs: HashMap::new(), ended: HashMap::new(), named: 0 }
	}

	/// The scene's clock: 0 until it is first stepped.
	fn clock(&self) -> f64 {
		self.time.unwrap_or(0.0)
	}

	fn resolve(&self, name: &str) -> Result<Ref, OpError> {
		self.refs.resolve(&self.editor, name).ok_or_else(|| OpError::new("unknown_ref", format!("no instance {name:?}")).on(name))
	}

	/// The ref string a request names in `key`, resolved; `default` when it names none.
	fn resolve_field(&self, request: &Value, key: &str, default: Option<&str>) -> Result<Ref, OpError> {
		match (request.get(key), default) {
			(Some(Value::String(name)), _) => self.resolve(name),
			(None | Some(Value::Null), Some(name)) => self.resolve(name),
			(None | Some(Value::Null), None) => Err(bad(format!("missing \"{key}\""))),
			(Some(other), _) => Err(bad(format!("\"{key}\" is a ref string, not {other}"))),
		}
	}

	/// Where new instances go by default: a place's Workspace, a model's root.
	fn default_parent(&self) -> &'static str {
		if self.editor.service("Workspace").is_some() { "Workspace" } else { "game" }
	}
}

/// An instance as an atomic batch's check sees it: one of the scene's, or the one an earlier op of the batch makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Node {
	Real(Ref),
	Made(usize),
}

/// A scene as an atomic batch's earlier ops would leave it, over the scene as it is ([`SceneServer::validate`]): what
/// they make, move and destroy.
#[derive(Default)]
struct Planned {
	/// The refs the ops give what they make
	names: HashMap<String, Node>,
	/// What they make: its class, and a stand-in referent for converting a value that names it
	made: Vec<(String, Ref)>,
	/// Parents set (`None`: nil)
	parents: HashMap<Node, Option<Node>>,
	destroyed: HashSet<Node>,
}

impl Planned {
	fn parent(&self, state: &SceneState, node: Node) -> Option<Node> {
		if let Some(parent) = self.parents.get(&node) {
			return *parent;
		}
		match node {
			Node::Real(referent) => state.editor.document().dom.get_by_ref(referent).map(|instance| instance.parent()).filter(|parent| parent.is_some()).map(Node::Real),
			Node::Made(_) => None,
		}
	}

	/// Where `node` ends up, going up its parents: `Some(true)` in the world, `Some(false)` out of it (a Parent of nil
	/// on the way), `None` destroyed.
	fn fate(&self, state: &SceneState, node: Node) -> Option<bool> {
		let dom = &state.editor.document().dom;
		let mut current = Some(node);
		while let Some(node) = current {
			if self.destroyed.contains(&node) {
				return None;
			}
			if let Node::Real(referent) = node {
				if referent == dom.root_ref() {
					return Some(true);
				}
				if referent == state.editor.graveyard() || dom.get_by_ref(referent).is_none() {
					return None;
				}
				if state.editor.is_holder(referent) {
					return Some(false);
				}
			}
			current = self.parent(state, node);
		}
		Some(false)
	}

	fn resolve(&self, state: &SceneState, name: &str) -> Result<Node, OpError> {
		let node = match self.names.get(name) {
			Some(node) => *node,
			None => Node::Real(state.resolve(name)?),
		};
		if self.fate(state, node).is_none() {
			return Err(OpError::new("unknown_ref", format!("no instance {name:?}: an earlier op of the batch destroys it")).on(name));
		}
		Ok(node)
	}

	/// [`SceneState::resolve_field`] over the batch.
	fn resolve_field(&self, state: &SceneState, request: &Value, key: &str, default: Option<&str>) -> Result<Node, OpError> {
		match (request.get(key), default) {
			(Some(Value::String(name)), _) => self.resolve(state, name),
			(None | Some(Value::Null), Some(name)) => self.resolve(state, name),
			(None | Some(Value::Null), None) => Err(bad(format!("missing \"{key}\""))),
			(Some(other), _) => Err(bad(format!("\"{key}\" is a ref string, not {other}"))),
		}
	}

	/// The referent a value naming `text` converts to: a stand-in for what the batch makes.
	fn referent(&self, state: &SceneState, text: &str) -> Option<Ref> {
		self.resolve(state, text).ok().map(|node| match node {
			Node::Real(referent) => referent,
			Node::Made(index) => self.made[index].1,
		})
	}

	fn node_of(&self, referent: Ref) -> Node {
		self.made.iter().position(|(_, stand_in)| *stand_in == referent).map_or(Node::Real(referent), Node::Made)
	}

	fn class(&self, state: &SceneState, node: Node) -> String {
		match node {
			Node::Real(referent) => state.editor.document().dom.get_by_ref(referent).map(|instance| instance.class.to_string()).unwrap_or_default(),
			Node::Made(index) => self.made[index].0.clone(),
		}
	}

	fn name_new(&self, state: &SceneState, name: &str) -> Result<(), OpError> {
		state.refs.check_new(name)?;
		if self.names.contains_key(name) {
			return Err(OpError::new("ref_taken", format!("the ref {name:?} is taken")).on(name));
		}
		Ok(())
	}

	fn make(&mut self, class: String, parent: Option<Node>, name: Option<&str>) -> Node {
		let node = Node::Made(self.made.len());
		self.made.push((class, Ref::new()));
		self.parents.insert(node, parent);
		if let Some(name) = name {
			self.names.insert(name.to_string(), node);
		}
		node
	}

	/// The Parent writes among `writes`, as `node` (named `name`) would take them.
	fn reparent(&mut self, state: &SceneState, node: Node, name: &str, writes: &[Write]) -> Result<(), OpError> {
		for write in writes {
			let Write::Parent(parent) = write else { continue };
			if let Node::Real(referent) = node
				&& is_service(&state.editor, referent)
			{
				return Err(fixed(&state.editor, referent, name, "moved").property("Parent"));
			}
			let parent = (!parent.is_none()).then(|| self.node_of(*parent));
			let mut above = parent;
			while let Some(current) = above {
				if current == node {
					return Err(OpError::new("cycle", format!("{name} cannot go under itself or its descendants")).on(name).property("Parent"));
				}
				above = self.parent(state, current);
			}
			self.parents.insert(node, parent);
		}
		Ok(())
	}

	/// Checks one op of an atomic batch against the scene as the ops before it leave it, and takes in what it does.
	fn check(&mut self, state: &SceneState, op: &str, request: &Value) -> Result<(), OpError> {
		match op {
			"create" => {
				let class = string(request, "class")?;
				if !value::class_exists(class) {
					return Err(value::unknown_class(class).into());
				}
				let parent = self.resolve_field(state, request, "parent", Some(state.default_parent()))?;
				let name = optional_string(request, "ref")?;
				if let Some(name) = name {
					self.name_new(state, name)?;
				}
				let (writes, _) = plan(class, None, object(request, "props")?, object(request, "attributes")?, &|text| self.referent(state, text))?;
				let node = self.make(class.to_string(), Some(parent), name);
				self.reparent(state, node, name.unwrap_or(class), &writes)?;
			}
			"set" => {
				let name = string(request, "ref")?;
				let node = self.resolve(state, name)?;
				let instance = match node {
					Node::Real(referent) => state.editor.document().dom.get_by_ref(referent),
					Node::Made(_) => None,
				};
				let (writes, _) = plan(&self.class(state, node), instance, object(request, "props")?, object(request, "attributes")?, &|text| self.referent(state, text)).map_err(|error| error.on(name))?;
				self.reparent(state, node, name, &writes)?;
			}
			"get" => {
				let name = string(request, "ref")?;
				let class = self.class(state, self.resolve(state, name)?);
				for property in wanted(request)?.into_iter().flatten() {
					readable(&class, &property).map_err(|error| error.on(name))?;
				}
			}
			"destroy" => {
				let name = string(request, "ref")?;
				let node = self.resolve(state, name)?;
				if let Node::Real(referent) = node
					&& is_service(&state.editor, referent)
				{
					return Err(fixed(&state.editor, referent, name, "destroyed"));
				}
				self.destroyed.insert(node);
			}
			"clone" => {
				let name = string(request, "ref")?;
				let node = self.resolve(state, name)?;
				let parent = match request.get("parent") {
					None | Some(Value::Null) => self.parent(state, node),
					Some(_) => Some(self.resolve_field(state, request, "parent", None)?),
				};
				if parent.is_none_or(|parent| self.fate(state, parent) != Some(true)) {
					return Err(bad("clone: name a parent in the world").on(name));
				}
				let alias = optional_string(request, "as")?;
				if let Some(alias) = alias {
					self.name_new(state, alias)?;
				}
				self.make(self.class(state, node), parent, alias);
			}
			"find" => match optional_string(request, "path")? {
				Some(path) => {
					crate::scene::load::split_path(path).map_err(|error| bad(format!("path {path:?}: {error:#}")))?;
				}
				None => {
					self.resolve_field(state, request, "under", Some("game"))?;
					optional_string(request, "name")?;
					optional_string(request, "class")?;
				}
			},
			"tree" => {
				self.resolve_field(state, request, "ref", Some("game"))?;
			}
			_ => {}
		}
		Ok(())
	}
}

/// The names a `get` asks for; `None`: every stored one, or with `"all"` every one it reads.
fn wanted(request: &Value) -> Result<Option<Vec<String>>, OpError> {
	if flag(request, "all")? && !matches!(request.get("props"), None | Some(Value::Null)) {
		return Err(bad("get takes \"props\" (the names to read) or \"all\": true (every one), not both"));
	}
	match request.get("props") {
		Some(Value::Array(names)) => Ok(Some(names.iter().map(|name| name.as_str().map(str::to_string).ok_or_else(|| bad("props is a list of names"))).collect::<Result<_, _>>()?)),
		None | Some(Value::Null) => Ok(None),
		Some(other) => Err(bad(format!("props is a list of names, not {other}"))),
	}
}

/// Whether `get` reads `name` on a `class`: a derived name, or a stored property.
fn readable(class: &str, name: &str) -> Result<(), OpError> {
	if matches!(name, "Name" | "ClassName" | "Parent") || (matches!(name, "Position" | "Orientation" | "Rotation" | "BrickColor") && props::class_is_a(class, "BasePart")) {
		return Ok(());
	}
	match value::stored_name(class, name) {
		Ok(Some(_)) => Ok(()),
		Ok(None) => Err(OpError::new("read_only", format!("{class}.{name} is not stored, so the scene has no value for it")).property(name)),
		Err(error) => Err(OpError::from(error).property(name)),
	}
}

/// The scenes of an `r-object scene` process and the renderer they share (module docs).
pub struct SceneServer {
	scenes: HashMap<String, SceneState>,
	renderer: Option<Renderer>,
	assets: r_object_assets::Assets,
	/// Where renders naming no file go, each process in a folder of its own: `<state dir>/scene` unless the host
	/// names another ([`SceneServer::frames_under`])
	frames_root: PathBuf,
	offline: bool,
	frames: u64,
	/// The renders written to the default place, oldest first, and the scene of each ([`KEPT_FRAMES`])
	written: VecDeque<(String, PathBuf)>,
	/// The ffmpeg recordings use, when the host named one (none: [`crate::video::find_ffmpeg`] at `record_start`)
	ffmpeg: Option<Option<PathBuf>>,
	/// Where the meshes and images of loaded glTF files are written (`<state dir>/gltf`), each named by its content
	imports: PathBuf,
}

/// A request's string field.
fn string<'a>(request: &'a Value, key: &str) -> Result<&'a str, OpError> {
	request.get(key).and_then(Value::as_str).ok_or_else(|| bad(format!("missing \"{key}\" (a string)")))
}

fn optional_string<'a>(request: &'a Value, key: &str) -> Result<Option<&'a str>, OpError> {
	match request.get(key) {
		None | Some(Value::Null) => Ok(None),
		Some(Value::String(text)) => Ok(Some(text)),
		Some(other) => Err(bad(format!("\"{key}\" is a string, not {other}"))),
	}
}

/// A request's true-or-false field, false when it is not given.
fn flag(request: &Value, key: &str) -> Result<bool, OpError> {
	match request.get(key) {
		None | Some(Value::Null) => Ok(false),
		Some(Value::Bool(flag)) => Ok(*flag),
		Some(other) => Err(bad(format!("\"{key}\" is true or false, not {other}"))),
	}
}

fn object<'a>(request: &'a Value, key: &str) -> Result<Option<&'a Map<String, Value>>, OpError> {
	match request.get(key) {
		None | Some(Value::Null) => Ok(None),
		Some(Value::Object(map)) => Ok(Some(map)),
		Some(other) => Err(bad(format!("\"{key}\" is an object, not {other}"))),
	}
}

/// A copy of an instance in a dom of its own, for converting values against without touching the scene.
fn scratch(class: &str, instance: Option<&rbx_dom_weak::Instance>) -> WeakDom {
	let mut builder = InstanceBuilder::new(class);
	if let Some(instance) = instance {
		builder = builder.with_name(instance.name.clone()).with_properties(instance.properties.iter().map(|(name, value)| (*name, value.clone())));
	}
	WeakDom::new(builder)
}

/// What a set of `props` and `attributes` writes to an instance like `instance` (or a new one of `class`), each
/// converted after the ones before it are applied (Position, then Orientation, both keep the other): checked whole
/// before anything is written.
fn plan(class: &str, instance: Option<&rbx_dom_weak::Instance>, props: Option<&Map<String, Value>>, attributes: Option<&Map<String, Value>>, refs: &dyn Fn(&str) -> Option<Ref>) -> Result<Plan, OpError> {
	let mut dom = scratch(class, instance);
	let mut writes = Vec::new();
	for (name, json) in props.into_iter().flatten() {
		let current = dom.root();
		let write = value::convert(current, name, json, refs).map_err(|error| OpError::from(error).property(name))?;
		match &write {
			Write::Props { set, clear } => {
				let current = dom.root_mut();
				for name in clear {
					current.properties.remove(name);
				}
				for (name, value) in set {
					current.properties.insert(*name, value.clone());
				}
			}
			Write::Name(text) => dom.root_mut().name = text.clone(),
			Write::Parent(_) => {}
		}
		writes.push(write);
	}
	let mut sets = Vec::new();
	for (name, json) in attributes.into_iter().flatten() {
		sets.push((name.clone(), value::attribute(json).map_err(|error| OpError::from(error).property(name))?));
	}
	Ok((writes, sets))
}

/// Writes what [`plan`] made to `referent`.
fn apply(editor: &mut Editor, referent: Ref, writes: Vec<Write>, attributes: Vec<(String, Option<Variant>)>) -> Result<bool, OpError> {
	let mut content = false;
	for write in writes {
		match write {
			Write::Props { set, clear } => {
				content |= set.iter().any(|(name, value)| matches!(value, Variant::Content(_) | Variant::ContentId(_)) || ["Material", "Texture", "Mesh", "Image", "Sky"].iter().any(|part| name.as_str().contains(part)));
				editor.set_many(referent, set, &clear).map_err(|error| OpError::new("internal", format!("{error:#}")))?;
			}
			Write::Name(text) => editor.rename(referent, &text).map_err(|error| OpError::new("internal", format!("{error:#}")))?,
			Write::Parent(parent) => reparent(editor, referent, parent)?,
		}
	}
	for (name, value) in attributes {
		editor.set_attribute(referent, &name, value).map_err(|error| OpError::new("internal", format!("{error:#}")))?;
	}
	Ok(content)
}

fn reparent(editor: &mut Editor, referent: Ref, parent: Ref) -> Result<(), OpError> {
	editor.set_parent(referent, parent).map_err(|error| {
		let message = format!("{error:#}");
		OpError::new(if message.contains("under itself") { "cycle" } else { "bad_request" }, message)
	})
}

/// Every -0 in a reply made 0: a rotation's zeros (`[-0.0, 90, 0]`) read as a plain number.
fn positive_zeros(value: &mut Value) {
	match value {
		Value::Number(number) if number.as_f64().is_some_and(|number| number == 0.0 && number.is_sign_negative()) => *value = json!(0.0),
		Value::Array(items) => items.iter_mut().for_each(positive_zeros),
		Value::Object(map) => map.values_mut().for_each(positive_zeros),
		_ => {}
	}
}

/// A request's `view` as a [`ViewRequest`] (its serde form).
fn view_of(request: &Value) -> Result<ViewRequest, OpError> {
	let view = request.get("view").ok_or_else(|| bad("missing \"view\" ({\"width\": .., \"height\": ..})"))?;
	let view: ViewRequest = serde_json::from_value(view.clone()).map_err(|error| bad(format!("view: {error}")))?;
	if !(1..=MAX_SIZE).contains(&view.width) || !(1..=MAX_SIZE).contains(&view.height) {
		return Err(bad(format!("view: width and height are 1..{MAX_SIZE}")));
	}
	Ok(view)
}

/// The Workspace's CurrentCamera as a camera spec, once its CFrame is set; otherwise the default orbit, which frames the
/// scene's bounds, and a warning saying why.
fn current_camera(editor: &Editor) -> (CameraSpec, Option<String>) {
	let why = match editor.current_camera() {
		Some(camera) => match instance_camera(editor, camera) {
			Some(spec) => return (spec, None),
			None => "the CurrentCamera's CFrame is not set",
		},
		None if editor.service("Workspace").is_none() => "a model scene has no CurrentCamera",
		None => "the Workspace has no CurrentCamera (nil, or destroyed)",
	};
	let warning = format!("no usable camera: {why}; drawn from the default orbit framing the scene (set the Camera's CFrame, or pass \"camera\")");
	(CameraSpec::default(), Some(warning))
}

/// A Camera instance's CFrame and FieldOfView (vertical degrees, in Roblox's 1-120 as a ViewportFrame's camera is
/// read), or None while its CFrame is unset.
fn instance_camera(editor: &Editor, referent: Ref) -> Option<CameraSpec> {
	let instance = editor.document().dom.get_by_ref(referent)?;
	let Some(Variant::CFrame(cframe)) = instance.properties.get(&rbx_dom_weak::ustr("CFrame")) else {
		return None;
	};
	let (p, o) = (cframe.position, cframe.orientation);
	let fov = crate::scene::nonfinite::instance_field_of_view(props::f32(instance, "FieldOfView", 70.0));
	Some(CameraSpec::CFrame { components: [p.x, p.y, p.z, o.x.x, o.x.y, o.x.z, o.y.x, o.y.y, o.y.z, o.z.x, o.z.y, o.z.z], fov, near: None })
}

/// A render's `camera` object as a [`CameraSpec`]. Without a `mode`, an `eye` and a `target` make a lookAt and
/// `components` a cFrame.
fn camera_spec(spec: &Value) -> Result<CameraSpec, OpError> {
	let mut spec = spec.clone();
	if let Value::Object(map) = &mut spec
		&& !map.contains_key("mode")
	{
		let mode = if map.contains_key("eye") && map.contains_key("target") {
			"lookAt"
		} else if map.contains_key("components") {
			"cFrame"
		} else {
			return Err(bad(format!("camera: name a \"mode\" (\"lookAt\", \"cFrame\" or \"orbit\"), or give \"eye\" and \"target\" (a lookAt) or \"components\" (a cFrame), not {spec}")));
		};
		map.insert("mode".into(), json!(mode));
	}
	serde_json::from_value(spec).map_err(|error| bad(format!("camera: {error} (a CameraSpec: {{\"mode\": \"cFrame\" | \"lookAt\" | \"orbit\", ..}})")))
}

/// The one line of a render's `warnings` that says it is drawn without assets: how many, the first few by their
/// content ids, and where the reasons are (`stats.missing`).
fn missing_warning(missing: &[String], offline: bool) -> String {
	let mut ids: Vec<&str> = Vec::new();
	for reason in missing {
		for (at, _) in reason.match_indices("rbxasset") {
			let id = reason[at..].split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ')' | '(' | '"' | '\'')).next().unwrap_or_default().trim_end_matches([':', '.']);
			if !ids.contains(&id) {
				ids.push(id);
			}
		}
	}
	let count = if ids.is_empty() { missing.len() } else { ids.len() };
	let mut line = format!("{count} asset{} missing{}", if count == 1 { "" } else { "s" }, if offline { " offline" } else { "" });
	if !ids.is_empty() {
		line += &format!(": {}{}", ids.iter().take(3).copied().collect::<Vec<_>>().join(", "), if ids.len() > 3 { ", .." } else { "" });
	}
	line + " (see stats.missing)"
}

/// Where a render's image goes (`out`).
enum Out {
	/// Nowhere: the frame is drawn for its timings, picking or a recording
	None,
	/// In the reply's `data`, base64: the PNG, or (`rgba`) the raw rows, top first, 4 bytes a pixel
	Inline { rgba: bool },
	/// A PNG file; none named: the default place
	File(Option<PathBuf>),
}

/// A render's `out`, checked before the frame is drawn: an RGBA frame too large for a reply is refused at once.
fn out_of(out: Option<&Value>, view: &ViewRequest) -> Result<Out, OpError> {
	match out {
		Some(Value::Object(map)) if map.get("none").and_then(Value::as_bool) == Some(true) => Ok(Out::None),
		Some(Value::Object(map)) if map.get("base64").and_then(Value::as_bool) == Some(true) => {
			let rgba = match map.get("format") {
				None | Some(Value::Null) => false,
				Some(Value::String(format)) if format == "png" => false,
				Some(Value::String(format)) if format == "rgba" => true,
				Some(other) => return Err(bad(format!("out.format is \"png\" or \"rgba\", not {other}"))),
			};
			let raw = view.width as usize * view.height as usize * 4;
			if rgba && raw > MAX_INLINE {
				return Err(bad(format!("a {} x {} RGBA frame is {raw} bytes, over the {MAX_INLINE} a reply carries: write a file (\"out\": {{\"file\": ..}})", view.width, view.height)));
			}
			Ok(Out::Inline { rgba })
		}
		None | Some(Value::Null) | Some(Value::Object(_)) => match out.and_then(|out| out.get("file")) {
			Some(Value::String(file)) => Ok(Out::File(Some(std::path::absolute(file).unwrap_or_else(|_| PathBuf::from(file))))),
			Some(other) => Err(bad(format!("out.file is a path, not {other}"))),
			None => Ok(Out::File(None)),
		},
		Some(other) => Err(bad(format!("out is {{\"file\": ..}}, {{\"base64\": true}} (with \"format\": \"png\" or \"rgba\") or {{\"none\": true}}, not {other}"))),
	}
}

/// A camera's spec as the reply names it.
fn camera_json(camera: &Camera) -> Value {
	json!({ "mode": "cFrame", "components": camera.cframe_components(), "fov": camera.fov })
}

impl SceneServer {
	/// A server whose renderer starts with the first `hello` or frame. Default images go under `state_dir`.
	pub fn new(assets: r_object_assets::Assets, state_dir: PathBuf, offline: bool) -> Self {
		// plain: a verbatim state dir (`\\?\C:\..`, the default) makes no file:// URI
		let imports = crate::output::plain_path(&state_dir.join("gltf"));
		Self { scenes: HashMap::new(), renderer: None, assets, frames_root: state_dir.join("scene"), offline, frames: 0, written: VecDeque::new(), ffmpeg: None, imports }
	}

	/// A server drawing with `renderer` (a test's, a host's).
	pub fn with_renderer(renderer: Renderer, state_dir: PathBuf, offline: bool) -> Self {
		let assets = renderer.assets.clone();
		let mut server = Self::new(assets, state_dir, offline);
		server.renderer = Some(renderer);
		server
	}

	/// Renders naming no file go to `<root>/<pid>` rather than `<state dir>/scene/<pid>`.
	pub fn frames_under(mut self, root: PathBuf) -> Self {
		self.frames_root = root;
		self
	}

	/// Recordings use `ffmpeg` (none: there is no ffmpeg) rather than the one found on the PATH.
	pub fn with_ffmpeg(mut self, ffmpeg: Option<PathBuf>) -> Self {
		self.ffmpeg = Some(ffmpeg);
		self
	}

	/// Where renders go when a request names no file: `<root>/<pid>`, removed when the server goes.
	fn frames_dir(&self) -> PathBuf {
		self.frames_root.join(std::process::id().to_string())
	}

	/// The renderer, opened on first use.
	fn open_renderer(&mut self) -> Result<(), OpError> {
		if self.renderer.is_none() {
			let gpu = Gpu::new().map_err(|error| OpError::new("render_failed", format!("opening the GPU: {error:#}")))?;
			self.renderer = Some(Renderer::new(Arc::new(gpu), self.assets.clone()).map_err(|error| OpError::new("render_failed", format!("{error:#}")))?);
		}
		Ok(())
	}

	/// The reply to one request: always an envelope with its `id` (module docs), never an error of the transport.
	pub fn handle_op(&mut self, request: &Value) -> Value {
		let id = request.get("id").cloned().unwrap_or(Value::Null);
		let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.dispatch(request, None)));
		let outcome = outcome.unwrap_or_else(|panic| {
			let message = panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|text| text.to_string())).unwrap_or_else(|| "a panic".into());
			// what the walks and the GPU keep between frames may be half made: every scene is drawn anew
			for state in self.scenes.values_mut() {
				state.editor.rebuild();
				state.warm = true;
				for stream in state.streams.values_mut() {
					stream.release();
				}
			}
			Err(OpError::new("internal", message))
		});
		let outcome = outcome.map(|mut reply| {
			positive_zeros(&mut reply);
			reply
		});
		match outcome {
			Ok(Value::Object(fields)) => {
				let mut reply = Map::new();
				reply.insert("id".into(), id);
				reply.insert("ok".into(), json!(true));
				reply.extend(fields);
				Value::Object(reply)
			}
			Ok(other) => json!({ "id": id, "ok": true, "value": other }),
			Err(error) => json!({ "id": id, "ok": false, "error": error.to_json() }),
		}
	}

	fn dispatch(&mut self, request: &Value, scene: Option<&str>) -> OpResult {
		if !request.is_object() {
			return Err(bad("a request is a JSON object"));
		}
		let op = string(request, "op")?;
		#[cfg(test)]
		if op == "panic for a test" {
			panic!("a test's panic");
		}
		check_keys(op, request)?;
		let scene = optional_string(request, "scene")?.or(scene).unwrap_or("main").to_string();
		match op {
			"hello" => self.hello(request),
			"new" => self.new_scene(&scene, request),
			"describe" => Ok(value::describe(string(request, "class")?, flag(request, "brief")?)?),
			"batch" => self.batch(&scene, request),
			"close" => {
				self.scenes.remove(&scene).ok_or_else(|| OpError::new("unknown_scene", format!("no scene {scene:?}")))?;
				self.written.retain(|(of, path)| {
					if *of == scene {
						let _ = std::fs::remove_file(path);
					}
					*of != scene
				});
				Ok(json!({}))
			}
			"stats" => self.stats(&scene),
			"release" => {
				self.release();
				Ok(json!({}))
			}
			"render" => self.render(&scene, request),
			"pick" => self.pick(&scene, request),
			"record_start" => self.record_start(&scene, request),
			"record_frame" => self.record_frame(&scene, request),
			"record_stop" => self.record_stop(&scene, request),
			"step" => step(self.state(&scene)?, request),
			"tween" => tween(self.state(&scene)?, request),
			"tween_cancel" => tween_cancel(self.state(&scene)?, request),
			"animate" => animate(self.state(&scene)?, request),
			"animate_stop" => animate_stop(self.state(&scene)?, request),
			"load" => {
				let imports = self.imports.clone();
				load(self.state(&scene)?, request, &imports)
			}
			"save" => {
				let assets = self.assets.clone();
				save(self.state(&scene)?, request, &assets)
			}
			"create" | "set" | "get" | "destroy" | "clone" | "find" | "tree" => {
				let state = self.state(&scene)?;
				match op {
					"create" => create(state, request),
					"set" => set(state, request),
					"get" => get(state, request),
					"destroy" => destroy(state, request),
					"clone" => clone(state, request),
					"find" => find(state, request),
					_ => tree(state, request),
				}
			}
			other => Err(OpError::new("unknown_op", format!("no op {other:?}"))),
		}
	}

	/// A scene by name; `main` is made, as a place, on first use.
	fn state(&mut self, scene: &str) -> Result<&mut SceneState, OpError> {
		if scene == "main" && !self.scenes.contains_key(scene) {
			self.scenes.insert(scene.to_string(), SceneState::new(Editor::new(Kind::Place, true, false)));
		}
		self.scenes.get_mut(scene).ok_or_else(|| OpError::new("unknown_scene", format!("no scene {scene:?} (make one with \"new\")")))
	}

	fn hello(&mut self, request: &Value) -> OpResult {
		if let Some(protocol) = request.get("protocol").and_then(Value::as_u64)
			&& protocol != PROTOCOL
		{
			return Err(bad(format!("this r-object speaks protocol {PROTOCOL}, not {protocol}")));
		}
		let opened = self.open_renderer();
		let adapter = self.renderer.as_ref().map(|renderer| renderer.gpu.adapter_info.name.clone());
		let mut reply = json!({ "protocol": PROTOCOL, "r_object": env!("CARGO_PKG_VERSION"), "adapter": adapter, "offline": self.offline });
		if let Err(error) = opened {
			reply["warnings"] = json!([error.message]);
		}
		Ok(reply)
	}

	fn new_scene(&mut self, scene: &str, request: &Value) -> OpResult {
		let kind = match optional_string(request, "kind")?.unwrap_or("place") {
			"place" => Kind::Place,
			"model" => Kind::Model,
			other => return Err(bad(format!("kind is \"place\" or \"model\", not {other:?}"))),
		};
		let lighting = match optional_string(request, "lighting")?.unwrap_or("default") {
			"default" => true,
			"none" => false,
			other => return Err(bad(format!("lighting is \"default\" or \"none\", not {other:?}"))),
		};
		let legacy = match optional_string(request, "materials")?.unwrap_or("2022") {
			"2022" => false,
			"legacy" => true,
			other => return Err(bad(format!("materials is \"2022\" or \"legacy\", not {other:?}"))),
		};
		let state = SceneState::new(Editor::new(kind, lighting, legacy));
		let workspace = state.editor.service("Workspace").map(|_| "Workspace");
		self.scenes.insert(scene.to_string(), state);
		Ok(json!({ "game": "game", "workspace": workspace }))
	}

	fn batch(&mut self, scene: &str, request: &Value) -> OpResult {
		let ops = request.get("ops").and_then(Value::as_array).ok_or_else(|| bad("missing \"ops\" (an array of requests)"))?;
		let atomic = match request.get("atomic") {
			None | Some(Value::Null) => false,
			Some(Value::Bool(atomic)) => *atomic,
			Some(other) => return Err(bad(format!("\"atomic\" is true or false, not {other}"))),
		};
		if atomic {
			self.validate(scene, ops)?;
		}
		let mut results = Vec::with_capacity(ops.len());
		for (index, op) in ops.iter().enumerate() {
			let at = |mut error: OpError| {
				error.index = Some(index);
				error
			};
			if op.get("op").and_then(Value::as_str) == Some("batch") {
				return Err(at(bad("a batch cannot hold a batch")));
			}
			results.push(self.dispatch(op, Some(scene)).map_err(at)?);
		}
		Ok(json!({ "results": results }))
	}

	/// Checks an atomic batch's ops before any is applied, each against the scene as the ops before it leave it
	/// ([`Planned`]): their ops and keys, refs (those made earlier in the batch too, not those destroyed earlier),
	/// classes, properties, values and parents (no cycles, no service moved). Ops that cannot be checked so or have
	/// effects outside the scene (load, save, render, pick, new, close, ..) are refused.
	fn validate(&mut self, scene: &str, ops: &[Value]) -> Result<(), OpError> {
		let mut planned: HashMap<String, Planned> = HashMap::new();
		for (index, op) in ops.iter().enumerate() {
			let at = |mut error: OpError| {
				error.index = Some(index);
				error
			};
			if !op.is_object() {
				return Err(at(bad("a request is a JSON object")));
			}
			let name = string(op, "op").map_err(at)?;
			if name == "batch" {
				return Err(at(bad("a batch cannot hold a batch")));
			}
			check_keys(name, op).map_err(at)?;
			if !ATOMIC_OPS.contains(&name) {
				return Err(at(bad(format!("an atomic batch holds edits and reads ({}), not {name:?}, which is not undone if a later op fails", ATOMIC_OPS.join(", ")))));
			}
			if name == "describe" {
				value::describe(string(op, "class").map_err(at)?, flag(op, "brief").map_err(at)?).map_err(|error| at(error.into()))?;
				continue;
			}
			let scene = optional_string(op, "scene").map_err(at)?.unwrap_or(scene).to_string();
			let state: &SceneState = self.state(&scene).map_err(at)?;
			if name == "stats" {
				continue;
			}
			planned.entry(scene).or_default().check(state, name, op).map_err(at)?;
		}
		Ok(())
	}

	fn stats(&mut self, scene: &str) -> OpResult {
		let renderer = self.renderer.as_ref().map(|renderer| renderer.memory_breakdown());
		let frames = self.frames;
		let state = self.state(scene)?;
		let instances = state.editor.document().dom.descendants().count();
		let generation = state.editor.generation();
		let parts = state.editor.frame().parts.len();
		Ok(json!({ "instances": instances, "parts": parts, "generation": generation, "streams": state.streams.len(), "frames": frames, "renderer": renderer }))
	}

	/// Gives back what is kept for the next frames: the renderer's leftovers and each stream's history (the next frame
	/// of a stream starts its history again). The scenes stay.
	pub fn release(&mut self) {
		self.release_kept();
		self.assets.release_memory();
		crate::release_free_memory();
	}

	/// The renderer's leftovers (prepared parts, materials, shadows, staging) and each stream's GPU history and last ids
	/// and depth. The GPU device, the textures and the scenes stay.
	fn release_kept(&mut self) {
		if let Some(renderer) = &self.renderer {
			renderer.release_idle();
		}
		for state in self.scenes.values_mut() {
			for stream in state.streams.values_mut() {
				stream.release();
			}
		}
	}

	fn render(&mut self, scene: &str, request: &Value) -> OpResult {
		let started = Instant::now();
		let stream_name = optional_string(request, "stream")?.unwrap_or("main").to_string();
		// a recording stream's frames are drawn at its size, with its view unless one is named, and its camera unless one is
		let recording = self.scenes.get(scene).and_then(|state| state.streams.get(&stream_name)).and_then(|stream| stream.recording.as_ref()).map(|recording| (recording.view.clone(), recording.camera.clone()));
		let mut view = match (request.get("view"), &recording) {
			(None | Some(Value::Null), Some((view, _))) => view.clone(),
			_ => view_of(request)?,
		};
		if let Some((recorded, _)) = &recording
			&& (view.width, view.height) != (recorded.width, recorded.height)
		{
			return Err(bad(format!("stream {stream_name:?} records {} x {} frames, not {} x {} (leave out \"view\", or render on another \"stream\")", recorded.width, recorded.height, view.width, view.height)));
		}
		let camera_asked = match request.get("camera") {
			None | Some(Value::Null) => recording.and_then(|(_, camera)| camera),
			Some(camera) => Some(camera.clone()),
		};
		let exact = request.get("exact").and_then(Value::as_bool).unwrap_or(false);
		let strict = request.get("strict").and_then(Value::as_bool).unwrap_or(false);
		let out = out_of(request.get("out"), &view)?;
		let offline = self.offline;
		self.open_renderer()?;
		self.frames += 1;
		let frame_number = self.frames;
		let default_out = self.frames_dir().join(format!("frame-{frame_number}.png"));
		self.state(scene)?;
		let renderer = self.renderer.as_ref().expect("opened above");
		let state = self.scenes.get_mut(scene).expect("made above");
		let stream_camera = state.streams.get(&stream_name).and_then(|stream| stream.camera.clone());
		let mut warnings: Vec<String> = Vec::new();
		view.camera = match camera_asked.as_ref() {
			None | Some(Value::Null) => {
				let (camera, why) = current_camera(&state.editor);
				warnings.extend(why);
				camera
			}
			Some(Value::String(word)) if word == "stream" => stream_camera.ok_or_else(|| bad(format!("stream {stream_name:?} has no camera yet")))?,
			Some(Value::Object(map)) if map.contains_key("instance") => {
				let name = map["instance"].as_str().ok_or_else(|| bad("camera.instance is a ref string"))?;
				// the CurrentCamera, as when no camera is named: the default orbit and a warning without a usable one
				let (camera, why) = if name == "Camera" {
					current_camera(&state.editor)
				} else {
					let referent = state.resolve(name)?;
					match instance_camera(&state.editor, referent) {
						Some(spec) => (spec, None),
						None => (CameraSpec::default(), Some(format!("no usable camera: {name}'s CFrame is not set; drawn from the default orbit framing the scene (set its CFrame, or pass another \"camera\")"))),
					}
				};
				warnings.extend(why);
				camera
			}
			Some(spec) => camera_spec(spec)?,
		};
		let stream = state.streams.entry(stream_name.clone()).or_insert_with(Stream::new);
		stream.camera = Some(view.camera.clone());
		let walk_started = Instant::now();
		let generation = state.editor.generation();
		// a stepped scene: the walked scene with its emitters', beams' and trails' history at its moment, as `r-object render
		// --time` draws its saved file (a playback that changes nothing, from the camera's eye)
		let timed = match state.time {
			Some(time) => {
				let mut timed = state.editor.frame().clone();
				let playback = crate::scene::Playback { time: time as f32, trail_eye: view.camera.fixed_eye(), ..Default::default() };
				let resolved = playback.resolve(state.editor.document()).map_err(|error| OpError::new("internal", format!("the scene at {time} s: {error:#}")))?;
				resolved.apply_history(state.editor.document(), &mut timed);
				Some(timed)
			}
			None => None,
		};
		// a timed scene's frames are drawn exactly: the history changes every frame, and a copy of the walk's scene keeps
		// no record of its edits
		let exact = exact || timed.is_some();
		let scene_ref = match &timed {
			Some(timed) => timed,
			None => state.editor.frame(),
		};
		let walk_ms = walk_started.elapsed().as_secs_f64() * 1000.0;
		let warm_started = Instant::now();
		if state.warm {
			renderer.assets.warm(&crate::render::downloads(scene_ref), &crate::render::transcode_packs);
			state.warm = false;
		}
		let warm_ms = warm_started.elapsed().as_secs_f64() * 1000.0;
		let gpu_started = Instant::now();
		let drawn = if exact {
			if !scene_ref.guis.is_empty() {
				warnings.extend(renderer.prefetch_guis(scene_ref, std::slice::from_ref(&view)));
			}
			renderer.render(scene_ref, std::slice::from_ref(&view))
		} else {
			renderer.render_kept(scene_ref, std::slice::from_ref(&view), &stream.clip)
		};
		let (mut images, stats) = drawn.map_err(|error| OpError::new("render_failed", format!("{error:#}")))?;
		let gpu_ms = gpu_started.elapsed().as_secs_f64() * 1000.0;
		let parts = scene_ref.parts.len();
		warnings.extend(scene_ref.warnings.iter().cloned());
		warnings.extend(stats.warnings.iter().cloned());
		let (stepped, remade) = (state.editor.stepped, state.editor.remade);
		warnings.extend(state.editor.take_warnings());
		// a kept frame names a missing asset on the frame that first meets it alone, and draws on without it after: the
		// stream keeps them, so every frame names what it is drawn without, as an exact frame does
		let missing = if !exact && stats.any_missing {
			let mut missing = std::mem::take(&mut stream.missing);
			missing.extend(stats.missing.iter().filter(|reason| !missing.contains(reason)).cloned().collect::<Vec<_>>());
			missing
		} else {
			stats.missing.clone()
		};
		stream.missing = missing.clone();
		if strict && !missing.is_empty() {
			return Err(OpError::new("missing_assets", format!("assets unavailable: {}", missing.join("; "))));
		}
		if !missing.is_empty() {
			warnings.push(missing_warning(&missing, offline));
		}
		let image = images.pop().ok_or_else(|| OpError::new("render_failed", "the renderer drew no image"))?;
		let encode_started = Instant::now();
		let mut reply = json!({ "width": image.width, "height": image.height, "generation": generation, "camera": camera_json(&image.camera) });
		if let Some(time) = state.time {
			reply["time"] = json!(time);
		}
		if let Some(recording) = &mut stream.recording {
			if let Err(error) = recording.recorder.write(&image.rgba) {
				let file = recording.file.clone();
				// its ffmpeg stopped and its partial file removed
				stream.recording = None;
				return Err(OpError::new("io", format!("recording {}: {error:#}; the recording is discarded", file.display())));
			}
			reply["recording"] = json!({ "file": recording.file, "frames": recording.recorder.frames() });
		}
		match out {
			Out::None => {}
			Out::Inline { rgba } => {
				let bytes = if rgba { image.rgba.clone() } else { crate::output::encode_png(image.width, image.height, &image.rgba, true).map_err(|error| OpError::new("internal", format!("{error:#}")))? };
				if bytes.len() > MAX_INLINE {
					return Err(bad(format!("the frame's PNG is {} bytes, over the {MAX_INLINE} a reply carries: write a file (\"out\": {{\"file\": ..}})", bytes.len())));
				}
				reply["data"] = json!(base64_encode(&bytes));
				reply["format"] = json!(if rgba { "rgba" } else { "png" });
			}
			Out::File(file) => {
				let (path, default) = match file {
					Some(path) => (path, false),
					None => (default_out, true),
				};
				if let Some(folder) = path.parent() {
					std::fs::create_dir_all(folder).map_err(|error| OpError::new("io", format!("creating {}: {error}", folder.display())))?;
				}
				crate::output::write_png(&path, image.width, image.height, &image.rgba, true).map_err(|error| OpError::new("io", format!("{error:#}")))?;
				reply["file"] = json!(path);
				if default {
					// the newest few kept: a program drawing frame after frame does not fill the disk
					self.written.push_back((scene.to_string(), path));
					while self.written.len() > KEPT_FRAMES {
						if let Some((_, old)) = self.written.pop_front() {
							let _ = std::fs::remove_file(old);
						}
					}
				}
			}
		}
		let encode_ms = encode_started.elapsed().as_secs_f64() * 1000.0;
		let ms = |value: f64| (value * 1000.0).round() / 1000.0;
		reply["stats"] = json!({
			"ms": { "walk": ms(walk_ms), "warm": ms(warm_ms), "gpu": ms(gpu_ms), "encode": ms(encode_ms), "total": ms(started.elapsed().as_secs_f64() * 1000.0) },
			"parts": parts,
			"stepped": stepped,
			"remade": remade,
			"reused": parts.saturating_sub(stepped),
			"missing": missing,
		});
		warnings.dedup();
		reply["warnings"] = json!(warnings);
		stream.last = Some(Last { generation, view: view.clone(), camera: image.camera, ids: image.ids, depth: image.depth });
		Ok(reply)
	}

	fn pick(&mut self, scene: &str, request: &Value) -> OpResult {
		let stream_name = optional_string(request, "stream")?.unwrap_or("main").to_string();
		let points: Vec<(u32, u32)> = match request.get("points") {
			Some(Value::Array(points)) => points
				.iter()
				.map(|point| match point.as_array().map(|pair| pair.iter().map(Value::as_f64).collect::<Vec<_>>()).as_deref() {
					Some(&[Some(x), Some(y)]) if x >= 0.0 && y >= 0.0 => Ok((x as u32, y as u32)),
					_ => Err(bad(format!("a point is [x, y] in pixels, not {point}"))),
				})
				.collect::<Result<_, _>>()?,
			_ => return Err(bad("missing \"points\" ([[x, y], ..])")),
		};
		self.open_renderer()?;
		self.state(scene)?;
		let renderer = self.renderer.as_ref().expect("opened above");
		let state = self.scenes.get_mut(scene).expect("made above");
		let generation = state.editor.generation();
		let stream = state.streams.get_mut(&stream_name).ok_or_else(|| bad(format!("stream {stream_name:?} has not rendered: render first")))?;
		let last = stream.last.as_mut().ok_or_else(|| bad("render first"))?;
		let scene_ref = state.editor.frame();
		if last.generation != generation || last.ids.is_none() {
			// an ids frame of the scene as it is, from the last frame's camera and size, not encoded
			let view = ViewRequest { ids: true, camera: last.camera.spec(), ..last.view.clone() };
			let (mut images, _) = renderer.render(scene_ref, std::slice::from_ref(&view)).map_err(|error| OpError::new("render_failed", format!("{error:#}")))?;
			let image = images.pop().ok_or_else(|| OpError::new("render_failed", "the renderer drew no image"))?;
			*last = Last { generation, view: last.view.clone(), camera: image.camera, ids: image.ids, depth: image.depth };
		}
		let (width, height) = (last.view.width, last.view.height);
		let ids = last.ids.as_deref().unwrap_or(&[]);
		// what each point hits, read while the scene is borrowed; the ref strings after
		let mut found = Vec::with_capacity(points.len());
		for (x, y) in points {
			if x >= width || y >= height {
				return Err(bad(format!("point [{x}, {y}] is outside the {width} x {height} frame")));
			}
			let at = (y * width + x) as usize;
			let id = ids.get(at).copied().unwrap_or(0);
			let Some(part) = id.checked_sub(1).and_then(|index| scene_ref.parts.get(index as usize)) else {
				found.push(None);
				continue;
			};
			let depth = last.depth.as_deref().and_then(|depth| depth.get(at)).copied().unwrap_or(0.0);
			let point = last.camera.world_at((x, y), (width, height), depth);
			let distance = point.map(|point| (point - last.camera.eye.as_dvec3()).length());
			found.push(Some((part.referent, part.class.clone(), part.path.clone(), point, distance)));
		}
		let mut hits = Vec::with_capacity(found.len());
		for entry in found {
			let Some((referent, class, path, point, distance)) = entry else {
				hits.push(Value::Null);
				continue;
			};
			let live = referent.filter(|referent| state.editor.document().dom.get_by_ref(*referent).is_some());
			let reference = live.map(|referent| state.refs.name_of(&state.editor, referent));
			let name = live.and_then(|referent| state.editor.document().dom.get_by_ref(referent)).map(|instance| instance.name.clone());
			let mut hit = json!({ "ref": reference, "class": class, "name": name, "path": path });
			if let (Some(point), Some(distance)) = (point, distance) {
				hit["position"] = json!([point.x, point.y, point.z]);
				hit["distance"] = json!(distance);
			}
			hits.push(hit);
		}
		Ok(json!({ "hits": hits, "generation": generation }))
	}
}

impl SceneServer {
	/// Starts a stream's recording: every frame the stream draws from now on (`render`, `record_frame`) goes into the
	/// video through ffmpeg, as `r-object video` encodes its clips, until `record_stop`.
	fn record_start(&mut self, scene: &str, request: &Value) -> OpResult {
		let stream_name = optional_string(request, "stream")?.unwrap_or("main").to_string();
		let view = view_of(request)?;
		let fps = match request.get("fps") {
			None | Some(Value::Null) => 30.0,
			Some(fps) => fps.as_f64().filter(|fps| *fps > 0.0 && *fps <= MAX_FPS).ok_or_else(|| bad(format!("fps is a number above 0, at most {MAX_FPS}, not {fps}")))?,
		};
		let file = match request.get("out") {
			Some(Value::String(file)) => file.as_str(),
			Some(Value::Object(map)) if map.get("file").is_some_and(Value::is_string) => map["file"].as_str().unwrap_or_default(),
			_ => return Err(bad("missing \"out\" (the video's path: .mp4, .webm or .gif)")),
		};
		let file = std::path::absolute(file).unwrap_or_else(|_| PathBuf::from(file));
		let format = match file.extension().and_then(|extension| extension.to_str()).map(str::to_ascii_lowercase).as_deref() {
			Some("mp4") => crate::video::VideoFormat::Mp4,
			Some("webm") => crate::video::VideoFormat::Webm,
			Some("gif") => crate::video::VideoFormat::Gif,
			_ => return Err(bad(format!("out: a .mp4, .webm or .gif file, not {}", file.display()))),
		};
		if format != crate::video::VideoFormat::Gif && (!view.width.is_multiple_of(2) || !view.height.is_multiple_of(2)) {
			return Err(bad(format!("an MP4 or WebM takes even sizes, not {} x {}", view.width, view.height)));
		}
		let camera = match request.get("camera") {
			None | Some(Value::Null) => None,
			// checked now when it is a spec; a camera instance or "stream" is read at each frame
			Some(camera) => {
				if camera.is_object() && camera.get("instance").is_none() {
					camera_spec(camera)?;
				} else if !camera.is_object() && camera.as_str() != Some("stream") {
					return Err(bad(format!("camera is a CameraSpec, {{\"instance\": ref}} or \"stream\", not {camera}")));
				}
				Some(camera.clone())
			}
		};
		let recording = self.state(scene)?.streams.get(&stream_name).is_some_and(|stream| stream.recording.is_some());
		if recording {
			return Err(bad(format!("stream {stream_name:?} is recording already (record_stop it, or record another \"stream\")")));
		}
		let ffmpeg = self.ffmpeg.clone().unwrap_or_else(crate::video::find_ffmpeg).ok_or_else(|| {
			let mut error = OpError::new("io", "recording needs ffmpeg, which was not found");
			error.hint = Some("install ffmpeg on the PATH, or set R_OBJECT_FFMPEG to its executable".into());
			error
		})?;
		if let Some(folder) = file.parent() {
			std::fs::create_dir_all(folder).map_err(|error| OpError::new("io", format!("creating {}: {error}", folder.display())))?;
		}
		let recorder = crate::video::FrameRecorder::start(format, &ffmpeg, &file, (view.width, view.height), fps as f32).map_err(|error| OpError::new("io", format!("{error:#}")))?;
		let encoder = recorder.encoder();
		let reply = json!({ "file": file, "fps": fps, "width": view.width, "height": view.height, "encoder": encoder });
		let state = self.scenes.get_mut(scene).expect("made above");
		state.streams.entry(stream_name).or_insert_with(Stream::new).recording = Some(Recording { recorder, file, view, camera, fps });
		Ok(reply)
	}

	/// A frame drawn into a stream's recording alone: a render with no image out.
	fn record_frame(&mut self, scene: &str, request: &Value) -> OpResult {
		let stream_name = optional_string(request, "stream")?.unwrap_or("main");
		if self.scenes.get(scene).and_then(|state| state.streams.get(stream_name)).is_none_or(|stream| stream.recording.is_none()) {
			self.state(scene)?;
			return Err(bad(format!("stream {stream_name:?} is not recording (record_start first)")));
		}
		let mut render = request.clone();
		render["out"] = json!({ "none": true });
		self.render(scene, &render)
	}

	/// Ends a stream's recording: the video is finished and put in place.
	fn record_stop(&mut self, scene: &str, request: &Value) -> OpResult {
		let stream_name = optional_string(request, "stream")?.unwrap_or("main");
		let state = self.state(scene)?;
		let recording = state.streams.get_mut(stream_name).and_then(|stream| stream.recording.take()).ok_or_else(|| bad(format!("stream {stream_name:?} is not recording")))?;
		let Recording { recorder, file, view, fps, .. } = recording;
		if recorder.frames() == 0 {
			return Err(bad("no frames were recorded (render or record_frame on the stream first); the recording is discarded"));
		}
		let encoder = recorder.encoder();
		let frames = recorder.finish().map_err(|error| OpError::new("io", format!("recording {}: {error:#}", file.display())))?;
		let duration = ((frames as f64 / fps) * 1e6).round() / 1e6;
		Ok(json!({ "file": file, "frames": frames, "duration": duration, "fps": fps, "width": view.width, "height": view.height, "encoder": encoder }))
	}
}

/// Moves a scene's clock: by `dt` seconds, or to `time`. Its emitters, beams and stars are drawn at the new moment.
fn step(state: &mut SceneState, request: &Value) -> OpResult {
	let number = |key: &str| -> Result<Option<f64>, OpError> {
		match request.get(key) {
			None | Some(Value::Null) => Ok(None),
			Some(value) => value.as_f64().filter(|value| *value >= 0.0 && value.is_finite()).map(Some).ok_or_else(|| bad(format!("\"{key}\" is seconds, 0 or more, not {value}"))),
		}
	};
	let time = match (number("dt")?, number("time")?) {
		(Some(dt), None) => state.time.unwrap_or(0.0) + dt,
		(None, Some(time)) => time,
		_ => return Err(bad("step takes \"dt\" (seconds to move on) or \"time\" (the moment to move to)")),
	};
	state.time = Some(time);
	advance(state)?;
	Ok(json!({ "time": time }))
}

/// A tween of one instance's properties (`tween`), as `TweenService:Create(instance, TweenInfo.new(..), props):Play()` at
/// the clock it was made at: each property stepped as a playback steps a `to` tween ([`LoneTween`]).
struct Tweening {
	id: String,
	referent: Ref,
	props: Vec<Tweened>,
}

/// One property a tween moves.
struct Tweened {
	/// The name it was given
	name: String,
	/// The property as TweenService tells tweens apart: the stored name, or a part's Position, Orientation or Rotation
	/// (`derived`: written through the part's CFrame)
	key: &'static str,
	derived: bool,
	/// Its value when the tween's first step came (`fixed`), as the playback's JSON holds it
	from: Value,
	fixed: bool,
	to: Value,
	tween: Tween,
	lone: LoneTween,
}

impl Tweened {
	/// How far its steps are worked out: past its end, or a minute on for one repeating for ever (worked out again later).
	fn until(tween: &Tween, clock: f32) -> f32 {
		let cycle = tween.duration.max(0.0) * if tween.reverses { 2.0 } else { 1.0 };
		if tween.repeat_count < 0 {
			clock.max(tween.at) + 60.0
		} else {
			tween.at + (tween.delay + cycle + 0.1) * (tween.repeat_count as f32 + 1.0) + 1.0
		}
	}

	fn work_out(&mut self, clock: f32) {
		self.lone = LoneTween::new(Tween { to: Some(self.to.clone()), ..self.tween.clone() }, self.from.clone(), Self::until(&self.tween, clock));
	}
}

/// An animation track (`animate`): a KeyframeSequence played onto a model's joints from the clock it was made at.
struct Track {
	id: String,
	model: Ref,
	sequence: Arc<Sequence>,
	start: f64,
	speed: f64,
	weight: f32,
	looped: bool,
	/// Seconds it fades in over (AnimationTrack:Play's fadeTime)
	fade: f64,
	/// When it stopped (`animate_stop`, or its end unlooped) and the seconds it fades out over then
	stopped: Option<(f64, f64)>,
}

impl Track {
	/// Its time in the sequence at `clock`, and its weight then (faded in and out); None once it has faded out.
	fn at(&mut self, clock: f64) -> Option<(f32, f32)> {
		let elapsed = (clock - self.start).max(0.0);
		let length = f64::from(self.sequence.length);
		let mut time = elapsed * self.speed;
		if self.looped {
			time = if length > 0.0 { time % length } else { 0.0 };
		} else if time >= length {
			// an unlooped track stops at its end, faded out as AnimationTrack:Stop() fades it (holding its last pose)
			if self.stopped.is_none() && self.speed > 0.0 {
				self.stopped = Some((self.start + length / self.speed, DEFAULT_FADE));
			}
			time = length;
		}
		let fade_in = if self.fade > 0.0 { (elapsed / self.fade).min(1.0) } else { 1.0 };
		let fade_out = match self.stopped {
			Some((at, fade)) if clock >= at + fade => return None,
			Some((at, fade)) if fade > 0.0 => (1.0 - (clock - at) / fade).clamp(0.0, 1.0),
			_ => 1.0,
		};
		Some((time as f32, self.weight * (fade_in * fade_out) as f32))
	}
}

/// AnimationTrack:Play's and :Stop's fadeTime.
const DEFAULT_FADE: f64 = 0.1;

/// A request's number field, finite and at least `least`; `default` when it is not given.
fn number_at_least(request: &Value, key: &str, least: f64, default: f64) -> Result<f64, OpError> {
	match request.get(key) {
		None | Some(Value::Null) => Ok(default),
		Some(value) => value.as_f64().filter(|number| number.is_finite() && *number >= least).ok_or_else(|| bad(format!("\"{key}\" is a number, {least} or more, not {value}"))),
	}
}

/// An item of `Enum.<enumeration>` a request names in `key` by its name (`"Quad"`, `"Enum.EasingStyle.Quad"`) or
/// number; `default` when it names none.
fn enum_word(request: &Value, key: &str, enumeration: &str, default: &'static str) -> Result<&'static str, OpError> {
	let descriptor: &'static rbx_reflection::EnumDescriptor<'static> = &props::database().enums[enumeration];
	let refuse = |given: &Value| {
		let mut error = OpError::new("bad_value", format!("\"{key}\" is an Enum.{enumeration} item, not {given}"));
		error.hint = given.as_str().and_then(|text| value::nearest(text, descriptor.items.keys().map(|name| name.as_ref()))).map(String::into_boxed_str);
		error.expected = Some(format!("Enum.{enumeration}: {}", { let mut names: Vec<&str> = descriptor.items.keys().map(|name| name.as_ref()).collect(); names.sort(); names.join(", ") }).into_boxed_str());
		error
	};
	match request.get(key) {
		None | Some(Value::Null) => Ok(default),
		Some(Value::String(text)) => {
			let name = text.strip_prefix(&format!("Enum.{enumeration}.")).unwrap_or(text);
			descriptor.items.get_key_value(name).map(|(name, _)| name.as_ref()).ok_or_else(|| refuse(&request[key]))
		}
		Some(Value::Number(number)) => number.as_u64().and_then(|number| u32::try_from(number).ok()).and_then(|number| props::enum_name(enumeration, number)).ok_or_else(|| refuse(&request[key])),
		Some(other) => Err(refuse(other)),
	}
}

/// A property's value as a tween goes between it (the playback's JSON form: numbers, `[x, y, z]`, a CFrame's 12
/// numbers): what is written for `name` and whether it is a part's Position, Orientation or Rotation. A type
/// TweenService cannot tween (text, content, sequences, BrickColor, ..) is refused.
fn tween_value(instance: &rbx_dom_weak::Instance, name: &str) -> Result<(Value, &'static str, bool), OpError> {
	let class = instance.class.as_str();
	if props::is_a(instance, "BasePart") && matches!(name, "Position" | "Orientation" | "Rotation") {
		let tagged = value::derived(instance, name, &mut |_| None).unwrap_or(Value::Null);
		let key = match name {
			"Position" => "Position",
			"Orientation" => "Orientation",
			_ => "Rotation",
		};
		return Ok((tagged["Vector3"].clone(), key, true));
	}
	let refuse = |why: &str| OpError::new("bad_value", format!("{class}.{name} cannot be tweened: {why}")).property(name).expecting("a number, bool, Vector3, Vector2, Color3, CFrame, UDim, UDim2, Rect or Enum property");
	if matches!(name, "Name" | "Parent" | "ClassName" | "BrickColor") {
		return Err(refuse("TweenService tweens numbers, vectors, colours, CFrames, UDims, Rects, bools and enums"));
	}
	let stored = match value::stored_name(class, name) {
		Ok(Some(stored)) => stored,
		Ok(None) => return Err(refuse("it is not stored")),
		Err(error) => return Err(OpError::from(error).property(name)),
	};
	let tweenable = matches!(
		props::get(instance, stored),
		Some(Variant::Float32(_) | Variant::Float64(_) | Variant::Int32(_) | Variant::Int64(_) | Variant::Bool(_) | Variant::Vector3(_) | Variant::Vector2(_) | Variant::Color3(_) | Variant::Color3uint8(_) | Variant::CFrame(_) | Variant::OptionalCFrame(Some(_)) | Variant::UDim(_) | Variant::UDim2(_) | Variant::Rect(_) | Variant::Enum(_))
	);
	match crate::scene::playback::authored(instance, stored) {
		Some(json) if tweenable => Ok((json, stored, false)),
		_ => Err(refuse("TweenService tweens numbers, vectors, colours, CFrames, UDims, Rects, bools and enums")),
	}
}

impl OpError {
	fn expecting(mut self, what: &str) -> Self {
		self.expected.get_or_insert_with(|| what.into());
		self
	}
}

/// `tween`: TweenService:Create(ref, TweenInfo.new(time, style, direction, repeat, reverses, delay), props):Play() at the
/// scene's clock. Each property goes from its value when the tween's first step comes to the one given, stepped once a
/// frame as `r-object render --time` steps a playback's tween; a tween of a property another tween is moving cancels that
/// one, as TweenService does.
fn tween(state: &mut SceneState, request: &Value) -> OpResult {
	let name = string(request, "ref")?;
	let referent = state.resolve(name)?;
	let given = object(request, "props")?.filter(|props| !props.is_empty()).ok_or_else(|| bad("tween takes \"props\": each property's end value").on(name))?;
	let duration = number_at_least(request, "time", 0.0, 1.0)?;
	let delay = number_at_least(request, "delay", 0.0, 0.0)?;
	let style = enum_word(request, "style", "EasingStyle", "Quad")?;
	let direction = enum_word(request, "direction", "EasingDirection", "Out")?;
	let repeat = match request.get("repeat") {
		None | Some(Value::Null) => 0,
		Some(value) => value.as_i64().filter(|count| *count >= -1 && *count <= i64::from(i32::MAX)).ok_or_else(|| bad(format!("\"repeat\" is the times played again, -1 for ever, not {value}")))? as i32,
	};
	let reverses = flag(request, "reverses")?;
	let clock = state.clock() as f32;
	let tween = Tween { at: clock, duration: duration as f32, easing: Some(style.to_string()), direction: Some(direction.to_string()), repeat_count: repeat, reverses, delay: delay as f32, ..Default::default() };
	let instance = state.editor.document().dom.get_by_ref(referent).ok_or_else(|| OpError::new("unknown_ref", format!("no instance {name:?}")).on(name))?;
	let class = instance.class.to_string();
	let refs = |text: &str| state.refs.resolve(&state.editor, text);
	let mut props = Vec::new();
	for (property, json) in given {
		let (from, key, derived) = tween_value(instance, property).map_err(|error| error.on(name))?;
		// the end value converted as `set` converts it, then read back as the tween goes between them
		let mut end = scratch(&class, Some(instance));
		match value::convert(end.root(), property, json, &refs).map_err(|error| OpError::from(error).property(property).on(name))? {
			Write::Props { set, clear } => {
				let root = end.root_mut();
				for name in clear {
					root.properties.remove(&name);
				}
				root.properties.extend(set);
			}
			_ => return Err(bad(format!("{property} cannot be tweened")).property(property).on(name)),
		}
		let (to, _, _) = tween_value(end.root(), property).map_err(|error| error.on(name))?;
		let mut tweened = Tweened { name: property.clone(), key, derived, from, fixed: delay <= 0.0, to, tween: tween.clone(), lone: LoneTween::new(Tween::default(), Value::Null, 0.0) };
		tweened.work_out(clock);
		props.push(tweened);
	}
	// a newer tween of a property takes it: the older tween is cancelled
	let keys: HashSet<&str> = props.iter().map(|prop| prop.key).collect();
	let SceneState { tweens, ended, .. } = state;
	tweens.retain(|older| {
		let taken = older.referent == referent && older.props.iter().any(|prop| keys.contains(prop.key));
		if taken {
			ended.insert(older.id.clone(), "Cancelled");
		}
		!taken
	});
	state.named += 1;
	let id = format!("tween:{}", state.named);
	state.tweens.push(Tweening { id: id.clone(), referent, props });
	advance(state)?;
	Ok(json!({ "tween": id }))
}

/// `tween_cancel`: stops a tween where it is (TweenBase:Cancel); its properties keep the values it last wrote. The reply
/// says how it ended: "Cancelled", or "Completed" for one that had already finished.
fn tween_cancel(state: &mut SceneState, request: &Value) -> OpResult {
	let id = string(request, "tween")?;
	if let Some(index) = state.tweens.iter().position(|tween| tween.id == id) {
		state.tweens.remove(index);
		state.ended.insert(id.to_string(), "Cancelled");
	}
	match state.ended.get(id) {
		Some(how) => Ok(json!({ "state": how })),
		None => Err(OpError::new("unknown_ref", format!("no tween {id:?}")).on(id)),
	}
}

/// `animate`: plays a KeyframeSequence (a ref in the scene, or the first one in a .rbxm / .rbxmx file) onto the joints of
/// a model (named by the model, or its Humanoid, AnimationController or Animator) from the scene's clock, as
/// AnimationTrack:Play(fade, weight, speed) does.
fn animate(state: &mut SceneState, request: &Value) -> OpResult {
	let name = string(request, "ref")?;
	let referent = state.resolve(name)?;
	let dom = &state.editor.document().dom;
	let instance = dom.get_by_ref(referent).ok_or_else(|| OpError::new("unknown_ref", format!("no instance {name:?}")).on(name))?;
	let parent_of = |referent: Ref| dom.get_by_ref(referent).map_or(Ref::none(), |instance| instance.parent());
	let model = match instance.class.as_str() {
		"Humanoid" | "AnimationController" => parent_of(referent),
		"Animator" => parent_of(parent_of(referent)),
		_ => referent,
	};
	if !dom.get_by_ref(model).is_some_and(|model| props::is_a(model, "Model")) || is_service(&state.editor, model) {
		return Err(bad(format!("animate plays on a Model, or its Humanoid, AnimationController or Animator, not {name} (a {})", instance.class)).on(name));
	}
	let animation = string(request, "animation")?;
	let sequence = match state.refs.resolve(&state.editor, animation) {
		Some(sequence) => Sequence::read(dom, sequence).map_err(|error| OpError::new("bad_value", format!("{animation}: {error:#}")).on(animation))?,
		None if animation.ends_with(".rbxm") || animation.ends_with(".rbxmx") || animation.contains(['/', '\\']) => {
			let bytes = std::fs::read(animation).map_err(|error| OpError::new("io", format!("reading {animation}: {error}")))?;
			let file = crate::scene::edit::read(&bytes).map_err(|error| OpError::new("load_failed", format!("{animation}: {error:#}")))?;
			let found = file.dom.descendants().find(|instance| instance.class == "KeyframeSequence").map(|instance| instance.referent()).ok_or_else(|| OpError::new("bad_value", format!("{animation} holds no KeyframeSequence")))?;
			Sequence::read(&file.dom, found).map_err(|error| OpError::new("bad_value", format!("{animation}: {error:#}")))?
		}
		None => return Err(OpError::new("unknown_ref", format!("no instance {animation:?} (a KeyframeSequence's ref, or a .rbxm / .rbxmx path)")).on(animation)),
	};
	let looped = match request.get("looped") {
		None | Some(Value::Null) => sequence.looped,
		Some(_) => flag(request, "looped")?,
	};
	let speed = number_at_least(request, "speed", 0.0, 1.0)?;
	let weight = number_at_least(request, "weight", 0.0, 1.0)? as f32;
	let fade = number_at_least(request, "fade", 0.0, DEFAULT_FADE)?;
	if let std::collections::hash_map::Entry::Vacant(entry) = state.rigs.entry(model) {
		entry.insert(Rig::of(dom, model).map_err(|error| bad(format!("{name}: {error:#}")).on(name))?);
	}
	let length = sequence.length;
	state.named += 1;
	let id = format!("track:{}", state.named);
	let start = state.clock();
	state.tracks.push(Track { id: id.clone(), model, sequence: Arc::new(sequence), start, speed, weight, looped, fade, stopped: None });
	advance(state)?;
	Ok(json!({ "track": id, "length": length, "looped": looped }))
}

/// `animate_stop`: AnimationTrack:Stop(fade): the track fades out from the scene's clock over `fade` seconds (0.1).
fn animate_stop(state: &mut SceneState, request: &Value) -> OpResult {
	let id = string(request, "track")?;
	let fade = number_at_least(request, "fade", 0.0, DEFAULT_FADE)?;
	let clock = state.clock();
	match state.tracks.iter_mut().find(|track| track.id == id) {
		Some(track) => {
			if track.stopped.is_none_or(|(at, old)| clock + fade < at + old) {
				track.stopped = Some((clock, fade));
			}
		}
		None if state.ended.contains_key(id) => {}
		None => return Err(OpError::new("unknown_ref", format!("no track {id:?}")).on(id)),
	}
	advance(state)?;
	Ok(json!({ "state": if state.tracks.iter().any(|track| track.id == id) { "Stopping" } else { "Stopped" } }))
}

/// Writes what the tweens and the animation tracks make of the scene at its clock: each tween's properties, and each
/// animated model's parts and Bones posed by its tracks (the highest priority keying a joint wins, tracks of one
/// priority blended by weight, a weight under 1 in all towards the rest pose). Tweens and tracks that ended, or whose
/// instance is gone, are dropped; a model whose last track ended is put back at rest.
fn advance(state: &mut SceneState) -> Result<(), OpError> {
	let clock = state.clock();
	let internal = |error: anyhow::Error| OpError::new("internal", format!("{error:#}"));
	let mut tweens = std::mem::take(&mut state.tweens);
	tweens.retain_mut(|tweening| {
		let alive = state.editor.document().dom.get_by_ref(tweening.referent).is_some() && !state.editor.is_destroyed(tweening.referent);
		if !alive {
			state.ended.insert(tweening.id.clone(), "Cancelled");
		}
		alive
	});
	for tweening in &mut tweens {
		let mut done = true;
		for prop in &mut tweening.props {
			if clock as f32 > prop.lone.until() - 1.0 {
				prop.work_out(clock as f32);
			}
			let Some(mut value) = prop.lone.at(clock as f32) else {
				done = false;
				continue;
			};
			if !prop.fixed {
				// a delayed tween goes from the value the property has when its delay ends
				prop.fixed = true;
				let instance = state.editor.document().dom.get_by_ref(tweening.referent).expect("alive");
				let (now, _, _) = tween_value(instance, &prop.name)?;
				if now != prop.from {
					prop.from = now;
					prop.work_out(clock as f32);
					value = prop.lone.at(clock as f32).unwrap_or(value);
				}
			}
			let instance = state.editor.document().dom.get_by_ref(tweening.referent).expect("alive");
			if prop.derived {
				let write = value::convert(instance, &prop.name, &value, &|_| None)?;
				apply(&mut state.editor, tweening.referent, vec![write], Vec::new())?;
			} else {
				let existing = props::get(instance, prop.key).cloned();
				let converted = value::limited(prop.key, crate::scene::playback::variant(&value, existing.as_ref()).map_err(internal)?);
				state.editor.set(tweening.referent, rbx_dom_weak::ustr(prop.key), converted).map_err(internal)?;
			}
			done &= prop.lone.ended().is_some_and(|end| clock as f32 >= end - 1e-6);
		}
		if done {
			state.ended.insert(tweening.id.clone(), "Completed");
		}
	}
	tweens.retain(|tweening| !state.ended.contains_key(&tweening.id));
	state.tweens = tweens;
	// the animated models: each one's joints' offsets from its tracks, its parts placed from its root along them
	let mut models: Vec<Ref> = Vec::new();
	for model in state.tracks.iter().map(|track| track.model).chain(state.rigs.keys().copied()) {
		if !models.contains(&model) {
			models.push(model);
		}
	}
	for model in models {
		let gone = state.editor.document().dom.get_by_ref(model).is_none() || state.editor.is_destroyed(model);
		let mut by_joint: HashMap<String, Vec<(u32, f32, glam::Affine3A)>> = HashMap::new();
		let mut tracks: Vec<&mut Track> = state.tracks.iter_mut().filter(|track| track.model == model).collect();
		let mut finished = Vec::new();
		for track in tracks.iter_mut() {
			match track.at(clock) {
				Some(_) if gone => finished.push(track.id.clone()),
				Some((time, weight)) => {
					if weight <= 0.0 {
						continue;
					}
					let sequence = &track.sequence;
					for joint in sequence.joints() {
						if let Some(pose) = sequence.pose(joint, time) {
							by_joint.entry(joint.to_string()).or_default().push((sequence.priority, weight, pose));
						}
					}
				}
				None => finished.push(track.id.clone()),
			}
		}
		let mut transforms: HashMap<String, glam::Affine3A> = HashMap::new();
		for (joint, poses) in by_joint {
			let top = poses.iter().map(|(priority, ..)| *priority).max().unwrap_or(0);
			let (mut blended, mut total) = (glam::Affine3A::IDENTITY, 0.0f32);
			for &(_, weight, pose) in poses.iter().filter(|(priority, ..)| *priority == top) {
				total += weight;
				blended = crate::scene::playback::between(&blended, &pose, weight / total);
			}
			if total < 1.0 {
				blended = crate::scene::playback::between(&glam::Affine3A::IDENTITY, &blended, total);
			}
			transforms.insert(joint, blended);
		}
		drop(tracks);
		let any_left = state.tracks.iter().any(|track| track.model == model && !finished.contains(&track.id));
		for id in finished {
			state.ended.insert(id, "Stopped");
		}
		state.tracks.retain(|track| !state.ended.contains_key(&track.id));
		if gone {
			state.rigs.remove(&model);
			continue;
		}
		let rig = &state.rigs[&model];
		let root = state.editor.document().dom.get_by_ref(rig.root).and_then(|part| props::cframe(part, "CFrame")).unwrap_or(glam::Affine3A::IDENTITY);
		let mut writes: Vec<(Ref, glam::Affine3A)> = rig.place(root, &transforms);
		writes.extend(rig.bones.iter().map(|(bone, name, rest)| (*bone, *rest * transforms.get(name).copied().unwrap_or(glam::Affine3A::IDENTITY))));
		for (referent, cframe) in writes {
			if state.editor.document().dom.get_by_ref(referent).is_some() {
				state.editor.set(referent, rbx_dom_weak::ustr("CFrame"), Variant::CFrame(crate::scene::build::cframe(cframe))).map_err(internal)?;
			}
		}
		if !any_left {
			state.rigs.remove(&model);
		}
	}
	Ok(())
}

impl Drop for SceneServer {
	/// The renders written to the default place go with the process.
	fn drop(&mut self) {
		if !self.written.is_empty() {
			let _ = std::fs::remove_dir_all(self.frames_dir());
		}
	}
}

impl crate::viewport::Commands for SceneServer {
	fn handle(&mut self, request: &Value) -> Option<anyhow::Result<Value>> {
		request.get("op")?;
		Some(Ok(self.handle_op(request)))
	}

	/// A line that is not JSON has no id to answer under: `{"id": null, "ok": false, ..}`.
	fn unparsed(&mut self, error: &anyhow::Error) -> Option<Value> {
		Some(json!({ "id": null, "ok": false, "error": bad(format!("{error:#}")).to_json() }))
	}

	fn release_idle(&mut self) {
		self.release_kept();
	}
}

fn create(state: &mut SceneState, request: &Value) -> OpResult {
	let class = string(request, "class")?;
	if !value::class_exists(class) {
		return Err(value::unknown_class(class).into());
	}
	let parent = state.resolve_field(request, "parent", Some(state.default_parent()))?;
	let name = optional_string(request, "ref")?;
	if let Some(name) = name {
		state.refs.check_new(name)?;
	}
	let refs = |text: &str| state.refs.resolve(&state.editor, text);
	let (writes, attributes) = plan(class, None, object(request, "props")?, object(request, "attributes")?, &refs)?;
	let referent = state.editor.create(class, parent).map_err(|error| OpError::new("bad_request", format!("{error:#}")))?;
	let name = match name {
		Some(name) => {
			state.refs.bind(name.to_string(), referent);
			name.to_string()
		}
		None => state.refs.name_of(&state.editor, referent),
	};
	apply(&mut state.editor, referent, writes, attributes).map_err(|error| error.on(&name))?;
	state.warm = true;
	Ok(json!({ "ref": name }))
}

fn set(state: &mut SceneState, request: &Value) -> OpResult {
	let name = string(request, "ref")?;
	let referent = state.resolve(name)?;
	let instance = state.editor.document().dom.get_by_ref(referent).ok_or_else(|| OpError::new("unknown_ref", format!("no instance {name:?}")).on(name))?;
	let class = instance.class.to_string();
	let refs = |text: &str| state.refs.resolve(&state.editor, text);
	let (writes, attributes) = plan(&class, Some(instance), object(request, "props")?, object(request, "attributes")?, &refs).map_err(|error| error.on(name))?;
	if writes.iter().any(|write| matches!(write, Write::Parent(_))) && is_service(&state.editor, referent) {
		return Err(fixed(&state.editor, referent, name, "moved").property("Parent"));
	}
	let content = apply(&mut state.editor, referent, writes, attributes).map_err(|error| error.on(name))?;
	state.warm |= content;
	Ok(json!({}))
}

fn get(state: &mut SceneState, request: &Value) -> OpResult {
	let name = string(request, "ref")?;
	let referent = state.resolve(name)?;
	let SceneState { editor, refs, .. } = state;
	let editor: &Editor = editor;
	let instance = editor.document().dom.get_by_ref(referent).ok_or_else(|| OpError::new("unknown_ref", format!("no instance {name:?}")).on(name))?;
	let class = instance.class.to_string();
	let mut name_ref = |target: Ref| editor.document().dom.get_by_ref(target).map(|_| refs.name_of(editor, target));
	let mut found = Map::new();
	let mut defaulted = Vec::new();
	let asked = wanted(request)?;
	let every = asked.is_none();
	let all = flag(request, "all")?;
	let wanted: Vec<String> = match asked {
		Some(names) => names,
		None => {
			let mut stored: Vec<String> = instance.properties.keys().map(|name| name.to_string()).collect();
			stored.sort();
			let mut names = vec!["Name".to_string(), "ClassName".to_string(), "Parent".to_string()];
			let part = props::is_a(instance, "BasePart");
			if part {
				names.extend(["Position".to_string(), "Orientation".to_string()]);
			}
			if all {
				// every name describe lists, a default for each one not set
				if part {
					names.extend(["Rotation".to_string(), "BrickColor".to_string()]);
				}
				names.extend(value::listed_names(&class)?.into_iter().map(str::to_string));
			}
			names.extend(stored);
			names
		}
	};
	let mut seen = HashSet::new();
	for property in wanted.iter().filter(|name| seen.insert(name.as_str())) {
		if let Some(value) = value::derived(instance, property, &mut name_ref) {
			found.insert(property.clone(), value);
			continue;
		}
		let stored = match value::stored_name(&class, property) {
			Ok(Some(stored)) => stored,
			other => {
				// every stored property: one the reflection database does not know (a newer file's) as it is stored
				if every && let Some(value) = instance.properties.get(&rbx_dom_weak::ustr(property)) {
					let value = editor.given(referent, rbx_dom_weak::ustr(property)).unwrap_or(value);
					found.insert(property.clone(), value::to_json(value, &mut name_ref));
					continue;
				}
				return Err(match other {
					Err(error) => OpError::from(error).property(property).on(name),
					Ok(_) => OpError::new("read_only", format!("{class}.{property} is not stored, so the scene has no value for it")).property(property).on(name),
				});
			}
		};
		let value = match editor.given(referent, rbx_dom_weak::ustr(stored)).or_else(|| instance.properties.get(&rbx_dom_weak::ustr(stored))) {
			Some(value) => value,
			None => match value::default(&class, stored) {
				Some(value) => {
					defaulted.push(property.clone());
					value
				}
				None => {
					found.insert(property.clone(), Value::Null);
					continue;
				}
			},
		};
		found.insert(property.clone(), value::property_json(&class, stored, value, &mut name_ref));
	}
	Ok(json!({ "props": found, "defaulted": defaulted }))
}

fn destroy(state: &mut SceneState, request: &Value) -> OpResult {
	let name = string(request, "ref")?;
	let referent = state.resolve(name)?;
	if is_service(&state.editor, referent) {
		return Err(fixed(&state.editor, referent, name, "destroyed"));
	}
	let gone = state.editor.destroy(referent).map_err(|error| bad(format!("{error:#}")).on(name))?;
	let destroyed: Vec<String> = gone.into_iter().filter_map(|referent| state.refs.retire(referent)).collect();
	Ok(json!({ "destroyed": destroyed }))
}

fn clone(state: &mut SceneState, request: &Value) -> OpResult {
	let name = string(request, "ref")?;
	let referent = state.resolve(name)?;
	let parent = match request.get("parent") {
		None | Some(Value::Null) => state.editor.document().dom.get_by_ref(referent).map(|instance| instance.parent()).unwrap_or_else(Ref::none),
		Some(_) => state.resolve_field(request, "parent", None)?,
	};
	if parent.is_none() || state.editor.is_parked(parent) {
		return Err(bad("clone: name a parent in the world").on(name));
	}
	let alias = optional_string(request, "as")?;
	if let Some(alias) = alias {
		state.refs.check_new(alias)?;
	}
	let copies = state.editor.clone_into(referent, parent).map_err(|error| bad(format!("{error:#}")).on(name))?;
	let top = copies[&referent];
	let top_name = match alias {
		Some(alias) => {
			state.refs.bind(alias.to_string(), top);
			alias.to_string()
		}
		None => state.refs.name_of(&state.editor, top),
	};
	let mut map = Map::new();
	let mut originals: Vec<(Ref, Ref)> = copies.into_iter().collect();
	originals.sort_by_key(|(original, _)| format!("{original:?}"));
	for (original, copy) in originals {
		if let Some(original_name) = state.refs.by_ref.get(&original).cloned() {
			let copy_name = if copy == top { top_name.clone() } else { state.refs.name_of(&state.editor, copy) };
			map.insert(original_name, json!(copy_name));
		}
	}
	state.warm = true;
	Ok(json!({ "ref": top_name, "map": map }))
}

fn find(state: &mut SceneState, request: &Value) -> OpResult {
	let dom = &state.editor.document().dom;
	let mut found = Vec::new();
	if let Some(path) = optional_string(request, "path")? {
		let segments = crate::scene::load::split_path(path).map_err(|error| bad(format!("path {path:?}: {error:#}")))?;
		let mut current = Some(dom.root_ref());
		for segment in &segments {
			current = current.and_then(|parent| dom.get_by_ref(parent)).and_then(|parent| parent.children().iter().copied().find(|&child| dom.get_by_ref(child).is_some_and(|child| &child.name == segment)));
		}
		found.extend(current.filter(|&referent| !state.editor.is_parked(referent)));
	} else {
		let under = state.resolve_field(request, "under", Some("game"))?;
		let name = optional_string(request, "name")?;
		let class = optional_string(request, "class")?;
		let recursive = request.get("recursive").and_then(Value::as_bool).unwrap_or(false);
		let mut stack: Vec<Ref> = dom.get_by_ref(under).map(|instance| instance.children().iter().rev().copied().collect()).unwrap_or_default();
		while let Some(referent) = stack.pop() {
			let Some(instance) = dom.get_by_ref(referent) else { continue };
			if state.editor.is_parked(referent) {
				continue;
			}
			if name.is_none_or(|name| instance.name == name) && class.is_none_or(|class| props::is_a(instance, class)) {
				found.push(referent);
			}
			if recursive {
				stack.extend(instance.children().iter().rev().copied());
			}
		}
	}
	Ok(listing(state, found))
}

/// The reply naming `found`: `refs`, and `items` with each one's ref, name and class.
fn listing(state: &mut SceneState, found: Vec<Ref>) -> Value {
	let mut refs = Vec::with_capacity(found.len());
	let mut items = Vec::with_capacity(found.len());
	for referent in found {
		let reference = state.refs.name_of(&state.editor, referent);
		let (name, class) = state.editor.document().dom.get_by_ref(referent).map(|instance| (instance.name.clone(), instance.class.to_string())).unwrap_or_default();
		items.push(json!({ "ref": reference, "name": name, "class": class }));
		refs.push(reference);
	}
	json!({ "refs": refs, "items": items })
}

fn tree(state: &mut SceneState, request: &Value) -> OpResult {
	let top = state.resolve_field(request, "ref", Some("game"))?;
	let depth = request.get("depth").and_then(Value::as_u64).unwrap_or(1).min(64) as u32;
	fn nodes(state: &mut SceneState, parent: Ref, depth: u32) -> Vec<Value> {
		let children: Vec<Ref> = state.editor.document().dom.get_by_ref(parent).map(|instance| instance.children().to_vec()).unwrap_or_default();
		let mut out = Vec::new();
		for child in children {
			if state.editor.is_parked(child) {
				continue;
			}
			let Some(instance) = state.editor.document().dom.get_by_ref(child) else { continue };
			let (class, name, count) = (instance.class.to_string(), instance.name.clone(), instance.children().len());
			let reference = state.refs.name_of(&state.editor, child);
			let mut node = json!({ "ref": reference, "class": class, "name": name });
			if depth > 1 {
				node["children"] = json!(nodes(state, child, depth - 1));
			} else {
				node["childCount"] = json!(count);
			}
			out.push(node);
		}
		out
	}
	Ok(json!({ "nodes": nodes(state, top, depth.max(1)) }))
}

/// The extension of a path, lower case.
fn extension_of(path: &str) -> Option<String> {
	Path::new(path).extension().and_then(|extension| extension.to_str()).map(str::to_ascii_lowercase)
}

/// A request's `scale` (metres a stud, for glTF files): None when it names none.
fn scale_of(request: &Value) -> Result<Option<f32>, OpError> {
	match request.get("scale") {
		None | Some(Value::Null) => Ok(None),
		Some(value) => match value.as_f64() {
			Some(scale) if scale.is_finite() && scale as f32 > 0.0 && (scale as f32).is_finite() => Ok(Some(scale as f32)),
			_ => Err(bad(format!("scale is metres a stud, a number above 0 (Roblox's: {}), not {value}", crate::scene::gltf::METRES_PER_STUD)).property("scale")),
		},
	}
}

fn load(state: &mut SceneState, request: &Value, imports: &Path) -> OpResult {
	let path = optional_string(request, "path")?;
	let bytes = match (path, optional_string(request, "bytes")?) {
		(Some(path), None) => std::fs::read(path).map_err(|error| OpError::new("io", format!("reading {path}: {error}")))?,
		(None, Some(data)) => base64_decode(data).ok_or_else(|| bad("bytes is not base64"))?,
		_ => return Err(bad("load takes \"path\" or \"bytes\" (base64)")),
	};
	let replace = match optional_string(request, "mode")?.unwrap_or("add") {
		"add" => false,
		"replace" => true,
		other => return Err(bad(format!("mode is \"add\" or \"replace\", not {other:?}"))),
	};
	// a glTF by its extension, or bytes of a .glb or of a .gltf's JSON
	let gltf = match path {
		Some(path) => matches!(extension_of(path).as_deref(), Some("glb" | "gltf")),
		None => bytes.starts_with(b"glTF") || bytes.trim_ascii_start().starts_with(b"{"),
	};
	let scale = scale_of(request)?;
	if gltf {
		return load_gltf(state, &bytes, path, replace, request, imports, scale);
	}
	if scale.is_some() {
		return Err(bad("scale is for glTF files (.glb, .gltf)").property("scale"));
	}
	let parent = if replace { Ref::none() } else { state.resolve_field(request, "parent", Some(state.default_parent()))? };
	let document = crate::scene::edit::read(&bytes).map_err(|error| OpError::new("load_failed", format!("{error:#}")))?;
	let tops = state.editor.load(document, parent, replace).map_err(|error| OpError::new("load_failed", format!("{error:#}")))?;
	if replace {
		state.refs = RefTable::default();
		state.streams.clear();
	}
	state.warm = true;
	let tops: Vec<Ref> = tops.into_iter().filter(|&referent| state.editor.document().dom.get_by_ref(referent).is_some()).collect();
	Ok(listing(state, tops))
}

/// A `file://` URI of an absolute path, as content names a local file.
fn file_uri(path: &Path) -> String {
	let text = path.display().to_string().replace('\\', "/").replace('%', "%25").replace(' ', "%20");
	format!("file:///{}", text.trim_start_matches('/'))
}

/// Writes `bytes` into `folder`, named by their content (FNV-1a and length), once; the file's path.
fn write_import(folder: &Path, bytes: &[u8], extension: &str) -> Result<PathBuf, OpError> {
	let mut hash = 0xcbf29ce484222325u64;
	for byte in bytes {
		hash ^= *byte as u64;
		hash = hash.wrapping_mul(0x100000001b3);
	}
	let path = folder.join(format!("{hash:016x}-{}.{extension}", bytes.len()));
	if !path.is_file() {
		std::fs::create_dir_all(folder).map_err(|error| OpError::new("io", format!("creating {}: {error}", folder.display())))?;
		crate::output::write_atomic(&path, bytes).map_err(|error| OpError::new("io", format!("{error:#}")))?;
	}
	Ok(path)
}

/// `load` of a `.gltf` / `.glb`: a Model of MeshParts under `parent` (with `replace`, in a new place's Workspace), each
/// primitive's mesh written as a `version 2.00` FileMesh under the state dir and named by a `file://` MeshId
/// ([`crate::scene::gltf::import`]).
fn load_gltf(state: &mut SceneState, bytes: &[u8], path: Option<&str>, replace: bool, request: &Value, imports: &Path, scale: Option<f32>) -> OpResult {
	use crate::scene::gltf;
	let folder = path.map(|path| std::path::absolute(path).unwrap_or_else(|_| PathBuf::from(path))).and_then(|path| path.parent().map(Path::to_path_buf));
	let imported = gltf::import(bytes, folder.as_deref(), scale.unwrap_or(gltf::METRES_PER_STUD)).map_err(|error| OpError::new("load_failed", format!("{error:#}")))?;
	let parent = if replace {
		state.editor = Editor::new(Kind::Place, true, false);
		state.refs = RefTable::default();
		state.streams.clear();
		state.resolve("Workspace")?
	} else {
		state.resolve_field(request, "parent", Some(state.default_parent()))?
	};
	let internal = |error: anyhow::Error| OpError::new("internal", format!("{error:#}"));
	let name = imported.name.clone().or_else(|| path.and_then(|path| Path::new(path).file_stem()).map(|stem| stem.to_string_lossy().into_owned())).unwrap_or_else(|| "glTF".into());
	let model = state.editor.create("Model", parent).map_err(internal)?;
	state.editor.rename(model, &name).map_err(internal)?;
	for part in &imported.parts {
		let mesh = write_import(imports, &part.mesh, "mesh")?;
		let mut props = json!({
			"Name": part.name,
			"Size": part.size.to_array(),
			"Color": part.color.to_array(),
			"Transparency": part.transparency,
			"Anchored": true,
			"DoubleSided": part.double_sided,
			"MeshId": file_uri(&mesh),
		});
		if let Some(material) = &part.material {
			props["Material"] = json!(material);
		}
		if let Some((image, extension)) = &part.texture {
			props["TextureID"] = json!(file_uri(&write_import(imports, image, extension)?));
		}
		let (writes, attributes) = plan("MeshPart", None, props.as_object(), None, &|_| None)?;
		let referent = state.editor.create("MeshPart", model).map_err(internal)?;
		apply(&mut state.editor, referent, writes, attributes)?;
		state.editor.set(referent, rbx_dom_weak::ustr("CFrame"), Variant::CFrame(crate::scene::build::cframe(part.cframe))).map_err(internal)?;
		let size = rbx_dom_weak::types::Vector3::new(part.size.x, part.size.y, part.size.z);
		state.editor.set(referent, rbx_dom_weak::ustr("InitialSize"), Variant::Vector3(size)).map_err(internal)?;
	}
	state.warm = true;
	let mut reply = listing(state, vec![model]);
	reply["parts"] = json!(imported.parts.len());
	if !imported.warnings.is_empty() {
		reply["warnings"] = json!(imported.warnings);
	}
	Ok(reply)
}

fn save(state: &mut SceneState, request: &Value, assets: &r_object_assets::Assets) -> OpResult {
	let path = optional_string(request, "path")?;
	let to_base64 = optional_string(request, "out")? == Some("base64");
	let format_name = optional_string(request, "format")?;
	let named = format_name.map(|name| name.trim_start_matches('.').to_ascii_lowercase()).or_else(|| path.and_then(extension_of));
	if named.as_deref() == Some("gltf") {
		return Err(bad("save writes glTF as one binary file: name it .glb (or format \"glb\")"));
	}
	let gltf = named.as_deref() == Some("glb");
	let scale = scale_of(request)?;
	if !gltf && scale.is_some() {
		return Err(bad("scale is for glTF files (.glb)").property("scale"));
	}
	let format = match format_name {
		_ if gltf => Format::Rbxm,
		Some(name) => Format::from_name(name).ok_or_else(|| bad(format!("format is rbxm, rbxmx, rbxl, rbxlx or glb, not {name:?}")))?,
		None => match path {
			Some(path) => Format::of_path(Path::new(path)).ok_or_else(|| bad(format!("{path}: name a format (rbxm, rbxmx, rbxl, rbxlx, glb) or use one as the extension")))?,
			None => Format::Rbxm,
		},
	};
	let refs: Vec<Ref> = match request.get("refs") {
		None | Some(Value::Null) => Vec::new(),
		Some(Value::Array(names)) => names.iter().map(|name| name.as_str().ok_or_else(|| bad("refs is a list of ref strings")).and_then(|name| state.resolve(name))).collect::<Result<_, _>>()?,
		Some(other) => return Err(bad(format!("refs is a list of ref strings, not {other}"))),
	};
	let mut bytes = Vec::new();
	let mut extra = Map::new();
	if gltf {
		// the parts at or under the instances named (none: every one)
		let dom = &state.editor.document().dom;
		let under: Option<HashSet<Ref>> = (!refs.is_empty()).then(|| refs.iter().flat_map(|&referent| std::iter::once(referent).chain(dom.descendants_of(referent).map(|instance| instance.referent()))).collect());
		let keep = |part: &crate::scene::Part| under.as_ref().is_none_or(|under| part.referent.is_some_and(|referent| under.contains(&referent)));
		let fetch = |uri: &str| assets.fetch_mesh(uri).map(|fetched| fetched.bytes.clone()).map_err(|error| anyhow::anyhow!("{error}"));
		let exported = crate::scene::gltf::export(state.editor.frame(), &keep, &fetch, scale.unwrap_or(crate::scene::gltf::METRES_PER_STUD)).map_err(|error| OpError::new("io", format!("{error:#}")))?;
		bytes = exported.bytes;
		extra.insert("nodes".into(), json!(exported.nodes));
		if !exported.warnings.is_empty() {
			extra.insert("warnings".into(), json!(exported.warnings));
		}
	} else {
		state.editor.save(&refs, format, &mut bytes).map_err(|error| OpError::new("io", format!("{error:#}")))?;
	}
	let mut reply = if to_base64 {
		json!({ "data": base64_encode(&bytes), "bytes": bytes.len() })
	} else {
		let path = path.ok_or_else(|| bad("save takes \"path\", or \"out\": \"base64\""))?;
		let path = std::path::absolute(path).unwrap_or_else(|_| PathBuf::from(path));
		if let Some(folder) = path.parent() {
			std::fs::create_dir_all(folder).map_err(|error| OpError::new("io", format!("creating {}: {error}", folder.display())))?;
		}
		crate::output::write_atomic(&path, &bytes).map_err(|error| OpError::new("io", format!("{error:#}")))?;
		json!({ "path": path, "bytes": bytes.len() })
	};
	if let Value::Object(fields) = &mut reply {
		fields.extend(extra);
	}
	Ok(reply)
}

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard base64 with padding.
pub fn base64_encode(bytes: &[u8]) -> String {
	let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
	for chunk in bytes.chunks(3) {
		let n = (chunk[0] as u32) << 16 | (*chunk.get(1).unwrap_or(&0) as u32) << 8 | *chunk.get(2).unwrap_or(&0) as u32;
		for index in 0..4 {
			if index <= chunk.len() {
				out.push(BASE64[(n >> (18 - 6 * index) & 63) as usize] as char);
			} else {
				out.push('=');
			}
		}
	}
	out
}

/// Standard base64 (padding and whitespace optional); None when it is not.
pub fn base64_decode(text: &str) -> Option<Vec<u8>> {
	let mut out = Vec::with_capacity(text.len() / 4 * 3);
	let (mut n, mut bits) = (0u32, 0u32);
	for byte in text.bytes() {
		let value = match byte {
			b'A'..=b'Z' => byte - b'A',
			b'a'..=b'z' => byte - b'a' + 26,
			b'0'..=b'9' => byte - b'0' + 52,
			b'+' | b'-' => 62,
			b'/' | b'_' => 63,
			b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
			_ => return None,
		};
		n = n << 6 | value as u32;
		bits += 6;
		if bits >= 8 {
			bits -= 8;
			out.push((n >> bits) as u8);
			n &= (1 << bits) - 1;
		}
	}
	Some(out)
}

#[cfg(test)]
mod tests {
	use super::*;

	fn state_dir(name: &str) -> PathBuf {
		let dir = std::env::temp_dir().join(format!("r-object-scene-{name}-{}", std::process::id()));
		std::fs::create_dir_all(&dir).unwrap();
		dir
	}

	/// A server without a GPU: every op but hello, render and pick.
	fn server(name: &str) -> (SceneServer, PathBuf) {
		let dir = state_dir(name);
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, ..r_object_assets::AssetConfig::new(&dir) });
		(SceneServer::new(assets, dir.clone(), true), dir)
	}

	/// A server drawing with the tests' GPU (or the software adapter), offline.
	fn drawing(name: &str) -> (SceneServer, PathBuf) {
		let dir = state_dir(name);
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, ..r_object_assets::AssetConfig::new(dir.join("cache")) });
		let renderer = Renderer::new(crate::render::test_gpu(), assets).expect("a renderer");
		(SceneServer::with_renderer(renderer, dir.clone(), true), dir)
	}

	fn ask(server: &mut SceneServer, request: Value) -> Value {
		server.handle_op(&request)
	}

	/// The reply's fields, after checking it succeeded.
	fn ok(server: &mut SceneServer, request: Value) -> Value {
		let reply = ask(server, request.clone());
		assert_eq!(reply["ok"], json!(true), "{request} -> {reply}");
		reply
	}

	/// The error code of a request that must fail.
	fn code(server: &mut SceneServer, request: Value) -> String {
		let reply = ask(server, request.clone());
		assert_eq!(reply["ok"], json!(false), "{request} -> {reply}");
		reply["error"]["code"].as_str().unwrap().to_string()
	}

	/// The red block and the blue ball of docs/scene.md, and a camera looking at them.
	fn red_and_blue(server: &mut SceneServer, kind: &str) {
		ok(server, json!({"id": 1, "op": "new", "kind": kind}));
		let parent = if kind == "place" { "Workspace" } else { "game" };
		ok(server, json!({"op": "create", "class": "Part", "parent": parent, "ref": "red", "props": {"Name": "Red", "Size": [4, 1, 2], "Color": "#ff0000", "Position": [0, 0.5, 0]}}));
		ok(server, json!({"op": "create", "class": "Part", "parent": parent, "ref": "ball", "props": {"Name": "Ball", "Shape": "Ball", "Size": [2, 2, 2], "BrickColor": "Bright blue", "Position": [3, 1, 0], "Material": "SmoothPlastic"}}));
	}

	/// A camera at (8, 6, 10) looking at (0, 1, 0), as CFrame.lookAt places it.
	fn look() -> CameraSpec {
		let camera = CameraSpec::LookAt { eye: [8.0, 6.0, 10.0], target: [0.0, 1.0, 0.0], fov: 70.0 }.place(None, 64, 48);
		CameraSpec::CFrame { components: camera.cframe_components(), fov: 70.0, near: None }
	}

	fn components(spec: &CameraSpec) -> Vec<f32> {
		match spec {
			CameraSpec::CFrame { components, .. } => components.to_vec(),
			_ => unreachable!(),
		}
	}

	#[test]
	fn replies_keep_their_ids_and_errors_name_what_failed() {
		let (mut server, dir) = server("protocol");
		red_and_blue(&mut server, "place");
		assert_eq!(ask(&mut server, json!({"id": "a", "op": "set", "ref": "red", "props": {"Transparency": 0.5}})), json!({"id": "a", "ok": true}));
		let reply = ask(&mut server, json!({"id": 9, "op": "set", "ref": "red", "props": {"Colour": [1, 0, 0]}}));
		assert_eq!(reply, json!({"id": 9, "ok": false, "error": {"code": "unknown_property", "message": "Part has no property \"Colour\"", "hint": "Color", "ref": "red", "property": "Colour"}}));
		// every error code a request can earn without a GPU
		assert_eq!(code(&mut server, json!({"id": 1})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "fly"})), "unknown_op");
		assert_eq!(code(&mut server, json!({"op": "get", "scene": "other", "ref": "red"})), "unknown_scene");
		assert_eq!(code(&mut server, json!({"op": "get", "ref": "nobody"})), "unknown_ref");
		assert_eq!(code(&mut server, json!({"op": "create", "class": "Part", "ref": "red"})), "ref_taken");
		assert_eq!(code(&mut server, json!({"op": "create", "class": "Part", "ref": "Camera"})), "ref_taken");
		assert_eq!(code(&mut server, json!({"op": "create", "class": "Prat"})), "unknown_class");
		assert_eq!(code(&mut server, json!({"op": "set", "ref": "red", "props": {"Size": "big"}})), "bad_value");
		assert_eq!(code(&mut server, json!({"op": "set", "ref": "red", "props": {"Mass": 3}})), "read_only");
		ok(&mut server, json!({"op": "create", "class": "Model", "ref": "m"}));
		ok(&mut server, json!({"op": "set", "ref": "red", "props": {"Parent": "m"}}));
		assert_eq!(code(&mut server, json!({"op": "set", "ref": "m", "props": {"Parent": "red"}})), "cycle");
		assert_eq!(code(&mut server, json!({"op": "load", "path": dir.join("none.rbxm")})), "io");
		assert_eq!(code(&mut server, json!({"op": "load", "bytes": base64_encode(b"not a model")})), "load_failed");
		// a create that fails makes nothing
		assert_eq!(code(&mut server, json!({"op": "create", "class": "Part", "ref": "half", "props": {"Size": [1]}})), "bad_value");
		assert_eq!(code(&mut server, json!({"op": "get", "ref": "half"})), "unknown_ref");
		let _ = std::fs::remove_dir_all(&dir);
	}

	#[test]
	fn get_returns_the_canonical_form() {
		let (mut server, dir) = server("get");
		red_and_blue(&mut server, "place");
		let reply = ok(&mut server, json!({"op": "get", "ref": "ball", "props": ["Position", "Shape", "Color", "BrickColor", "Parent", "Name", "Reflectance"]}));
		let blue = rbx_dom_weak::types::Color3::from(rbx_dom_weak::types::BrickColor::from_name("Bright blue").unwrap().to_color3uint8());
		assert_eq!(
			reply["props"],
			json!({"Position": {"Vector3": [3.0, 1.0, 0.0]}, "Shape": {"Enum": 0, "name": "Ball"}, "Color": {"Color3": [blue.r, blue.g, blue.b]}, "BrickColor": {"BrickColor": 23}, "Parent": {"Ref": "Workspace"}, "Name": {"String": "Ball"}, "Reflectance": {"Float32": 0.0}})
		);
		assert_eq!(reply["defaulted"], json!(["Reflectance"]));
		let camera = ok(&mut server, json!({"op": "get", "ref": "Workspace", "props": ["CurrentCamera"]}));
		assert_eq!(camera["props"]["CurrentCamera"], json!({"Ref": "Camera"}));
		let _ = std::fs::remove_dir_all(&dir);
	}

	#[test]
	fn an_atomic_batch_applies_nothing_on_error_and_a_plain_one_stops_there() {
		let (mut server, dir) = server("batch");
		red_and_blue(&mut server, "place");
		let ops = json!([
			{"op": "create", "class": "Part", "ref": "a", "props": {"Name": "A"}},
			{"op": "set", "ref": "a", "props": {"Position": [1, 2, 3]}},
			{"op": "set", "ref": "red", "props": {"Transparency": 1}},
			{"op": "set", "ref": "a", "props": {"Size": "big"}},
		]);
		let reply = ask(&mut server, json!({"id": 3, "op": "batch", "ops": ops, "atomic": true}));
		assert_eq!((reply["error"]["code"].as_str(), reply["error"]["index"].as_u64()), (Some("bad_value"), Some(3)), "{reply}");
		assert_eq!(code(&mut server, json!({"op": "get", "ref": "a"})), "unknown_ref");
		let red = ok(&mut server, json!({"op": "get", "ref": "red", "props": ["Transparency"]}));
		assert_eq!(red["props"]["Transparency"], json!({"Float32": 0.0}));
		// without atomic: applied up to the failing op
		let reply = ask(&mut server, json!({"op": "batch", "ops": ops}));
		assert_eq!(reply["error"]["index"], json!(3));
		ok(&mut server, json!({"op": "get", "ref": "a"}));
		let reply = ok(&mut server, json!({"op": "batch", "ops": [{"op": "create", "class": "Folder", "ref": "f"}, {"op": "get", "ref": "f", "props": ["Name"]}]}));
		assert_eq!(reply["results"], json!([{"ref": "f"}, {"props": {"Name": {"String": "Folder"}}, "defaulted": []}]));
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A key an op does not read is refused with the nearest as its hint, not ignored; so is an op no one has.
	#[test]
	fn unknown_keys_are_refused_with_the_nearest() {
		let (mut server, dir) = server("keys");
		red_and_blue(&mut server, "place");
		let reply = ask(&mut server, json!({"op": "create", "class": "Part", "ref": "p", "parnet": "ball"}));
		assert_eq!((reply["error"]["code"].as_str(), reply["error"]["hint"].as_str()), (Some("bad_request"), Some("parent")), "{reply}");
		assert_eq!(code(&mut server, json!({"op": "get", "ref": "p"})), "unknown_ref");
		let reply = ask(&mut server, json!({"op": "rendr", "view": {}}));
		assert_eq!((reply["error"]["code"].as_str(), reply["error"]["hint"].as_str()), (Some("unknown_op"), Some("render")), "{reply}");
		// inside a batch too, atomic or not
		let reply = ask(&mut server, json!({"op": "batch", "atomic": true, "ops": [{"op": "set", "ref": "red", "props": {"Transparency": 1}}, {"op": "set", "ref": "red", "prop": {}}]}));
		assert_eq!((reply["error"]["code"].as_str(), reply["error"]["index"].as_u64(), reply["error"]["hint"].as_str()), (Some("bad_request"), Some(1), Some("props")), "{reply}");
		assert_eq!(ok(&mut server, json!({"op": "get", "ref": "red", "props": ["Transparency"]}))["props"]["Transparency"], json!({"Float32": 0.0}));
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// The root and the services stay where they are.
	#[test]
	fn services_are_not_destroyed_or_moved() {
		let (mut server, dir) = server("services");
		red_and_blue(&mut server, "place");
		ok(&mut server, json!({"op": "create", "class": "Model", "ref": "m"}));
		for reference in ["Workspace", "Lighting", "MaterialService", "game"] {
			assert_eq!(code(&mut server, json!({"op": "destroy", "ref": reference})), "read_only", "{reference}");
			assert_eq!(code(&mut server, json!({"op": "set", "ref": reference, "props": {"Parent": "m"}})), "read_only", "{reference}");
			assert_eq!(code(&mut server, json!({"op": "set", "ref": reference, "props": {"Parent": null}})), "read_only", "{reference}");
		}
		assert_eq!(code(&mut server, json!({"op": "batch", "atomic": true, "ops": [{"op": "destroy", "ref": "Lighting"}]})), "read_only");
		assert_eq!(ok(&mut server, json!({"op": "find", "path": "Lighting"}))["refs"], json!(["Lighting"]));
		// the Camera is no service
		ok(&mut server, json!({"op": "set", "ref": "Camera", "props": {"Parent": "m"}}));
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// An atomic batch applies nothing when a later op would fail on what an earlier one does: a cycle made through
	/// Parent, a ref taken by an earlier clone, an instance an earlier op destroys, an op it cannot undo.
	#[test]
	fn an_atomic_batch_checks_each_op_against_the_ones_before_it() {
		let (mut server, dir) = server("atomic");
		red_and_blue(&mut server, "place");
		ok(&mut server, json!({"op": "create", "class": "Model", "ref": "m"}));
		ok(&mut server, json!({"op": "set", "ref": "red", "props": {"Parent": "m"}}));
		let save = dir.join("never.rbxl");
		let cases = [
			("cycle", json!([{"op": "set", "ref": "m", "props": {"Parent": "red"}}])),
			("cycle", json!([{"op": "create", "class": "Model", "ref": "a"}, {"op": "create", "class": "Model", "ref": "b", "parent": "a"}, {"op": "set", "ref": "a", "props": {"Parent": "b"}}])),
			("ref_taken", json!([{"op": "clone", "ref": "ball", "as": "c"}, {"op": "clone", "ref": "red", "as": "c"}])),
			("ref_taken", json!([{"op": "clone", "ref": "ball", "as": "red"}])),
			("unknown_ref", json!([{"op": "destroy", "ref": "ball"}, {"op": "set", "ref": "ball", "props": {"Transparency": 1}}])),
			("unknown_ref", json!([{"op": "destroy", "ref": "m"}, {"op": "get", "ref": "red"}])),
			("unknown_ref", json!([{"op": "create", "class": "Folder", "ref": "f"}, {"op": "create", "class": "Part", "ref": "p", "parent": "f"}, {"op": "destroy", "ref": "f"}, {"op": "set", "ref": "p", "props": {"Transparency": 1}}])),
			("unknown_ref", json!([{"op": "destroy", "ref": "ball"}, {"op": "create", "class": "Part", "props": {"Parent": "ball"}}])),
			("bad_request", json!([{"op": "set", "ref": "ball", "props": {"Parent": null}}, {"op": "clone", "ref": "ball"}])),
			("unknown_property", json!([{"op": "create", "class": "Folder", "ref": "f"}, {"op": "get", "ref": "f", "props": ["Size"]}])),
			("bad_request", json!([{"op": "create", "class": "Folder", "ref": "f"}, {"op": "save", "path": save}])),
			("bad_request", json!([{"op": "create", "class": "Folder", "ref": "f"}, {"op": "new", "scene": "x"}])),
			("bad_request", json!([{"op": "create", "class": "Folder", "ref": "f"}, {"op": "render", "view": {"width": 8, "height": 8}}])),
			("bad_request", json!([{"op": "create", "class": "Folder", "ref": "f"}, {"op": "load", "path": save}])),
			("bad_request", json!([{"op": "create", "class": "Folder", "ref": "f"}, {"op": "batch", "ops": []}])),
		];
		for (expected, ops) in cases {
			let last = ops.as_array().unwrap().len() - 1;
			let before = ok(&mut server, json!({"op": "stats"}))["generation"].clone();
			let mut all = vec![json!({"op": "set", "ref": "ball", "props": {"Transparency": 0.5}})];
			all.extend(ops.as_array().unwrap().iter().cloned());
			let reply = ask(&mut server, json!({"op": "batch", "atomic": true, "ops": all}));
			assert_eq!((reply["error"]["code"].as_str(), reply["error"]["index"].as_u64()), (Some(expected), Some(last as u64 + 1)), "{ops} -> {reply}");
			assert_eq!(ok(&mut server, json!({"op": "stats"}))["generation"], before, "{ops}: applied in part");
		}
		assert!(!save.exists());
		assert_eq!(ok(&mut server, json!({"op": "get", "ref": "ball", "props": ["Transparency"]}))["props"]["Transparency"], json!({"Float32": 0.0}));
		// what the checks follow, done for real
		let reply = ok(&mut server, json!({"op": "batch", "atomic": true, "ops": [
			{"op": "create", "class": "Model", "ref": "a"},
			{"op": "create", "class": "Model", "ref": "b", "parent": "a"},
			{"op": "set", "ref": "b", "props": {"Parent": "Workspace"}},
			{"op": "set", "ref": "a", "props": {"Parent": "b"}},
			{"op": "clone", "ref": "b", "as": "b2"},
			{"op": "set", "ref": "ball", "props": {"Parent": null}},
			{"op": "set", "ref": "ball", "props": {"Parent": "b2"}},
			{"op": "destroy", "ref": "red"},
			{"op": "get", "ref": "b2", "props": ["Name"]},
			{"op": "find", "under": "b2", "recursive": true},
		]}));
		assert_eq!(reply["results"][8]["props"]["Name"], json!({"String": "Model"}), "{reply}");
		assert_eq!(code(&mut server, json!({"op": "get", "ref": "red"})), "unknown_ref");
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// With no names, `get` reads every stored property: one the reflection database does not know as it is stored.
	#[test]
	fn get_of_every_property_reads_ones_the_database_does_not_know() {
		let (mut server, dir) = server("raw");
		red_and_blue(&mut server, "place");
		let state = server.scenes.get_mut("main").unwrap();
		let red = state.resolve("red").unwrap();
		state.editor.set(red, rbx_dom_weak::ustr("NotYetKnown"), Variant::Float32(2.5)).unwrap();
		let reply = ok(&mut server, json!({"op": "get", "ref": "red"}));
		assert_eq!(reply["props"]["NotYetKnown"], json!({"Float32": 2.5}), "{reply}");
		assert_eq!(reply["props"]["Name"], json!({"String": "Red"}));
		// named, it is still an unknown property
		assert_eq!(code(&mut server, json!({"op": "get", "ref": "red", "props": ["NotYetKnown"]})), "unknown_property");
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// After a panic the scene's walk is made anew: what it kept may be half made.
	#[test]
	fn a_panic_makes_the_walk_anew() {
		let (mut server, dir) = server("panic");
		red_and_blue(&mut server, "place");
		server.scenes.get_mut("main").unwrap().editor.frame();
		assert_eq!(code(&mut server, json!({"op": "panic for a test"})), "internal");
		let editor = &mut server.scenes.get_mut("main").unwrap().editor;
		editor.frame();
		assert!(editor.remade);
		ok(&mut server, json!({"op": "set", "ref": "ball", "props": {"Position": [0, 5, 0]}}));
		let editor = &mut server.scenes.get_mut("main").unwrap().editor;
		editor.frame();
		assert!(!editor.remade, "then kept again");
		let _ = std::fs::remove_dir_all(&dir);
	}

	#[test]
	fn refs_are_given_destroyed_and_never_reused() {
		let (mut server, dir) = server("refs");
		red_and_blue(&mut server, "place");
		ok(&mut server, json!({"op": "create", "class": "Model", "ref": "car"}));
		let wheel = ok(&mut server, json!({"op": "create", "class": "Part", "parent": "car"}))["ref"].as_str().unwrap().to_string();
		assert!(wheel.starts_with('#'));
		let copy = ok(&mut server, json!({"op": "clone", "ref": "car", "as": "car2"}));
		assert_eq!(copy["ref"], json!("car2"));
		assert!(copy["map"][&wheel].as_str().unwrap().starts_with('#'));
		let found = ok(&mut server, json!({"op": "find", "under": "Workspace", "class": "Model"}));
		assert_eq!(found["refs"], json!(["car", "car2"]));
		let ball = ok(&mut server, json!({"op": "find", "path": "Workspace.Ball"}));
		assert_eq!((&ball["refs"], &ball["items"]), (&json!(["ball"]), &json!([{"ref": "ball", "name": "Ball", "class": "Part"}])));
		let gone = ok(&mut server, json!({"op": "destroy", "ref": "car"}));
		assert_eq!(gone["destroyed"], json!(["car", wheel]));
		assert_eq!(code(&mut server, json!({"op": "get", "ref": "car"})), "unknown_ref");
		assert_eq!(code(&mut server, json!({"op": "create", "class": "Model", "ref": "car"})), "ref_taken");
		let tree = ok(&mut server, json!({"op": "tree", "ref": "Workspace", "depth": 1}));
		let names: Vec<&str> = tree["nodes"].as_array().unwrap().iter().map(|node| node["name"].as_str().unwrap()).collect();
		assert_eq!(names, ["Camera", "Terrain", "Red", "Ball", "Model"]);
		let described = ok(&mut server, json!({"op": "describe", "class": "Part"}));
		assert_eq!(described["class"], json!("Part"));
		let _ = std::fs::remove_dir_all(&dir);
	}

	#[test]
	fn save_and_load_round_trip() {
		let (mut server, dir) = server("save");
		red_and_blue(&mut server, "place");
		for format in ["rbxm", "rbxmx", "rbxl", "rbxlx"] {
			let path = dir.join(format!("scene.{format}"));
			assert!(ok(&mut server, json!({"op": "save", "path": path}))["bytes"].as_u64().unwrap() > 100);
		}
		let ball = ok(&mut server, json!({"op": "save", "refs": ["ball"], "out": "base64"}))["data"].as_str().unwrap().to_string();
		ok(&mut server, json!({"op": "new", "scene": "other", "kind": "model"}));
		let added = ok(&mut server, json!({"op": "load", "scene": "other", "bytes": ball}));
		let reference = added["refs"][0].as_str().unwrap().to_string();
		assert_eq!(added["items"], json!([{"ref": reference, "name": "Ball", "class": "Part"}]));
		assert_eq!(ok(&mut server, json!({"op": "get", "scene": "other", "ref": reference, "props": ["Name"]}))["props"]["Name"], json!({"String": "Ball"}));
		ok(&mut server, json!({"op": "load", "scene": "other", "path": dir.join("scene.rbxl"), "mode": "replace"}));
		assert_eq!(ok(&mut server, json!({"op": "find", "scene": "other", "path": "Workspace.Red"}))["refs"].as_array().unwrap().len(), 1);
		ok(&mut server, json!({"op": "close", "scene": "other"}));
		assert_eq!(code(&mut server, json!({"op": "stats", "scene": "other"})), "unknown_scene");
		assert_eq!(base64_decode(&base64_encode(b"r-object scene")).unwrap(), b"r-object scene");
		assert_eq!(base64_encode(b"ab"), "YWI=");
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A place of a block, a ball, a cylinder, a turned wedge, a Neon part and a half-transparent part: each its ref,
	/// its box's half size and its position.
	fn shapes(server: &mut SceneServer) -> Vec<(&'static str, [f32; 3], [f32; 3])> {
		ok(server, json!({"op": "new"}));
		let parts = [
			("block", json!({"Size": [4, 1, 2], "Color": "#ff0000", "Position": [0, 0.5, 0]}), [2.0, 0.5, 1.0], [0.0, 0.5, 0.0]),
			("ball", json!({"Shape": "Ball", "Size": [2, 2, 2], "Color": "#0000ff", "Position": [3, 1, 0]}), [1.0, 1.0, 1.0], [3.0, 1.0, 0.0]),
			("cylinder", json!({"Shape": "Cylinder", "Size": [3, 2, 2], "Color": "#00ff00", "Position": [-3.5, 1, 0]}), [1.5, 1.0, 1.0], [-3.5, 1.0, 0.0]),
			("wedge", json!({"Shape": "Wedge", "Size": [2, 2, 3], "Color": "#ffff00", "Position": [0, 1, -3], "Orientation": [0, 30, 0]}), [1.0, 1.0, 1.5], [0.0, 1.0, -3.0]),
			("neon", json!({"Size": [1, 3, 1], "Color": "#ff00ff", "Material": "Neon", "Position": [3, 1.5, -3]}), [0.5, 1.5, 0.5], [3.0, 1.5, -3.0]),
			("glass", json!({"Size": [2, 2, 0.5], "Color": "#00ffff", "Transparency": 0.5, "Position": [-3, 1, -3]}), [1.0, 1.0, 0.25], [-3.0, 1.0, -3.0]),
		];
		let mut out = Vec::new();
		for (name, mut props, half, position) in parts {
			props["Name"] = json!(name);
			ok(server, json!({"op": "create", "class": "Part", "ref": name, "props": props}));
			out.push((name, half, position));
		}
		out
	}

	/// A part's node in an exported glTF, by its path (`Workspace.<name>`).
	fn node<'a>(document: &'a Value, name: &str) -> &'a Value {
		document["nodes"].as_array().unwrap().iter().find(|node| node["name"] == json!(format!("Workspace.{name}"))).unwrap_or_else(|| panic!("no node {name}"))
	}

	/// The scene saved as a .glb: its 12-byte header and two chunks (JSON padded with spaces, then the binary, both
	/// 4-byte aligned) add up to the file; a node a part, at its position in metres (0.28 a stud), its mesh's POSITION
	/// bounds the part's box (the ball's and cylinder's too), every accessor inside its view and its bounds the data's;
	/// Neon glows, Transparency is BLEND alpha, the material's name kept. `scale` and `refs` are taken; a .gltf, a
	/// scale for a .rbxm and a scale of 0 are refused.
	#[test]
	fn a_scene_saves_as_a_glb() {
		let (mut server, dir) = server("glb");
		let parts = shapes(&mut server);
		let file = dir.join("scene.glb");
		let reply = ok(&mut server, json!({"op": "save", "path": file}));
		assert_eq!(reply["nodes"], json!(6));
		assert!(reply.get("warnings").is_none(), "{reply}");
		let bytes = std::fs::read(&file).unwrap();
		let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
		assert_eq!((&bytes[..4], word(4), word(8)), (&b"glTF"[..], 2, bytes.len()));
		let (json_length, bin_at) = (word(12), 20 + word(12));
		assert_eq!((word(16), json_length % 4), (0x4E4F_534A, 0));
		assert_eq!((word(bin_at + 4), word(bin_at) % 4, bin_at + 8 + word(bin_at)), (0x004E_4942, 0, bytes.len()));
		let (document, bin) = crate::scene::gltf::parse_glb(&bytes).unwrap();
		assert_eq!(document["buffers"][0]["byteLength"].as_u64().unwrap() as usize, bin.len());
		assert_eq!(document["nodes"].as_array().unwrap().len(), 6);
		// every accessor within its view, its view within the buffer
		let views = document["bufferViews"].as_array().unwrap();
		let floats = |accessor: &Value| -> Vec<f32> {
			let view = &views[accessor["bufferView"].as_u64().unwrap() as usize];
			let (offset, length) = (view["byteOffset"].as_u64().unwrap() as usize, view["byteLength"].as_u64().unwrap() as usize);
			assert!(offset % 4 == 0 && offset + length <= bin.len());
			bin[offset..offset + length].chunks_exact(4).map(|word| f32::from_le_bytes(word.try_into().unwrap())).collect()
		};
		for (name, half, position) in &parts {
			let node = node(&document, name);
			let translation: Vec<f32> = node["translation"].as_array().unwrap().iter().map(|value| value.as_f64().unwrap() as f32).collect();
			assert!(translation.iter().zip(position).all(|(t, p)| (t - p * 0.28).abs() < 1e-5), "{name}: {translation:?}");
			let primitive = &document["meshes"][node["mesh"].as_u64().unwrap() as usize]["primitives"][0];
			let accessor = &document["accessors"][primitive["attributes"]["POSITION"].as_u64().unwrap() as usize];
			let values = floats(accessor);
			let count = accessor["count"].as_u64().unwrap() as usize;
			assert_eq!(values.len(), count * 3, "{name}: POSITION's view holds its count");
			for (key, attribute, width) in [("NORMAL", "VEC3", 3), ("TEXCOORD_0", "VEC2", 2)] {
				let other = &document["accessors"][primitive["attributes"][key].as_u64().unwrap() as usize];
				assert_eq!((other["count"].as_u64().unwrap() as usize, other["type"].as_str().unwrap()), (count, attribute));
				assert_eq!(floats(other).len(), count * width);
			}
			let indices = &document["accessors"][primitive["indices"].as_u64().unwrap() as usize];
			assert_eq!(indices["count"].as_u64().unwrap() % 3, 0);
			let view = &views[indices["bufferView"].as_u64().unwrap() as usize];
			let start = view["byteOffset"].as_u64().unwrap() as usize;
			assert_eq!(indices["componentType"], json!(5123));
			assert!(bin[start..start + view["byteLength"].as_u64().unwrap() as usize].chunks_exact(2).all(|word| (u16::from_le_bytes([word[0], word[1]]) as usize) < count));
			for (axis, half) in half.iter().enumerate() {
				let (min, max) = (accessor["min"][axis].as_f64().unwrap() as f32, accessor["max"][axis].as_f64().unwrap() as f32);
				let data = values.iter().skip(axis).step_by(3);
				assert_eq!((min, max), (data.clone().copied().fold(f32::INFINITY, f32::min), data.copied().fold(f32::NEG_INFINITY, f32::max)), "{name}: bounds are the data's");
				assert!((min + half * 0.28).abs() < 1e-5 && (max - half * 0.28).abs() < 1e-5, "{name} axis {axis}: {min} .. {max}, the part's box {}", half * 0.28);
			}
		}
		let material = |name: &str| &document["materials"][document["meshes"][node(&document, name)["mesh"].as_u64().unwrap() as usize]["primitives"][0]["material"].as_u64().unwrap() as usize];
		assert_eq!(material("neon")["emissiveFactor"], json!([1.0, 0.0, 1.0]));
		assert_eq!(material("neon")["extras"]["robloxMaterial"], json!("Neon"));
		assert!(material("block").get("emissiveFactor").is_none() && material("block").get("alphaMode").is_none());
		assert_eq!(material("block")["pbrMetallicRoughness"]["baseColorFactor"], json!([1.0, 0.0, 0.0, 1.0]));
		assert_eq!((material("glass")["alphaMode"].as_str(), material("glass")["pbrMetallicRoughness"]["baseColorFactor"][3].as_f64()), (Some("BLEND"), Some(0.5)));
		// the turned wedge's rotation: 30 degrees about +Y
		let rotation: Vec<f32> = node(&document, "wedge")["rotation"].as_array().unwrap().iter().map(|value| value.as_f64().unwrap() as f32).collect();
		assert!(glam::Quat::from_slice(&rotation).dot(glam::Quat::from_rotation_y(30f32.to_radians())).abs() > 1.0 - 1e-5, "{rotation:?}");
		// a stud a metre; only the ball
		let unscaled = crate::scene::gltf::parse_glb(&base64_decode(ok(&mut server, json!({"op": "save", "format": "glb", "out": "base64", "scale": 1}))["data"].as_str().unwrap()).unwrap()).unwrap().0;
		let block = &unscaled["accessors"][unscaled["meshes"][node(&unscaled, "block")["mesh"].as_u64().unwrap() as usize]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize];
		assert_eq!(block["max"], json!([2.0, 0.5, 1.0]));
		let ball = ok(&mut server, json!({"op": "save", "format": "glb", "out": "base64", "refs": ["ball"]}));
		assert_eq!(ball["nodes"], json!(1));
		assert_eq!(code(&mut server, json!({"op": "save", "path": dir.join("scene.gltf")})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "save", "path": dir.join("scene.rbxm"), "scale": 1})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "save", "path": file, "scale": 0})), "bad_request");
		// the meshes of a load are named by plain file:// URIs, from a verbatim state dir too
		if cfg!(windows) {
			let verbatim = SceneServer::new(server.assets.clone(), PathBuf::from(r"\\?\C:\state dir"), true);
			assert_eq!(file_uri(&verbatim.imports.join("m.mesh")), "file:///C:/state%20dir/gltf/m.mesh");
		}
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// The exported .glb loaded back (MeshParts of `version 2.00` meshes under the state dir) draws the scene's
	/// silhouette: from the same camera, the pixels something covers and which part covers them match the original
	/// frame's (shading may differ: the parts are MeshParts of Plastic, Neon and the transparent one's alpha).
	#[test]
	fn an_exported_glb_loads_back_and_draws_the_same_silhouette() {
		let (mut server, dir) = drawing("glb-round-trip");
		let parts = shapes(&mut server);
		let (width, height) = (320usize, 240usize);
		let ids = |server: &mut SceneServer| -> Vec<u32> {
			let camera = json!({"eye": [5.0, 4.5, 6.0], "target": [0.0, 1.0, -1.5], "fov": 70});
			ok(server, json!({"op": "render", "view": {"width": width, "height": height, "ids": true}, "camera": camera, "out": {"none": true}}));
			server.scenes["main"].streams["main"].last.as_ref().unwrap().ids.clone().unwrap()
		};
		let original = ids(&mut server);
		let file = dir.join("scene.glb");
		ok(&mut server, json!({"op": "save", "path": file}));
		let loaded = ok(&mut server, json!({"op": "load", "path": file, "mode": "replace"}));
		assert_eq!((loaded["items"][0]["class"].as_str(), loaded["items"][0]["name"].as_str(), loaded["parts"].as_u64()), (Some("Model"), Some("scene"), Some(parts.len() as u64)));
		assert!(loaded.get("warnings").is_none(), "{loaded}");
		let model = loaded["refs"][0].as_str().unwrap().to_string();
		let found = ok(&mut server, json!({"op": "find", "under": model, "class": "MeshPart"}));
		assert_eq!(found["refs"].as_array().unwrap().len(), parts.len());
		let mesh_id = ok(&mut server, json!({"op": "get", "ref": found["refs"][0], "props": ["MeshId"]}))["props"].to_string();
		assert!(mesh_id.contains("file:///") && mesh_id.contains("/gltf/"), "{mesh_id}");
		let neon = ok(&mut server, json!({"op": "find", "under": model, "name": "Workspace.neon"}))["refs"][0].clone();
		assert!(ok(&mut server, json!({"op": "get", "ref": neon, "props": ["Material"]}))["props"].to_string().contains("Neon"));
		let back = ids(&mut server);
		let covered = |id: u32| id != 0;
		let same_cover = original.iter().zip(&back).filter(|(a, b)| covered(**a) == covered(**b)).count();
		let (in_a, in_b) = (original.iter().filter(|id| covered(**id)).count(), back.iter().filter(|id| covered(**id)).count());
		let both = original.iter().zip(&back).filter(|(a, b)| covered(**a) && covered(**b)).count();
		// each original part's pixels: the share the one part most of them came back as covers
		let mut pairs: HashMap<(u32, u32), usize> = HashMap::new();
		for (a, b) in original.iter().zip(&back).filter(|(a, b)| covered(**a) && covered(**b)) {
			*pairs.entry((*a, *b)).or_default() += 1;
		}
		let mut best: HashMap<u32, usize> = HashMap::new();
		for ((a, _), count) in &pairs {
			let entry = best.entry(*a).or_default();
			*entry = (*entry).max(*count);
		}
		let agree = best.values().sum::<usize>();
		let (pixels, iou, ids_match) = (same_cover as f64 / (width * height) as f64, both as f64 / (in_a + in_b - both) as f64, agree as f64 / in_a as f64);
		eprintln!("glTF round trip: {:.3}% of pixels covered alike, coverage IoU {:.3}%, {:.3}% of covered pixels the same part ({in_a} covered before, {in_b} after)", pixels * 100.0, iou * 100.0, ids_match * 100.0);
		assert!(in_a > width * height / 10, "the scene covers {in_a} pixels");
		assert!(iou > 0.99 && ids_match > 0.99, "IoU {iou}, ids {ids_match}");
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// The PNG a reply names, decoded.
	fn pixels(reply: &Value) -> Vec<u8> {
		crate::output::decode_png(Path::new(reply["file"].as_str().unwrap())).unwrap().2
	}

	/// `r-object render` of a saved file: the same job path, in this process, with the same view.
	fn rendered(server: &SceneServer, file: &Path, view: &ViewRequest, out: &Path) -> Vec<u8> {
		rendered_at(server, file, view, out, None)
	}

	/// `r-object render` of a saved file, at a moment (`--time`) when one is given.
	fn rendered_at(server: &SceneServer, file: &Path, view: &ViewRequest, out: &Path, time: Option<f32>) -> Vec<u8> {
		let mut job = json!({
			"input": file,
			"out": out,
			"views": [serde_json::to_value(crate::job::NamedView { name: "render".into(), view: view.clone() }).unwrap()],
			"relativeTo": std::env::current_dir().unwrap(),
		});
		if let Some(time) = time {
			job["playback"] = json!({ "time": time });
		}
		let job: crate::job::Job = serde_json::from_value(job).unwrap();
		let result = crate::job::run(server.renderer.as_ref().unwrap(), &crate::job::SceneCache::default(), &job).unwrap();
		crate::output::decode_png(result.views[0].file.as_ref().unwrap()).unwrap().2
	}

	/// The CurrentCamera's FieldOfView is kept in Roblox's 1-120 degrees: `set` stores it there, as `r-object render`'s
	/// playback writes it, and a value out of range already in a file is drawn at the limit, as a ViewportFrame's camera is.
	#[test]
	fn the_current_cameras_field_of_view_is_kept_in_robloxs_range() {
		let (mut server, dir) = server("fov");
		red_and_blue(&mut server, "place");
		let fov_of = |server: &mut SceneServer| match current_camera(&server.scenes["main"].editor) {
			(CameraSpec::CFrame { fov, .. }, None) => fov,
			other => panic!("{other:?}"),
		};
		let spec = look();
		for (given, held) in [(150.0, 120.0), (0.5, 1.0), (70.0, 70.0)] {
			ok(&mut server, json!({"op": "set", "ref": "Camera", "props": {"CFrame": components(&spec), "FieldOfView": given}}));
			let got = ok(&mut server, json!({"op": "get", "ref": "Camera", "props": ["FieldOfView"]}));
			assert_eq!(got["props"]["FieldOfView"], json!({"Float32": held}), "{given}");
			assert_eq!(fov_of(&mut server), held as f32, "{given}");
		}
		let camera = server.scenes["main"].resolve("Camera").unwrap();
		for (raw, drawn) in [(130.0f32, 120.0f32), (0.25, 1.0)] {
			server.scenes.get_mut("main").unwrap().editor.set(camera, rbx_dom_weak::ustr("FieldOfView"), Variant::Float32(raw)).unwrap();
			assert_eq!(fov_of(&mut server), drawn, "{raw}");
		}
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// The scene built through the API draws, pixel for pixel, what the same scene saved and drawn by `r-object render`'s
	/// job path draws with the same camera and size; before and after a move; the kept frames (`exact: false`) too;
	/// a model saved as .rbxm too.
	#[test]
	fn an_api_scene_draws_what_its_saved_file_draws() {
		let (mut server, dir) = drawing("identity");
		let (width, height) = (96, 72);
		for (kind, extension) in [("place", "rbxl"), ("model", "rbxm")] {
			red_and_blue(&mut server, kind);
			let spec = look();
			if kind == "place" {
				// the CurrentCamera is the default camera
				let c = components(&spec);
				ok(&mut server, json!({"op": "set", "ref": "Camera", "props": {"CFrame": c, "FieldOfView": 70}}));
			}
			let camera = if kind == "place" { Value::Null } else { serde_json::to_value(&spec).unwrap() };
			let view = ViewRequest { width, height, camera: spec.clone(), ..Default::default() };
			for step in ["first", "moved"] {
				if step == "moved" {
					ok(&mut server, json!({"op": "set", "ref": "ball", "props": {"Position": [-3, 1, 0]}}));
				}
				let exact = ok(&mut server, json!({"op": "render", "view": {"width": width, "height": height}, "camera": camera, "exact": true, "stream": "exact", "out": {"file": dir.join(format!("{kind}-{step}-exact.png"))}}));
				let kept = ok(&mut server, json!({"op": "render", "view": {"width": width, "height": height}, "camera": camera, "out": {"file": dir.join(format!("{kind}-{step}-kept.png"))}}));
				assert_eq!(exact["camera"]["components"], kept["camera"]["components"]);
				let file = dir.join(format!("{kind}-{step}.{extension}"));
				ok(&mut server, json!({"op": "save", "path": file}));
				let reference = rendered(&server, &file, &view, &dir.join(format!("{kind}-{step}-job")));
				let a = pixels(&exact);
				assert!(a == reference, "{kind} {step}: the API's exact frame differs from the saved file's ({} of {} bytes)", a.iter().zip(&reference).filter(|(x, y)| x != y).count(), a.len());
				let b = pixels(&kept);
				assert!(b == a, "{kind} {step}: the kept frame differs from the exact one ({} of {} bytes)", a.iter().zip(&b).filter(|(x, y)| x != y).count(), a.len());
			}
		}
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// The pixel at the ball's centre picks the ball, a point on its surface; the sky picks nothing; after a move the
	/// pick reads the scene as it is now.
	#[test]
	fn pick_finds_what_is_at_a_pixel() {
		let (mut server, dir) = drawing("pick");
		red_and_blue(&mut server, "place");
		let (width, height) = (160u32, 120u32);
		let spec = look();
		ok(&mut server, json!({"op": "set", "ref": "Camera", "props": {"CFrame": components(&spec), "FieldOfView": 70}}));
		assert_eq!(code(&mut server, json!({"op": "pick", "points": [[1, 1]]})), "bad_request");
		ok(&mut server, json!({"op": "render", "view": {"width": width, "height": height, "ids": true}, "out": {"none": true}}));
		// a quiet worker lets go of the last frame's ids and depth: a pick draws them again
		assert!(server.scenes["main"].streams["main"].last.as_ref().unwrap().ids.is_some());
		crate::viewport::Commands::release_idle(&mut server);
		let last = server.scenes["main"].streams["main"].last.as_ref().unwrap();
		assert!(last.ids.is_none() && last.depth.is_none());
		let camera = spec.place(None, width, height);
		let pixel_of = |point: glam::Vec3| {
			let clip = camera.view_projection(width as f32 / height as f32) * point.extend(1.0);
			let ndc = clip.truncate() / clip.w;
			(((ndc.x + 1.0) * 0.5 * width as f32) as u32, ((1.0 - ndc.y) * 0.5 * height as f32) as u32)
		};
		let centre = glam::Vec3::new(3.0, 1.0, 0.0);
		let (x, y) = pixel_of(centre);
		let reply = ok(&mut server, json!({"op": "pick", "points": [[x, y], [2, 2]]}));
		let hit = &reply["hits"][0];
		assert_eq!((hit["ref"].as_str(), hit["name"].as_str(), hit["class"].as_str()), (Some("ball"), Some("Ball"), Some("Part")), "{reply}");
		assert_eq!(reply["hits"][1], Value::Null, "the sky at a corner");
		let point: Vec<f32> = hit["position"].as_array().unwrap().iter().map(|value| value.as_f64().unwrap() as f32).collect();
		let distance = hit["distance"].as_f64().unwrap() as f32;
		// a pixel's footprint at that distance
		let footprint = distance * 2.0 * (35.0f32.to_radians()).tan() / height as f32;
		let off = (glam::Vec3::from_slice(&point) - centre).length() - 1.0;
		assert!(off.abs() < 2.0 * footprint, "{point:?} is {off} off the sphere (footprint {footprint})");
		// moved away: no stale ball, without another render
		ok(&mut server, json!({"op": "set", "ref": "ball", "props": {"Position": [-30, 1, 0]}}));
		let reply = ok(&mut server, json!({"op": "pick", "points": [[x, y]]}));
		assert_ne!(reply["hits"][0]["ref"], json!("ball"), "{reply}");
		// destroyed: the same
		ok(&mut server, json!({"op": "set", "ref": "ball", "props": {"Position": [3, 1, 0]}}));
		assert_eq!(ok(&mut server, json!({"op": "pick", "points": [[x, y]]}))["hits"][0]["ref"], json!("ball"));
		ok(&mut server, json!({"op": "destroy", "ref": "ball"}));
		assert_ne!(ok(&mut server, json!({"op": "pick", "points": [[x, y]]}))["hits"][0]["ref"], json!("ball"));
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// Renders with no file named go to `<state dir>/scene/<pid>`: the newest few are kept, a scene's go when it is
	/// closed, and the folder when the server goes.
	#[test]
	fn default_renders_keep_the_newest_and_go_with_the_server() {
		let (mut server, dir) = drawing("frames");
		red_and_blue(&mut server, "place");
		let folder = server.frames_dir();
		let render = json!({"op": "render", "view": {"width": 16, "height": 12}, "camera": serde_json::to_value(look()).unwrap()});
		let mut files = Vec::new();
		for _ in 0..KEPT_FRAMES + 3 {
			files.push(PathBuf::from(ok(&mut server, render.clone())["file"].as_str().unwrap()));
		}
		assert!(files.iter().all(|file| file.starts_with(&folder)));
		let kept: Vec<bool> = files.iter().map(|file| file.exists()).collect();
		assert_eq!(kept.iter().filter(|&&kept| kept).count(), KEPT_FRAMES);
		assert!(kept[3..].iter().all(|&kept| kept), "the newest are kept: {kept:?}");
		ok(&mut server, json!({"op": "new", "scene": "other", "kind": "model"}));
		ok(&mut server, json!({"op": "create", "scene": "other", "class": "Part"}));
		let other = PathBuf::from(ok(&mut server, json!({"op": "render", "scene": "other", "view": {"width": 16, "height": 12}}))["file"].as_str().unwrap());
		ok(&mut server, json!({"op": "close"}));
		assert!(files.iter().all(|file| !file.exists()) && other.exists(), "closing a scene takes its renders");
		drop(server);
		assert!(!folder.exists());
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A render with no usable camera says so, and is drawn from the default orbit.
	#[test]
	fn a_render_without_a_usable_camera_warns() {
		let (mut server, dir) = drawing("no-camera");
		let warned = |reply: &Value| reply["warnings"].as_array().unwrap().iter().any(|warning| warning.as_str().unwrap().starts_with("no usable camera"));
		for kind in ["model", "place"] {
			red_and_blue(&mut server, kind);
			let reply = ok(&mut server, json!({"op": "render", "view": {"width": 16, "height": 12}, "out": {"none": true}}));
			assert!(warned(&reply), "{kind}: {reply}");
		}
		ok(&mut server, json!({"op": "set", "ref": "Camera", "props": {"CFrame": components(&look())}}));
		assert!(!warned(&ok(&mut server, json!({"op": "render", "view": {"width": 16, "height": 12}, "out": {"none": true}}))));
		ok(&mut server, json!({"op": "destroy", "ref": "Camera"}));
		let reply = ok(&mut server, json!({"op": "render", "view": {"width": 16, "height": 12}, "out": {"none": true}}));
		assert!(warned(&reply), "{reply}");
		assert!(!warned(&ok(&mut server, json!({"op": "render", "view": {"width": 16, "height": 12}, "camera": serde_json::to_value(look()).unwrap(), "out": {"none": true}}))));
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A kept frame names the assets it is drawn without, as an exact frame does, frame after frame.
	#[test]
	fn kept_frames_name_their_missing_assets_as_exact_ones_do() {
		let (mut server, dir) = drawing("missing");
		red_and_blue(&mut server, "place");
		ok(&mut server, json!({"op": "create", "class": "Decal", "parent": "red", "props": {"Texture": "rbxassetid://1"}}));
		ok(&mut server, json!({"op": "create", "class": "MeshPart", "props": {"MeshId": "rbxassetid://2", "TextureID": "rbxassetid://3", "Position": [0, 3, 0]}}));
		ok(&mut server, json!({"op": "create", "class": "SpecialMesh", "parent": "ball", "props": {"MeshType": "FileMesh", "MeshId": "rbxassetid://4"}}));
		let render = |exact: bool, stream: &str| json!({"op": "render", "view": {"width": 32, "height": 24}, "camera": serde_json::to_value(look()).unwrap(), "exact": exact, "stream": stream, "out": {"none": true}});
		for frame in 0..4 {
			// a few edits between frames: the kept frame reuses what it prepared before
			ok(&mut server, json!({"op": "set", "ref": "ball", "props": {"Position": [3, 1 + frame, 0]}}));
			ok(&mut server, json!({"op": "set", "ref": "red", "props": {"Transparency": 0.1 * frame as f64}}));
			let exact = ok(&mut server, render(true, "exact"))["stats"]["missing"].clone();
			assert!(!exact.as_array().unwrap().is_empty(), "offline, the decal's texture and the meshes are missing");
			let reply = ok(&mut server, render(false, "kept"));
			let kept = reply["stats"]["missing"].clone();
			assert_eq!(kept, exact, "kept frame {frame}");
			// one short line says so among the warnings
			let lines: Vec<&str> = reply["warnings"].as_array().unwrap().iter().filter_map(Value::as_str).filter(|line| line.ends_with("(see stats.missing)")).collect();
			assert_eq!(lines.len(), 1, "{reply}");
			assert!(lines[0].contains(" missing offline: rbxasset") && lines[0].contains("rbxassetid://"), "{}", lines[0]);
		}
		assert_eq!(code(&mut server, json!({"op": "render", "view": {"width": 32, "height": 24}, "camera": serde_json::to_value(look()).unwrap(), "stream": "kept", "strict": true, "out": {"none": true}})), "missing_assets");
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// The missing-assets warning: a count, the first few ids, where the rest are.
	#[test]
	fn the_missing_assets_warning_is_one_short_line() {
		let reasons = ["rbxassetid://1: not on disk (offline)".to_string(), "mesh rbxassetid://2: offline; rbxassetid://2 again".to_string(), "rbxassetid://3, rbxassetid://4".to_string()];
		assert_eq!(missing_warning(&reasons, true), "4 assets missing offline: rbxassetid://1, rbxassetid://2, rbxassetid://3, .. (see stats.missing)");
		assert_eq!(missing_warning(&reasons[..1], false), "1 asset missing: rbxassetid://1 (see stats.missing)");
		assert_eq!(missing_warning(&["out of GPU memory".to_string()], false), "1 asset missing (see stats.missing)");
	}

	/// `describe` lists an enum's items and, `brief`, what is drawn or scripted; `get` names an enum's item.
	#[test]
	fn enums_are_named_and_describe_can_be_brief() {
		let (mut server, dir) = server("enums");
		red_and_blue(&mut server, "place");
		let full = ok(&mut server, json!({"op": "describe", "class": "Part"}));
		let brief = ok(&mut server, json!({"op": "describe", "class": "Part", "brief": true}));
		assert!(brief["props"].as_array().unwrap().len() < full["props"].as_array().unwrap().len());
		let shape = brief["props"].as_array().unwrap().iter().find(|entry| entry["name"] == "Shape").unwrap().clone();
		assert_eq!((&shape["enum"], &shape["items"][0], &shape["default"]["name"]), (&json!("PartType"), &json!("Ball"), &json!("Block")));
		assert_eq!(code(&mut server, json!({"op": "describe", "class": "Part", "brief": 1})), "bad_request");
		ok(&mut server, json!({"op": "batch", "atomic": true, "ops": [{"op": "describe", "class": "Part", "brief": true}]}));
		// the item's name comes back, and what get returns is what set takes
		let shape = ok(&mut server, json!({"op": "get", "ref": "ball", "props": ["Shape", "Material"]}))["props"].clone();
		assert_eq!(shape, json!({"Shape": {"Enum": 0, "name": "Ball"}, "Material": {"Enum": 272, "name": "SmoothPlastic"}}));
		ok(&mut server, json!({"op": "set", "ref": "red", "props": shape}));
		assert_eq!(ok(&mut server, json!({"op": "get", "ref": "red", "props": ["Shape"]}))["props"]["Shape"]["name"], json!("Ball"));
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// `get` with `all` reads every property describe lists, with the class's default for each one not set.
	#[test]
	fn get_of_all_fills_in_the_defaults() {
		let (mut server, dir) = server("all");
		red_and_blue(&mut server, "place");
		let reply = ok(&mut server, json!({"op": "get", "ref": "ball", "all": true}));
		let props = reply["props"].as_object().unwrap();
		let listed = ok(&mut server, json!({"op": "describe", "class": "Part"}))["props"].as_array().unwrap().len();
		assert!(props.len() >= listed, "{} of {listed}", props.len());
		for name in ["Name", "ClassName", "Parent", "Position", "Orientation", "Rotation", "BrickColor", "Size", "Shape", "CastShadow", "Reflectance", "Anchored"] {
			assert!(props.contains_key(name), "{name}: {reply}");
		}
		assert_eq!(props["CastShadow"], json!({"Bool": true}));
		let defaulted = reply["defaulted"].as_array().unwrap();
		assert!(defaulted.contains(&json!("CastShadow")) && !defaulted.contains(&json!("Size")), "{defaulted:?}");
		// without all, only what is stored
		assert!(!ok(&mut server, json!({"op": "get", "ref": "ball"}))["props"].as_object().unwrap().contains_key("CastShadow"));
		assert_eq!(code(&mut server, json!({"op": "get", "ref": "ball", "all": true, "props": ["Size"]})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "batch", "atomic": true, "ops": [{"op": "get", "ref": "ball", "all": "yes"}]})), "bad_request");
		ok(&mut server, json!({"op": "batch", "atomic": true, "ops": [{"op": "get", "ref": "ball", "all": true}]}));
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A reply's -0 reads 0; load and find name what they found by name and class too.
	#[test]
	fn replies_have_no_negative_zero() {
		let (mut server, dir) = server("zero");
		red_and_blue(&mut server, "place");
		ok(&mut server, json!({"op": "set", "ref": "ball", "props": {"CFrame": [-0.0, 1, -0.0, 1, -0.0, 0, 0, 1, -0.0, 0, 0, 1]}}));
		let reply = ok(&mut server, json!({"op": "batch", "ops": [{"op": "get", "ref": "ball", "props": ["Position", "Orientation", "CFrame"]}]}));
		let text = reply.to_string();
		assert!(!text.contains("-0.0") && !text.contains("-0,") && !text.contains("-0]"), "{text}");
		assert_eq!(reply["results"][0]["props"]["Position"], json!({"Vector3": [0.0, 1.0, 0.0]}));
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// Renders naming no file stay out of a checkout: the temp dir unless the state dir was chosen or is elsewhere.
	#[test]
	fn default_frames_stay_out_of_the_checkout() {
		let checkout = std::env::temp_dir().join("r-object-frames-checkout");
		let cache = checkout.join(".cache");
		assert_eq!(frames_root(&cache, false, Some(&checkout)), std::env::temp_dir().join("r-object-scene"));
		assert_eq!(frames_root(&cache, true, Some(&checkout)), cache.join("scene"));
		let user = std::env::temp_dir().join("user-cache").join("state");
		assert_eq!(frames_root(&user, false, Some(&checkout)), user.join("scene"));
		assert_eq!(frames_root(&user, false, None), user.join("scene"));
		let (server, dir) = server("frames-root");
		let server = server.frames_under(std::env::temp_dir().join("r-object-scene"));
		assert_eq!(server.frames_dir(), std::env::temp_dir().join("r-object-scene").join(std::process::id().to_string()));
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A render camera without a mode is a lookAt with an eye and a target, a cFrame with components; a Camera's CFrame
	/// set by `lookAt` draws as that lookAt; `{"instance": "Camera"}` without a usable one warns as no camera does.
	#[test]
	fn cameras_need_no_mode_and_take_a_look_at() {
		let (mut server, dir) = drawing("camera-modes");
		red_and_blue(&mut server, "place");
		let view = json!({"width": 32, "height": 24});
		let render = |server: &mut SceneServer, camera: Value| ok(server, json!({"op": "render", "view": view, "camera": camera, "out": {"none": true}}));
		let look_at = render(&mut server, json!({"mode": "lookAt", "eye": [8, 6, 10], "target": [0, 1, 0]}))["camera"].clone();
		assert_eq!(render(&mut server, json!({"eye": [8, 6, 10], "target": [0, 1, 0]}))["camera"], look_at);
		let components = look_at["components"].clone();
		assert_eq!(render(&mut server, json!({"components": components, "fov": 70}))["camera"], look_at);
		assert_eq!(code(&mut server, json!({"op": "render", "view": view, "camera": {"fov": 50}})), "bad_request");
		// the CurrentCamera aimed without a matrix
		ok(&mut server, json!({"op": "set", "ref": "Camera", "props": {"CFrame": {"lookAt": {"eye": [8, 6, 10], "target": [0, 1, 0]}}, "FieldOfView": 70}}));
		let current = ok(&mut server, json!({"op": "render", "view": view, "out": {"none": true}}));
		assert_eq!(current["camera"], look_at);
		assert_eq!(render(&mut server, json!({"instance": "Camera"}))["camera"], look_at);
		// no usable CurrentCamera: the default orbit and the warning, as with no camera
		let warned = |reply: &Value| reply["warnings"].as_array().unwrap().iter().any(|warning| warning.as_str().unwrap().starts_with("no usable camera"));
		ok(&mut server, json!({"op": "destroy", "ref": "Camera"}));
		let none = ok(&mut server, json!({"op": "render", "view": view, "out": {"none": true}}));
		let named = render(&mut server, json!({"instance": "Camera"}));
		assert!(warned(&none) && warned(&named), "{named}");
		assert_eq!(named["camera"], none["camera"]);
		ok(&mut server, json!({"op": "create", "class": "Camera", "ref": "unset"}));
		assert!(warned(&render(&mut server, json!({"instance": "unset"}))));
		assert_eq!(code(&mut server, json!({"op": "render", "view": view, "camera": {"instance": "nobody"}})), "unknown_ref");
		red_and_blue(&mut server, "model");
		assert!(warned(&render(&mut server, json!({"instance": "Camera"}))));
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A frame in the reply is the file render's bytes: the PNG byte for byte, the RGBA its pixels. An RGBA frame over
	/// [`MAX_INLINE`] is refused before it is drawn.
	#[test]
	fn an_image_in_the_reply_is_the_file_byte_for_byte() {
		let (mut server, dir) = drawing("inline");
		red_and_blue(&mut server, "place");
		let view = json!({"width": 64, "height": 48});
		let camera = json!({"eye": [8, 6, 10], "target": [0, 1, 0]});
		let file = dir.join("frame.png");
		let written = ok(&mut server, json!({"op": "render", "view": view, "camera": camera, "out": {"file": file}}));
		let png = ok(&mut server, json!({"op": "render", "view": view, "camera": camera, "out": {"base64": true}}));
		assert_eq!(png["format"], json!("png"));
		assert!(base64_decode(png["data"].as_str().unwrap()).unwrap() == std::fs::read(&file).unwrap(), "the reply's PNG differs from the file's");
		let rgba = ok(&mut server, json!({"op": "render", "view": view, "camera": camera, "out": {"base64": true, "format": "rgba"}}));
		assert_eq!((&rgba["format"], &rgba["width"], &rgba["height"]), (&json!("rgba"), &json!(64), &json!(48)));
		let raw = base64_decode(rgba["data"].as_str().unwrap()).unwrap();
		assert_eq!(raw.len(), 64 * 48 * 4);
		assert!(raw == pixels(&written), "the reply's RGBA differs from the file's pixels");
		assert_eq!(code(&mut server, json!({"op": "render", "view": {"width": 8192, "height": 8192}, "out": {"base64": true, "format": "rgba"}})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "render", "view": view, "out": {"base64": true, "format": "jpeg"}})), "bad_request");
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// What ffprobe counts of a video's first stream: its frames, width and height.
	fn probed(ffmpeg: &Path, video: &Path) -> (u64, u64, u64) {
		let ffprobe = ffmpeg.with_file_name(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" });
		let ffprobe = if ffprobe.is_file() { ffprobe } else { PathBuf::from("ffprobe") };
		let output = std::process::Command::new(ffprobe).args(["-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames,width,height", "-of", "json"]).arg(video).output().unwrap();
		let probed: Value = serde_json::from_slice(&output.stdout).unwrap_or_else(|error| panic!("ffprobe {}: {error} {}", video.display(), String::from_utf8_lossy(&output.stderr)));
		let stream = &probed["streams"][0];
		(stream["nb_read_frames"].as_str().and_then(|frames| frames.parse().ok()).unwrap_or(0), stream["width"].as_u64().unwrap_or(0), stream["height"].as_u64().unwrap_or(0))
	}

	/// A recording takes every frame its stream draws, renders and record_frames alike, at its size; record_stop
	/// finishes an MP4 ffprobe reads as those frames. Without ffmpeg (on the PATH, or R_OBJECT_FFMPEG) it is skipped.
	#[test]
	fn a_recording_takes_every_frame_of_its_stream() {
		let Some(ffmpeg) = crate::video::find_ffmpeg() else {
			eprintln!("no ffmpeg: skipped");
			return;
		};
		let (mut server, dir) = drawing("record");
		red_and_blue(&mut server, "place");
		let video = dir.join("clip").join("moving.mp4");
		let started = ok(&mut server, json!({"op": "record_start", "out": video, "fps": 10, "view": {"width": 64, "height": 48}, "camera": {"eye": [8, 6, 10], "target": [0, 1, 0]}}));
		assert_eq!((&started["width"], &started["height"], &started["fps"]), (&json!(64), &json!(48), &json!(10.0)));
		assert_eq!(code(&mut server, json!({"op": "record_start", "out": video, "view": {"width": 64, "height": 48}})), "bad_request");
		for frame in 0..10 {
			ok(&mut server, json!({"op": "set", "ref": "ball", "props": {"Position": [-3.0 + frame as f64 * 0.6, 1, 0]}}));
			let reply = if frame < 5 { ok(&mut server, json!({"op": "render", "out": {"none": true}})) } else { ok(&mut server, json!({"op": "record_frame"})) };
			assert_eq!(reply["recording"]["frames"], json!(frame + 1), "{reply}");
			assert_eq!(reply["width"], json!(64));
		}
		// a frame of another size does not go in; another stream's frames do not either
		assert_eq!(code(&mut server, json!({"op": "render", "view": {"width": 32, "height": 24}})), "bad_request");
		assert!(ok(&mut server, json!({"op": "render", "stream": "other", "view": {"width": 32, "height": 24}, "out": {"none": true}})).get("recording").is_none());
		let stopped = ok(&mut server, json!({"op": "record_stop"}));
		assert_eq!((&stopped["frames"], &stopped["duration"], &stopped["file"]), (&json!(10), &json!(1.0), &json!(video)));
		assert_eq!(probed(&ffmpeg, &video), (10, 64, 48));
		let leftovers: Vec<_> = std::fs::read_dir(video.parent().unwrap()).unwrap().flatten().map(|entry| entry.file_name()).collect();
		assert_eq!(leftovers.len(), 1, "{leftovers:?}");
		assert_eq!(code(&mut server, json!({"op": "record_stop"})), "bad_request");
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// What a recording refuses before it starts, and one without ffmpeg; one stopped without frames leaves no file.
	#[test]
	fn recordings_say_what_is_wrong() {
		let (server, dir) = server("record-errors");
		let mut server = server.with_ffmpeg(None);
		let view = json!({"width": 64, "height": 48});
		let reply = ask(&mut server, json!({"op": "record_start", "out": dir.join("a.mp4"), "view": view}));
		assert_eq!(reply["error"]["code"], json!("io"), "{reply}");
		assert!(reply["error"]["hint"].as_str().unwrap().contains("R_OBJECT_FFMPEG"), "{reply}");
		assert_eq!(code(&mut server, json!({"op": "record_start", "out": dir.join("a.avi"), "view": view})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "record_start", "out": dir.join("a.mp4"), "view": {"width": 63, "height": 48}})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "record_start", "out": dir.join("a.mp4"), "view": view, "fps": 0})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "record_start", "view": view})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "record_frame"})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "record_stop"})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "batch", "atomic": true, "ops": [{"op": "step", "dt": 1}]})), "bad_request");
		if let Some(ffmpeg) = crate::video::find_ffmpeg() {
			let (server, other) = self::server("record-empty");
			let mut server = server.with_ffmpeg(Some(ffmpeg));
			let file = dir.join("empty").join("a.gif");
			ok(&mut server, json!({"op": "record_start", "out": file, "view": {"width": 63, "height": 47}}));
			assert_eq!(code(&mut server, json!({"op": "record_stop"})), "bad_request");
			drop(server);
			assert_eq!(std::fs::read_dir(file.parent().unwrap()).unwrap().count(), 0, "nothing left of the empty recording");
			let _ = std::fs::remove_dir_all(&other);
		}
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// `step` moves the scene's clock by dt or to a time; bad values are refused.
	#[test]
	fn step_moves_the_clock() {
		let (mut server, dir) = server("step");
		assert_eq!(ok(&mut server, json!({"op": "step", "dt": 0.5}))["time"], json!(0.5));
		assert_eq!(ok(&mut server, json!({"op": "step", "dt": 0.25}))["time"], json!(0.75));
		assert_eq!(ok(&mut server, json!({"op": "step", "time": 2}))["time"], json!(2.0));
		assert_eq!(code(&mut server, json!({"op": "step", "dt": -1})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "step", "dt": 1, "time": 1})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "step"})), "bad_request");
		// a new scene starts still
		ok(&mut server, json!({"op": "new", "scene": "other"}));
		assert_eq!(ok(&mut server, json!({"op": "step", "scene": "other", "dt": 1}))["time"], json!(1.0));
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A stepped scene's emitters draw what `r-object render --time` draws of the saved file at that moment, pixel for
	/// pixel, and move from one moment to the next.
	#[test]
	fn a_stepped_scene_draws_what_r_object_render_draws_at_its_time() {
		let (mut server, dir) = drawing("stepped");
		red_and_blue(&mut server, "place");
		// the emitter's own texture: the default one is Studio's, which a machine without Studio lacks
		let sprite = dir.join("sprite.png");
		crate::output::write_png(&sprite, 4, 4, &[255; 64], true).unwrap();
		ok(&mut server, json!({"op": "create", "class": "Attachment", "parent": "red", "ref": "at", "props": {"CFrame": [0, 1, 0]}}));
		ok(&mut server, json!({"op": "create", "class": "ParticleEmitter", "parent": "at", "props": {"Rate": 40, "Speed": [6, 6], "Texture": format!("file://{}", sprite.display())}}));
		let spec = look();
		let c = components(&spec);
		ok(&mut server, json!({"op": "set", "ref": "Camera", "props": {"CFrame": c, "FieldOfView": 70}}));
		let (width, height) = (96, 72);
		let view = ViewRequest { width, height, camera: spec, ..Default::default() };
		let mut frames = Vec::new();
		for time in [0.5f32, 1.0] {
			let stepped = ok(&mut server, json!({"op": "step", "time": time}));
			assert_eq!(stepped["time"], json!(time));
			let reply = ok(&mut server, json!({"op": "render", "view": {"width": width, "height": height}, "out": {"file": dir.join(format!("api-{time}.png"))}}));
			assert_eq!(reply["time"], json!(time));
			let file = dir.join(format!("at-{time}.rbxl"));
			ok(&mut server, json!({"op": "save", "path": file}));
			let reference = rendered_at(&server, &file, &view, &dir.join(format!("job-{time}")), Some(time));
			let api = pixels(&reply);
			assert!(api == reference, "at {time} s the API's frame differs from r-object render --time's ({} of {} bytes)", api.iter().zip(&reference).filter(|(x, y)| x != y).count(), api.len());
			frames.push(api);
		}
		assert!(frames[0] != frames[1], "the particles moved between 0.5 and 1 s");
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A number property of an instance, read through `get`.
	fn number(server: &mut SceneServer, reference: &str, name: &str) -> f64 {
		let props = ok(server, json!({"op": "get", "ref": reference, "props": [name]}))["props"].clone();
		props[name].as_object().and_then(|tagged| tagged.values().next()).and_then(Value::as_f64).unwrap()
	}

	/// A part's position, read through `get`.
	fn position(server: &mut SceneServer, reference: &str) -> [f64; 3] {
		let props = ok(server, json!({"op": "get", "ref": reference, "props": ["Position"]}))["props"].clone();
		let at = |index: usize| props["Position"]["Vector3"][index].as_f64().unwrap();
		[at(0), at(1), at(2)]
	}

	/// A tween moves its properties as TweenService does, by its easing (Linear, Quad Out, Sine InOut, Bounce Out against
	/// their formulas), from the frame it is played in, which draws it one frame's step (1/60 s) in, as a Roblox client
	/// draws it; it completes, reverses and repeats; a newer tween of a property cancels the older; a delayed one goes from
	/// the value the property has when its delay ends; errors name what is wrong.
	#[test]
	fn tweens_move_properties_as_tweenservice_does() {
		let (mut server, dir) = server("tween");
		red_and_blue(&mut server, "place");
		let frame = 1.0 / 60.0;
		let close = |a: f64, b: f64, what: &str| assert!((a - b).abs() < 2e-4, "{what}: {a} is not {b}");
		// Linear, played on a still scene: at the clock's 0
		let reply = ok(&mut server, json!({"op": "tween", "ref": "red", "props": {"Transparency": 1}, "time": 2, "style": "Linear"}));
		assert_eq!(reply["tween"], json!("tween:1"));
		close(number(&mut server, "red", "Transparency"), frame / 2.0, "the frame it is played in");
		for time in [0.5, 1.0, 1.5] {
			ok(&mut server, json!({"op": "step", "time": time}));
			close(number(&mut server, "red", "Transparency"), (time + frame) / 2.0, "Linear");
		}
		ok(&mut server, json!({"op": "step", "time": 3}));
		assert_eq!(number(&mut server, "red", "Transparency"), 1.0);
		assert_eq!(ok(&mut server, json!({"op": "tween_cancel", "tween": "tween:1"}))["state"], json!("Completed"));
		// Quad Out of a part's Position (its rotation kept), played at 3 s: the frame before is its origin
		ok(&mut server, json!({"op": "set", "ref": "ball", "props": {"Orientation": [0, 90, 0]}}));
		ok(&mut server, json!({"op": "tween", "ref": "ball", "props": {"Position": [3, 5, 0]}, "time": 1, "style": "Enum.EasingStyle.Quad", "direction": "Out"}));
		let origin = 3.0 - frame;
		for time in [3.25, 3.5, 3.9] {
			ok(&mut server, json!({"op": "step", "time": time}));
			let alpha: f64 = (time - origin) / 1.0;
			let eased = 1.0 - (1.0 - alpha) * (1.0 - alpha);
			let at = position(&mut server, "ball");
			close(at[1], 1.0 + 4.0 * eased, "Quad Out");
			close(at[0], 3.0, "x");
		}
		let orientation = ok(&mut server, json!({"op": "get", "ref": "ball", "props": ["Orientation"]}))["props"]["Orientation"]["Vector3"][1].as_f64().unwrap();
		close(orientation, 90.0, "the rotation kept");
		// Sine InOut and Bounce Out, two properties of one tween
		ok(&mut server, json!({"op": "step", "time": 5}));
		ok(&mut server, json!({"op": "tween", "ref": "red", "props": {"Transparency": 0, "Reflectance": 1}, "time": 1, "style": "Sine", "direction": "InOut"}));
		ok(&mut server, json!({"op": "step", "time": 5.3}));
		let alpha: f64 = 0.3 + frame;
		close(number(&mut server, "red", "Transparency"), 1.0 + (0.0 - 1.0) * (-((std::f64::consts::PI * alpha).cos() - 1.0) / 2.0), "Sine InOut");
		close(number(&mut server, "red", "Reflectance"), -((std::f64::consts::PI * alpha).cos() - 1.0) / 2.0, "Sine InOut");
		ok(&mut server, json!({"op": "tween", "ref": "red", "props": {"Reflectance": 0}, "time": 1, "style": "Bounce"}));
		// the newer tween took Reflectance: the older is cancelled, its Transparency where it was
		let held = number(&mut server, "red", "Transparency");
		ok(&mut server, json!({"op": "step", "time": 5.6}));
		assert_eq!(number(&mut server, "red", "Transparency"), held);
		assert_eq!(ok(&mut server, json!({"op": "tween_cancel", "tween": "tween:3"}))["state"], json!("Cancelled"));
		let bounce = |t: f64| {
			let (n, d) = (7.5625, 2.75);
			if t < 1.0 / d {
				n * t * t
			} else if t < 2.0 / d {
				n * (t - 1.5 / d).powi(2) + 0.75
			} else if t < 2.5 / d {
				n * (t - 2.25 / d).powi(2) + 0.9375
			} else {
				n * (t - 2.625 / d).powi(2) + 0.984375
			}
		};
		let from = -((std::f64::consts::PI * alpha).cos() - 1.0) / 2.0;
		close(number(&mut server, "red", "Reflectance"), from * (1.0 - bounce(0.3 + frame)), "Bounce Out");
		// reverses and repeats: back where it started at the end of its two iterations
		ok(&mut server, json!({"op": "step", "time": 10}));
		ok(&mut server, json!({"op": "tween", "ref": "ball", "props": {"Size": [4, 4, 4]}, "time": 0.5, "style": "Linear", "reverses": true, "repeat": 1}));
		ok(&mut server, json!({"op": "step", "time": 10.5 - frame}));
		close(number(&mut server, "ball", "Transparency"), 0.0, "untouched");
		let size = ok(&mut server, json!({"op": "get", "ref": "ball", "props": ["Size"]}))["props"]["Size"]["Vector3"][0].as_f64().unwrap();
		close(size, 4.0, "the turn");
		ok(&mut server, json!({"op": "step", "time": 12.5}));
		let size = ok(&mut server, json!({"op": "get", "ref": "ball", "props": ["Size"]}))["props"]["Size"]["Vector3"][0].as_f64().unwrap();
		close(size, 2.0, "back");
		assert_eq!(ok(&mut server, json!({"op": "tween_cancel", "tween": "tween:5"}))["state"], json!("Completed"));
		// a delay: nothing moves until it ends, and the tween goes from what the property is then
		ok(&mut server, json!({"op": "tween", "ref": "red", "props": {"Transparency": 1}, "time": 1, "style": "Linear", "delay": 0.5}));
		ok(&mut server, json!({"op": "step", "time": 12.75}));
		assert_eq!(number(&mut server, "red", "Transparency"), held);
		ok(&mut server, json!({"op": "set", "ref": "red", "props": {"Transparency": 0.5}}));
		ok(&mut server, json!({"op": "step", "time": 13.5}));
		let now = number(&mut server, "red", "Transparency");
		assert!(now > 0.5 && now < 0.8, "from 0.5, half way: {now}");
		// a tween of a destroyed instance is cancelled
		ok(&mut server, json!({"op": "destroy", "ref": "red"}));
		ok(&mut server, json!({"op": "step", "dt": 0.1}));
		assert_eq!(ok(&mut server, json!({"op": "tween_cancel", "tween": "tween:6"}))["state"], json!("Cancelled"));
		// errors
		let error = ask(&mut server, json!({"op": "tween", "ref": "ball", "props": {"Transparency": 1}, "style": "Quadd"}));
		assert_eq!((error["error"]["code"].as_str(), error["error"]["hint"].as_str()), (Some("bad_value"), Some("Quad")));
		assert_eq!(code(&mut server, json!({"op": "tween", "ref": "ball", "props": {"Name": "x"}})), "bad_value");
		assert_eq!(code(&mut server, json!({"op": "tween", "ref": "ball", "props": {"BrickColor": "Bright red"}})), "bad_value");
		assert_eq!(code(&mut server, json!({"op": "tween", "ref": "ball", "props": {"Colour": [1, 0, 0]}})), "unknown_property");
		assert_eq!(code(&mut server, json!({"op": "tween", "ref": "ball", "props": {"Transparency": "x"}})), "bad_value");
		assert_eq!(code(&mut server, json!({"op": "tween", "ref": "ball", "props": {}})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "tween", "ref": "ball", "props": {"Transparency": 1}, "repeat": -2})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "tween", "ref": "nope", "props": {"Transparency": 1}})), "unknown_ref");
		assert_eq!(code(&mut server, json!({"op": "tween_cancel", "tween": "tween:99"})), "unknown_ref");
		assert_eq!(code(&mut server, json!({"op": "batch", "atomic": true, "ops": [{"op": "tween", "ref": "ball", "props": {"Transparency": 1}}]})), "bad_request");
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A tween of a field of view that overshoots its end (Back Out) is held in Roblox's 1-120 degrees on the way, as
	/// a set of it is.
	#[test]
	fn a_tweened_field_of_view_stays_in_robloxs_range() {
		let (mut server, dir) = server("tween-fov");
		red_and_blue(&mut server, "place");
		ok(&mut server, json!({"op": "set", "ref": "Camera", "props": {"FieldOfView": 70}}));
		ok(&mut server, json!({"op": "tween", "ref": "Camera", "props": {"FieldOfView": 120}, "time": 1, "style": "Back", "direction": "Out"}));
		let mut highest: f64 = 0.0;
		for step in 1..=12 {
			ok(&mut server, json!({"op": "step", "time": step as f64 / 12.0}));
			let fov = number(&mut server, "Camera", "FieldOfView");
			assert!((1.0..=120.0).contains(&fov), "at step {step}: {fov}");
			highest = highest.max(fov);
		}
		// Back Out passes its end on the way: held at the limit there
		assert_eq!(highest, 120.0);
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A tweened scene stepped to a moment draws, pixel for pixel, what `r-object render --time` draws of the scene saved
	/// before the tweens with the same tweens in its playback (`to` tweens played at the same clock).
	#[test]
	fn a_tweened_scene_draws_what_r_object_render_draws_of_its_playback() {
		let (mut server, dir) = drawing("tweened");
		red_and_blue(&mut server, "place");
		let spec = look();
		ok(&mut server, json!({"op": "set", "ref": "Camera", "props": {"CFrame": components(&spec), "FieldOfView": 70}}));
		let file = dir.join("before.rbxl");
		ok(&mut server, json!({"op": "save", "path": file}));
		let cframe = [-3.0, 2.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
		ok(&mut server, json!({"op": "tween", "ref": "ball", "props": {"Size": [3, 3, 3], "Color": [1, 1, 0], "CFrame": cframe}, "time": 1, "style": "Quad", "direction": "Out"}));
		ok(&mut server, json!({"op": "tween", "ref": "red", "props": {"Transparency": 0.8}, "time": 0.5, "style": "Sine", "direction": "InOut", "reverses": true, "repeat": 1, "delay": 0.25}));
		let quad = |target: &str, property: &str, to: Value| json!({"target": target, "property": property, "to": to, "at": 0, "duration": 1, "easing": "Quad", "direction": "Out"});
		let tweens = json!([
			quad("Workspace.Ball", "Size", json!([3, 3, 3])),
			quad("Workspace.Ball", "Color", json!([1, 1, 0])),
			quad("Workspace.Ball", "CFrame", json!(cframe)),
			{"target": "Workspace.Red", "property": "Transparency", "to": 0.8, "at": 0, "duration": 0.5, "easing": "Sine", "direction": "InOut", "reverses": true, "repeatCount": 1, "delay": 0.25},
		]);
		let (width, height) = (96, 72);
		let view = ViewRequest { width, height, camera: spec, ..Default::default() };
		let mut frames = Vec::new();
		for time in [0.5f32, 1.25] {
			ok(&mut server, json!({"op": "step", "time": time}));
			let reply = ok(&mut server, json!({"op": "render", "view": {"width": width, "height": height}, "out": {"file": dir.join(format!("api-{time}.png"))}}));
			let mut job = json!({
				"input": file,
				"out": dir.join(format!("job-{time}")),
				"views": [serde_json::to_value(crate::job::NamedView { name: "render".into(), view: view.clone() }).unwrap()],
				"relativeTo": std::env::current_dir().unwrap(),
			});
			job["playback"] = json!({ "time": time, "tweens": tweens });
			let job: crate::job::Job = serde_json::from_value(job).unwrap();
			let result = crate::job::run(server.renderer.as_ref().unwrap(), &crate::job::SceneCache::default(), &job).unwrap();
			let reference = crate::output::decode_png(result.views[0].file.as_ref().unwrap()).unwrap().2;
			let api = pixels(&reply);
			assert!(api == reference, "at {time} s the API's frame differs from r-object render --time's ({} of {} bytes)", api.iter().zip(&reference).filter(|(x, y)| x != y).count(), api.len());
			frames.push(api);
		}
		assert!(frames[0] != frames[1], "the tweens moved between 0.5 and 1.25 s");
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A rig built in code (a root part, an arm, a Motor6D) and a two-keyframe KeyframeSequence: `animate` poses the arm
	/// at Part0 * C0 * Transform * C1:Inverse(), Transform the keys' interpolation at the track's time, faded in over 0.1
	/// s; the arm follows its root; the track fades out at its end and the arm is back at rest; a looped, faster track;
	/// `animate_stop`.
	#[test]
	fn an_animation_poses_a_rig_built_in_code() {
		use glam::Affine3A;
		let (mut server, dir) = server("animate");
		ok(&mut server, json!({"op": "create", "class": "Model", "ref": "rig", "props": {"Name": "Rig"}}));
		ok(&mut server, json!({"op": "create", "class": "Part", "parent": "rig", "ref": "root", "props": {"Name": "Root", "Anchored": true, "Size": [2, 2, 2], "Position": [0, 5, 0]}}));
		ok(&mut server, json!({"op": "create", "class": "Part", "parent": "rig", "ref": "arm", "props": {"Name": "Arm", "Size": [1, 3, 1]}}));
		ok(&mut server, json!({"op": "create", "class": "Motor6D", "parent": "root", "props": {"Part0": "root", "Part1": "arm", "C0": [1, 0, 0], "C1": [0, 1.5, 0]}}));
		ok(&mut server, json!({"op": "create", "class": "AnimationController", "parent": "rig", "ref": "controller"}));
		ok(&mut server, json!({"op": "create", "class": "KeyframeSequence", "parent": "rig", "ref": "wave", "props": {"Loop": false}}));
		// a quarter turn about Z at 1 s
		let turn = [0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
		for (index, (time, cframe)) in [(0.0, [0.0, 0.0, 0.0]), (1.0, [0.0; 3])].into_iter().enumerate() {
			ok(&mut server, json!({"op": "create", "class": "Keyframe", "parent": "wave", "ref": format!("key{index}"), "props": {"Time": time}}));
			ok(&mut server, json!({"op": "create", "class": "Pose", "parent": format!("key{index}"), "ref": format!("rootpose{index}"), "props": {"Name": "Root", "CFrame": cframe}}));
			let pose = if index == 0 { json!([0, 0, 0]) } else { json!(turn) };
			ok(&mut server, json!({"op": "create", "class": "Pose", "parent": format!("rootpose{index}"), "props": {"Name": "Arm", "CFrame": pose, "EasingStyle": "Linear"}}));
		}
		let arm = |server: &mut SceneServer| -> Affine3A {
			let props = ok(server, json!({"op": "get", "ref": "arm", "props": ["CFrame"]}))["props"].clone();
			let cframe: rbx_dom_weak::types::CFrame = match serde_json::from_value::<Variant>(props["CFrame"].clone()).unwrap() {
				Variant::CFrame(cframe) => cframe,
				other => panic!("{other:?}"),
			};
			props::to_affine(&cframe)
		};
		let (c0, c1) = (Affine3A::from_translation(glam::Vec3::new(1.0, 0.0, 0.0)), Affine3A::from_translation(glam::Vec3::new(0.0, 1.5, 0.0)));
		let posed = |root: f32, angle: f32| Affine3A::from_translation(glam::Vec3::new(0.0, root, 0.0)) * c0 * Affine3A::from_rotation_z(angle) * c1.inverse();
		let near = |a: Affine3A, b: Affine3A, what: &str| assert!(a.abs_diff_eq(b, 1e-4), "{what}: {a:?} is not {b:?}");
		let quarter = std::f32::consts::FRAC_PI_2;
		let reply = ok(&mut server, json!({"op": "animate", "ref": "controller", "animation": "wave"}));
		assert_eq!((reply["track"].as_str(), reply["length"].as_f64(), reply["looped"].as_bool()), (Some("track:1"), Some(1.0), Some(false)));
		// played at 0 with its weight 0 (AnimationTrack:Play fades in over 0.1 s): at rest
		near(arm(&mut server), posed(5.0, 0.0), "at rest");
		// half faded in, at 0.05 s of the keys: half of their 4.5 degrees
		ok(&mut server, json!({"op": "step", "time": 0.05}));
		near(arm(&mut server), posed(5.0, quarter * 0.05 * 0.5), "fading in");
		// t = 0.5: half way between the keys
		ok(&mut server, json!({"op": "step", "time": 0.5}));
		near(arm(&mut server), posed(5.0, quarter * 0.5), "half way");
		// the arm follows its root
		ok(&mut server, json!({"op": "set", "ref": "root", "props": {"Position": [0, 10, 0]}}));
		ok(&mut server, json!({"op": "step", "time": 0.75}));
		near(arm(&mut server), posed(10.0, quarter * 0.75), "with the root");
		// at its end (1 s) it holds the last key and fades out over 0.1 s, then the arm is back at rest
		ok(&mut server, json!({"op": "step", "time": 1.05}));
		near(arm(&mut server), posed(10.0, quarter * 0.5), "fading out");
		ok(&mut server, json!({"op": "step", "time": 1.2}));
		near(arm(&mut server), posed(10.0, 0.0), "back at rest");
		assert_eq!(ok(&mut server, json!({"op": "animate_stop", "track": "track:1"}))["state"], json!("Stopped"));
		// looped, twice as fast, named by the model, no fade: 0.75 s in is 1.5 s of keys, 0.5 s into its second loop
		let reply = ok(&mut server, json!({"op": "animate", "ref": "rig", "animation": "wave", "looped": true, "speed": 2, "fade": 0}));
		ok(&mut server, json!({"op": "step", "dt": 0.75}));
		near(arm(&mut server), posed(10.0, quarter * 0.5), "looped");
		let track = reply["track"].as_str().unwrap();
		assert_eq!(ok(&mut server, json!({"op": "animate_stop", "track": track, "fade": 0}))["state"], json!("Stopped"));
		near(arm(&mut server), posed(10.0, 0.0), "stopped");
		// errors
		assert_eq!(code(&mut server, json!({"op": "animate", "ref": "arm", "animation": "wave"})), "bad_request");
		assert_eq!(code(&mut server, json!({"op": "animate", "ref": "rig", "animation": "nope"})), "unknown_ref");
		assert_eq!(code(&mut server, json!({"op": "animate", "ref": "rig", "animation": "arm"})), "bad_value");
		assert_eq!(code(&mut server, json!({"op": "animate", "ref": "rig", "animation": "missing.rbxm"})), "io");
		assert_eq!(code(&mut server, json!({"op": "animate_stop", "track": "track:99"})), "unknown_ref");
		assert_eq!(code(&mut server, json!({"op": "animate", "ref": "rig", "animation": "wave", "speed": -1})), "bad_request");
		let _ = std::fs::remove_dir_all(&dir);
	}
}
