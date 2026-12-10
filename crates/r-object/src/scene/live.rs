//! A recording drawn while it is made (r-interface's `play` window): [`Live`] takes what a recorder streaming a run
//! hands over after each frame (r-engine's `Recorder::take`: the scene's new instances, the playback's new entries, the camera's
//! new keys) and gives the scene and the camera of the latest frame.
//!
//! The rule it keeps: its scene and camera at a frame are what `r-object video` draws from the written recording of the same run
//! at that frame's moment (a streaming recorder writes exactly what its takes handed over). It holds the takes as one
//! growing recording, a document and a playback. The recording's resolution is kept from frame to frame and extended by
//! each take's entries, and a copy of the document is kept at the latest frame's state, each take setting what it changed
//! ([`super::playback::LiveState`]): a frame's work grows with what its take holds, not with the recording. What a take
//! cannot extend it by (an entry out of time order, an action whose effect reaches back) is resolved anew, as a clip
//! resolves its moments. `R_OBJECT_LIVE=anew` resolves every frame anew ([`super::playback::Playback::resolve_at`], the state
//! applied, extracted and undone, the history's scans taken up from the frame before: [`super::playback::Scans`]);
//! `R_OBJECT_LIVE_CHECK=1` does both and says where they differ.
//!
//! A host that draws only the latest frames forgets the history before a moment behind them ([`Live::forget_before`]): each
//! motion keeps its last key before that moment, each property its value then, each action that holds the latest of
//! something it sets; the rest goes. The frames from that moment on are drawn as before. What still looks further back (an
//! emitter's view worked out anew from the first frame, a resolution made anew) finds the world as it stood at that moment
//! all along.
//!
//! Its frames draw what a clip of the recording draws, with the same differences from a client: where the written
//! recording knows the future and the stream does not, they differ (a reference to an instance that comes later, which the
//! file holds from the start; the first frame of a recording whose camera moves on frame 1, which `r-object video` draws from
//! frame 1's camera).

use std::collections::HashMap;

use anyhow::{Context, Result};
use rbx_dom_weak::types::Ref;
use serde::Deserialize;

use super::load::Document;
use super::playback::{Action, Changes, LiveState, Motion, Playback, Scans, ViewerKey};
use super::{Part, Scene};
use crate::render::camera::CameraSpec;
use crate::video::CameraKey;

/// What one take of a streaming recorder hands over (r-engine's `Streamed`, borrowed).
#[derive(Clone, Copy, Debug, Default)]
pub struct LiveFrame<'a> {
	/// The scene's new instances: a model file whose top-level instances go under `parents`, in order
	pub scene: Option<&'a [u8]>,
	/// The dotted path of the instance each top-level instance of `scene` goes under (empty: the recording's root)
	pub parents: &'a [String],
	/// Instance references to set as the file's values: (instance, property, the instance it names), each a path
	pub refs: &'a [(String, String, String)],
	/// The playback's new entries: `{"actions": [...], "motion": [...], "frames": [...]}`
	pub playback: &'a [u8],
	/// The camera's new keys (camera.json's form)
	pub camera: &'a [u8],
}

/// The playback entries of one take.
#[derive(Deserialize, Default)]
struct Entries {
	#[serde(default)]
	actions: Vec<Action>,
	#[serde(default)]
	motion: Vec<Motion>,
	#[serde(default)]
	frames: Vec<f32>,
}

/// How a live scene resolves its frames (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
	/// The resolution kept and extended take by take
	Kept,
	/// Resolved anew each frame (`R_OBJECT_LIVE=anew`)
	Anew,
	/// Both, compared (`R_OBJECT_LIVE_CHECK=1`)
	Check,
}

/// A recording drawn while it is made (module docs).
pub struct Live {
	document: Document,
	playback: Playback,
	/// Each moving target's entry in the playback's motion, by its path: the takes' keys go on its keys
	motion: HashMap<String, usize>,
	/// O(1) mapping from stable streaming recorder IDs to live DOM referents, paths, and motion indices.
	records: super::typed_delta::RecordTable,
	/// Indices of existing `playback.motion` entries that received new keys or `physics_from` updates since the last frame.
	touched_motion: Vec<usize>,
	camera: Vec<CameraKey>,
	/// The width over the height of the view the frames are drawn at: the emitters a client updates are those its camera
	/// could draw ([`ViewerKey`])
	aspect: f32,
	/// The history's scans of the last frame resolved anew
	scans: Option<Scans>,
	/// The Lighting and the Terrain's Clouds a playback that changes them is given are given
	lit: bool,
	/// The walk's stretches kept between frames resolved anew ([`super::extract::RootReuse`], as a clip keeps them), for
	/// the instances the playback touched and the takes of new instances there were when they were made (a new instance
	/// anywhere makes them anew: they hold the document's shape)
	reuse: Option<(Vec<Ref>, u64, super::extract::RootReuse)>,
	/// The takes that brought new instances so far
	grafts: u64,
	/// Leaves out the recording's `PlayerGui` (its ScreenGuis), which the host draws itself ([`Live::without_screen`])
	screen: bool,
	/// The recording's resolution kept at its latest frame, the document at that frame's state and its walk
	/// ([`super::extract::kept::KeptWalk`]: the scene kept)
	kept: Option<(LiveState, Document, super::extract::kept::KeptWalk)>,
	/// The last scene resolved anew ([`Live::frame`])
	resolved_anew: Option<Scene>,
	/// What came since the frame last drawn: each new subtree's top, each reference set as the file's
	grafted: Vec<Ref>,
	file_refs: Vec<(Ref, &'static str)>,
	/// The document changed otherwise since (given a Lighting): the kept resolution is made anew
	anew: bool,
	mode: Mode,
	/// The frames drawn, and of those the ones `R_OBJECT_LIVE_CHECK` found different
	drawn: u64,
	differed: u64,
	/// The frames `R_OBJECT_LIVE_CHECK` found the kept document different in
	documents_differed: u64,
	/// The frames whose kept resolution was made anew after the first (a take it could not be extended by)
	remade: u64,
	/// Whether any take since the last [`Live::frame`] changed instances, references, actions, motion, lighting, or aspect
	dirty_since_draw: bool,
	/// Latest timestamp of any action or motion key kept in `playback`, so advancing past a future event is never called still
	max_event_at: f32,
	/// Camera bit-signature and moment of the last [`Live::frame`]
	last_drawn_camera: Option<([u32; 12], u32, Option<u32>)>,
	last_drawn_time: f32,
	/// The last kept frame's ms: grow, apply, extract, history ([`Live::frame_times`]), and the history's parts: before the
	/// particles, the particles, after them ([`super::playback::HistoryStats`])
	times: [f64; 4],
	history_parts: [f64; 3],
	/// The emitters the kept frames drew, and those of them that went on from the frame before
	/// ([`super::playback::HistoryStats::emitters_kept`])
	emitters_drawn: u64,
	emitters_kept: u64,
	/// Whether its history takes the fast forms ([`super::playback::history_fast`])
	history_fast: bool,
	/// Where [`Live::forget_before`] goes on from
	forgetting: Forgetting,
}

/// Where [`Live::forget_before`] goes on from: the next motion and channel it looks at, and its calls.
#[derive(Default)]
struct Forgetting {
	motion: usize,
	channel: usize,
	calls: u64,
}

/// The calls [`Live::forget_before`] spreads a sweep of the motion and the channels over (and forgets actions once in).
const FORGET_SWEEP: usize = 240;

/// What [`Live::forget_before`] forgot: motion keys (the playback's and its tracks'), channel states and actions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Forgot {
	pub keys: usize,
	pub track_keys: usize,
	pub states: usize,
	pub actions: usize,
}

/// Bit-exact signature of a [`CameraSpec::CFrame`] (what [`Live::camera`] always returns), for change detection.
fn camera_bits(spec: &CameraSpec) -> Option<([u32; 12], u32, Option<u32>)> {
	match spec {
		CameraSpec::CFrame { components, fov, near } => Some((components.map(f32::to_bits), fov.to_bits(), near.map(f32::to_bits))),
		_ => None,
	}
}

/// Whether a recording's path is in its `PlayerGui` (the scene's root of the local player's ScreenGuis).
fn in_player_gui(path: &str) -> bool {
	path == "PlayerGui" || path.starts_with("PlayerGui.") || path.starts_with("PlayerGui[")
}

impl Default for Live {
	fn default() -> Self {
		Self::new()
	}
}

impl Live {
	/// An empty recording of play.
	pub fn new() -> Self {
		let mut document = Document::new(rbx_dom_weak::WeakDom::new(rbx_dom_weak::InstanceBuilder::new("DataModel")));
		document.play = true;
		let playback = Playback { play: true, frames: Some(Vec::new()), ..Default::default() };
		let mode = if std::env::var_os("R_OBJECT_LIVE_CHECK").is_some_and(|value| !value.is_empty() && value != "0") {
			Mode::Check
		} else if std::env::var("R_OBJECT_LIVE").is_ok_and(|value| value == "anew") {
			Mode::Anew
		} else {
			Mode::Kept
		};
		Self {
			document,
			playback,
			motion: HashMap::new(),
			records: super::typed_delta::RecordTable::new(),
			touched_motion: Vec::new(),
			camera: Vec::new(),
			aspect: 16.0 / 9.0,
			scans: None,
			lit: false,
			reuse: None,
			grafts: 0,
			screen: true,
			kept: None,
			resolved_anew: None,
			grafted: Vec::new(),
			file_refs: Vec::new(),
			anew: false,
			mode,
			drawn: 0,
			differed: 0,
			documents_differed: 0,
			remade: 0,
			dirty_since_draw: true,
			max_event_at: f32::NEG_INFINITY,
			last_drawn_camera: None,
			last_drawn_time: f32::NEG_INFINITY,
			times: [0.0; 4],
			history_parts: [0.0; 3],
			emitters_drawn: 0,
			emitters_kept: 0,
			history_fast: super::playback::history_fast(),
			forgetting: Forgetting::default(),
		}
	}

	/// Resolves each frame as `mode` says, whatever the environment says (tests).
	#[cfg(test)]
	fn with_mode(mut self, mode: Mode) -> Self {
		self.mode = mode;
		self
	}

	/// Takes the history's fast forms or not, whatever `R_OBJECT_LIVE_HISTORY_FAST` says (tests).
	#[cfg(test)]
	fn with_history_fast(mut self, fast: bool) -> Self {
		self.history_fast = fast;
		self
	}

	/// Leaves the recording's ScreenGuis out (the instances and the changes in its `PlayerGui`): a host that draws the
	/// screen's GUI over the world itself (r-interface's `play`) spends nothing on them. The world is drawn as before (a clip drawn
	/// with `R_OBJECT_NO_GUIS=screen`).
	pub fn without_screen(mut self) -> Self {
		self.screen = false;
		self.kept = None;
		self.dirty_since_draw = true;
		self
	}

	/// The width over the height of the view the next frames are drawn at.
	pub fn set_aspect(&mut self, aspect: f32) {
		if aspect.is_finite() && aspect > 0.0 && aspect.to_bits() != self.aspect.to_bits() {
			self.aspect = aspect;
			self.dirty_since_draw = true;
		}
	}

	/// Adds a take.
	pub fn push(&mut self, frame: LiveFrame<'_>) -> Result<()> {
		if let Some(bytes) = frame.scene {
			let mut fragment = super::load::read_bytes(bytes).context("a live frame's new instances")?;
			let mut parents = frame.parents.to_vec();
			if !self.screen {
				let tops: Vec<Ref> = fragment.dom.root().children().to_vec();
				let mut kept = Vec::with_capacity(parents.len());
				for (top, parent) in tops.into_iter().zip(parents) {
					let player_gui = parent.trim().is_empty() && fragment.dom.get_by_ref(top).is_some_and(|instance| instance.class == "PlayerGui");
					if player_gui || in_player_gui(&parent) {
						fragment.dom.destroy(top);
					} else {
						kept.push(parent);
					}
				}
				parents = kept;
			}
			if !parents.is_empty() {
				let tops: Vec<Ref> = fragment.dom.root().children().to_vec();
				self.document.graft(fragment, &parents)?;
				self.grafted.extend(tops);
				self.grafts += 1;
				self.dirty_since_draw = true;
			}
		}
		let screen = self.screen;
		for (instance, property, named) in frame.refs.iter().filter(|(instance, ..)| screen || !in_player_gui(instance)) {
			let (Some(&instance), Some(&named)) = (super::playback::resolve(&self.document, instance)?.first(), super::playback::resolve(&self.document, named)?.first()) else {
				continue;
			};
			if let Some(holder) = self.document.dom.get_by_ref_mut(instance) {
				holder.properties.insert(property.as_str().into(), rbx_dom_weak::types::Variant::Ref(named));
				self.file_refs.push((instance, rbx_dom_weak::ustr(property).as_str()));
				self.grafts += 1;
				self.dirty_since_draw = true;
			}
		}
		let entries: Entries = if frame.playback.is_empty() { Entries::default() } else { serde_json::from_slice(frame.playback).context("a live frame's playback")? };
		let actions_before = self.playback.actions.len();
		for action in entries.actions.into_iter().filter(|action| screen || !in_player_gui(&action.target)) {
			self.dirty_since_draw = true;
			self.max_event_at = self.max_event_at.max(action.at);
			self.playback.actions.push(action);
		}
		// (a rig moving in a ScreenGui's ViewportFrame is left out with its ScreenGui)
		for motion in entries.motion.into_iter().filter(|motion| screen || !in_player_gui(&motion.target)) {
			self.dirty_since_draw = true;
			for key in &motion.keys {
				self.max_event_at = self.max_event_at.max(key.at);
			}
			match self.motion.get(&motion.target) {
				Some(&index) => {
					let kept = &mut self.playback.motion[index];
					kept.keys.extend(motion.keys);
					kept.physics_from = motion.physics_from;
					self.touched_motion.push(index);
				}
				None => {
					let index = self.playback.motion.len();
					self.motion.insert(motion.target.clone(), index);
					self.playback.motion.push(motion);
				}
			}
		}
		if let Some(frames) = self.playback.frames.as_mut() {
			frames.extend(entries.frames);
		}
		if !frame.camera.is_empty() {
			let keys: Vec<CameraKey> = serde_json::from_slice(frame.camera).context("a live frame's camera keys")?;
			for mut key in keys {
				key.hold_fov(self.camera.last().map_or_else(crate::render::camera::default_fov, |last| last.fov));
				self.playback.viewer.push(ViewerKey { at: key.at, cframe: key.cframe, fov: key.fov, aspect: self.aspect });
				self.camera.push(key);
			}
		}
		// (a playback that changes the Lighting or the Terrain's Clouds draws them from the recording's own, else r-object's default:
		// job::SceneCache::give_lighting without another place's; only check the actions added in this take)
		if !self.lit && self.playback.actions[actions_before..].iter().any(Playback::action_touches_lighting) {
			self.document.give_lighting(None);
			self.lit = true;
			self.grafts += 1;
			self.anew = true;
			self.dirty_since_draw = true;
		}
		Ok(())
	}

	/// Adds a typed streaming take directly into the live document and playback without `.rbxm` or JSON
	/// serialization/deserialization ([`super::typed_delta::TypedDeltaFrame`]).
	pub fn push_typed(&mut self, mut frame: super::typed_delta::TypedDeltaFrame) -> Result<()> {
		self.push_typed_reuse(&mut frame)
	}

	/// Like [`Live::push_typed`], borrowing `frame` mutably so callers can reuse `TypedDeltaFrame`
	/// vector capacities across frames with zero per-frame allocations.
	pub fn push_typed_reuse(&mut self, frame: &mut super::typed_delta::TypedDeltaFrame) -> Result<()> {
		let screen = self.screen;
		if !frame.instances.is_empty() || !frame.file_roots.is_empty() || !frame.refs.is_empty() {
			let (tops, refs) = self.records.apply_instances(&mut self.document, frame, screen)?;
			if !tops.is_empty() {
				self.grafted.extend(tops);
				self.grafts += 1;
				self.dirty_since_draw = true;
			}
			if !refs.is_empty() {
				self.file_refs.extend(refs);
				self.grafts += 1;
				self.dirty_since_draw = true;
			}
		}
		let actions_before = self.playback.actions.len();
		if !frame.actions.is_empty() {
			self.records.convert_actions(frame, screen, &mut self.playback.actions);
			for action in &self.playback.actions[actions_before..] {
				self.dirty_since_draw = true;
				self.max_event_at = self.max_event_at.max(action.at);
			}
		}
		for entry in &frame.motion {
			if !screen && self.records.referent(entry.record_id).is_none() {
				continue;
			}
			let physics_from = entry.physics_from.map(|v| v as f32);
			if let Some(index) = self.records.motion_index(entry.record_id) {
				self.dirty_since_draw = true;
				let kept = &mut self.playback.motion[index];
				let max_at = self.records.extend_motion_keys(frame, entry, &mut kept.keys);
				self.max_event_at = self.max_event_at.max(max_at);
				kept.physics_from = physics_from;
				self.touched_motion.push(index);
				continue;
			}
			let Some(path) = self.records.path(entry.record_id) else {
				continue;
			};
			if !screen && in_player_gui(path) {
				continue;
			}
			self.dirty_since_draw = true;
			let index = match self.motion.get(path) {
				Some(&index) => {
					let kept = &mut self.playback.motion[index];
					let max_at = self.records.extend_motion_keys(frame, entry, &mut kept.keys);
					self.max_event_at = self.max_event_at.max(max_at);
					kept.physics_from = physics_from;
					self.touched_motion.push(index);
					index
				}
				None => {
					let mut keys = Vec::with_capacity(entry.keys_len as usize);
					let max_at = self.records.extend_motion_keys(frame, entry, &mut keys);
					self.max_event_at = self.max_event_at.max(max_at);
					let index = self.playback.motion.len();
					let target = path.to_string();
					self.motion.insert(target.clone(), index);
					self.playback.motion.push(Motion { target, tagged: None, relative: false, keys, physics_from });
					index
				}
			};
			self.records.set_motion_index(entry.record_id, index);
		}
		if let Some(frames) = self.playback.frames.as_mut() {
			frames.extend(frame.frames.iter().map(|&t| t as f32));
		}
		if !frame.camera.is_empty() {
			for mut key in super::typed_delta::RecordTable::camera_keys(frame) {
				key.hold_fov(self.camera.last().map_or_else(crate::render::camera::default_fov, |last| last.fov));
				self.playback.viewer.push(ViewerKey { at: key.at, cframe: key.cframe, fov: key.fov, aspect: self.aspect });
				self.camera.push(key);
			}
		}
		if !self.lit && self.playback.actions[actions_before..].iter().any(Playback::action_touches_lighting) {
			self.document.give_lighting(None);
			self.lit = true;
			self.grafts += 1;
			self.anew = true;
			self.dirty_since_draw = true;
		}
		Ok(())
	}

	/// Whether drawing the latest frame would produce the exact same scene and camera as the last [`Live::frame`]:
	/// no new instances, references, actions, motion, camera change, future event, star twinkle step, local GUI files,
	/// or time-evolving effects (active emitters, live trails, scrolling beams). Used by live hosts (`r-interface` `play`) to
	/// skip redundant 3D draws on idle frames.
	pub fn is_still_since_draw(&self) -> bool {
		if self.mode != Mode::Kept || self.screen || self.drawn == 0 || self.dirty_since_draw || self.anew || !self.grafted.is_empty() || !self.file_refs.is_empty() {
			return false;
		}
		if !self.playback.tweens.is_empty() || self.playback.texture_streaming > 0.0 {
			return false;
		}
		let Some((state, applied, walk)) = self.kept.as_ref() else {
			return false;
		};
		let time = self.time();
		if !time.is_finite() || time < self.last_drawn_time || self.max_event_at > self.last_drawn_time {
			return false;
		}
		if camera_bits(&self.camera()) != self.last_drawn_camera {
			return false;
		}
		let scene = walk.scene();
		if scene.environment.twinkle_at(time) != scene.environment.twinkle_at(scene.time) {
			return false;
		}
		if !state.effects_still(applied, scene, scene.time, time) {
			return false;
		}
		if scene.guis.iter().any(|gui| {
			!gui.local_files.is_empty()
				|| gui.viewports.iter().any(|viewport| matches!(&viewport.kind, super::guis::ViewportKind::Framed(framed) if !framed.over_local_files.is_empty()))
		}) {
			return false;
		}
		true
	}

	/// The latest frame's moment, seconds after the recording's first.
	pub fn time(&self) -> f32 {
		self.playback.frames.as_ref().and_then(|frames| frames.last().copied()).unwrap_or(0.0)
	}

	/// The camera of the latest frame (the recording's camera track at its moment: `r-object video --camera-track`).
	pub fn camera(&self) -> CameraSpec {
		if self.camera.is_empty() {
			return CameraSpec::CFrame { components: crate::video::default_camera_cframe(), fov: crate::render::camera::default_fov(), near: None };
		}
		crate::video::track_camera(&self.camera, self.time(), self.playback.frames.as_deref()).0
	}

	/// The scene of the latest frame, as a clip of the written recording resolves it at that frame's moment.
	pub fn scene(&mut self) -> Result<Scene> {
		self.frame().cloned()
	}

	/// [`Live::scene`], kept by the live scene (drawn from where it is: a frame's scene changes where the takes changed
	/// it, and is not copied).
	pub fn frame(&mut self) -> Result<&Scene> {
		self.drawn += 1;
		match self.mode {
			Mode::Kept => {
				self.scene_kept(None)?;
			}
			Mode::Anew => {
				let scene = self.scene_anew(None)?;
				self.dirty_since_draw = false;
				self.last_drawn_camera = camera_bits(&self.camera());
				self.last_drawn_time = self.time();
				self.resolved_anew = Some(scene);
				return Ok(self.resolved_anew.as_ref().expect("resolved above"));
			}
			Mode::Check => {
				let mut kept_document = None;
				self.scene_kept(Some(&mut kept_document))?;
				let mut anew = self.scene_anew(kept_document.as_ref())?;
				if !self.screen {
					anew.guis.retain(|gui| !matches!(gui.kind, super::guis::GuiKind::Screen(_) | super::guis::GuiKind::Chrome(_)));
				}
				let kept = &self.kept.as_ref().expect("kept above").2;
				let (a, b) = (compared(kept.scene()), compared(&anew));
				if a != b {
					self.differed += 1;
				}
				// (the first few)
				if a != b && self.differed <= 3 {
					let at = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
					let from = at.saturating_sub(300);
					let around = |text: &str| text.get(from..(at + 300).min(text.len())).unwrap_or("").to_string();
					eprintln!(
						"live check: frame {} at {:.5}: the kept scene differs from the one resolved anew ({} of {} frames so far) at byte {at}:\n  kept: ...{}\n  anew: ...{}",
						self.drawn,
						self.time(),
						self.differed,
						self.drawn,
						around(&a),
						around(&b)
					);
				}
			}
		}
		self.dirty_since_draw = false;
		self.last_drawn_camera = camera_bits(&self.camera());
		self.last_drawn_time = self.time();
		Ok(self.kept.as_ref().expect("kept above").2.scene())
	}

	/// The ms the last frame's kept scene took to grow by its take, to apply it, to step the walk and to work out its
	/// history (as `R_OBJECT_PROFILE` prints them).
	pub fn frame_times(&self) -> [f64; 4] {
		self.times
	}

	/// The frames `R_OBJECT_LIVE_CHECK` found the kept scene different in (tests).
	#[cfg(test)]
	fn differed(&self) -> u64 {
		self.differed
	}

	/// The frames `R_OBJECT_LIVE_CHECK` found the kept document different in (tests).
	#[cfg(test)]
	fn documents_differed(&self) -> u64 {
		self.documents_differed
	}

	/// The frames whose kept resolution was made anew after the first (tests).
	#[cfg(test)]
	fn remade(&self) -> u64 {
		self.remade
	}

	/// Brings the kept scene to the latest frame: the kept resolution extended by the takes since the frame before, the
	/// document set where they changed it, the walk stepped again where that reaches. With `compare`, a copy of the
	/// document at the frame's state goes there.
	fn scene_kept(&mut self, compare: Option<&mut Option<Document>>) -> Result<()> {
		let time = self.time();
		static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
		let profile = *PROFILE.get_or_init(|| std::env::var_os("R_OBJECT_PROFILE").is_some());
		let started = std::time::Instant::now();
		let grafted = std::mem::take(&mut self.grafted);
		let file_refs = std::mem::take(&mut self.file_refs);
		let touched_motion = std::mem::take(&mut self.touched_motion);
		let mut changes = Changes::default();
		let (grown, reason) = match (self.kept.as_mut(), self.anew) {
			(Some((state, _, _)), false) => match state.grow(&self.playback, &self.document, &grafted, &file_refs, &touched_motion) {
				Ok(grown) => {
					let reason = grown.anew;
					(reason.is_none().then_some(grown), reason)
				}
				Err(error) => {
					self.kept = None;
					return Err(error);
				}
			},
			_ => (None, Some(if self.kept.is_none() { "first frame" } else { "the document changed" })),
		};
		let grown_at = started.elapsed();
		let applied_at;
		match grown {
			Some(grown) => {
				let (state, applied, walk) = self.kept.as_mut().expect("grown above");
				if let Err(error) = state.apply(&self.document, applied, &grown, &mut changes) {
					self.kept = None;
					return Err(error);
				}
				applied_at = started.elapsed();
				walk.update(applied, &changes);
			}
			None => {
				let scans = self.kept.take().map(|(state, _, _)| state.into_scans());
				self.remade += u64::from(scans.is_some());
				let mut applied = self.document.copy();
				let mut state = LiveState::new(&self.playback, &self.document, time, !self.screen, self.history_fast, &mut applied)?;
				if let Some(scans) = scans {
					state.resume(scans);
				}
				applied_at = started.elapsed();
				let walk = super::extract::kept::KeptWalk::new(&applied, !self.screen);
				self.kept = Some((state, applied, walk));
				self.anew = false;
			}
		}
		let extracted_at = started.elapsed();
		let (state, applied, walk) = self.kept.as_mut().expect("kept above");
		let history = state.resolved().apply_history_timed(applied, walk.scene_mut());
		let history_at = started.elapsed();
		self.emitters_drawn += walk.scene().particles.len() as u64;
		self.emitters_kept += history.emitters_kept;
		if let Some(compare) = compare {
			*compare = Some(applied.copy());
		}
		let ms = |duration: std::time::Duration| duration.as_secs_f64() * 1000.0;
		self.times = [ms(grown_at), ms(applied_at - grown_at), ms(extracted_at - applied_at), ms(history_at - extracted_at)];
		self.history_parts = [history.before_ms, history.particle_ms, history.after_ms];
		if profile {
			eprintln!(
				"profile: live kept {:.2} ms: grow {:.3}, apply {:.3}, extract {:.3}, history {:.3} [before {:.3}, particles {:.3} in {} steps, {} of {} emitters kept, after {:.3}] ({} actions, {} motion tracks; {} props, {} parents, {} came; {} stepped, {} moved in{}{})",
				ms(started.elapsed()),
				ms(grown_at),
				ms(applied_at - grown_at),
				ms(extracted_at - applied_at),
				ms(history_at - extracted_at),
				history.before_ms,
				history.particle_ms,
				history.particle_substeps,
				history.emitters_kept,
				walk.scene().particles.len(),
				history.after_ms,
				self.playback.actions.len(),
				self.playback.motion.len(),
				changes.props.len(),
				changes.parents.len(),
				changes.came.len(),
				walk.stepped,
				walk.moved,
				if reason.is_some() { ", anew: " } else { "" },
				reason.unwrap_or("")
			);
		}
		Ok(())
	}

	/// [`Live::scene`] resolved anew at the latest frame. With `compare`, the document's state at the frame is checked
	/// against it.
	fn scene_anew(&mut self, compare: Option<&Document>) -> Result<Scene> {
		let time = self.time();
		static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
		let profile = *PROFILE.get_or_init(|| std::env::var_os("R_OBJECT_PROFILE").is_some());
		let started = std::time::Instant::now();
		let Self { document, playback, scans, reuse, grafts, documents_differed, history_fast, .. } = self;
		let mut resolved = playback.resolve_at(document, time)?;
		resolved.for_live(*history_fast);
		let resolved_at = started.elapsed();
		if let Some(kept) = scans.take() {
			resolved.resume(kept);
		}
		// (made on the file's state, before the moment's: video.rs Builder::scene_checked)
		let touched = resolved.touched();
		if reuse.as_ref().is_none_or(|(kept, made_at, _)| *kept != touched || made_at != grafts) {
			let made = super::extract::RootReuse::new(document, &touched);
			*reuse = Some((touched, *grafts, made));
		}
		let reused_at = started.elapsed();
		let undo = resolved.apply_state(document)?;
		let applied_at = started.elapsed();
		if let Some(compare) = compare
			&& let Some(difference) = differs(document, compare)
		{
			*documents_differed += 1;
			eprintln!("live check: at {time:.5}: the kept document differs from the state resolved anew: {difference}");
		}
		// (checked, the whole walk: a RootReuse walks a stretch where the file has it, not where a parent action puts it)
		let mut scene = if compare.is_some() { super::extract::extract(document) } else { super::extract::extract_reusing(document, &mut reuse.as_mut().expect("made above").2, &undo) };
		let extracted_at = started.elapsed();
		resolved.apply_history(document, &mut scene);
		let history_at = started.elapsed();
		undo.restore(document);
		*scans = Some(resolved.into_scans());
		if profile {
			let ms = |duration: std::time::Duration| duration.as_secs_f64() * 1000.0;
			eprintln!(
				"profile: live scene {:.1} ms: resolve {:.1}, reuse {:.1}, state {:.1}, extract {:.1}, history {:.1}, restore {:.1} ({} actions, {} motion tracks, {} instances)",
				ms(started.elapsed()),
				ms(resolved_at),
				ms(reused_at - resolved_at),
				ms(applied_at - reused_at),
				ms(extracted_at - applied_at),
				ms(history_at - extracted_at),
				ms(started.elapsed() - history_at),
				playback.actions.len(),
				playback.motion.len(),
				document.dom.descendants().count()
			);
		}
		Ok(scene)
	}

	/// Forgets the recording's history before `cut` (seconds after its first frame; module docs): each motion's keys before
	/// its last one before `cut`, each property's states before its value then, the actions before `cut` that hold the latest
	/// of nothing they set (an Emit or a Clear, a value set again later). The scene and camera of every frame from `cut` on
	/// stay as they were. Each call does a slice of the work ([`FORGET_SWEEP`] calls sweep the motion and the properties, and
	/// forget actions once), so a host calls it every frame with `cut` a window behind its latest frame; a list is cut when
	/// what it would forget is at least half what it keeps. Nothing the kept resolution has not taken in is forgotten, and
	/// nothing under `R_OBJECT_LIVE=anew` or `R_OBJECT_LIVE_CHECK`, or while a playback it cannot extend (tweens, forced switches)
	/// resolves each frame anew from the whole recording.
	pub fn forget_before(&mut self, cut: f32) -> Forgot {
		let mut forgot = Forgot::default();
		if self.mode != Mode::Kept || !cut.is_finite() || cut <= 0.0 {
			return forgot;
		}
		let Some((state, _, _)) = self.kept.as_mut() else {
			return forgot;
		};
		if state.unsupported() {
			return forgot;
		}
		let motions = self.playback.motion.len();
		for _ in 0..motions.div_ceil(FORGET_SWEEP) {
			let index = self.forgetting.motion % motions;
			self.forgetting.motion = index + 1;
			let Some(taken) = state.keys_taken(index) else { continue };
			let keys = &mut self.playback.motion[index].keys;
			let taken = taken.min(keys.len());
			let floor = state.motion_floor(index, cut);
			let before = keys[..taken].partition_point(|key| key.at < floor - 1e-3);
			let count = before.saturating_sub(1);
			let cut_keys = count > 0 && count * 2 >= keys.len() - count && keys[..before].windows(2).all(|pair| pair[0].at <= pair[1].at);
			if cut_keys {
				keys.drain(..count);
				forgot.keys += count;
			}
			// (its tracks by their own keys: [`super::playback::LiveState::forget_motion`])
			forgot.track_keys += state.forget_motion(index, if cut_keys { count } else { 0 }, cut);
		}
		let channels = state.channel_count();
		for _ in 0..channels.div_ceil(FORGET_SWEEP) {
			let index = self.forgetting.channel % channels;
			self.forgetting.channel = index + 1;
			forgot.states += state.forget_channel(index, cut);
		}
		self.forgetting.calls += 1;
		if self.forgetting.calls.is_multiple_of(FORGET_SWEEP as u64) {
			forgot.actions = self.forget_actions(cut);
		}
		forgot
	}

	/// The actions before `cut` that hold the latest of nothing they set, forgotten ([`Live::forget_before`]). Returns how many.
	fn forget_actions(&mut self, cut: f32) -> usize {
		let Some((state, _, _)) = self.kept.as_mut() else {
			return 0;
		};
		let taken = state.actions_taken().min(self.playback.actions.len());
		let before = self.playback.actions[..taken].partition_point(|action| action.at < cut - 1e-3);
		if before == 0 {
			return 0;
		}
		// what each action sets, latest first: (what, its target, its class, the property)
		let mut latest: std::collections::HashSet<(u8, &str, Option<&str>, &str)> = std::collections::HashSet::new();
		let mut relative: std::collections::HashSet<(&str, Option<&str>, &str)> = std::collections::HashSet::new();
		for action in &self.playback.actions[..before] {
			for (property, value) in &action.set {
				// (a value relative to the one before: `{"add": ..}`, `{"initial": true}`; its property keeps every action)
				if value.as_object().is_some_and(|map| map.contains_key("add") || map.contains_key("initial")) {
					relative.insert((action.target.as_str(), action.class.as_deref(), property.as_str()));
				}
			}
		}
		let mut kept = vec![true; self.playback.actions.len()];
		let mut forgotten = 0;
		for (index, action) in self.playback.actions[..before].iter().enumerate().rev() {
			let (target, class) = (action.target.as_str(), action.class.as_deref());
			let mut holds = action.force;
			for property in action.set.keys() {
				holds |= relative.contains(&(target, class, property.as_str())) | latest.insert((0, target, class, property.as_str()));
			}
			if action.enabled.is_some() {
				holds |= latest.insert((1, target, class, ""));
			}
			if action.time_scale.is_some() {
				holds |= latest.insert((2, target, class, ""));
			}
			if action.parent.is_some() {
				holds |= latest.insert((3, target, class, ""));
			}
			if !holds {
				kept[index] = false;
				forgotten += 1;
			}
		}
		drop(latest);
		drop(relative);
		// (a few, against the actions kept: once their dropping would move as much as it frees)
		if forgotten * 2 < self.playback.actions.len() - forgotten {
			return 0;
		}
		let mut index = 0;
		self.playback.actions.retain(|_| {
			index += 1;
			kept[index - 1]
		});
		state.forgot_actions(&kept);
		forgotten
	}

	/// The recording so far: its document (the file's state) and its playback.
	pub fn recording(&self) -> (&Document, &Playback) {
		(&self.document, &self.playback)
	}
}

/// A scene as text to compare, its lineage in name order (a HashMap's own order differs from map to map).
pub(crate) fn compared(scene: &Scene) -> String {
	use std::fmt::Write;
	let lineage: std::collections::BTreeMap<_, _> = scene.lineage.iter().collect();
	// (a name tag tests its occluders as a set: guis.rs NameTag)
	let mut guis = scene.guis.clone();
	for gui in &mut guis {
		super::guis::kept_world_form(gui);
		if let super::guis::GuiKind::NameTag(tag) = &mut gui.kind {
			let mut occluders: Vec<String> = tag.occluders.iter().map(|occluder| format!("{occluder:?}")).collect();
			occluders.sort();
			tag.occluders = std::sync::Arc::new(Vec::new());
			gui.path.push_str(&format!(" occluders {occluders:?}"));
		}
	}
	// (a skeleton's bones as a set: a map's order is its own)
	let parts: Vec<_> = scene
		.parts
		.iter()
		.map(|part| {
			let bones = part.skeleton.as_ref().map(|skeleton| (skeleton.bones.iter().collect::<std::collections::BTreeMap<_, _>>(), skeleton.face));
			let mut part = Part::clone(part);
			part.skeleton = None;
			(part, bones)
		})
		.collect();
	let mut text = String::new();
	let _ = write!(text, "{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {lineage:?}", parts, scene.lights, scene.beams, scene.highlights, scene.kept_glass, scene.particles, scene.trails, guis, scene.skipped_guis, scene.environment, scene.materials, scene.warnings);
	let _ = write!(text, " {:?} {:?} {:?} {:?}", scene.live, scene.setting, scene.time, scene.play);
	text
}

/// Where two documents of the same referents differ: an instance's parent, children's order or a property; None when
/// they do not.
fn differs(a: &Document, b: &Document) -> Option<String> {
	for instance in a.dom.descendants() {
		let referent = instance.referent();
		let Some(other) = b.dom.get_by_ref(referent) else {
			return Some(format!("{} is not in the kept document", a.path_of(referent)));
		};
		if instance.parent() != other.parent() {
			return Some(format!("{}: parent {:?}, kept {:?}", a.path_of(referent), instance.parent(), other.parent()));
		}
		if instance.children() != other.children() {
			return Some(format!("{}: children {:?}, kept {:?}", a.path_of(referent), instance.children(), other.children()));
		}
		for (name, value) in &instance.properties {
			if other.properties.get(name) != Some(value) {
				return Some(format!("{}.{name}: {value:?}, kept {:?}", a.path_of(referent), other.properties.get(name)));
			}
		}
		for name in other.properties.keys() {
			if !instance.properties.contains_key(name) {
				return Some(format!("{}.{name}: none, kept {:?}", a.path_of(referent), other.properties.get(name)));
			}
		}
	}
	if a.roots != b.roots {
		return Some("the roots".into());
	}
	None
}

#[cfg(test)]
mod tests {
	use rbx_dom_weak::types::{CFrame, Matrix3, Vector3};
	use rbx_dom_weak::{InstanceBuilder, WeakDom};

	use super::{Live, LiveFrame};
	use crate::scene::{Playback, Scene, load};

	/// An rbxm of `roots` (built under a model's root, in order).
	fn model(roots: Vec<InstanceBuilder>) -> Vec<u8> {
		let mut dom = WeakDom::new(InstanceBuilder::new("DataModel"));
		let root = dom.root_ref();
		let refs: Vec<_> = roots.into_iter().map(|builder| dom.insert(root, builder)).collect();
		let mut bytes = Vec::new();
		rbx_binary::to_writer(&mut bytes, &dom, &refs).unwrap();
		bytes
	}

	fn mover() -> InstanceBuilder {
		let emitter = InstanceBuilder::new("ParticleEmitter").with_name("Sparks").with_property("Enabled", false).with_property("Rate", 30.0f32);
		InstanceBuilder::new("Part")
			.with_name("Mover")
			.with_property("Anchored", true)
			.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
			.with_property("CFrame", CFrame::new(Vector3::new(0.0, 5.0, 0.0), Matrix3::identity()))
			.with_child(InstanceBuilder::new("Attachment").with_name("Tip"))
			.with_child(emitter)
	}

	fn late() -> InstanceBuilder {
		InstanceBuilder::new("Part").with_name("Late").with_property("Anchored", true).with_property("Transparency", 1.0f32).with_property("CFrame", CFrame::new(Vector3::new(4.0, 2.0, 0.0), Matrix3::identity()))
	}

	/// The moment of frame `n` as a recording writes it.
	fn at(frame: u32) -> f64 {
		((frame as f64 / 60.0) * 1e5).round() / 1e5
	}

	/// What each take of the stream adds: (new roots, actions, motion), frame by frame.
	fn take(frame: u32) -> (Vec<InstanceBuilder>, Vec<serde_json::Value>, Vec<serde_json::Value>) {
		let t = at(frame);
		let mut roots = Vec::new();
		let mut actions = Vec::new();
		let mut motion = Vec::new();
		if frame == 0 {
			roots.push(mover());
		}
		if frame >= 1 {
			let x = frame as f64 * 0.5;
			motion.push(serde_json::json!({"keys": [{"at": t, "cframe": [x, 5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]}], "target": "Mover"}));
		}
		if frame == 3 {
			actions.push(serde_json::json!({"at": t, "class": "ParticleEmitter", "enabled": true, "target": "Mover.Sparks"}));
		}
		if frame == 5 {
			roots.push(late());
			actions.push(serde_json::json!({"at": t, "set": {"Transparency": 0.0}, "target": "Late"}));
		}
		(roots, actions, motion)
	}

	/// A scene as text without what differs between two loads of the same file (referents) or between runs (map order), and
	/// without where a chrome was read (its `Origin`, which compares equal to any other: a live scene's holds the frames so
	/// far, the written recording's all of them).
	fn text(mut scene: Scene) -> String {
		scene.lineage.clear();
		let text = format!("{scene:?}");
		let mut out = String::with_capacity(text.len());
		let mut rest = text.as_str();
		while let Some(found) = rest.find("Ref(Some(") {
			out.push_str(&rest[..found]);
			out.push_str("Ref(Some)");
			let after = &rest[found + "Ref(Some(".len()..];
			let end = after.find("))").map_or(after.len(), |end| end + 2);
			rest = &after[end..];
		}
		out.push_str(rest);
		while let Some(found) = out.find("origin: Origin(") {
			let open = found + "origin: Origin".len();
			let mut depth = 0;
			let close = out[open..]
				.char_indices()
				.find(|&(_, c)| {
					depth += match c {
						'(' | '[' | '{' => 1,
						')' | ']' | '}' => -1,
						_ => 0,
					};
					depth == 0
				})
				.map_or(out.len(), |(at, _)| open + at + 1);
			out.replace_range(found..close, "origin");
		}
		out
	}

	#[test]
	fn a_live_scene_without_the_screen_leaves_the_player_gui_out() {
		let mut live = Live::new().without_screen();
		let gui = InstanceBuilder::new("PlayerGui").with_name("PlayerGui").with_child(InstanceBuilder::new("ScreenGui").with_name("Hud"));
		let scene = model(vec![mover(), gui]);
		let parents = [String::new(), String::new()];
		let playback = serde_json::to_vec(&serde_json::json!({
			"actions": [{"at": 0.0, "set": {"Enabled": false}, "target": "PlayerGui.Hud"}, {"at": 0.0, "set": {"Transparency": 0.5}, "target": "Mover"}],
			"motion": [],
			"frames": [0.0]
		}))
		.unwrap();
		live.push(LiveFrame { scene: Some(&scene), parents: &parents, refs: &[], playback: &playback, camera: b"[]" }).unwrap();
		// a ScreenGui that comes later, under the PlayerGui already handed over
		let later = model(vec![InstanceBuilder::new("ScreenGui").with_name("Later")]);
		live.push(LiveFrame { scene: Some(&later), parents: &["PlayerGui".to_string()], refs: &[], playback: b"{\"frames\":[0.01667]}", camera: b"[]" }).unwrap();
		let (document, playback) = live.recording();
		assert!(document.dom.descendants().all(|instance| instance.class != "PlayerGui" && instance.class != "ScreenGui"));
		assert_eq!(playback.actions.len(), 1);
		assert_eq!(playback.actions[0].target, "Mover");
		assert!(live.scene().is_ok());
	}

	/// A rig moving in a ViewportFrame of a ScreenGui: its motion is left out with the PlayerGui it moves in, as its
	/// actions are (a track kept would move an instance the scene does not hold).
	#[test]
	fn a_live_scene_without_the_screen_leaves_a_rig_moving_in_the_player_gui_out() {
		let mut live = Live::new().without_screen();
		let rig = InstanceBuilder::new("Model").with_name("Rig").with_child(InstanceBuilder::new("Part").with_name("Torso").with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity())));
		let world_model = InstanceBuilder::new("WorldModel").with_name("WorldModel").with_child(rig);
		let viewport = InstanceBuilder::new("ViewportFrame").with_name("ViewportFrame").with_child(world_model);
		let gui = InstanceBuilder::new("PlayerGui").with_name("PlayerGui").with_child(InstanceBuilder::new("ScreenGui").with_name("Rewards").with_child(viewport));
		let scene = model(vec![mover(), gui]);
		let parents = [String::new(), String::new()];
		let key = |x: f64| serde_json::json!([x, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
		let playback = serde_json::to_vec(&serde_json::json!({
			"motion": [{"keys": [{"at": 0.0, "cframe": key(0.0)}], "target": "PlayerGui.Rewards.ViewportFrame.WorldModel.Rig.Torso"}, {"keys": [{"at": 0.0, "cframe": key(1.0)}], "target": "Mover"}],
			"frames": [0.0]
		}))
		.unwrap();
		live.push(LiveFrame { scene: Some(&scene), parents: &parents, refs: &[], playback: &playback, camera: b"[]" }).unwrap();
		let more = serde_json::to_vec(&serde_json::json!({"motion": [{"keys": [{"at": 0.01667, "cframe": key(2.0)}], "target": "PlayerGui.Rewards.ViewportFrame.WorldModel.Rig.Torso"}], "frames": [0.01667]})).unwrap();
		live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &more, camera: b"[]" }).unwrap();
		let (_, playback) = live.recording();
		assert_eq!(playback.motion.len(), 1);
		assert_eq!(playback.motion[0].target, "Mover");
		assert!(live.scene().is_ok());
	}

	#[test]
	fn a_live_scene_is_the_written_recording_at_each_frame() {
		const FRAMES: u32 = 40;
		let mut live = Live::new();
		let (mut all_actions, mut keys) = (Vec::new(), Vec::new());
		for frame in 0..FRAMES {
			let (roots, actions, motion) = take(frame);
			let scene = (!roots.is_empty()).then(|| model(roots));
			let parents: Vec<String> = scene.iter().map(|_| String::new()).collect();
			let playback = serde_json::to_vec(&serde_json::json!({"actions": actions, "motion": motion, "frames": [at(frame)]})).unwrap();
			all_actions.extend(actions);
			keys.extend(motion.iter().flat_map(|entry| entry["keys"].as_array().unwrap().clone()));
			live.push(LiveFrame { scene: scene.as_deref(), parents: &parents, refs: &[], playback: &playback, camera: b"[]" }).unwrap();
			let drawn = live.scene().unwrap();
			// the written recording: every instance in one file, the playback whole, resolved at this frame
			let mut document = load::read_bytes(&model(vec![mover(), late()])).unwrap();
			document.play = true;
			let written = serde_json::json!({"actions": all_actions, "motion": [{"keys": keys, "target": "Mover"}], "frames": (0..FRAMES).map(at).collect::<Vec<_>>(), "play": true});
			let playback: Playback = serde_json::from_value(written).unwrap();
			// (the written file holds the late part from the start, hidden: a live scene before it came draws it nowhere either)
			let time = at(frame) as f32;
			let resolved = playback.resolve_at(&document, time).unwrap();
			let undo = resolved.apply_state(&mut document).unwrap();
			let mut whole = crate::scene::extract::extract(&document);
			resolved.apply_history(&document, &mut whole);
			undo.restore(&mut document);
			if frame >= 5 {
				assert_eq!(text(drawn), text(whole), "frame {frame}");
			} else {
				// (before it came, the written file's late part is a hidden part the live scene does not have)
				let mut whole = whole;
				whole.parts.retain(|part| part.transparency < 1.0);
				let mut drawn = drawn;
				drawn.parts.retain(|part| part.transparency < 1.0);
				assert_eq!(text(drawn), text(whole), "frame {frame}");
			}
		}
	}

	/// A small random stream, the same for a seed: a rig walking and holding still, a trail and an emitter on it, effects
	/// switched under a model that new parts keep coming into, a model parented out of the world and back and into a
	/// folder, parts parented into a folder in another order than they first moved, beams given their attachments later
	/// by reference, Explosions, two frames in a take at times.
	struct Stream {
		seed: u64,
		frame: u32,
		parts: u32,
		beams: u32,
	}

	/// A take: new roots (with their parents' paths), references, playback entries, camera keys
	type Take = (Vec<(InstanceBuilder, String)>, Vec<(String, String, String)>, serde_json::Value, serde_json::Value);

	impl Stream {
		fn next(&mut self) -> u64 {
			self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
			self.seed >> 33
		}

		fn chance(&mut self, percent: u64) -> bool {
			self.next() % 100 < percent
		}

		fn world() -> InstanceBuilder {
			let body = InstanceBuilder::new("Part")
				.with_name("Body")
				.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
				.with_property("CFrame", CFrame::new(Vector3::new(0.0, 3.0, 0.0), Matrix3::identity()))
				.with_child(InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", CFrame::new(Vector3::new(0.0, 1.0, 0.0), Matrix3::identity())))
				.with_child(InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", CFrame::new(Vector3::new(0.0, -1.0, 0.0), Matrix3::identity())))
				.with_child(InstanceBuilder::new("ParticleEmitter").with_name("Sparks").with_property("Enabled", false).with_property("Rate", 40.0f32))
				.with_child(InstanceBuilder::new("PointLight").with_name("Lamp").with_property("Enabled", false));
			let rig = InstanceBuilder::new("Model").with_name("Rig").with_child(body);
			let core = InstanceBuilder::new("Part")
				.with_name("Core")
				.with_property("CFrame", CFrame::new(Vector3::new(6.0, 2.0, 0.0), Matrix3::identity()))
				.with_child(InstanceBuilder::new("ParticleEmitter").with_name("Glow").with_property("Rate", 15.0f32))
				.with_child(InstanceBuilder::new("Fire").with_name("Flame").with_property("Enabled", false));
			let fx = InstanceBuilder::new("Model").with_name("Fx").with_child(core);
			let pad = InstanceBuilder::new("Part").with_name("Pad").with_property("Size", Vector3::new(8.0, 1.0, 8.0)).with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity()));
			let crates = (0..3).map(|index| InstanceBuilder::new("Part").with_name(format!("Crate{index}")).with_property("CFrame", CFrame::new(Vector3::new(-4.0 - index as f32 * 2.0, 1.0, 3.0), Matrix3::identity())));
			InstanceBuilder::new("Folder").with_name("World").with_child(rig).with_child(fx).with_child(pad).with_children(crates).with_child(InstanceBuilder::new("Folder").with_name("Store"))
		}

		/// The next take: new roots (with their parents' paths), references, playback entries, camera keys.
		fn take(&mut self) -> Take {
			let mut roots = Vec::new();
			let mut refs = Vec::new();
			let mut actions = Vec::new();
			let mut motion = Vec::new();
			let mut frames = Vec::new();
			let mut camera = Vec::new();
			if self.frame == 0 {
				roots.push((Self::world(), String::new()));
			}
			let count = if self.frame > 0 && self.chance(20) { 2 } else { 1 };
			for _ in 0..count {
				let frame = self.frame;
				self.frame += 1;
				let t = at(frame);
				frames.push(t);
				let x = (frame as f64 * 0.3).sin() * 4.0;
				camera.push(serde_json::json!({"at": t, "cframe": [x, 6.0, 14.0, 1.0, 0.0, 0.0, 0.0, 0.94, 0.33, 0.0, -0.33, 0.94], "fov": 70.0}));
				// the rig walks, or holds still (no key) for a while
				if frame == 0 || self.chance(70) {
					let y = 3.0 + (frame % 7) as f64 * 0.1;
					motion.push(serde_json::json!({"keys": [{"at": t, "cframe": [x, y, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]}], "target": "World.Rig.Body"}));
				}
				if self.chance(30) {
					actions.push(serde_json::json!({"at": t, "set": {"Transparency": (self.next() % 10) as f64 / 10.0}, "target": "World.Pad"}));
				}
				if self.chance(15) {
					actions.push(serde_json::json!({"at": t, "enabled": self.chance(50), "target": "World.Fx"}));
				}
				if self.chance(15) {
					actions.push(serde_json::json!({"at": t, "class": "ParticleEmitter", "enabled": self.chance(60), "target": "World.Rig.Body.Sparks"}));
				}
				if self.chance(10) {
					actions.push(serde_json::json!({"at": t, "emit": 1 + self.next() % 5, "target": "World.Rig.Body.Sparks"}));
				}
				if self.chance(8) {
					actions.push(serde_json::json!({"at": t, "set": {"Enabled": self.chance(50)}, "target": "World.Rig.Body.Lamp"}));
				}
				if self.chance(6) {
					let to = ["", "World", "World.Store"][(self.next() % 3) as usize];
					actions.push(serde_json::json!({"at": t, "parent": to, "target": "World.Fx"}));
				}
				if self.chance(6) {
					let index = self.next() % 3;
					let to = ["World.Store", "World", ""][(self.next() % 3) as usize];
					actions.push(serde_json::json!({"at": t, "parent": to, "target": format!("World.Crate{index}")}));
				}
				if self.chance(10) {
					// a new part with its emitter under the switched model, after its switches
					let name = format!("P{}", self.parts);
					self.parts += 1;
					let part = InstanceBuilder::new("Part")
						.with_name(name.clone())
						.with_property("CFrame", CFrame::new(Vector3::new(6.0, 4.0 + self.parts as f32, 0.0), Matrix3::identity()))
						.with_child(InstanceBuilder::new("ParticleEmitter").with_name("Puff").with_property("Rate", 8.0f32));
					roots.push((part, "World.Fx".into()));
					if self.chance(50) {
						actions.push(serde_json::json!({"at": t, "set": {"Color": [0.2, 0.4, 0.9]}, "target": format!("World.Fx.{name}")}));
					}
				}
				if self.chance(5) {
					let name = format!("Boom{}", self.parts);
					self.parts += 1;
					roots.push((InstanceBuilder::new("Explosion").with_name(name), "World".into()));
				}
				if self.chance(6) {
					// a model with an emitter that appears now: the recorder hides it from the start (out of the world at 0)
					// and shows it at its frame, in one take
					let name = format!("Prop{}", self.parts);
					self.parts += 1;
					let base = InstanceBuilder::new("Part")
						.with_name("Base")
						.with_property("CFrame", CFrame::new(Vector3::new(-6.0, 1.0 + self.parts as f32, -3.0), Matrix3::identity()))
						.with_child(InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 12.0f32));
					roots.push((InstanceBuilder::new("Model").with_name(name.clone()).with_child(base), "World".into()));
					actions.push(serde_json::json!({"at": 0.0, "parent": "", "target": format!("World.{name}")}));
					actions.push(serde_json::json!({"at": t, "parent": "World", "target": format!("World.{name}")}));
				}
				if self.chance(6) {
					let name = format!("Beam{}", self.beams);
					self.beams += 1;
					roots.push((InstanceBuilder::new("Beam").with_name(name.clone()).with_property("Width0", 0.5f32).with_property("Width1", 0.5f32), "World.Rig.Body".into()));
					refs.push((format!("World.Rig.Body.{name}"), "Attachment0".into(), "World.Rig.Body.A0".into()));
					refs.push((format!("World.Rig.Body.{name}"), "Attachment1".into(), "World.Fx.Core".into()));
				}
			}
			// (the recorder hands over a take's actions record by record, not in time order)
			if actions.len() > 1 && self.chance(50) {
				actions.reverse();
			}
			let playback = serde_json::json!({"actions": actions, "motion": motion, "frames": frames});
			(roots, refs, playback, serde_json::Value::Array(camera))
		}
	}

	/// What a recorder hides from the start as it appears later (parented out of the world at 0 and back at its frame, in
	/// the take it came in) extends the kept resolution, after other actions and parentings, and draws what resolving anew
	/// draws.
	#[test]
	fn what_came_hidden_from_the_start_extends_the_kept_resolution() {
		let mut live = Live::new().with_mode(super::Mode::Check);
		let mut frame = 0;
		for index in 0..12 {
			let t = at(frame);
			let mut roots = Vec::new();
			let mut actions = vec![
				serde_json::json!({"at": t, "set": {"Transparency": (index % 3) as f64 / 4.0}, "target": "World.Pad"}),
				serde_json::json!({"at": t, "parent": (["World.Store", "World"][index % 2]), "target": "World.Crate1"}),
			];
			if index == 0 {
				roots.push((Stream::world(), String::new()));
			} else if index % 3 == 0 {
				let name = format!("Prop{index}");
				let base = InstanceBuilder::new("Part")
					.with_name("Base")
					.with_property("CFrame", CFrame::new(Vector3::new(-6.0, 1.0, -3.0), Matrix3::identity()))
					.with_child(InstanceBuilder::new("ParticleEmitter").with_name("Dust").with_property("Rate", 12.0f32));
				roots.push((InstanceBuilder::new("Model").with_name(name.clone()).with_child(base), "World".into()));
				actions.push(serde_json::json!({"at": 0.0, "parent": "", "target": format!("World.{name}")}));
				actions.push(serde_json::json!({"at": t, "parent": "World", "target": format!("World.{name}")}));
			}
			frame += 1;
			let parents: Vec<String> = roots.iter().map(|(_, parent)| parent.clone()).collect();
			let scene = (!roots.is_empty()).then(|| model(roots.into_iter().map(|(root, _)| root).collect()));
			let playback = serde_json::to_vec(&serde_json::json!({"actions": actions, "frames": [t]})).unwrap();
			live.push(LiveFrame { scene: scene.as_deref(), parents: &parents, refs: &[], playback: &playback, camera: b"[]" }).unwrap();
			live.scene().unwrap();
		}
		assert_eq!((live.differed(), live.documents_differed(), live.remade()), (0, 0, 0));
		// (an earlier action on what was there before is still made anew)
		let t = at(frame);
		let actions = serde_json::json!([{"at": 0.0, "parent": "", "target": "World.Crate2"}]);
		let playback = serde_json::to_vec(&serde_json::json!({"actions": actions, "frames": [t]})).unwrap();
		live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &playback, camera: b"[]" }).unwrap();
		live.scene().unwrap();
		assert_eq!((live.differed(), live.documents_differed(), live.remade()), (0, 0, 1));
	}

	#[test]
	fn live_is_still_since_draw_tracks_camera_actions_and_effects() {
		let mut live = Live::new().without_screen();
		assert!(!live.is_still_since_draw(), "not still before the first draw");
		let cam = |x: f64, at: f64| serde_json::to_vec(&serde_json::json!([{"at": at, "cframe": [x, 5.0, 12.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "fov": 70.0}])).unwrap();
		let scene_bytes = model(vec![mover()]);
		let pb0 = serde_json::to_vec(&serde_json::json!({"frames": [0.0]})).unwrap();
		live.push(LiveFrame { scene: Some(&scene_bytes), parents: &[String::new()], refs: &[], playback: &pb0, camera: &cam(0.0, 0.0) }).unwrap();
		assert!(!live.is_still_since_draw());
		live.frame().unwrap();
		assert!(live.is_still_since_draw(), "still right after drawing a static scene");

		// Advancing frame with identical camera and no world deltas stays still.
		let pb1 = serde_json::to_vec(&serde_json::json!({"frames": [at(1)]})).unwrap();
		live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb1, camera: &cam(0.0, at(1)) }).unwrap();
		assert!(live.is_still_since_draw(), "identical camera key and empty delta stays still");

		// PlayerGui-only actions are filtered out by `without_screen`, so the 3D world remains still.
		let pb_gui = serde_json::to_vec(&serde_json::json!({"actions": [{"at": at(2), "set": {"Visible": false}, "target": "PlayerGui.Hud"}], "frames": [at(2)]})).unwrap();
		live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb_gui, camera: &cam(0.0, at(2)) }).unwrap();
		assert!(live.is_still_since_draw(), "PlayerGui-only action does not dirty the 3D world");

		// Moving the camera breaks stillness until redrawn.
		let pb3 = serde_json::to_vec(&serde_json::json!({"frames": [at(3)]})).unwrap();
		live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb3, camera: &cam(1.0, at(3)) }).unwrap();
		assert!(!live.is_still_since_draw(), "camera move breaks stillness");
		live.frame().unwrap();
		assert!(live.is_still_since_draw(), "still again after redrawing");

		// Enabling a particle emitter via timeline action breaks stillness on subsequent frames even with empty takes.
		let pb4 = serde_json::to_vec(&serde_json::json!({"actions": [{"at": at(4), "class": "ParticleEmitter", "enabled": true, "target": "Mover.Sparks"}], "frames": [at(4)]})).unwrap();
		live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb4, camera: &cam(1.0, at(4)) }).unwrap();
		assert!(!live.is_still_since_draw());
		live.frame().unwrap();
		let pb5 = serde_json::to_vec(&serde_json::json!({"frames": [at(5)]})).unwrap();
		live.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb5, camera: &cam(1.0, at(5)) }).unwrap();
		assert!(!live.is_still_since_draw(), "active ParticleEmitter is never still when time advances");
	}

	#[test]
	fn a_kept_live_scene_is_the_scene_resolved_anew_at_each_frame() {
		for seed in [1u64, 7, 42, 1234] {
			let mut live = Live::new().with_mode(super::Mode::Check);
			let mut stream = Stream { seed, frame: 0, parts: 0, beams: 0 };
			while stream.frame < 150 {
				let (roots, refs, playback, camera) = stream.take();
				let parents: Vec<String> = roots.iter().map(|(_, parent)| parent.clone()).collect();
				let scene = (!roots.is_empty()).then(|| model(roots.into_iter().map(|(root, _)| root).collect()));
				let playback = serde_json::to_vec(&playback).unwrap();
				let camera = serde_json::to_vec(&camera).unwrap();
				live.push(LiveFrame { scene: scene.as_deref(), parents: &parents, refs: &refs, playback: &playback, camera: &camera }).unwrap();
				live.scene().unwrap();
			}
			assert_eq!((live.differed(), live.documents_differed()), (0, 0), "seed {seed}");
		}
	}

	/// A long session of moving emitters ([`fast_live_history_draws_what_the_forms_before_draw_across_moving_emitters_bursts_and_long_sessions`]): a
	/// part's and an attachment's on a rig that walks round and turns (and holds still a while), a still one's, a burst-only
	/// one's; bursts, Rate switched off and on, Clears, lifetimes short enough that births die all along, and a camera that
	/// cuts away from them and back.
	struct Session {
		seed: u64,
		frame: u32,
		away: bool,
		smoke_out: bool,
	}

	impl Session {
		fn next(&mut self) -> u64 {
			self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
			self.seed >> 33
		}

		fn chance(&mut self, percent: u64) -> bool {
			self.next() % 100 < percent
		}

		fn world() -> InstanceBuilder {
			let emitter = |name: &str, rate: f32, life: (f32, f32)| {
				InstanceBuilder::new("ParticleEmitter").with_name(name).with_property("Rate", rate).with_property("Lifetime", rbx_dom_weak::types::NumberRange::new(life.0, life.1)).with_property("Speed", rbx_dom_weak::types::NumberRange::new(2.0, 4.0))
			};
			let body = InstanceBuilder::new("Part")
				.with_name("Body")
				.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
				.with_property("CFrame", CFrame::new(Vector3::new(0.0, 3.0, 4.0), Matrix3::identity()))
				.with_child(InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", CFrame::new(Vector3::new(0.5, 1.0, 0.0), Matrix3::identity())).with_child(emitter("Wisp", 30.0, (0.4, 0.8))))
				.with_child(emitter("Sparks", 25.0, (0.5, 1.0)));
			let post = InstanceBuilder::new("Part").with_name("Post").with_property("CFrame", CFrame::new(Vector3::new(5.0, 2.0, 0.0), Matrix3::identity())).with_child(emitter("Smoke", 12.0, (1.0, 2.0)));
			let ground = InstanceBuilder::new("Part").with_name("Ground").with_property("CFrame", CFrame::new(Vector3::new(-5.0, 1.0, 0.0), Matrix3::identity())).with_child(emitter("Dust", 0.0, (0.3, 0.6)));
			InstanceBuilder::new("Folder").with_name("World").with_child(InstanceBuilder::new("Model").with_name("Rig").with_child(body)).with_child(post).with_child(ground)
		}

		fn take(&mut self) -> Take {
			let mut actions = Vec::new();
			let mut motion = Vec::new();
			let roots = if self.frame == 0 { vec![(Self::world(), String::new())] } else { Vec::new() };
			let frame = self.frame;
			self.frame += 1;
			let t = at(frame);
			// the camera looks at the emitters, or cuts away from them for a while
			if self.chance(3) {
				self.away = !self.away;
			}
			let x = if self.away { 400.0 } else { (frame as f64 * 0.02).sin() * 2.0 };
			let camera = serde_json::json!([{"at": t, "cframe": [x, 6.0, 16.0, 1.0, 0.0, 0.0, 0.0, 0.94, 0.33, 0.0, -0.33, 0.94], "fov": 70.0}]);
			// the rig walks round, turning, or holds still (no key) for a while
			if frame == 0 || self.chance(80) {
				let angle = frame as f64 * 0.05;
				let (sin, cos) = angle.sin_cos();
				motion.push(serde_json::json!({"keys": [{"at": t, "cframe": [4.0 * sin, 3.0, 4.0 * cos, cos, 0.0, sin, 0.0, 1.0, 0.0, -sin, 0.0, cos]}], "target": "World.Rig.Body"}));
			}
			if self.chance(6) {
				actions.push(serde_json::json!({"at": t, "emit": 1 + self.next() % 6, "target": "World.Rig.Body.Sparks"}));
			}
			if self.chance(8) {
				actions.push(serde_json::json!({"at": t, "emit": 1 + self.next() % 6, "target": "World.Ground.Dust"}));
			}
			if self.chance(4) {
				actions.push(serde_json::json!({"at": t, "enabled": self.chance(50), "target": "World.Rig.Body.Sparks"}));
			}
			if self.chance(4) {
				actions.push(serde_json::json!({"at": t, "enabled": self.chance(60), "target": "World.Rig.Body.Tip.Wisp"}));
			}
			if self.chance(2) {
				actions.push(serde_json::json!({"at": t, "clear": true, "target": "World.Post.Smoke"}));
			}
			// Smoke leaves the world and comes back: it goes on from the scans it left
			if self.chance(3) {
				self.smoke_out = !self.smoke_out;
				actions.push(serde_json::json!({"at": t, "parent": if self.smoke_out { "" } else { "World.Post" }, "target": "World.Post.Smoke"}));
			}
			if self.chance(2) {
				actions.push(serde_json::json!({"at": t, "clear": true, "target": "World.Rig.Body.Sparks"}));
			}
			let playback = serde_json::json!({"actions": actions, "motion": motion, "frames": [t]});
			(roots, Vec::new(), playback, camera)
		}
	}

	#[test]
	fn fast_live_history_draws_what_the_forms_before_draw_across_moving_emitters_bursts_and_long_sessions() {
		for seed in [3u64, 11] {
			// a live scene with the fast forms against one with the forms before (`R_OBJECT_LIVE_HISTORY_FAST=0`, what a live scene
			// drew before them), each frame: the whole scene (`compared`) and its history bit for bit
			let mut fast = Live::new().with_mode(super::Mode::Kept).with_history_fast(true);
			let mut before = Live::new().with_mode(super::Mode::Kept).with_history_fast(false);
			let mut session = Session { seed, frame: 0, away: false, smoke_out: false };
			while session.frame < 500 {
				let (roots, refs, playback, camera) = session.take();
				let parents: Vec<String> = roots.iter().map(|(_, parent)| parent.clone()).collect();
				let scene = (!roots.is_empty()).then(|| model(roots.into_iter().map(|(root, _)| root).collect()));
				let playback = serde_json::to_vec(&playback).unwrap();
				let camera = serde_json::to_vec(&camera).unwrap();
				for live in [&mut fast, &mut before] {
					live.push(LiveFrame { scene: scene.as_deref(), parents: &parents, refs: &refs, playback: &playback, camera: &camera }).unwrap();
				}
				let drawn = fast.frame().unwrap();
				let births: usize = drawn.particles.iter().map(|emitter| emitter.births.as_ref().map_or(0, |births| births.len())).sum();
				let drawn_before = before.frame().unwrap();
				if history_hash(drawn) != history_hash(drawn_before) {
					panic!("seed {seed}: frame {} ({births} births): {}", session.frame, history_difference(drawn, drawn_before));
				}
				let (a, b) = (without_referents(&super::compared(drawn)), without_referents(&super::compared(drawn_before)));
				if a != b {
					let at = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
					let near = |text: &str| String::from_utf8_lossy(&text.as_bytes()[at.saturating_sub(200)..(at + 200).min(text.len())]).into_owned();
					panic!("seed {seed}: frame {}: the scenes differ at byte {at}: {} / {}", session.frame, near(&a), near(&b));
				}
			}
			// (the still emitters went on from the frame before, not worked out again but for the clears, switches and
			// bursts; the two on the moving rig are worked out again each frame, as the forms before work out every one)
			assert!(fast.emitters_kept * 10 >= fast.emitters_drawn * 3, "seed {seed}: {} of {} emitters went on", fast.emitters_kept, fast.emitters_drawn);
			assert_eq!(before.emitters_kept, 0, "seed {seed}");
		}
	}

	/// A live scene that forgets its history behind a window draws every frame as one that keeps it all (the whole scene and
	/// its history bit for bit: moving emitters, bursts, switches, clears, an emitter leaving the world and coming back, a
	/// part's Transparency set every frame and its Color now and then), and holds at most half again the window's keys,
	/// states and actions, while the other's grow with the frames.
	#[test]
	fn a_live_scene_forgetting_behind_a_window_draws_every_frame_as_before() {
		// (cut at the latest frame: every list keeps only what the frame reads, a track back to its emitters' oldest live
		// birth)
		const WINDOW: f32 = 0.0;
		let window_frames = (WINDOW * 60.0) as usize;
		for seed in [5u64, 17] {
			let mut forgetting = Live::new().with_mode(super::Mode::Kept).with_history_fast(true);
			let mut keeping = Live::new().with_mode(super::Mode::Kept).with_history_fast(true);
			let mut session = Session { seed, frame: 0, away: false, smoke_out: false };
			let mut forgot = super::Forgot::default();
			while session.frame < 1200 {
				let frame = session.frame;
				let (roots, refs, mut playback, camera) = session.take();
				let t = at(frame);
				let actions = playback["actions"].as_array_mut().unwrap();
				actions.push(serde_json::json!({"at": t, "set": {"Transparency": (frame % 7) as f64 * 0.1}, "target": "World.Post"}));
				if frame.is_multiple_of(10) {
					actions.push(serde_json::json!({"at": t, "set": {"Color": [(frame % 3) as f64 * 0.3, 0.5, 0.2]}, "target": "World.Ground"}));
				}
				let parents: Vec<String> = roots.iter().map(|(_, parent)| parent.clone()).collect();
				let scene = (!roots.is_empty()).then(|| model(roots.into_iter().map(|(root, _)| root).collect()));
				let playback = serde_json::to_vec(&playback).unwrap();
				let camera = serde_json::to_vec(&camera).unwrap();
				for live in [&mut forgetting, &mut keeping] {
					live.push(LiveFrame { scene: scene.as_deref(), parents: &parents, refs: &refs, playback: &playback, camera: &camera }).unwrap();
				}
				let time = forgetting.time();
				let gone = forgetting.forget_before(time - WINDOW);
				forgot = super::Forgot { keys: forgot.keys + gone.keys, track_keys: forgot.track_keys + gone.track_keys, states: forgot.states + gone.states, actions: forgot.actions + gone.actions };
				let drawn = forgetting.frame().unwrap();
				let drawn_kept = keeping.frame().unwrap();
				if history_hash(drawn) != history_hash(drawn_kept) {
					panic!("seed {seed}: frame {frame}: {}", history_difference(drawn, drawn_kept));
				}
				let (a, b) = (without_referents(&super::compared(drawn)), without_referents(&super::compared(drawn_kept)));
				if a != b {
					let at = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
					let near = |text: &str| String::from_utf8_lossy(&text.as_bytes()[at.saturating_sub(200)..(at + 200).min(text.len())]).into_owned();
					panic!("seed {seed}: frame {frame}: the scenes differ at byte {at}: {} / {}", near(&a), near(&b));
				}
			}
			assert!(forgot.keys > 0 && forgot.track_keys > 0 && forgot.states > 0 && forgot.actions > 0, "seed {seed}: {forgot:?}");
			let keys = |live: &Live| live.playback.motion.iter().map(|motion| motion.keys.len()).sum::<usize>();
			let held = |live: &Live| live.kept.as_ref().unwrap().0.held();
			let _ = window_frames;
			// (what the live births read back to, half again: the rig's emitters' particles live up to 2 s, longer while the
			// camera looks away)
			assert!(keys(&forgetting) * 3 <= keys(&keeping), "seed {seed}: {} of {} motion keys held", keys(&forgetting), keys(&keeping));
			assert!(held(&forgetting)[0] * 3 <= held(&keeping)[0], "seed {seed}: {:?} / {:?}", held(&forgetting), held(&keeping));
			assert!(held(&forgetting)[1] * 3 <= held(&keeping)[1], "seed {seed}: {:?} / {:?}", held(&forgetting), held(&keeping));
			// (actions: forgotten once a sweep)
			let actions = forgetting.playback.actions.len();
			assert!(actions * 2 <= keeping.playback.actions.len(), "seed {seed}: {actions} actions held");
			assert!(keys(&keeping) >= 800 && keeping.playback.actions.len() >= 1200, "seed {seed}: the other keeps every key and action");
		}
	}

	/// Where two frames' histories first differ ([`history_hash`]), kept / anew.
	fn history_difference(a: &Scene, b: &Scene) -> String {
		if a.time.to_bits() != b.time.to_bits() {
			return format!("time {} / {}", a.time, b.time);
		}
		for (x, y) in a.particles.iter().zip(&b.particles) {
			let path = &x.path;
			if x.path != y.path || x.cframe != y.cframe || x.transparency != y.transparency {
				return format!("{path}: emitter {:?} / {:?}", (&x.path, x.cframe, &x.transparency), (&y.path, y.cframe, &y.transparency));
			}
			let (p, q) = (x.births.as_deref(), y.births.as_deref());
			if p.map(|births| births.len()) != q.map(|births| births.len()) {
				let streams = |emitter: &crate::scene::particles::ParticleEmitter| emitter.births.as_deref().map(|births| births.iter().map(|birth| (birth.stream, emitter.age(birth))).collect::<Vec<_>>());
				return format!("{path}: births {:?} / {:?}", streams(x), streams(y));
			}
			for (index, (u, v)) in p.into_iter().flatten().zip(q.into_iter().flatten()).enumerate() {
				if format!("{u:?}") != format!("{v:?}") {
					return format!("{path}: birth {index}: {u:?} / {v:?}");
				}
			}
		}
		if a.particles.len() != b.particles.len() {
			return format!("{} / {} emitters", a.particles.len(), b.particles.len());
		}
		for (x, y) in a.trails.iter().zip(&b.trails) {
			if format!("{x:?}") != format!("{y:?}") {
				return format!("trail {}: {:?} / {:?}", x.path, (x.time, x.dropped_length, &x.points), (y.time, y.dropped_length, &y.points));
			}
		}
		for (x, y) in a.beams.iter().zip(&b.beams) {
			if x.texture_offset.to_bits() != y.texture_offset.to_bits() {
				return format!("beam {}: offset {} / {}", x.path, x.texture_offset, y.texture_offset);
			}
		}
		"no difference found".into()
	}

	/// A scene's [`super::compared`] text with each referent put as the order it first comes in: two live scenes load a
	/// recording each, with referents of their own.
	fn without_referents(text: &str) -> String {
		use std::fmt::Write;
		const REF: &str = "Ref(Some(";
		let mut seen: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
		let mut out = String::with_capacity(text.len());
		let mut rest = text;
		while let Some(at) = rest.find(REF) {
			let start = at + REF.len();
			let len = rest[start..].find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len() - start);
			let count = seen.len();
			let index = *seen.entry(&rest[start..start + len]).or_insert(count);
			out.push_str(&rest[..start]);
			let _ = write!(out, "#{index}");
			rest = &rest[start + len..];
		}
		out.push_str(rest);
		out
	}

	/// What a frame's history wrote into a scene, bit for bit: each emitter's frame, opacities and births, each trail's
	/// points, each beam's scroll, the moment.
	fn history_hash(scene: &Scene) -> u64 {
		let mut hash = 0xcbf2_9ce4_8422_2325u64;
		let mut add = |word: u64| hash = (hash.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
		let affine = |add: &mut dyn FnMut(u64), affine: &glam::Affine3A| affine.to_cols_array().iter().for_each(|value| add(u64::from(value.to_bits())));
		add(u64::from(scene.time.to_bits()));
		for emitter in &scene.particles {
			add(emitter.path.len() as u64);
			affine(&mut add, &emitter.cframe);
			for key in &emitter.transparency {
				add((u64::from(key.0.to_bits()) << 32) | u64::from(key.1.to_bits()));
				add(u64::from(key.2.to_bits()));
			}
			match &emitter.births {
				None => add(u64::MAX),
				Some(births) => {
					add(births.len() as u64);
					for birth in births.iter() {
						add((u64::from(emitter.age(birth).to_bits()) << 32) | u64::from(emitter.lived(birth).to_bits()));
						affine(&mut add, &birth.cframe);
						birth.velocity.to_array().iter().chain(birth.size.to_array().iter()).for_each(|value| add(u64::from(value.to_bits())));
						add(birth.stream);
						add(birth.index);
						match &birth.follow {
							Some(follow) => affine(&mut add, follow),
							None => add(u64::MAX - 1),
						}
					}
				}
			}
		}
		for trail in &scene.trails {
			add((u64::from(trail.time.to_bits()) << 32) | u64::from(trail.dropped_length.to_bits()));
			add(trail.points.len() as u64);
			for point in &trail.points {
				add(u64::from(point.time.to_bits()) | (u64::from(point.starts_strip) << 32));
				point.position0.to_array().iter().chain(point.position1.to_array().iter()).for_each(|value| add(u64::from(value.to_bits())));
			}
		}
		for beam in &scene.beams {
			add(u64::from(beam.texture_offset.to_bits()));
		}
		hash
	}

	/// A written recording of play (`r-interface play --session`'s `record`: scene.rbxm, playback.json and camera.json in the folder
	/// `R_OBJECT_LIVE_REPLAY`) handed to a live scene without the screen, as r-interface's play window hands a run over: a frame's
	/// entries a take (the written file's instances all in the first). One line a frame into `R_OBJECT_LIVE_REPLAY_OUT`: the
	/// frame, its moment, the ms of grow, apply, extract and history, the births drawn, [`history_hash`], the emitters kept
	/// and drawn, and the history's ms before the particles, of them and after.
	/// `R_OBJECT_LIVE_REPLAY_FRAMES` stops after that many frames; `R_OBJECT_LIVE_REPLAY_CHECK=1` resolves each frame anew as well and
	/// counts the frames whose scenes differ.
	#[test]
	#[ignore = "needs a recording: R_OBJECT_LIVE_REPLAY=<folder>"]
	fn replay_a_written_recording() {
		use std::io::Write;
		let Some(folder) = std::env::var_os("R_OBJECT_LIVE_REPLAY").map(std::path::PathBuf::from) else {
			return;
		};
		let limit = std::env::var("R_OBJECT_LIVE_REPLAY_FRAMES").ok().and_then(|value| value.parse::<usize>().ok()).unwrap_or(usize::MAX);
		let check = std::env::var("R_OBJECT_LIVE_REPLAY_CHECK").is_ok_and(|value| value == "1");
		let scene = std::fs::read(folder.join("scene.rbxm")).unwrap();
		let playback: serde_json::Value = serde_json::from_slice(&std::fs::read(folder.join("playback.json")).unwrap()).unwrap();
		let camera: serde_json::Value = serde_json::from_slice(&std::fs::read(folder.join("camera.json")).unwrap()).unwrap();
		let frames: Vec<f64> = playback["frames"].as_array().unwrap().iter().map(|frame| frame.as_f64().unwrap()).collect();
		let frames = &frames[..frames.len().min(limit)];
		// the take each entry comes in: the first frame at or after it
		let take_of = |at: f64| frames.partition_point(|&frame| frame < at - 1e-6);
		let mut actions: Vec<Vec<serde_json::Value>> = vec![Vec::new(); frames.len()];
		for action in playback["actions"].as_array().into_iter().flatten() {
			let take = take_of(action["at"].as_f64().unwrap_or(0.0));
			if take < frames.len() {
				actions[take].push(action.clone());
			}
		}
		let mut motion: Vec<Vec<serde_json::Value>> = vec![Vec::new(); frames.len()];
		for entry in playback["motion"].as_array().into_iter().flatten() {
			let mut by_take: std::collections::BTreeMap<usize, Vec<serde_json::Value>> = std::collections::BTreeMap::new();
			for key in entry["keys"].as_array().into_iter().flatten() {
				by_take.entry(take_of(key["at"].as_f64().unwrap_or(0.0))).or_default().push(key.clone());
			}
			let physics_from = entry.get("physics_from").and_then(serde_json::Value::as_f64);
			let mut template = entry.clone();
			template["keys"] = serde_json::Value::Array(Vec::new());
			for (take, keys) in by_take.into_iter().filter(|(take, _)| *take < frames.len()) {
				let mut part = template.clone();
				part["keys"] = serde_json::Value::Array(keys);
				// (physics takes the part over from its moment on)
				if physics_from.is_some_and(|from| frames[take] < from) {
					part.as_object_mut().unwrap().remove("physics_from");
				}
				motion[take].push(part);
			}
		}
		let mut keys: Vec<Vec<serde_json::Value>> = vec![Vec::new(); frames.len()];
		for key in camera.as_array().into_iter().flatten() {
			let take = take_of(key["at"].as_f64().unwrap_or(0.0));
			if take < frames.len() {
				keys[take].push(key.clone());
			}
		}
		let tops = load::read_bytes(&scene).unwrap().dom.root().children().len();
		let parents = vec![String::new(); tops];
		let mut live = Live::new().without_screen();
		if check {
			live = live.with_mode(super::Mode::Check);
		}
		live.set_aspect(16.0 / 9.0);
		let mut out = std::env::var_os("R_OBJECT_LIVE_REPLAY_OUT").map(|path| std::io::BufWriter::new(std::fs::File::create(path).unwrap()));
		let started = std::time::Instant::now();
		for (index, &frame) in frames.iter().enumerate() {
			let entries = serde_json::json!({"actions": actions[index], "motion": motion[index], "frames": [frame]});
			let entries = serde_json::to_vec(&entries).unwrap();
			let camera = serde_json::to_vec(&keys[index]).unwrap();
			let first = index == 0;
			let (kept_before, drawn_before) = (live.emitters_kept, live.emitters_drawn);
			live.push(LiveFrame { scene: first.then_some(scene.as_slice()), parents: if first { parents.as_slice() } else { &[] }, refs: &[], playback: &entries, camera: &camera }).unwrap();
			let drawn = live.frame().unwrap();
			let births: usize = drawn.particles.iter().map(|emitter| emitter.births.as_ref().map_or(0, |births| births.len())).sum();
			let hash = history_hash(drawn);
			let [grow, apply, extract, history] = live.frame_times();
			// (and of the frame's emitters, how many went on from the frame before)
			let (kept, emitters) = (live.emitters_kept - kept_before, live.emitters_drawn - drawn_before);
			if let Some(out) = out.as_mut() {
				let [before, particles, after] = live.history_parts;
				writeln!(out, "{index}\t{frame:.5}\t{grow:.4}\t{apply:.4}\t{extract:.4}\t{history:.4}\t{births}\t{hash:016x}\t{kept}\t{emitters}\t{before:.4}\t{particles:.4}\t{after:.4}").unwrap();
			}
		}
		eprintln!(
			"replayed {} frames in {:.1} s ({} actions, {} motion tracks); {} differed, {} documents differed, {} remade",
			frames.len(),
			started.elapsed().as_secs_f64(),
			live.playback.actions.len(),
			live.playback.motion.len(),
			live.differed,
			live.documents_differed,
			live.remade
		);
	}

	/// Differential proof: identical multi-frame streams fed through `Live::push` (.rbxm + JSON)
	/// and `Live::push_typed` (`TypedDeltaFrame`) must yield identical scenes, histories, and cameras
	/// on every single frame (including multi-root folders, ContentId folding, inline/cross-take refs,
	/// `Set`/`SetRef`/`Enabled`/`TimeScale`/`Emit`/`Clear`/`Parent`/`Stage`, `Lighting`, `PlayerGui`
	/// filtering, and moving/reparented attachments).
	#[test]
	fn typed_delta_matches_rbxm_live_scene_every_frame() {
		use crate::scene::typed_delta::{
			TypedDeltaAction, TypedDeltaCameraKey, TypedDeltaFolder, TypedDeltaFrame, TypedDeltaInstance, TypedDeltaMotion, TypedDeltaMotionKey, TypedDeltaRef, TypedDeltaTarget, TypedDeltaValue,
		};
		use rbx_dom_weak::types::{ContentId, Variant};
		use rbx_dom_weak::ustr;

		for screen in [false, true] {
			let mut rbxm_live = if screen { Live::new() } else { Live::new().without_screen() };
			let mut typed_live = if screen { Live::new() } else { Live::new().without_screen() };
			rbxm_live.set_aspect(16.0 / 9.0);
			typed_live.set_aspect(16.0 / 9.0);

			for frame in 0u32..16 {
				let t = at(frame);
				let cam_cf = [frame as f64 * 0.25, 6.0, 14.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
				let mut typed = TypedDeltaFrame {
					frame,
					time: t,
					frames: vec![t],
					camera: vec![TypedDeltaCameraKey { at: t, cframe: cam_cf, fov: 70.0 }],
					..Default::default()
				};
				let mut rbxm_roots: Vec<(InstanceBuilder, String)> = Vec::new();
				let mut rbxm_refs: Vec<(String, String, String)> = Vec::new();
				let mut rbxm_actions: Vec<serde_json::Value> = Vec::new();
				let mut rbxm_motion: Vec<serde_json::Value> = Vec::new();

				if frame == 0 {
					let part_cf = CFrame::new(Vector3::new(0.0, 3.0, 0.0), Matrix3::identity());
					let part2_cf = CFrame::new(Vector3::new(5.0, 3.0, 0.0), Matrix3::identity());
					let att_cf = CFrame::new(Vector3::new(0.0, 1.0, 0.0), Matrix3::identity());

					// World (0) -> Body (1) -> Tip (2, Attachment), Sparks (3, ParticleEmitter with legacy ContentId Texture);
					// World (0) -> TargetPart (4); ~Lighting -> SkyA (5) + BloomA (6) (two instances in one new folder);
					// PlayerGui -> Hud (7) (filtered when !screen).
					let leaf_color = rbx_dom_weak::types::Color3::new(0.23333, 0.40555, 0.21444);
					let body = InstanceBuilder::new("Part")
						.with_name("Body")
						.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
						.with_property("Color", leaf_color)
						.with_property("CFrame", part_cf)
						.with_child(InstanceBuilder::new("Attachment").with_name("Tip").with_property("CFrame", att_cf))
						.with_child(
							InstanceBuilder::new("ParticleEmitter")
								.with_name("Sparks")
								.with_property("Enabled", false)
								.with_property("Rate", 20.0f32)
								.with_property("Texture", Variant::ContentId(ContentId::from("rbxasset://textures/particles/sparkles_main.dds"))),
						);
					let target_part = InstanceBuilder::new("Part")
						.with_name("TargetPart")
						.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
						.with_property("CFrame", part2_cf);
					let world = InstanceBuilder::new("Folder").with_name("World").with_child(body).with_child(target_part);
					let lighting_folder = InstanceBuilder::new("Folder")
						.with_name("~Lighting")
						.with_child(InstanceBuilder::new("BloomEffect").with_name("BloomA").with_property("Enabled", true))
						.with_child(InstanceBuilder::new("BlurEffect").with_name("BlurA").with_property("Enabled", false));
					let player_gui = InstanceBuilder::new("PlayerGui").with_name("PlayerGui").with_child(InstanceBuilder::new("ScreenGui").with_name("Hud"));
					let starter_gui = InstanceBuilder::new("StarterGui").with_name("~StarterGui").with_property("TopbarEnabled", true);
					rbxm_roots.push((world, String::new()));
					rbxm_roots.push((lighting_folder, String::new()));
					rbxm_roots.push((player_gui, String::new()));
					rbxm_roots.push((starter_gui, String::new()));

					typed.instances = vec![
						TypedDeltaInstance {
							record_id: 0,
							parent_record: None,
							parent_folder: None,
							create_folder: None,
							class_name: "Folder".into(),
							name: "World".into(),
							path: "World".into(),
							properties: Vec::new(),
							inline_refs: Vec::new(),
						},
						TypedDeltaInstance {
							record_id: 1,
							parent_record: Some(0),
							parent_folder: None,
							create_folder: None,
							class_name: "Part".into(),
							name: "Body".into(),
							path: "World.Body".into(),
							properties: vec![(ustr("Size"), Vector3::new(2.0, 2.0, 2.0).into()), (ustr("Color"), leaf_color.into()), (ustr("CFrame"), part_cf.into())],
							inline_refs: Vec::new(),
						},
						TypedDeltaInstance {
							record_id: 2,
							parent_record: Some(1),
							parent_folder: None,
							create_folder: None,
							class_name: "Attachment".into(),
							name: "Tip".into(),
							path: "World.Body.Tip".into(),
							properties: vec![(ustr("CFrame"), att_cf.into())],
							inline_refs: Vec::new(),
						},
						TypedDeltaInstance {
							record_id: 3,
							parent_record: Some(1),
							parent_folder: None,
							create_folder: None,
							class_name: "ParticleEmitter".into(),
							name: "Sparks".into(),
							path: "World.Body.Sparks".into(),
							properties: vec![
								(ustr("Enabled"), false.into()),
								(ustr("Rate"), 20.0f32.into()),
								(ustr("Texture"), Variant::ContentId(ContentId::from("rbxasset://textures/particles/sparkles_main.dds"))),
							],
							inline_refs: Vec::new(),
						},
						TypedDeltaInstance {
							record_id: 4,
							parent_record: Some(0),
							parent_folder: None,
							create_folder: None,
							class_name: "Part".into(),
							name: "TargetPart".into(),
							path: "World.TargetPart".into(),
							properties: vec![(ustr("Size"), Vector3::new(2.0, 2.0, 2.0).into()), (ustr("CFrame"), part2_cf.into())],
							inline_refs: Vec::new(),
						},
						TypedDeltaInstance {
							record_id: 5,
							parent_record: None,
							parent_folder: Some("~Lighting"),
							create_folder: Some(TypedDeltaFolder { class_name: "Folder", name: "~Lighting" }),
							class_name: "BloomEffect".into(),
							name: "BloomA".into(),
							path: "~Lighting.BloomA".into(),
							properties: vec![(ustr("Enabled"), true.into())],
							inline_refs: Vec::new(),
						},
						TypedDeltaInstance {
							record_id: 6,
							parent_record: None,
							parent_folder: Some("~Lighting"),
							create_folder: None,
							class_name: "BlurEffect".into(),
							name: "BlurA".into(),
							path: "~Lighting.BlurA".into(),
							properties: vec![(ustr("Enabled"), false.into())],
							inline_refs: Vec::new(),
						},
						TypedDeltaInstance {
							record_id: 7,
							parent_record: None,
							parent_folder: Some("PlayerGui"),
							create_folder: Some(TypedDeltaFolder { class_name: "PlayerGui", name: "PlayerGui" }),
							class_name: "ScreenGui".into(),
							name: "Hud".into(),
							path: "PlayerGui.Hud".into(),
							properties: Vec::new(),
							inline_refs: Vec::new(),
						},
					];
					typed.file_roots = vec![InstanceBuilder::new("StarterGui").with_name("~StarterGui").with_property("TopbarEnabled", true)];
				}

				// Frame 1+: move Body and its Attachment Tip; verify Mover::Attachment updates when either Body or Tip moves.
				if (1..=10).contains(&frame) {
					let x = frame as f64 * 0.4;
					let body_cf = [x, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
					let start = typed.motion_keys.len() as u32;
					typed.motion_keys.push(TypedDeltaMotionKey { at: t, cframe: body_cf });
					typed.motion.push(TypedDeltaMotion { record_id: 1, physics_from: None, keys_start: start, keys_len: 1 });
					rbxm_motion.push(serde_json::json!({"keys": [{"at": t, "cframe": body_cf}], "target": "World.Body"}));
				}
				if frame == 1 || frame == 4 || frame == 9 {
					let tip_cf = [frame as f64 * 0.5, 4.5, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
					let start = typed.motion_keys.len() as u32;
					typed.motion_keys.push(TypedDeltaMotionKey { at: t, cframe: tip_cf });
					typed.motion.push(TypedDeltaMotion { record_id: 2, physics_from: None, keys_start: start, keys_len: 1 });
					rbxm_motion.push(serde_json::json!({"keys": [{"at": t, "cframe": tip_cf}], "target": "World.Body.Tip"}));
				}
				// Frame 2: enable emitter, burst, PlayerGui action (filtered when !screen), and Lighting change.
				if frame == 2 {
					typed.actions.push(TypedDeltaAction::Enabled { at: t, record_id: 3, class: ustr("ParticleEmitter"), enabled: true });
					typed.actions.push(TypedDeltaAction::Emit { at: t, record_id: 3, class: ustr("ParticleEmitter"), emit: 3, cframe: None, part_size: None });
					typed.actions.push(TypedDeltaAction::Set { at: t, target: TypedDeltaTarget::Record(7), property: ustr("Enabled"), value: TypedDeltaValue::Bool(false) });
					typed.actions.push(TypedDeltaAction::Set { at: t, target: TypedDeltaTarget::Lighting, property: ustr("Brightness"), value: TypedDeltaValue::Float(2.5) });
					rbxm_actions.push(serde_json::json!({"at": t, "class": "ParticleEmitter", "enabled": true, "target": "World.Body.Sparks"}));
					rbxm_actions.push(serde_json::json!({"at": t, "class": "ParticleEmitter", "emit": 3, "target": "World.Body.Sparks"}));
					rbxm_actions.push(serde_json::json!({"at": t, "set": {"Enabled": false}, "target": "PlayerGui.Hud"}));
					rbxm_actions.push(serde_json::json!({"at": t, "set": {"Brightness": 2.5}, "target": "Lighting"}));
				}
				// Frame 5: graft a Beam with a cross-take ref and a SetRef, plus TimeScale.
				if frame == 5 {
					rbxm_roots.push((InstanceBuilder::new("Beam").with_name("Ray").with_property("Width0", 0.5f32).with_property("Width1", 0.5f32), "World.Body".into()));
					rbxm_refs.push(("World.Body.Ray".into(), "Attachment0".into(), "World.Body.Tip".into()));
					rbxm_actions.push(serde_json::json!({"at": t, "set": {"Attachment1": "World.TargetPart"}, "target": "World.Body.Ray"}));
					rbxm_actions.push(serde_json::json!({"at": t, "class": "ParticleEmitter", "timeScale": 0.5, "target": "World.Body.Sparks"}));

					typed.instances.push(TypedDeltaInstance {
						record_id: 8,
						parent_record: Some(1),
						parent_folder: None,
						create_folder: None,
						class_name: "Beam".into(),
						name: "Ray".into(),
						path: "World.Body.Ray".into(),
						properties: vec![(ustr("Width0"), 0.5f32.into()), (ustr("Width1"), 0.5f32.into())],
						inline_refs: Vec::new(),
					});
					typed.refs.push(TypedDeltaRef { source_record: 8, property: ustr("Attachment0"), target_record: 2 });
					typed.actions.push(TypedDeltaAction::SetRef { at: t, record_id: 8, property: ustr("Attachment1"), target_record: Some(4) });
					typed.actions.push(TypedDeltaAction::TimeScale { at: t, record_id: 3, class: ustr("ParticleEmitter"), time_scale: 0.5 });
				}
				// Frame 7: reparent moving Attachment Tip onto TargetPart, then move TargetPart on frame 8+!
				if frame == 7 {
					typed.actions.push(TypedDeltaAction::Parent { at: t, record_id: 2, parent_record: Some(4), parent_path: "World.TargetPart".into() });
					typed.actions.push(TypedDeltaAction::Clear { at: t, record_id: 3, class: ustr("ParticleEmitter") });
					typed.actions.push(TypedDeltaAction::Set { at: t, target: TypedDeltaTarget::Clouds, property: ustr("Cover"), value: TypedDeltaValue::Float(0.4) });
					rbxm_actions.push(serde_json::json!({"at": t, "parent": "World.TargetPart", "target": "World.Body.Tip"}));
					rbxm_actions.push(serde_json::json!({"at": t, "class": "ParticleEmitter", "clear": true, "target": "World.Body.Sparks"}));
					rbxm_actions.push(serde_json::json!({"at": t, "set": {"Cover": 0.4}, "target": "Workspace.Terrain.Clouds"}));
				}
				if (8..=12).contains(&frame) {
					let tcf = [5.0, 3.0 + (frame - 7) as f64 * 0.3, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
					let start = typed.motion_keys.len() as u32;
					typed.motion_keys.push(TypedDeltaMotionKey { at: t, cframe: tcf });
					typed.motion.push(TypedDeltaMotion { record_id: 4, physics_from: None, keys_start: start, keys_len: 1 });
					rbxm_motion.push(serde_json::json!({"keys": [{"at": t, "cframe": tcf}], "target": "World.TargetPart"}));
				}

				let parents: Vec<String> = rbxm_roots.iter().map(|(_, parent)| parent.clone()).collect();
				let scene_bytes = (!rbxm_roots.is_empty()).then(|| model(rbxm_roots.into_iter().map(|(root, _)| root).collect()));
				let playback_bytes = serde_json::to_vec(&serde_json::json!({"actions": rbxm_actions, "motion": rbxm_motion, "frames": [t]})).unwrap();
				let camera_bytes = serde_json::to_vec(&serde_json::json!([{"at": t, "cframe": cam_cf, "fov": 70.0}])).unwrap();

				rbxm_live
					.push(LiveFrame { scene: scene_bytes.as_deref(), parents: &parents, refs: &rbxm_refs, playback: &playback_bytes, camera: &camera_bytes })
					.unwrap();
				typed_live.push_typed(typed).unwrap();

				let a_cam = rbxm_live.camera();
				let b_cam = typed_live.camera();
				assert_eq!(format!("{a_cam:?}"), format!("{b_cam:?}"), "screen={screen} frame={frame}: camera mismatch");

				let a_scene = rbxm_live.frame().unwrap();
				let b_scene = typed_live.frame().unwrap();
				assert_eq!(history_hash(a_scene), history_hash(b_scene), "screen={screen} frame={frame}: history_hash mismatch: {}", history_difference(a_scene, b_scene));
				let (a_txt, b_txt) = (without_referents(&super::compared(a_scene)), without_referents(&super::compared(b_scene)));
				if a_txt != b_txt {
					let at = a_txt.bytes().zip(b_txt.bytes()).take_while(|(x, y)| x == y).count();
					let near = |s: &str| String::from_utf8_lossy(&s.as_bytes()[at.saturating_sub(200)..(at + 200).min(s.len())]).into_owned();
					panic!("screen={screen} frame={frame}: scene mismatch at byte {at}:\n  rbxm:  {}\n  typed: {}", near(&a_txt), near(&b_txt));
				}
			}
		}
	}

	/// A track whose last key lands on frame `k` leaves `between(..., 1.0)` for its raw last key on frame `k + 1`
	/// even when it receives no new keys: `Mover::Attachment` (including attachments under moving parents) must
	/// settle identically to a fresh `Resolved::apply_state`, and `fast=true` must match `fast=false` bit-for-bit
	/// across both `BasePart` and `Attachment` movers.
	#[test]
	fn live_settles_part_and_attachment_tracks_when_keys_stop() {
		let mut fast = Live::new().with_mode(super::Mode::Kept).with_history_fast(true);
		let mut before = Live::new().with_mode(super::Mode::Kept).with_history_fast(false);
		let mut att_check = Live::new().with_mode(super::Mode::Check).with_history_fast(true);
		// Rounded 5-decimal rotation where `between(..., 1.0)` re-normalizes by ~1e-6 vs the raw key.
		let rot_a = [-0.38766f32, 0.0, 0.9218, 0.0, 1.0, 0.0, -0.9218, 0.0, -0.38766];
		let rot_b = [-0.29059f32, 0.15142, -0.94479, 0.46211, 0.88682, 0.0, 0.83786, -0.4366, -0.32767];
		let cf = |x: f32, y: f32, z: f32, r: [f32; 9]| [x, y, z, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]];
		let id_cf = CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity());

		let cam = serde_json::to_vec(&serde_json::json!([{"at": 0.0, "cframe": [0.0, 5.0, 20.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "fov": 70.0}])).unwrap();
		let scene0 = model(vec![
			InstanceBuilder::new("Folder").with_name("World").with_children([
				InstanceBuilder::new("Part")
					.with_name("Eyes")
					.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
					.with_property("CFrame", id_cf),
				InstanceBuilder::new("Part")
					.with_name("Core")
					.with_property("Size", Vector3::new(2.0, 2.0, 2.0))
					.with_property("CFrame", id_cf)
					.with_children([
						InstanceBuilder::new("Attachment")
							.with_name("Arc")
							.with_property("CFrame", id_cf)
							.with_children([
								InstanceBuilder::new("ParticleEmitter")
									.with_name("Spark")
									.with_property("Rate", 20.0f32)
									.with_property("Enabled", true)
									.with_property("Lifetime", rbx_dom_weak::types::NumberRange::new(0.5, 0.8))
									.with_property("Speed", rbx_dom_weak::types::NumberRange::new(2.0, 4.0)),
							]),
					]),
			]),
		]);
		let pb0 = serde_json::to_vec(&serde_json::json!({
			"frames": [0.0],
			"motion": [
				{"target": "World.Eyes", "keys": [{"at": 0.0, "cframe": cf(1.0, 2.0, 3.0, rot_a)}]},
				{"target": "World.Core", "keys": [{"at": 0.0, "cframe": cf(0.0, 0.0, 0.0, rot_a)}]},
				{"target": "World.Core.Arc", "keys": [{"at": 0.0, "cframe": cf(0.0, 1.0, 0.0, rot_b)}]},
			]
		}))
		.unwrap();
		let att_pb0 = serde_json::to_vec(&serde_json::json!({
			"frames": [0.0],
			"motion": [
				{"target": "World.Core.Arc", "keys": [{"at": 0.0, "cframe": cf(0.0, 1.0, 0.0, rot_b)}]},
			]
		}))
		.unwrap();
		for live in [&mut fast, &mut before] {
			live.push(LiveFrame { scene: Some(&scene0), parents: &[String::new()], refs: &[], playback: &pb0, camera: &cam }).unwrap();
			let _ = live.frame().unwrap();
		}
		att_check.push(LiveFrame { scene: Some(&scene0), parents: &[String::new()], refs: &[], playback: &att_pb0, camera: &cam }).unwrap();
		let _ = att_check.frame().unwrap();

		for frame in 1..=8 {
			let t = frame as f32 * 0.1;
			let mut motion = Vec::new();
			let mut att_motion = Vec::new();
			if frame <= 2 {
				motion.push(serde_json::json!({"target": "World.Eyes", "keys": [{"at": t, "cframe": cf(1.0, 2.0 - frame as f32 * 5.0, 3.0, rot_a)}]}));
			}
			if frame <= 4 {
				motion.push(serde_json::json!({"target": "World.Core", "keys": [{"at": t, "cframe": cf(frame as f32 * 0.5, 0.0, 0.0, rot_a)}]}));
			}
			if frame <= 3 || frame == 6 {
				let entry = serde_json::json!({"target": "World.Core.Arc", "keys": [{"at": t, "cframe": cf(frame as f32 * 0.5, 1.0 + frame as f32 * 0.25, 0.0, rot_b)}]});
				motion.push(entry.clone());
				att_motion.push(entry);
			}
			let pb = serde_json::to_vec(&serde_json::json!({"frames": [t], "motion": motion})).unwrap();
			let att_pb = serde_json::to_vec(&serde_json::json!({"frames": [t], "motion": att_motion})).unwrap();
			let cam_k = serde_json::to_vec(&serde_json::json!([{"at": t, "cframe": [0.0, 5.0, 20.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "fov": 70.0}])).unwrap();
			fast.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb, camera: &cam_k }).unwrap();
			before.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &pb, camera: &cam_k }).unwrap();
			att_check.push(LiveFrame { scene: None, parents: &[], refs: &[], playback: &att_pb, camera: &cam_k }).unwrap();
			let a = fast.frame().unwrap();
			let b = before.frame().unwrap();
			assert_eq!(history_hash(a), history_hash(b), "frame {frame}: {}", history_difference(a, b));
			assert_eq!(without_referents(&super::compared(a)), without_referents(&super::compared(b)), "frame {frame}: scene mismatch");
			let _ = att_check.frame().unwrap();
		}
		assert_eq!(att_check.documents_differed, 0, "attachment document drifted after track stopped receiving keys");
		assert_eq!(att_check.differed, 0, "attachment scene drifted after track stopped receiving keys");
	}
}
