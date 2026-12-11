//! Playback: an effect at a moment of its timeline (notes/render.md "Playback"). Time 0 is when the
//! effect is placed in the world (an attack clones its effects then); `time` is the moment drawn.
//! Actions emit particles, enable and disable emitters, trails, beams and lights, change TimeScale
//! and set properties at given times; tweens interpolate properties; motion moves parts, models and
//! attachments along keyframed CFrames. The state at `time` is applied to the model before its scene
//! is extracted ([`Playback::apply_state`]); then trails get the points their attachments left and
//! emitters the particles they emitted, when and where ([`Playback::apply_history`]).

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail};
use glam::{Affine3A, Quat, Vec3};
use rayon::prelude::*;
use rbx_dom_weak::Instance;
use rbx_dom_weak::types::{Ref, Variant};
use serde::{Deserialize, Serialize};

use super::nonfinite;
use super::load::Document;
use super::trails::TrailPoint;
use super::{Scene, props};

/// Studio's rendered frames come at 60 a second: trails take a point and the world updates once a
/// frame (the capture Studio's RenderStepped, 58-60 a second in edit mode).
pub const FRAME_RATE: f32 = 60.0;

/// The most of a frame's step that counts towards Rate emission in that frame (the rest counts with
/// the next one; particle-rate-start).
const EMISSION_STEP: f32 = 1.0 / 60.0;

/// How close a tween's steps must come to its delay or its iteration's length to reach it: the f32
/// times of frames a minute or more into a playback are several microseconds off their 1/60 s grid,
/// and an exact multiple of a frame (a delay of 0.25 s, 15 frames) must end on its frame.
const FRAME_SLACK: f32 = 1e-4;

/// How far a Rate emitter's count must pass a whole particle before it emits one. A Roblox client
/// emits a particle once its count is past a whole one, not on reaching it: on the sim's exact
/// 60-frames-a-second clock Rate 60 emits from the second frame after it is switched on and Rate 30
/// every second frame from the third, Rate 15 waits from the eighth to the ninth (fixtures/
/// playback-timing.luau "rate", Rates 1-60 switched on and parented in, two sessions alike).
const RATE_WHOLE: f64 = 1e-9;

/// A frame's step of particle time `step` (its wall step `wall`) as Rate emission counts it: the part
/// that counts in that frame (at most 1/60 s of wall time's worth) and the rest, which counts with the
/// next frame (particle-rate-start). Steps within 0.1 ms of 1/60 s are a 60-frames-a-second grid's and
/// count exactly 1/60 s: the f32 times of a long playback are a few microseconds apart from their frames,
/// which would decide a whole particle reached exactly (Rate 60, 30, 20...) one way or the other.
fn emission_step(step: f32, wall: f32) -> (f64, f64) {
	const STEP: f64 = 1.0 / 60.0;
	let snap = |value: f64| if (value - STEP).abs() < 1e-4 { STEP } else { value };
	let (step, wall) = (snap(f64::from(step)), snap(f64::from(wall)));
	let counted = step * (STEP / wall.max(1e-6)).min(1.0);
	(counted, step - counted)
}

/// The least of the effects' level of detail (crate::render::distance_lod) a trail's MinLength is divided by:
/// from 955 studs on Studio's trails spaced their points ten times MinLength (trail-lod).
const TRAIL_LOD_FLOOR: f32 = 0.1;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Playback {
	/// The moment drawn, seconds after the start.
	#[serde(default)]
	pub time: f32,
	/// What happens when (any order).
	#[serde(default)]
	pub actions: Vec<Action>,
	/// Properties interpolated over time.
	#[serde(default)]
	pub tweens: Vec<Tween>,
	/// Parts, models and attachments moving along keyframed CFrames.
	#[serde(default)]
	pub motion: Vec<Motion>,
	/// When the world updates, seconds after the start (Studio's rendered frames, as a capture
	/// recorded them): trails take a point at each, and every event happens at the first of them at
	/// or after its time. Default: every 1/60 s from 0.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub frames: Option<Vec<f32>>,
	/// Emitters and trails enabled in the file have been running this many seconds at time 0
	/// (default 0: they start at 0, as an effect cloned into the world does).
	#[serde(default)]
	pub prewarm: f32,
	/// A recording of play (an engine emulator's `r-engine record`): drawn as a running game draws it
	/// ([`super::Scene::play`]).
	#[serde(default, skip_serializing_if = "std::ops::Not::not")]
	pub play: bool,
	/// The camera the playback was watched through (a recording's camera track: `r-object video
	/// --camera-track` gives it), each key from its moment until the next: Studio updates only the
	/// emitters it could draw, so one out of that camera's view neither emits nor ages ([`ViewerKey`]).
	/// Empty: every emitter runs all along.
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub viewer: Vec<ViewerKey>,
	/// Where the picture is drawn from when there is no `viewer` (a still's camera): trails space their
	/// points by their distance from it ([`Resolved::apply_history`]). None: as from up close.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub trail_eye: Option<[f32; 3]>,
	/// What kind of device the recorded client ran on (a recording's `summary.json` beside its playback: its client
	/// profile's `device.kind`), `None` when the recording does not say (a desktop's: [`super::chrome::Device`]).
	#[serde(skip)]
	pub device: Option<String>,
	/// Draws every emitter's random stream anew, as another cast of the same effect would show (how far
	/// one draw strays from another: notes/render.md "Particles"); empty: the streams of every other render.
	/// In the job, not the environment, so it reaches whichever service runs it.
	#[serde(default, skip_serializing_if = "String::is_empty")]
	pub salt: String,
	/// Seconds a texture is drawn from its transcode's first pack (32 x 32) after its first particles
	/// leave (`R_OBJECT_TEXTURE_STREAMING`; 0, the default: whole chains from the start). A Roblox client
	/// fetches a texture's larger packs only once it draws the texture, preloaded or not, and draws the
	/// first pack until they come (notes/render.md "Texture streaming", a 0.748 client: sixteen still
	/// particles of eight textures preloaded and emitted at once show their 32 x 32 packs in the first
	/// frame, r-object's first packs 96.2 % of pixels within 2 of 255 there against 85.3 % for its whole
	/// chains; textures drawn for the first time show the larger packs 0.2 to 0.65 s on; a recorded
	/// effect's sheets 0.22 s after their first Emit still the first pack, at 0.39 s the whole). How long
	/// depends on the network: a recording compared with a take of its first play wants about 0.3.
	#[serde(default, skip_serializing_if = "is_zero")]
	pub texture_streaming: f32,
}

fn is_zero(value: &f32) -> bool {
	*value == 0.0
}

/// One key of the camera a playback was watched through: from `at` the camera stands at this Roblox
/// CFrame (x, y, z and the rotation's rows), with this vertical field of view (degrees) and the view's
/// width over its height.
///
/// Studio does not update an emitter it does not draw (particle-offscreen: Rate columns and a burst
/// started while the camera looked the other way for 3 s show, once it is back, a column grown from
/// the emitter since then and the burst still a heap at the emitter, at 0.1, 0.5 and 1.5 s; one watched
/// for 1.5 s, unseen for 1 s and frozen as the camera came back holds its 1.5 s column, no gap at its
/// foot; an emitter 2 studs past the view's edge sending its particles across it runs). What counts is
/// how far its particles can reach ([`reach`]; particle-offscreen-reach: emitters 1, 5 and 10 studs past
/// the edge whose particles fly 15 studs in their life run, one 20 studs past does not, and one 20
/// studs past whose particles fly 30 does). A cutscene
/// that builds its scene away from the camera and runs its emitters while it loads (one ran six seconds
/// so in Studio) shows them starting as its camera arrives.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ViewerKey {
	pub at: f32,
	pub cframe: [f32; 12],
	pub fov: f32,
	pub aspect: f32,
}

/// Precomputed camera frustum parameters for [`ViewerKey::sees`], preserving exact `f32` arithmetic
/// while hoisting `tan()` and `sqrt()` out of per-emitter loops.
#[derive(Clone, Copy, Debug)]
struct PreparedViewer {
	eye: Vec3,
	right: Vec3,
	up: Vec3,
	back: Vec3,
	half_width: f32,
	half_height: f32,
	norm_x: f32,
	norm_y: f32,
	lipschitz: f32,
}

impl PreparedViewer {
	fn of(key: &ViewerKey) -> Self {
		let c = &key.cframe;
		let eye = Vec3::new(c[0], c[1], c[2]);
		let right = Vec3::new(c[3], c[6], c[9]);
		let up = Vec3::new(c[4], c[7], c[10]);
		let back = Vec3::new(c[5], c[8], c[11]);
		let half_height = (key.fov.clamp(1.0, 179.0).to_radians() * 0.5).tan();
		let half_width = half_height * key.aspect.max(1e-3);
		let norm_x = (1.0 + half_width * half_width).sqrt();
		let norm_y = (1.0 + half_height * half_height).sqrt();
		let r_len = right.length();
		let u_len = up.length();
		let b_len = back.length();
		let lipschitz = b_len.max((half_width * b_len + r_len) / norm_x).max((half_height * b_len + u_len) / norm_y).max(1e-6);
		Self { eye, right, up, back, half_width, half_height, norm_x, norm_y, lipschitz }
	}

	#[inline]
	fn sees(&self, center: Vec3, radius: f32) -> bool {
		let offset = center - self.eye;
		let (x, y, depth) = (offset.dot(self.right), offset.dot(self.up), -offset.dot(self.back));
		if depth < -radius {
			return false;
		}
		(self.half_width * depth - x.abs()) / self.norm_x > -radius && (self.half_height * depth - y.abs()) / self.norm_y > -radius
	}

	/// Returns `(sees, margin_studs)` where `sees` is bit-identical to [`ViewerKey::sees`] and
	/// `margin_studs` is a conservative lower bound on `||center' - center||` required to flip `sees`.
	#[inline]
	fn sees_with_margin(&self, center: Vec3, radius: f32) -> (bool, f32) {
		let offset = center - self.eye;
		let (x, y, depth) = (offset.dot(self.right), offset.dot(self.up), -offset.dot(self.back));
		let sx = (self.half_width * depth - x.abs()) / self.norm_x;
		let sy = (self.half_height * depth - y.abs()) / self.norm_y;
		let inside0 = depth >= -radius;
		let inside1 = sx > -radius;
		let inside2 = sy > -radius;
		let seen = inside0 && inside1 && inside2;
		let d0 = (depth + radius).abs();
		let d1 = (sx + radius).abs();
		let d2 = (sy + radius).abs();
		let dist = if seen {
			d0.min(d1).min(d2)
		} else {
			let mut worst = 0.0f32;
			if !inside0 {
				worst = worst.max(d0);
			}
			if !inside1 {
				worst = worst.max(d1);
			}
			if !inside2 {
				worst = worst.max(d2);
			}
			worst
		};
		let margin = if dist.is_finite() && self.lipschitz.is_finite() { dist / self.lipschitz } else { 0.0 };
		(seen, margin)
	}
}

impl ViewerKey {
	/// Whether a ball reaches into this camera's view (its four sides and its near plane).
	fn sees(&self, center: Vec3, radius: f32) -> bool {
		PreparedViewer::of(self).sees(center, radius)
	}
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Action {
	/// Seconds after the start.
	#[serde(default)]
	pub at: f32,
	/// A dotted instance path from the file's root (as `select`; every instance of that path; `*` any
	/// child). Emit, enabled, timeScale and clear apply to it and to the ParticleEmitters, Trails,
	/// Beams, lights, Highlights and post effects under it; `set` and `parent` to it alone.
	pub target: String,
	/// ParticleEmitter:Emit(n), or a mode reading each emitter's EmitCount, EmitDelay and EmitDuration
	/// attributes ([`ByAttributes`]): "attributes" (EmitCount after EmitDelay, enabled from the call
	/// for EmitDuration), "immediate" (the same without the delay), "cutscene" (cutscene timing) or
	/// "delayed" (the calibration runs').
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub emit: Option<Emit>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub enabled: Option<bool>,
	/// With `enabled`: a switch that wins, as the command line's `--enable` / `--disable` are. From
	/// `at` on, what it reaches stays switched so whatever else the playback does (other switches,
	/// sets and tweens of Enabled), wherever the playback parents it, and what the playback parents
	/// under it is reached too; switched off, it emits nothing more. A later forced switch takes over.
	#[serde(default, skip_serializing_if = "std::ops::Not::not")]
	pub force: bool,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub time_scale: Option<f32>,
	/// ParticleEmitter:Clear(), Trail:Clear().
	#[serde(default, skip_serializing_if = "std::ops::Not::not")]
	pub clear: bool,
	/// Emit, enabled, timeScale and clear apply only to instances of this class (or one inheriting it)
	/// under the target (e.g. "Trail": a projectile's trails, not its emitters); `set` and `parent`
	/// then apply to every such instance at or under it.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub class: Option<String>,
	/// Properties of the target from this time on (numbers, booleans, [x, y, z] vectors and colours,
	/// 12-number CFrames, strings and content URIs, sequences and ranges, an instance reference as the
	/// dotted path of the instance it names or null for none), or relative to its value then (`{"add":
	/// 4}`, numbers and vectors), or as in the file (`{"initial": true}`).
	#[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
	pub set: BTreeMap<String, serde_json::Value>,
	/// The target's parent from this time on: a dotted path (`Lighting`, where a post effect an effect
	/// carries takes effect, as code parents it there), or "" for none (out of the world, as `Parent =
	/// nil`).
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub parent: Option<String>,
	/// With an `emit` count: the world CFrame (12 numbers) of the emitter's part or attachment at the
	/// call, as recordings write it. Read and checked, not drawn from: a Roblox client spawns an Emit's
	/// particles at its next particle step, from where the emitter is then, so the bursts of a script
	/// that moves an attachment between Emit calls in one frame all leave from its last place, and an
	/// Emit called after a frame's render from where the next frame's step finds it (notes/render.md
	/// "Playback"). A burst leaves from where the playback has the part or attachment at its frame.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub cframe: Option<Vec<f32>>,
	/// With `cframe`, an emitter on a part: the part's Size at the call. Not drawn from either: a part
	/// emitter spawns over the part's Size at the burst's frame.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub part_size: Option<[f32; 3]>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum Emit {
	Count(u32),
	/// "attributes", "immediate", "cutscene" or "delayed" ([`ByAttributes`])
	Mode(String),
}

/// A property of one target over time (numbers, vectors, colours, CFrames), one of two ways:
/// - `keys`: between keyframes, each segment eased like TweenService (`easing` / `direction` of the
///   key it ends at; Linear when absent), the first key's value before it and the last's after it:
///   the property at every moment.
/// - `to`: as `TweenService:Create(target, TweenInfo.new(duration, easing, direction, repeatCount,
///   reverses, delay), {[property] = to}):Play()` at `at`: from the value the property has when it
///   starts to `to` (TweenInfo's defaults: 1 s, Quad, Out), back again each time with `reverses`; a
///   later tween of the property takes over from where this one is, and a set while it runs is lost.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Tween {
	pub target: String,
	pub property: String,
	#[serde(default, skip_serializing_if = "Vec::is_empty")]
	pub keys: Vec<TweenKey>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub to: Option<serde_json::Value>,
	/// When `Play` is called (seconds after the start); the tween starts `delay` later.
	#[serde(default)]
	pub at: f32,
	#[serde(default = "one_second")]
	pub duration: f32,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub easing: Option<String>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub direction: Option<String>,
	/// Times played again after the first (-1: for ever).
	#[serde(default)]
	pub repeat_count: i32,
	#[serde(default)]
	pub reverses: bool,
	#[serde(default)]
	pub delay: f32,
	/// The tween applies to every instance of this class (or one inheriting it) at or under the
	/// target instead: "Light" fades every light of an effect, as effect scripts often do.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub class: Option<String>,
}

fn one_second() -> f32 {
	1.0
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TweenKey {
	pub at: f32,
	pub value: serde_json::Value,
	/// `Enum.EasingStyle` name (Linear when absent) and `Enum.EasingDirection` name (Out).
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub easing: Option<String>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub direction: Option<String>,
}

/// A target's world CFrame over time (a part's CFrame, a model's pivot, an attachment's world
/// CFrame): everything under it moves with it.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Motion {
	pub target: String,
	pub keys: Vec<MotionKey>,
	/// The keys are in the target's own frame at rest (its pose is its rest CFrame times the key):
	/// [0, 0, -20] is 20 studs ahead of where it stands.
	#[serde(default, skip_serializing_if = "std::ops::Not::not")]
	pub relative: bool,
	/// Only the instances at the path holding this CollectionService tag move: a path names every
	/// same-named sibling (a map's "Models.Part" is one CameraFollow mist host and 49 floors).
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub tagged: Option<String>,
	/// From this moment physics moves it (a recording's free fall): its LockedToPart particles stay
	/// where it left them (a capture Studio's playtest client: four locked particles, their emitters on or off,
	/// TimeScale 1 or 0.125, stayed put while their parts fell 27 studs in a playtest; a CFrame write
	/// carries them).
	#[serde(default, rename = "physicsFrom", skip_serializing_if = "Option::is_none")]
	pub physics_from: Option<f32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MotionKey {
	pub at: f32,
	/// `CFrame.new(x, y, z, R00, R01, R02, R10, R11, R12, R20, R21, R22)` components; a position alone
	/// ([x, y, z]) keeps the target's rotation at rest.
	pub cframe: Vec<f32>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub easing: Option<String>,
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub direction: Option<String>,
}

/// One particle emission of an emitter's playback: when it was born on the emitter's clocks (its age at the moment
/// drawn is the time on them since: [`ParticleEmitter::age`](super::particles::ParticleEmitter::age)), where the
/// emitter was then, its velocity (VelocityInheritance) and the particle's random stream.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Birth {
	/// The emitter's particle time it was born at
	pub born: f32,
	/// The emitter's spawning clock then (its death test reads its age by that clock:
	/// [`ParticleEmitter::lived`](super::particles::ParticleEmitter::lived))
	pub spawned: f32,
	pub cframe: Affine3A,
	pub velocity: Vec3,
	pub stream: u64,
	/// Its place among the emitter's spawns, from 0: Emit's and Rate's alike in time order, a frame's
	/// bursts before its Rate spawns (a Random flipbook's frames follow it: render::particles::flipbook).
	pub index: u64,
	/// The emitting part's size then (its shape's volume; a tweened Size changes it).
	pub size: Vec3,
	/// A LockedToPart particle's frame now when not the emitter's: where the emitter was as physics
	/// took its part over ([`Motion::physics_from`]), or where it was born after that.
	pub follow: Option<Affine3A>,
}

/// An emitter's [`Birth`]s at the moment drawn ([`super::particles::ParticleEmitter::births`]): shared, so a live scene's
/// emitter goes on from the frame before's ([`live_emitters`]) without copying them.
pub type Births = std::sync::Arc<std::collections::VecDeque<Birth>>;

/// TweenService's easing (`Enum.EasingStyle`, `Enum.EasingDirection`) of a 0..1 fraction.
pub fn ease(alpha: f32, style: Option<&str>, direction: Option<&str>) -> f32 {
	let t = alpha.clamp(0.0, 1.0);
	let ease_in = |t: f32| -> f32 {
		match style.unwrap_or("Linear") {
			"Sine" => 1.0 - (t * std::f32::consts::FRAC_PI_2).cos(),
			"Quad" => t * t,
			"Cubic" => t * t * t,
			"Quart" => t.powi(4),
			"Quint" => t.powi(5),
			"Exponential" => {
				if t <= 0.0 {
					0.0
				} else {
					2f32.powf(10.0 * t - 10.0)
				}
			}
			"Circular" => 1.0 - (1.0 - t * t).max(0.0).sqrt(),
			"Back" => 2.70158 * t * t * t - 1.70158 * t * t,
			"Elastic" => {
				if t <= 0.0 || t >= 1.0 {
					t
				} else {
					-(2f32.powf(10.0 * t - 10.0)) * ((t * 10.0 - 10.75) * std::f32::consts::TAU / 3.0).sin()
				}
			}
			"Bounce" => 1.0 - bounce_out(1.0 - t),
			_ => t,
		}
	};
	match direction.unwrap_or("Out") {
		"In" => ease_in(t),
		"InOut" => {
			if t < 0.5 {
				ease_in(2.0 * t) * 0.5
			} else {
				1.0 - ease_in(2.0 - 2.0 * t) * 0.5
			}
		}
		_ => 1.0 - ease_in(1.0 - t),
	}
}

fn bounce_out(t: f32) -> f32 {
	let (n, d) = (7.5625, 2.75);
	if t < 1.0 / d {
		n * t * t
	} else if t < 2.0 / d {
		let t = t - 1.5 / d;
		n * t * t + 0.75
	} else if t < 2.5 / d {
		let t = t - 2.25 / d;
		n * t * t + 0.9375
	} else {
		let t = t - 2.625 / d;
		n * t * t + 0.984375
	}
}

/// Every instance at a dotted path from the file's root (siblings may share a name; `*` is every
/// child: `Lighting.*`, all that is in Lighting); the empty path is everything drawn (the document's
/// roots).
pub fn resolve(document: &Document, path: &str) -> Result<Vec<Ref>> {
	if path.trim().is_empty() {
		return Ok(document.roots.clone());
	}
	let segments = super::load::split_path(path)?;
	let mut current = vec![document.dom.root_ref()];
	for segment in &segments {
		let mut next = Vec::new();
		for referent in &current {
			let Some(instance) = document.dom.get_by_ref(*referent) else {
				continue;
			};
			next.extend(instance.children().iter().copied().filter(|&child| segment == "*" || document.dom.get_by_ref(child).is_some_and(|child| &child.name == segment)));
		}
		// a name that is not there is a mistake; every child of what has none is nothing
		if next.is_empty() && segment != "*" {
			bail!("playback: no instance {path:?} ({segment:?} not found)");
		}
		current = next;
	}
	Ok(current)
}

/// [`resolve`] for many paths of one document: each parent's children by name indexed at its first
/// lookup, each path found once (a cutscene's 17,000 actions name parts in a folder of 3,000: a scan
/// of the folder per action took a second a document).
struct Paths<'d> {
	document: &'d Document,
	cache: std::cell::RefCell<PathCache>,
}

/// What [`Paths`] has found: each parent's children by name, and each path (a live scene keeps it from take to take
/// while no instance comes: [`live`]).
#[derive(Default)]
struct PathCache {
	children: std::collections::HashMap<Ref, std::collections::HashMap<String, Vec<Ref>>>,
	found: std::collections::HashMap<String, Vec<Ref>>,
}

impl<'d> Paths<'d> {
	fn new(document: &'d Document) -> Self {
		Self::with(document, PathCache::default())
	}

	fn with(document: &'d Document, cache: PathCache) -> Self {
		Self { document, cache: std::cell::RefCell::new(cache) }
	}

	fn into_cache(self) -> PathCache {
		self.cache.into_inner()
	}

	/// What `path` names, as [`resolve`] finds it.
	fn get(&self, path: &str) -> Result<Vec<Ref>> {
		if let Some(found) = self.cache.borrow().found.get(path) {
			return Ok(found.clone());
		}
		let document = self.document;
		if path.trim().is_empty() {
			return Ok(document.roots.clone());
		}
		let segments = super::load::split_path(path)?;
		let mut current = vec![document.dom.root_ref()];
		for segment in &segments {
			let mut next = Vec::new();
			for &referent in &current {
				let Some(instance) = document.dom.get_by_ref(referent) else {
					continue;
				};
				if segment == "*" {
					next.extend(instance.children().iter().copied());
					continue;
				}
				let mut cache = self.cache.borrow_mut();
				let by_name = cache.children.entry(referent).or_insert_with(|| {
					let mut by_name: std::collections::HashMap<String, Vec<Ref>> = std::collections::HashMap::new();
					for &child in instance.children() {
						if let Some(child_instance) = document.dom.get_by_ref(child) {
							by_name.entry(child_instance.name.clone()).or_default().push(child);
						}
					}
					by_name
				});
				if let Some(named) = by_name.get(segment.as_str()) {
					next.extend(named.iter().copied());
				}
			}
			// a name that is not there is a mistake; every child of what has none is nothing
			if next.is_empty() && segment != "*" {
				bail!("playback: no instance {path:?} ({segment:?} not found)");
			}
			current = next;
		}
		self.cache.borrow_mut().found.insert(path.to_string(), current.clone());
		Ok(current)
	}

	/// An action's new parent: the first instance at `path`, or none for "" and "nil".
	fn parent(&self, path: &str) -> Result<Ref> {
		let path = path.trim();
		if path.is_empty() || path == "nil" {
			return Ok(Ref::none());
		}
		self.get(path)?.first().copied().with_context(|| format!("playback: no parent {path:?}"))
	}
}

/// When each of `instances` is in the world while the playback parents things elsewhere (`parents`, each
/// instance's (time, new parent; none out of the world) in time order): (time, in the world) from `start`,
/// a change at every parenting that moves it in or out, for those whose own or an ancestor's parent the
/// playback sets; the rest are left out.
fn world_spans(document: &Document, parents: &[(Ref, Vec<(f32, Ref)>)], start: f32, instances: impl Iterator<Item = Ref>) -> Vec<(Ref, Vec<(f32, bool)>)> {
	if parents.is_empty() {
		return Vec::new();
	}
	let moved: std::collections::HashMap<Ref, &[(f32, Ref)]> = parents.iter().map(|(referent, events)| (*referent, events.as_slice())).collect();
	let mut times: Vec<f32> = parents.iter().flat_map(|(_, events)| events.iter().map(|&(time, _)| time)).filter(|&time| time > start).collect();
	times.sort_by(f32::total_cmp);
	times.dedup();
	// the parent at `time`: the last one the playback gave at or before it, else the file's
	let parent_at = |referent: Ref, time: f32| -> Ref {
		match moved.get(&referent).and_then(|events| events.iter().rev().find(|&&(at, _)| at <= time + 1e-6)) {
			Some(&(_, parent)) => parent,
			None => document.dom.get_by_ref(referent).map_or(Ref::none(), |instance| instance.parent()),
		}
	};
	let in_world = |referent: Ref, time: f32| -> bool {
		let mut current = referent;
		for _ in 0..4096 {
			if document.roots.contains(&current) {
				return true;
			}
			current = parent_at(current, time);
			if current.is_none() {
				return false;
			}
		}
		false
	};
	let mut out = Vec::new();
	for referent in instances {
		// only what has the playback's parenting in its line
		let mut current = referent;
		let mut touched = false;
		while current.is_some() {
			if moved.contains_key(&current) {
				touched = true;
				break;
			}
			current = document.dom.get_by_ref(current).map_or(Ref::none(), |instance| instance.parent());
		}
		if !touched {
			continue;
		}
		let mut spans = vec![(start, in_world(referent, start))];
		for &time in &times {
			let inside = in_world(referent, time);
			if spans.last().is_some_and(|&(_, last)| last != inside) {
				spans.push((time, inside));
			}
		}
		if spans.len() > 1 {
			out.push((referent, spans));
		}
	}
	out
}

/// Whether a client runs nothing of an instance of `class` out of the world, and starts it afresh back in
/// ([`Timeline::in_world`]): emitters, trails, beams and the legacy Fire, Smoke and Sparkles; an Explosion
/// goes off again ([`Timeline::goes_off_entering`]). A ForceField back in fades in as a new one does
/// ([`Resolved::forcefield_onset`]).
fn world_runs(class: &str) -> bool {
	matches!(class, "ParticleEmitter" | "Trail" | "Beam" | "Fire" | "Smoke" | "Sparkles" | "Explosion")
}

fn descendants(document: &Document, referent: Ref) -> Vec<Ref> {
	let mut list = Vec::new();
	let mut stack = vec![referent];
	while let Some(current) = stack.pop() {
		list.push(current);
		if let Some(instance) = document.dom.get_by_ref(current) {
			stack.extend(instance.children().iter().copied());
		}
	}
	list
}

fn affine(components: &[f32], rest: Affine3A) -> Result<Affine3A> {
	match components.len() {
		3 => Ok(Affine3A::from_mat3_translation(rest.matrix3.into(), Vec3::new(components[0], components[1], components[2]))),
		12 => Ok(cframe_transform(components.try_into()?)),
		count => bail!("playback: a CFrame has 3 or 12 numbers, not {count}"),
	}
}

/// A Roblox CFrame's 12 numbers (position, then the rotation by rows) as a transform.
pub fn cframe_transform(c: &[f32; 12]) -> Affine3A {
	let matrix = glam::Mat3::from_cols(Vec3::new(c[3], c[6], c[9]), Vec3::new(c[4], c[7], c[10]), Vec3::new(c[5], c[8], c[11]));
	Affine3A::from_mat3_translation(matrix, Vec3::new(c[0], c[1], c[2]))
}

/// A transform as a Roblox CFrame's 12 numbers (position, then the rotation by rows).
pub fn transform_cframe(transform: &Affine3A) -> [f32; 12] {
	let (m, p) = (transform.matrix3, transform.translation);
	[p.x, p.y, p.z, m.x_axis.x, m.y_axis.x, m.z_axis.x, m.x_axis.y, m.y_axis.y, m.z_axis.y, m.x_axis.z, m.y_axis.z, m.z_axis.z]
}

/// A rotation without scale (an odd CFrame may carry some), for slerping.
fn rotation(transform: &Affine3A) -> Quat {
	let m = transform.matrix3;
	let x = Vec3::from(m.x_axis).normalize_or(Vec3::X);
	let y = Vec3::from(m.y_axis);
	let z = x.cross(y).normalize_or(Vec3::Z);
	Quat::from_mat3(&glam::Mat3::from_cols(x, z.cross(x), z))
}

/// `alpha` of the way from `a` to `b`: the position lerped, the rotation slerped. What a motion draws
/// between two keys, and a camera track ([`crate::video::track_camera`]) the same way, so a camera that
/// rides a moving part stays where it is on the part.
pub fn between(a: &Affine3A, b: &Affine3A, alpha: f32) -> Affine3A {
	let position = Vec3::from(a.translation).lerp(Vec3::from(b.translation), alpha);
	Affine3A::from_rotation_translation(rotation(a).slerp(rotation(b), alpha), position)
}

/// Marks the emitters whose texture a Roblox client still draws from its first pack at `time`
/// ([`Playback::texture_streaming`]): those whose texture first left any emitter (`firsts`, each
/// emitter's first emission) less than `window` seconds before.
fn streamed_textures(emitters: &mut [super::particles::ParticleEmitter], firsts: &[Option<f32>], time: f32, window: f32) {
	let mut first_of: std::collections::HashMap<&str, f32> = std::collections::HashMap::new();
	for (emitter, first) in emitters.iter().zip(firsts) {
		if let (Some(texture), Some(first)) = (emitter.texture.as_deref(), *first) {
			let entry = first_of.entry(texture).or_insert(first);
			*entry = entry.min(first);
		}
	}
	let fresh: std::collections::HashSet<String> = first_of.into_iter().filter(|&(_, first)| first <= time + 1e-6 && time - first < window).map(|(texture, _)| texture.to_string()).collect();
	for emitter in emitters.iter_mut() {
		emitter.first_pack = emitter.texture.as_deref().is_some_and(|texture| fresh.contains(texture));
	}
}

/// The last world update before `time`: the playback's frames, else the 1/60 s grid ([`frame_times`]);
/// `time` itself when there is none. A recorded key at `time` held its value up to this update.
pub fn update_before(frames: Option<&[f32]>, time: f32) -> f32 {
	match frames {
		Some(frames) => match frames.partition_point(|&frame| frame < time - 1e-5) {
			0 => time,
			index => frames[index - 1],
		},
		// in f64: a key minutes in is closer to its update than f32 tells apart
		None => (((f64::from(time) - 1e-5) * f64::from(FRAME_RATE)).floor() / f64::from(FRAME_RATE)) as f32,
	}
}

/// A target's resolved motion: its keys as world transforms and its pose at rest.
#[derive(Clone, Debug, PartialEq)]
struct Track {
	referent: Ref,
	rest: Affine3A,
	keys: Vec<(f32, Affine3A, Option<String>, Option<String>)>,
	/// [`Motion::physics_from`]
	physics_from: Option<f32>,
}

impl Track {
	/// The target's world CFrame at `t`: its first key before the first, its last after the last,
	/// position lerped and rotation slerped between, eased by the later key; between equal keys
	/// exactly that key.
	fn pose(&self, t: f32) -> Affine3A {
		let Some(first) = self.keys.first() else {
			return self.rest;
		};
		if t <= first.0 {
			return first.1;
		}
		let len = self.keys.len();
		if t > self.keys[len - 1].0 {
			return self.keys[len - 1].1;
		}
		let index = if len >= 2 && self.keys[len - 2].0 < t {
			len - 1
		} else {
			self.keys.partition_point(|key| key.0 < t)
		};
		let ((t0, a, ..), (t1, b, easing, direction)) = (&self.keys[index - 1], &self.keys[index]);
		// a key held (a recording leaves out the frames a part stood still in) stays put: a lerp of
		// a key with itself lands a last bit off it at some moments, and the rotation rebuilt from
		// its quaternion a little off the key's own (rock unions held still for a second shaded a
		// few hundred pixels 1-6 levels differently from frame to frame, an edge pixel 171)
		if a == b {
			return *a;
		}
		let alpha = if t1 - t0 > 1e-6 { ease((t - t0) / (t1 - t0), easing.as_deref(), direction.as_deref()) } else { 1.0 };
		between(a, b, alpha)
	}

	/// Like [`Track::pose`], advancing a monotonic key cursor in O(1) amortized across sorted `t`.
	fn pose_cursor(&self, t: f32, cursor: &mut usize) -> Affine3A {
		let Some(first) = self.keys.first() else {
			return self.rest;
		};
		if t <= first.0 {
			return first.1;
		}
		while *cursor < self.keys.len() && self.keys[*cursor].0 < t {
			*cursor += 1;
		}
		let index = *cursor;
		if index >= self.keys.len() {
			return self.keys[self.keys.len() - 1].1;
		}
		let ((t0, a, ..), (t1, b, easing, direction)) = (&self.keys[index - 1], &self.keys[index]);
		if a == b {
			return *a;
		}
		let alpha = if t1 - t0 > 1e-6 { ease((t - t0) / (t1 - t0), easing.as_deref(), direction.as_deref()) } else { 1.0 };
		between(a, b, alpha)
	}

	/// What the motion does to everything under the target at `t` (its pose over its rest).
	fn delta(&self, t: f32) -> Affine3A {
		self.pose(t) * self.rest.inverse()
	}
}

/// An instance's world CFrame in the file: a part's CFrame, an attachment's (its parent's times its
/// own), a model's pivot (WorldPivot, else its PrimaryPart's CFrame, else the centre of its parts).
pub fn rest_cframe(document: &Document, referent: Ref) -> Option<Affine3A> {
	let instance = document.dom.get_by_ref(referent)?;
	if props::is_a(instance, "Attachment") {
		return super::beams::world_cframe(document, referent);
	}
	if props::is_a(instance, "BasePart") {
		return props::cframe(instance, "CFrame");
	}
	if props::is_a(instance, "PVInstance") || instance.class == "Folder" {
		if let Some(pivot) = props::cframe(instance, "WorldPivotData") {
			return Some(pivot);
		}
		if let Some(primary) = props::reference(instance, "PrimaryPart").and_then(|part| document.dom.get_by_ref(part)).and_then(|part| props::cframe(part, "CFrame")) {
			return Some(primary);
		}
		let centers: Vec<Vec3> = descendants(document, referent)
			.into_iter()
			.filter_map(|child| document.dom.get_by_ref(child))
			.filter(|child| props::is_a(child, "BasePart"))
			.filter_map(|part| props::cframe(part, "CFrame").map(|cframe| Vec3::from(cframe.translation)))
			.collect();
		if centers.is_empty() {
			return Some(Affine3A::IDENTITY);
		}
		let (min, max) = centers.iter().fold((Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)), |(min, max), center| (min.min(*center), max.max(*center)));
		return Some(Affine3A::from_translation((min + max) * 0.5));
	}
	None
}

/// The world updates of a playback up to `end`: its frame times (finite and sorted in ascending
/// time order), or every 1/60 s from 0, and every 1/60 s of the prewarm before 0.
fn frame_times(frames: Option<&[f32]>, end: f32, prewarm: f32) -> Vec<f32> {
	let mut times: Vec<f32> = (1..=(prewarm.max(0.0) * FRAME_RATE).ceil() as usize).rev().map(|index| -(index as f32) / FRAME_RATE).collect();
	match frames {
		Some(frames) => {
			let mut recorded: Vec<f32> = frames.iter().copied().filter(|&time| time.is_finite() && time >= 0.0 && time <= end + 1e-4).collect();
			recorded.sort_by(f32::total_cmp);
			times.extend(recorded);
		}
		None => times.extend((0..=(end.max(0.0) * FRAME_RATE + 1e-3).floor() as usize).map(|index| index as f32 / FRAME_RATE)),
	}
	times
}

/// The time an event happens: the first frame at or after it (events between frames wait for the
/// next one, as a script's do). `frames` is sorted in ascending time order.
fn quantize(frames: &[f32], time: f32) -> f32 {
	let target = time - 1e-5;
	if let Some(&last) = frames.last() {
		if last < target {
			return time;
		}
		if frames.len() >= 2 && frames[frames.len() - 2] < target {
			return last;
		}
	}
	let index = frames.partition_point(|&frame| frame < target);
	frames.get(index).copied().unwrap_or(time)
}

/// When a TimeScale set at `time` starts to count: the frame before the one it is set in, whose
/// step it already governs (particle-emission emit-times, timescale-change: frozen particles are a
/// frame younger than the frame they were frozen in).
fn quantize_step(frames: &[f32], time: f32) -> f32 {
	let index = frames.partition_point(|&frame| frame < time - 1e-5);
	if index < frames.len() { frames[index.saturating_sub(1)] } else { time }
}

/// The client's device a recording says it ran on: its folder's `summary.json` (`r-engine record` writes it with the recording)
/// holds the client profile it ran with, when it had one.
fn recorded_device(folder: &std::path::Path) -> Option<String> {
	let summary: serde_json::Value = serde_json::from_slice(&std::fs::read(folder.join("summary.json")).ok()?).ok()?;
	summary["clientProfile"]["profile"]["device"]["kind"].as_str().map(str::to_string)
}

/// A JSON value as the Variant of the type `existing` has (the property's current value or default):
/// UDim2s are `[xScale, xOffset, yScale, yOffset]`, UDims `[scale, offset]` and Rects `[minX, minY,
/// maxX, maxY]` (a GUI's sizes, placements and image rects, as a SurfaceGui's content animates them;
/// offsets round to whole pixels, as Roblox stores them). A property keeps its type, as in Roblox,
/// where `Size = "big"` is an error: a value its type cannot take is one here too, never stored (r-object's
/// readers would draw the property's default, and rbx_binary refuses a GUI holding it: guis::content).
pub(crate) fn variant(value: &serde_json::Value, existing: Option<&Variant>) -> Result<Variant> {
	use rbx_dom_weak::types::{BrickColor, Color3, Color3uint8, ColorSequence, ColorSequenceKeypoint, Content, ContentId, EnumItem, NumberRange, NumberSequence, NumberSequenceKeypoint, Rect, UDim, UDim2, Vector2, Vector3};
	let numbers = |value: &serde_json::Value| -> Option<Vec<f32>> { value.as_array().map(|array| array.iter().filter_map(nonfinite::number).map(|item| item as f32).collect()) };
	// "nan", "inf" and "-inf" are numbers where the property is one
	let spelled = match (value, existing) {
		(serde_json::Value::String(text), Some(Variant::Float32(_))) => nonfinite::word(text).map(|number| Variant::Float32(number as f32)),
		(serde_json::Value::String(text), Some(Variant::Float64(_))) => nonfinite::word(text).map(Variant::Float64),
		(serde_json::Value::String(text), Some(Variant::NumberSequence(_))) => nonfinite::word(text)
			.map(|number| NumberSequence { keypoints: vec![NumberSequenceKeypoint::new(0.0, number as f32, 0.0), NumberSequenceKeypoint::new(1.0, number as f32, 0.0)] }.into()),
		_ => None,
	};
	if let Some(converted) = spelled {
		return Ok(converted);
	}
	let converted = match (value, existing) {
		(serde_json::Value::Bool(flag), _) => Variant::Bool(*flag),
		(serde_json::Value::Number(number), existing) => {
			let number = number.as_f64().unwrap_or_default();
			match existing {
				Some(Variant::Float64(_)) => Variant::Float64(number),
				Some(Variant::Int32(_)) => Variant::Int32(number as i32),
				Some(Variant::Int64(_)) => Variant::Int64(number as i64),
				Some(Variant::NumberSequence(_)) => NumberSequence { keypoints: vec![NumberSequenceKeypoint::new(0.0, number as f32, 0.0), NumberSequenceKeypoint::new(1.0, number as f32, 0.0)] }.into(),
				Some(Variant::NumberRange(_)) => NumberRange::new(number as f32, number as f32).into(),
				Some(Variant::Enum(_)) => rbx_dom_weak::types::Enum::from_u32(number as u32).into(),
				Some(Variant::EnumItem(item)) => EnumItem { ty: item.ty.clone(), value: number as u32 }.into(),
				Some(Variant::BrickColor(_)) => match BrickColor::from_number(number as u16) {
					Some(color) => color.into(),
					None => bail!("{} is not a BrickColor number", shown(value)),
				},
				// text, as Luau writes a number given to a string property (`Text = 5` shows "5")
				Some(Variant::String(_)) => Variant::String(number.to_string()),
				_ => Variant::Float32(number as f32),
			}
		}
		(serde_json::Value::String(text), existing) => match existing {
			// "" clears it, as `Image = ""` leaves ImageContent none
			Some(Variant::Content(_)) if text.trim().is_empty() => Content::none().into(),
			Some(Variant::Content(_)) => Content::from_uri(text.as_str()).into(),
			Some(Variant::ContentId(_)) => ContentId::from(text.as_str()).into(),
			_ => Variant::String(text.clone()),
		},
		// sequences: [[time, value, envelope], ...] or [[time, r, g, b], ...]
		(serde_json::Value::Array(items), existing) if items.first().is_some_and(|item| item.is_array()) => {
			let rows: Vec<Vec<f32>> = items.iter().map(|item| numbers(item).unwrap_or_default()).collect();
			match existing {
				Some(Variant::ColorSequence(_)) => {
					if rows.iter().any(|row| row.len() < 4) {
						bail!("playback: a ColorSequence key is [time, r, g, b]");
					}
					ColorSequence { keypoints: rows.iter().map(|row| ColorSequenceKeypoint::new(row[0], Color3::new(row[1], row[2], row[3]))).collect() }.into()
				}
				_ => {
					if rows.iter().any(|row| row.len() < 2) {
						bail!("playback: a NumberSequence key is [time, value, envelope]");
					}
					NumberSequence { keypoints: rows.iter().map(|row| NumberSequenceKeypoint::new(row[0], row[1], row.get(2).copied().unwrap_or(0.0))).collect() }.into()
				}
			}
		}
		(serde_json::Value::Array(_), existing) => {
			let numbers = numbers(value).unwrap_or_default();
			match (numbers.len(), existing) {
				(2, Some(Variant::NumberRange(_))) => NumberRange::new(numbers[0], numbers[1]).into(),
				(2, Some(Variant::UDim(_))) => UDim::new(numbers[0], numbers[1].round() as i32).into(),
				(4, Some(Variant::UDim2(_))) => UDim2::new(UDim::new(numbers[0], numbers[1].round() as i32), UDim::new(numbers[2], numbers[3].round() as i32)).into(),
				(4, Some(Variant::Rect(_))) => Rect::new(Vector2::new(numbers[0], numbers[1]), Vector2::new(numbers[2], numbers[3])).into(),
				(2, Some(Variant::Vector2(_))) => Vector2::new(numbers[0], numbers[1]).into(),
				(3, Some(Variant::ColorSequence(_))) => {
					let color = Color3::new(numbers[0], numbers[1], numbers[2]);
					ColorSequence { keypoints: vec![ColorSequenceKeypoint::new(0.0, color), ColorSequenceKeypoint::new(1.0, color)] }.into()
				}
				// (a team's colour in recordings: its Color3, the palette's nearest one)
				(3, Some(Variant::BrickColor(_))) => nearest_brick_color([numbers[0], numbers[1], numbers[2]]).into(),
				(3, Some(Variant::Color3(_))) => Color3::new(numbers[0], numbers[1], numbers[2]).into(),
				(3, Some(Variant::Color3uint8(_))) => Color3uint8::new((numbers[0] * 255.0).round() as u8, (numbers[1] * 255.0).round() as u8, (numbers[2] * 255.0).round() as u8).into(),
				(3, _) => Vector3::new(numbers[0], numbers[1], numbers[2]).into(),
				// a model's pivot (WorldPivotData) holds an optional one
				(12, Some(Variant::OptionalCFrame(_))) => Variant::OptionalCFrame(Some(crate::scene::build::cframe(affine(&numbers, Affine3A::IDENTITY)?))),
				(12, _) => crate::scene::build::cframe(affine(&numbers, Affine3A::IDENTITY)?).into(),
				(_, Some(existing)) => bail!("{} is not {}", shown(value), takes(existing)),
				(count, None) => bail!("playback: a value of {count} numbers"),
			}
		}
		(other, _) => bail!("playback: cannot set {other}"),
	};
	if let Some(existing) = existing
		&& converted.ty() != existing.ty()
	{
		bail!("{} is not {}", shown(value), takes(existing));
	}
	Ok(converted)
}

/// The BrickColor nearest a colour (0..1 components).
fn nearest_brick_color(color: [f32; 3]) -> rbx_dom_weak::types::BrickColor {
	use rbx_dom_weak::types::BrickColor;
	let distance = |brick: &BrickColor| {
		let rgb = brick.to_color3uint8();
		[rgb.r, rgb.g, rgb.b].into_iter().zip(color).map(|(have, want)| (have as f32 / 255.0 - want).powi(2)).sum::<f32>()
	};
	(1..=1100u16).filter_map(BrickColor::from_number).min_by(|a, b| distance(a).total_cmp(&distance(b))).unwrap_or(BrickColor::MediumStoneGrey)
}

/// A playback value as messages quote it: text in quotes, anything else as JSON.
fn shown(value: &serde_json::Value) -> String {
	match value {
		serde_json::Value::String(text) => format!("{text:?}"),
		other => other.to_string(),
	}
}

/// What a property of `existing`'s type takes in a playback, for messages.
fn takes(existing: &Variant) -> String {
	match existing {
		Variant::UDim2(_) => "a UDim2 ([xScale, xOffset, yScale, yOffset])".into(),
		Variant::UDim(_) => "a UDim ([scale, offset])".into(),
		Variant::Rect(_) => "a Rect ([minX, minY, maxX, maxY])".into(),
		Variant::Vector2(_) => "a Vector2 ([x, y])".into(),
		Variant::Vector3(_) => "a Vector3 ([x, y, z])".into(),
		Variant::Color3(_) | Variant::Color3uint8(_) => "a Color3 ([r, g, b] from 0 to 1, or #rrggbb)".into(),
		Variant::CFrame(_) | Variant::OptionalCFrame(_) => "a CFrame (its 12 numbers, x, y, z, R00 ... R22)".into(),
		Variant::NumberSequence(_) => "a NumberSequence (a number, or [[time, value, envelope], ...])".into(),
		Variant::ColorSequence(_) => "a ColorSequence ([r, g, b], or [[time, r, g, b], ...])".into(),
		Variant::NumberRange(_) => "a NumberRange (a number, or [min, max])".into(),
		Variant::Bool(_) => "a bool (true or false)".into(),
		Variant::Float32(_) | Variant::Float64(_) | Variant::Int32(_) | Variant::Int64(_) => "a number".into(),
		Variant::Enum(_) | Variant::EnumItem(_) => "an enum (its item's number)".into(),
		Variant::String(_) => "text".into(),
		Variant::Content(_) | Variant::ContentId(_) => "content (a URI, \"\" for none)".into(),
		other => format!("a {:?}", other.ty()),
	}
}

/// A keyframe tween's value at `time`: its first key's before it, its last key's after it, eased
/// between; keys relative to the property's value in the file (`initial`) taken from it.
#[cfg(test)]
fn tween_at(tween: &Tween, time: f32, initial: Option<&serde_json::Value>) -> Option<serde_json::Value> {
	let mut keys: Vec<&TweenKey> = tween.keys.iter().collect();
	keys.sort_by(|a, b| a.at.total_cmp(&b.at));
	let value = |key: &TweenKey| resolved_value(&key.value, initial, initial).unwrap_or_else(|| key.value.clone());
	let first = keys.first()?;
	if time <= first.at {
		return Some(value(first));
	}
	Some(match keys.windows(2).find(|pair| time <= pair[1].at) {
		Some(pair) => {
			let span = pair[1].at - pair[0].at;
			let alpha = if span > 1e-6 { ease((time - pair[0].at) / span, pair[1].easing.as_deref(), pair[1].direction.as_deref()) } else { 1.0 };
			lerp_value(&value(pair[0]), &value(pair[1]), alpha)
		}
		None => value(keys[keys.len() - 1]),
	})
}

/// A property value between two keys (numbers, vectors, colours, sequences key by key; a CFrame's
/// position lerped and its rotation slerped, as CFrame:Lerp), `alpha` of the way; anything else
/// changes at the end.
fn lerp_value(a: &serde_json::Value, b: &serde_json::Value, alpha: f32) -> serde_json::Value {
	let cframe = |value: &serde_json::Value| -> Option<Affine3A> {
		let numbers: Vec<f32> = value.as_array().filter(|array| array.len() == 12)?.iter().map(|item| item.as_f64().map(|item| item as f32)).collect::<Option<_>>()?;
		affine(&numbers, Affine3A::IDENTITY).ok()
	};
	match (a, b) {
		(serde_json::Value::Number(a), serde_json::Value::Number(b)) => {
			let (a, b) = (a.as_f64().unwrap_or_default(), b.as_f64().unwrap_or_default());
			serde_json::json!(a + (b - a) * alpha as f64)
		}
		// a skewed CFrame (a window camera's: scene::guis) has no rotation to slerp: its numbers are
		// lerped one by one below, so it stays as skewed as its keys
		(serde_json::Value::Array(_), serde_json::Value::Array(_)) if cframe(a).is_some_and(|from| !skewed(&from)) && cframe(b).is_some_and(|to| !skewed(&to)) => {
			let (from, to) = (cframe(a).unwrap_or_default(), cframe(b).unwrap_or_default());
			let position = Vec3::from(from.translation).lerp(Vec3::from(to.translation), alpha);
			cframe_json(Affine3A::from_rotation_translation(rotation(&from).slerp(rotation(&to), alpha), position))
		}
		(serde_json::Value::Array(a), serde_json::Value::Array(b)) if a.len() == b.len() => {
			serde_json::Value::Array(a.iter().zip(b).map(|(a, b)| lerp_value(a, b, alpha)).collect())
		}
		_ => if alpha < 1.0 { a.clone() } else { b.clone() },
	}
}

/// Whether a CFrame's axes are off unit length or square (a window camera's skewed CFrame).
pub(crate) fn skewed(cframe: &Affine3A) -> bool {
	let m = cframe.matrix3;
	let (x, y, z) = (Vec3::from(m.x_axis), Vec3::from(m.y_axis), Vec3::from(m.z_axis));
	[x, y, z].iter().any(|axis| (axis.length() - 1.0).abs() > 0.01) || x.dot(y).abs() > 0.01 || y.dot(z).abs() > 0.01 || z.dot(x).abs() > 0.01
}

/// A CFrame as a playback value: `CFrame.new(x, y, z, R00, R01, R02, R10, R11, R12, R20, R21, R22)`'s numbers.
fn cframe_json(cframe: Affine3A) -> serde_json::Value {
	let (m, t) = (cframe.matrix3, cframe.translation);
	serde_json::json!([t.x, t.y, t.z, m.x_axis.x, m.y_axis.x, m.z_axis.x, m.x_axis.y, m.y_axis.y, m.z_axis.y, m.x_axis.z, m.y_axis.z, m.z_axis.z])
}

/// A property's value as the file holds it (or its class's default), as a playback value: what a
/// tween starts from when nothing changed the property before, and `{"initial": true}`. A content
/// value is the URI drawn from either of its names ("" for none).
pub(crate) fn authored(instance: &Instance, property: &str) -> Option<serde_json::Value> {
	use serde_json::json;
	if let Some(names) = super::load::content_names(instance.class.as_str(), property) {
		return Some(json!(props::content(instance, &[names.content, names.legacy]).unwrap_or_default()));
	}
	let number = |value: f32| nonfinite::json(value as f64);
	let numbers = |values: &[f32]| serde_json::Value::Array(values.iter().map(|&value| number(value)).collect());
	let value = props::get(instance, property)?;
	if nonfinite::holds(value) {
		match value {
			Variant::Float32(value) => return Some(number(*value)),
			Variant::Float64(value) => return Some(nonfinite::json(*value)),
			Variant::Color3(color) => return Some(numbers(&[color.r, color.g, color.b])),
			Variant::Vector2(vector) => return Some(numbers(&[vector.x, vector.y])),
			Variant::UDim(udim) => return Some(numbers(&[udim.scale, udim.offset as f32])),
			Variant::UDim2(udim) => return Some(numbers(&[udim.x.scale, udim.x.offset as f32, udim.y.scale, udim.y.offset as f32])),
			Variant::NumberSequence(sequence) => return Some(sequence.keypoints.iter().map(|key| numbers(&[key.time, key.value, key.envelope])).collect()),
			Variant::ColorSequence(sequence) => return Some(sequence.keypoints.iter().map(|key| numbers(&[key.time, key.color.r, key.color.g, key.color.b])).collect()),
			_ => {}
		}
	}
	Some(match value {
		Variant::Bool(value) => json!(value),
		Variant::Float32(value) => json!(value),
		Variant::Float64(value) => json!(value),
		Variant::Int32(value) => json!(value),
		Variant::Int64(value) => json!(value),
		Variant::Enum(value) => json!(value.to_u32()),
		Variant::Color3(color) => json!([color.r, color.g, color.b]),
		Variant::Color3uint8(color) => json!([color.r as f32 / 255.0, color.g as f32 / 255.0, color.b as f32 / 255.0]),
		Variant::Vector3(vector) => json!([vector.x, vector.y, vector.z]),
		Variant::Vector2(vector) => json!([vector.x, vector.y]),
		Variant::UDim(udim) => json!([udim.scale, udim.offset]),
		Variant::UDim2(udim) => json!([udim.x.scale, udim.x.offset, udim.y.scale, udim.y.offset]),
		Variant::Rect(rect) => json!([rect.min.x, rect.min.y, rect.max.x, rect.max.y]),
		Variant::NumberRange(range) => json!([range.min, range.max]),
		Variant::NumberSequence(sequence) => json!(sequence.keypoints.iter().map(|key| [key.time, key.value, key.envelope]).collect::<Vec<_>>()),
		Variant::ColorSequence(sequence) => json!(sequence.keypoints.iter().map(|key| [key.time, key.color.r, key.color.g, key.color.b]).collect::<Vec<_>>()),
		Variant::CFrame(_) | Variant::OptionalCFrame(_) => cframe_json(props::cframe(instance, property)?),
		Variant::String(text) => json!(text),
		Variant::ContentId(id) => json!(id.as_str()),
		Variant::Content(content) => json!(content.as_uri().unwrap_or_default()),
		_ => return None,
	})
}

/// A playback value as the property then takes it: `{"add": x}` added to `current` (a number, or a
/// vector or colour component by component; a number adds to every component), `{"initial": true}`
/// its value in the file, anything else as it is. None when there is nothing to add to.
fn resolved_value(value: &serde_json::Value, current: Option<&serde_json::Value>, initial: Option<&serde_json::Value>) -> Option<serde_json::Value> {
	fn added(base: &serde_json::Value, add: &serde_json::Value) -> serde_json::Value {
		match (base, add) {
			(serde_json::Value::Number(a), serde_json::Value::Number(b)) => serde_json::json!(a.as_f64().unwrap_or_default() + b.as_f64().unwrap_or_default()),
			(serde_json::Value::Array(a), serde_json::Value::Array(b)) if a.len() == b.len() => serde_json::Value::Array(a.iter().zip(b).map(|(a, b)| added(a, b)).collect()),
			(serde_json::Value::Array(a), serde_json::Value::Number(_)) => serde_json::Value::Array(a.iter().map(|a| added(a, add)).collect()),
			_ => base.clone(),
		}
	}
	match value {
		serde_json::Value::Object(map) if map.get("initial").and_then(|flag| flag.as_bool()) == Some(true) => initial.cloned(),
		serde_json::Value::Object(map) if map.contains_key("add") => Some(added(current.or(initial)?, &map["add"])),
		other => Some(other.clone()),
	}
}

/// A TweenService tween's value `elapsed` seconds into one of its iterations from `from` (to `to`, and
/// back again within the iteration when it reverses), held at the iteration's end past it.
fn tweened(tween: &Tween, from: &serde_json::Value, elapsed: f32, initial: Option<&serde_json::Value>) -> serde_json::Value {
	let to = tween.to.as_ref().and_then(|to| resolved_value(to, Some(from), initial)).unwrap_or_else(|| from.clone());
	let duration = tween.duration.max(0.0);
	let cycle = tween_cycle(tween);
	if duration <= 0.0 || elapsed >= cycle {
		return if tween.reverses { from.clone() } else { to };
	}
	let elapsed = elapsed.max(0.0);
	// reversing, time carries through the turn: the way back is the same curve traced backwards
	let progress = if elapsed <= duration { elapsed / duration } else { 2.0 - elapsed / duration };
	lerp_value(from, &to, ease(progress, Some(tween.easing.as_deref().unwrap_or("Quad")), Some(tween.direction.as_deref().unwrap_or("Out"))))
}

/// One iteration of a TweenService tween: its duration, twice that when it reverses.
fn tween_cycle(tween: &Tween) -> f32 {
	tween.duration.max(0.0) * if tween.reverses { 2.0 } else { 1.0 }
}

/// One `to` tween of one value alone, from `from`, stepped on the 1/60 s grid as a playback steps it ([`Running`]): what
/// `r-object scene`'s `tween` op writes as its clock moves, so a scene stepped to a moment holds what `r-object render --time` of
/// the same tween in a playback draws. Worked out once to `until` seconds.
pub(crate) struct LoneTween {
	channel: Channel,
	until: f32,
}

impl LoneTween {
	pub(crate) fn new(tween: Tween, from: serde_json::Value, until: f32) -> Self {
		let grid = frame_times(None, until, 0.0);
		let start = quantize(&grid, tween.at);
		let mut channel = Channel {
			referent: Ref::none(),
			property: "",
			alias: None,
			initial: Some(from),
			events: vec![(start, Event::Tween(std::sync::Arc::new(tween)))],
			keyframes: None,
			sorted_keyframes: Vec::new(),
			states: Vec::new(),
			done: 0,
			tweens: false,
		};
		channel.finalize(&grid);
		Self { channel, until }
	}

	/// The value at `time`; None before the tween is played and while its delay runs.
	pub(crate) fn at(&self, time: f32) -> Option<serde_json::Value> {
		self.channel.at(time)
	}

	/// How far it was worked out.
	pub(crate) fn until(&self) -> f32 {
		self.until
	}

	/// The moment it wrote its end value and stopped, when that came by `until` (never for a tween repeating for ever).
	pub(crate) fn ended(&self) -> Option<f32> {
		match self.channel.states.last() {
			Some((time, ChannelState::Value { json: Some(_), .. })) if self.channel.events.iter().all(|(_, event)| !matches!(event, Event::Tween(tween) if tween.repeat_count < 0)) => Some(*time),
			_ => None,
		}
	}
}

/// A TweenService tween as a Roblox client steps it, once a frame after the frame's scripts and before
/// its render (TweenService's clock is the frames' steps; a headless and a rendered client step it by
/// RenderStepped's deltaTime, 1/60 s each frame): in the frame it is played in it takes the property
/// from every tween before (they write no more) and takes its first step, so that frame draws it a
/// step in, from the value the property had then (that frame's sets before or after the Play
/// included); a delay counts those steps until they reach it, its last frame writing nothing and its
/// leftover dropped, and the playing steps start from that frame; an iteration ends at the first frame
/// its steps reach its length (twice that reversing, the turn's time carried), writing its end, and a
/// repeat starts again from the next frame, after the delay again when it has one, from the same start
/// value. A set is lost in a frame the tween writes (fixtures: notes/render.md "Playback").
struct Running {
	tween: std::sync::Arc<Tween>,
	/// The value it goes from, taken at its first playing step.
	from: Option<serde_json::Value>,
	/// Where the steps of the current phase are counted from: the frame before the one the tween was
	/// played in, the frame its delay ended in, or the frame its last iteration ended in.
	origin: f32,
	/// Counting its delay (no writes) rather than playing.
	delaying: bool,
	/// Iterations finished.
	done: i32,
}

/// One property of one instance over a playback: what sets and tweens it, in time order, or a
/// keyframe tween holding it at every moment.
struct Channel {
	referent: Ref,
	/// A content value's Content name (`ImageContent` for `Image` too: one value, which r-object draws).
	property: &'static str,
	/// That value's content ID name, set alike where the instance holds it (a model built in code).
	alias: Option<&'static str>,
	/// The value in the file (or the class's default).
	initial: Option<serde_json::Value>,
	events: Vec<(f32, Event)>,
	keyframes: Option<std::sync::Arc<Tween>>,
	/// Pre-sorted and pre-resolved keyframe entries (populated in [`Channel::finalize`]).
	sorted_keyframes: Vec<(f32, serde_json::Value, Option<String>, Option<String>)>,
	/// Precomputed state immediately after each event in `events` (populated in [`Channel::finalize`]),
	/// so [`Channel::at`] runs in O(log E) with bit-for-bit identical results.
	states: Vec<(f32, ChannelState)>,
	/// How many of `events` (sorted) `states` follow: a live scene's later events go on from there ([`live`])
	done: usize,
	/// Some of those is a tween's play
	tweens: bool,
}

enum ChannelState {
	Value {
		json: Option<serde_json::Value>,
		/// Lazily converted primary property Variant (base document state is invariant across frames)
		primary: std::sync::OnceLock<Variant>,
		/// Lazily converted alias property Variant (`Some(None)` when instance lacks the alias property)
		alias: std::sync::OnceLock<Option<Variant>>,
	},
	/// A TweenService tween's iteration: its value `t - start` into it from `from` ([`tweened`]).
	Tween { start: f32, from: serde_json::Value, tween: std::sync::Arc<Tween> },
}

impl ChannelState {
	fn value(json: Option<serde_json::Value>) -> Self {
		Self::Value { json, primary: std::sync::OnceLock::new(), alias: std::sync::OnceLock::new() }
	}
}

enum Event {
	/// The value from this time on (an action's `set` or `enabled`).
	Set(serde_json::Value),
	/// A TweenService tween starts.
	Tween(std::sync::Arc<Tween>),
}

impl Channel {
	fn finalize(&mut self, grid: &[f32]) {
		let initial = self.initial.as_ref();
		if let Some(tween) = &self.keyframes {
			let mut keys: Vec<&TweenKey> = tween.keys.iter().collect();
			keys.sort_by(|a, b| a.at.total_cmp(&b.at));
			self.sorted_keyframes = keys
				.into_iter()
				.map(|key| {
					let value = resolved_value(&key.value, initial, initial).unwrap_or_else(|| key.value.clone());
					(key.at, value, key.easing.clone(), key.direction.clone())
				})
				.collect();
			return;
		}
		// sets and plays in time order, an action's before a tween's at one time; the tweens stepped frame
		// by frame on the playback's grid as a Roblox client steps them ([`Running`])
		self.events.sort_by(|a, b| a.0.total_cmp(&b.0));
		let events = &self.events;
		let current = |value: &Option<serde_json::Value>| value.clone().or_else(|| self.initial.clone());
		let previous_frame = |t: f32| match grid.partition_point(|&frame| frame < t - 1e-5) {
			0 => t - EMISSION_STEP,
			index => grid[index - 1],
		};
		let mut value: Option<serde_json::Value> = None;
		let mut running: Option<Running> = None;
		let mut states: Vec<(f32, ChannelState)> = Vec::with_capacity(events.len());
		let mut next = 0usize;
		let mut last: Option<f32> = None;
		loop {
			// the next frame: the next event's, or the next one of the grid while a tween runs
			let after = |t: f32| last.is_none_or(|last| t > last + 1e-6);
			let event_time = events.get(next).map(|(time, _)| *time);
			let time = if running.is_some() {
				let index = grid.partition_point(|&frame| last.is_some_and(|last| frame <= last + 1e-6));
				match (grid.get(index).copied(), event_time) {
					(Some(frame), Some(event)) if event < frame - 1e-6 && after(event) => event,
					(Some(frame), _) => frame,
					(None, Some(event)) => event,
					(None, None) => break,
				}
			} else {
				match event_time {
					Some(event) => event,
					None => break,
				}
			};
			last = Some(time);
			let first = next;
			while next < events.len() && events[next].0 <= time + 1e-6 {
				next += 1;
			}
			let here = &events[first..next];
			// a tween played in the frame takes the property from the one before before either steps: that
			// one writes no more (its value stays the last it wrote), and the frame's sets reach the new one
			if here.iter().any(|(_, event)| matches!(event, Event::Tween(_))) {
				running = None;
			}
			// a set is lost in a frame the running tween writes (its step comes after the frame's scripts)
			let writes = running.as_ref().is_some_and(|run| !run.delaying);
			for (_, event) in here {
				match event {
					Event::Set(set) => {
						if !writes {
							value = resolved_value(set, current(&value).as_ref(), initial).or(value);
							// Clamp after resolving a relative set so the next set starts at the limit.
							if set.is_object() && nonfinite::is_field_of_view(self.property)
								&& let Some(fov) = value.as_ref().and_then(nonfinite::number)
							{
								value = Some(nonfinite::json(nonfinite::instance_field_of_view(fov as f32) as f64));
							}
						}
					}
					Event::Tween(tween) => running = Some(Running { tween: tween.clone(), from: None, origin: previous_frame(time), delaying: tween.delay > 0.0, done: 0 }),
				}
			}
			// the frame's tween step
			let mut piece = None;
			if let Some(run) = running.as_mut() {
				let tween = run.tween.clone();
				if run.delaying {
					// the delay ends in the frame its steps reach it, which writes nothing
					if time - run.origin >= tween.delay - FRAME_SLACK {
						run.delaying = false;
						run.origin = time;
						if run.from.is_none() {
							run.from = current(&value);
						}
					}
				} else {
					if run.from.is_none() {
						run.from = current(&value);
					}
					match run.from.clone() {
						// nothing to go from (a value r-object cannot read): the end at once
						None => {
							value = tween.to.as_ref().and_then(|to| resolved_value(to, None, initial));
							running = None;
						}
						Some(from) => {
							let elapsed = time - run.origin;
							let cycle = tween_cycle(&tween);
							if cycle <= 0.0 || elapsed >= cycle - FRAME_SLACK {
								// the iteration ends: its end value, then the next one from the next frame
								value = Some(tweened(&tween, &from, cycle, initial));
								run.done += 1;
								if tween.repeat_count < 0 || run.done <= tween.repeat_count {
									run.origin = time;
									run.delaying = tween.delay > 0.0;
								} else {
									running = None;
								}
							} else {
								value = Some(tweened(&tween, &from, elapsed, initial));
								piece = Some(ChannelState::Tween { start: run.origin, from, tween });
							}
						}
					}
				}
			}
			let state = piece.unwrap_or_else(|| ChannelState::value(value.clone()));
			// the same piece goes on: one state per change
			let same = match (states.last().map(|(_, state)| state), &state) {
				(Some(ChannelState::Value { json: a, .. }), ChannelState::Value { json: b, .. }) => a == b,
				(Some(ChannelState::Tween { start: a, tween: ta, .. }), ChannelState::Tween { start: b, tween: tb, .. }) => a.to_bits() == b.to_bits() && std::sync::Arc::ptr_eq(ta, tb),
				_ => false,
			};
			if !same {
				states.push((time, state));
			}
		}
		self.states = states;
		self.done = self.events.len();
		self.tweens = self.events.iter().any(|(_, event)| matches!(event, Event::Tween(_)));
	}

	/// The property at `t`; None while nothing has changed it.
	fn at(&self, t: f32) -> Option<serde_json::Value> {
		if self.keyframes.is_some() {
			let first = self.sorted_keyframes.first()?;
			if t <= first.0 {
				return Some(first.1.clone());
			}
			let index = self.sorted_keyframes.partition_point(|key| key.0 < t);
			if index >= self.sorted_keyframes.len() {
				return Some(self.sorted_keyframes[self.sorted_keyframes.len() - 1].1.clone());
			}
			let (t0, v0, _, _) = &self.sorted_keyframes[index - 1];
			let (t1, v1, easing, direction) = &self.sorted_keyframes[index];
			let span = t1 - t0;
			let alpha = if span > 1e-6 { ease((t - t0) / span, easing.as_deref(), direction.as_deref()) } else { 1.0 };
			return Some(lerp_value(v0, v1, alpha));
		}
		let index = self.states.partition_point(|(time, _)| *time <= t + 1e-6);
		if index == 0 {
			return None;
		}
		match &self.states[index - 1].1 {
			ChannelState::Value { json, .. } => json.clone(),
			ChannelState::Tween { start, from, tween } => Some(tweened(tween, from, t - start, self.initial.as_ref())),
		}
	}

	/// Reads a 3-number vector property at `t` without cloning `serde_json::Value` on the common
	/// non-tweened path.
	fn at_vec3(&self, t: f32) -> Option<Vec3> {
		let to_vec3 = |value: &serde_json::Value| -> Option<Vec3> {
			let values = value.as_array().filter(|values| values.len() == 3)?;
			Some(Vec3::new(values[0].as_f64().unwrap_or_default() as f32, values[1].as_f64().unwrap_or_default() as f32, values[2].as_f64().unwrap_or_default() as f32))
		};
		if self.keyframes.is_none() {
			let index = self.states.partition_point(|(time, _)| *time <= t + 1e-6);
			if index == 0 {
				return None;
			}
			if let ChannelState::Value { json, .. } = &self.states[index - 1].1 {
				return json.as_ref().and_then(to_vec3);
			}
		}
		self.at(t).as_ref().and_then(to_vec3)
	}

	/// Reads a scalar property at `t` without cloning `serde_json::Value` on the common non-tweened path.
	fn at_f32(&self, t: f32) -> Option<f32> {
		if self.keyframes.is_none() {
			let index = self.states.partition_point(|(time, _)| *time <= t + 1e-6);
			if index == 0 {
				return None;
			}
			if let ChannelState::Value { json, .. } = &self.states[index - 1].1 {
				return json.as_ref().and_then(|v| v.as_f64()).map(|v| v as f32);
			}
		}
		self.at(t).and_then(|v| v.as_f64()).map(|v| v as f32)
	}
}

/// What an action or tween with `class` applies to: every instance of that class (or one inheriting
/// it) at or under each target; without one, the targets.
fn of_class(document: &Document, targets: Vec<Ref>, class: Option<&str>) -> Vec<Ref> {
	match class {
		None => targets,
		Some(class) => targets.into_iter().flat_map(|target| descendants(document, target)).filter(|&referent| document.dom.get_by_ref(referent).is_some_and(|instance| props::is_a(instance, class))).collect(),
	}
}


/// What draws nothing in the world but changes the Lighting it is in: post effects, a Sky, an
/// Atmosphere.
fn environment_class(class: &str) -> bool {
	matches!(class, "Sky" | "Atmosphere" | "BloomEffect" | "BlurEffect" | "ColorCorrectionEffect" | "ColorGradingEffect" | "DepthOfFieldEffect" | "SunRaysEffect")
}

/// An instance's dotted path from the file's root, for messages.
fn path_of(document: &Document, referent: Ref) -> String {
	let mut names = Vec::new();
	let mut current = referent;
	while let Some(instance) = document.dom.get_by_ref(current) {
		if current == document.dom.root_ref() {
			break;
		}
		names.push(instance.name.clone());
		current = instance.parent();
	}
	names.reverse();
	names.join(".")
}

/// The classes `enabled` turns on and off: effects, lights, Highlights, and post effects (with a Sky
/// and an Atmosphere, which a playback keeps out of the Lighting while their Enabled is false).
fn switchable(class: &str) -> bool {
	matches!(class, "ParticleEmitter" | "Trail" | "Beam" | "PointLight" | "SpotLight" | "SurfaceLight" | "Highlight" | "Fire" | "Smoke" | "Sparkles") || environment_class(class)
}

/// Whether an `enabled` action switches `instance` (`referent`, at or under one of its `targets`): what
/// is switchable, of its class if it names one. A Sky, an Atmosphere or a post effect only when its path
/// or class is named: under a broader path (`--disable ""`, bisecting a frame) it is the look the effects
/// play in, not one of them.
fn switches(action: &Action, instance: &Instance, referent: Ref, targets: &[Ref]) -> bool {
	let class = instance.class.as_str();
	switchable(class) && action.class.as_deref().is_none_or(|named| props::is_a(instance, named)) && (!environment_class(class) || action.class.is_some() || targets.contains(&referent))
}

/// The classes with a TimeScale (`timeScale` sets it).
fn timed(class: &str) -> bool {
	matches!(class, "ParticleEmitter" | "Fire" | "Smoke" | "Sparkles" | "Explosion")
}

fn attribute_number(instance: &Instance, name: &str) -> Option<f32> {
	match instance.properties.get(&rbx_dom_weak::ustr("Attributes")) {
		Some(Variant::Attributes(attributes)) => match attributes.get(name)? {
			Variant::Float64(value) => Some(*value as f32),
			Variant::Float32(value) => Some(*value),
			Variant::Int32(value) => Some(*value as f32),
			Variant::Int64(value) => Some(*value as f32),
			_ => None,
		},
		_ => None,
	}
}

/// How an `"emit"` mode plays a ParticleEmitter by its EmitCount, EmitDelay and EmitDuration
/// attributes, a convention effect scripts use (r-object's own reading of it, not measured in Studio).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByAttributes {
	/// `"attributes"`: EmitCount (5 without one) EmitDelay after the call (at once without one), and
	/// Enabled from the call until EmitDuration after it, 0 without one (an emitter enabled in the file
	/// is switched off at once too).
	Attributes,
	/// `"immediate"`: the same without the delay: EmitCount at once whatever its EmitDelay.
	Immediate,
	/// `"cutscene"`: cutscene timing: after EmitDelay, enabled for EmitDuration when it is above 0 (no burst), else EmitCount emitted
	/// (`ParticleEmitter:Emit`'s own 16 without one).
	Cutscene,
	/// `"delayed"`: r-object's rule before 2026-10-10, which the Studio timeline runs were captured with
	/// and still play (`studio::calibrate::timeline`'s runner): EmitCount (5 without one) after
	/// EmitDelay, and enabled from then for EmitDuration when it is above 0.
	Delayed,
}

impl ByAttributes {
	pub fn parse(mode: &str) -> Result<Self> {
		Ok(match mode {
			"attributes" => Self::Attributes,
			"immediate" => Self::Immediate,
			"cutscene" => Self::Cutscene,
			"delayed" => Self::Delayed,
			other => bail!("playback: emit {other:?} (a count, \"attributes\", \"immediate\", \"cutscene\" or \"delayed\")"),
		})
	}

	/// An emitter's events for an emit called at `at` (each at the first frame at or after its
	/// time, as a script's waits end).
	fn schedule(self, instance: &Instance, grid: &[f32], at: f32, timeline: &mut Timeline) {
		let delay = attribute_number(instance, "EmitDelay").unwrap_or(0.0).max(0.0);
		let duration = attribute_number(instance, "EmitDuration").unwrap_or(0.0).max(0.0);
		let count = |default: f32| attribute_number(instance, "EmitCount").unwrap_or(default).max(0.0).round() as u32;
		match self {
			// Enabled = true, then Enabled = false Duration later, both from the call
			Self::Attributes | Self::Immediate => {
				let burst = if self == Self::Attributes { at + delay } else { at };
				timeline.emits.push(Burst::at(quantize(grid, burst), count(5.0)));
				timeline.enabled.push((quantize(grid, at), true));
				timeline.enabled.push((quantize(grid, at + duration), false));
			}
			Self::Cutscene if duration > 0.0 => {
				timeline.enabled.push((quantize(grid, at + delay), true));
				timeline.enabled.push((quantize(grid, at + delay + duration), false));
			}
			Self::Cutscene => timeline.emits.push(Burst::at(quantize(grid, at + delay), count(16.0))),
			Self::Delayed => {
				let start = quantize(grid, at + delay);
				timeline.emits.push(Burst::at(start, count(5.0)));
				if duration > 0.0 {
					timeline.enabled.push((start, true));
					timeline.enabled.push((quantize(grid, at + delay + duration), false));
				}
			}
		}
	}
}

/// One burst of an emitter's playback: when and how many. It leaves from where the emitter's part or
/// attachment is at that time, the frame's particle step ([`Action::cframe`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Burst {
	at: f32,
	count: u32,
}

impl Burst {
	fn at(at: f32, count: u32) -> Self {
		Self { at, count }
	}
}

/// Precomputed piecewise-linear integral of a sorted `(time, scale)` step function from `start`.
/// Produces bit-for-bit identical `f32` results to [`Timeline::integral`] in O(log N) time.
#[derive(Clone, Debug, Default, PartialEq)]
struct ScaleCurve {
	valid: bool,
	/// True when every active scale is non-negative (so the integral is non-decreasing in time).
	monotonic: bool,
	start: f32,
	initial_scale: f32,
	/// Active knots strictly after `start`: `(time, scale_after, cumulative_integral_at_time)`.
	knots: Vec<(f32, f32, f32)>,
}

impl ScaleCurve {
	fn from_scales(scales: &[(f32, f32)], start: f32) -> Self {
		let mut initial_scale = scales.first().map(|(_, scale)| *scale).unwrap_or(1.0);
		let mut monotonic = initial_scale >= 0.0;
		let mut knots = Vec::new();
		let mut total = 0.0f32;
		let mut previous = start;
		let mut scale = initial_scale;
		for &(time, next) in scales {
			if time <= start {
				scale = next;
				initial_scale = next;
				monotonic = next >= 0.0;
				continue;
			}
			total += (time - previous) * scale;
			knots.push((time, next, total));
			previous = time;
			scale = next;
			monotonic &= next >= 0.0;
		}
		Self { valid: true, monotonic, start, initial_scale, knots }
	}

	fn valid_for(&self, start: f32) -> bool {
		self.valid && self.start.to_bits() == start.to_bits()
	}

	/// Takes the curve on through `scales` appended to those it was made from, each after `start` and the last of them:
	/// the curve [`ScaleCurve::from_scales`] makes from them all, bit for bit (the same sums in the same order).
	fn extend(&mut self, scales: &[(f32, f32)]) {
		let (mut previous, mut scale, mut total) = match self.knots.last() {
			Some(&(time, scale, total)) => (time, scale, total),
			None => (self.start, self.initial_scale, 0.0f32),
		};
		for &(time, next) in scales {
			total += (time - previous) * scale;
			self.knots.push((time, next, total));
			previous = time;
			scale = next;
			self.monotonic &= next >= 0.0;
		}
	}

	fn at(&self, t: f32) -> f32 {
		if let Some(&(previous, scale, total)) = self.knots.last()
			&& previous < t
		{
			return total + (t - previous).max(0.0) * scale;
		}
		let index = self.knots.partition_point(|&(time, _, _)| time < t);
		if index == 0 {
			(t - self.start).max(0.0) * self.initial_scale
		} else {
			let (previous, scale, total) = self.knots[index - 1];
			total + (t - previous).max(0.0) * scale
		}
	}
}

/// What happens to one emitter or trail over the playback.
#[derive(Clone, Debug, Default, PartialEq)]
struct Timeline {
	/// (time, enabled)
	enabled: Vec<(f32, bool)>,
	/// (time, TimeScale) for ageing: from the step of the frame it is set in
	time_scale: Vec<(f32, f32)>,
	/// (time, TimeScale) for spawning and dying: from the step after the frame it is set in
	spawn_scale: Vec<(f32, f32)>,
	emits: Vec<Burst>,
	clears: Vec<f32>,
	time_curve: ScaleCurve,
	spawn_curve: ScaleCurve,
}

impl Timeline {
	/// The lengths of its lists of events: enabled, time_scale, spawn_scale, emits, clears.
	fn lens(&self) -> [usize; 5] {
		[self.enabled.len(), self.time_scale.len(), self.spawn_scale.len(), self.emits.len(), self.clears.len()]
	}

	fn sorted(mut self, start: f32) -> Self {
		self.enabled.sort_by(|a, b| a.0.total_cmp(&b.0));
		self.time_scale.sort_by(|a, b| a.0.total_cmp(&b.0));
		self.spawn_scale.sort_by(|a, b| a.0.total_cmp(&b.0));
		self.emits.sort_by(|a, b| a.at.total_cmp(&b.at));
		self.clears.sort_by(f32::total_cmp);
		self.time_curve = ScaleCurve::from_scales(&self.time_scale, start);
		self.spawn_curve = ScaleCurve::from_scales(&self.spawn_scale, start);
		self
	}

	fn with_curves(mut self, start: f32) -> Self {
		self.time_curve = ScaleCurve::from_scales(&self.time_scale, start);
		self.spawn_curve = ScaleCurve::from_scales(&self.spawn_scale, start);
		self
	}

	/// Whether [`Timeline::extend_masked`] can take this timeline, `base` [`masked`] by a view (its curves from
	/// `start`), on through the view's new turns: each after `start`, the turn before and every time the two
	/// timelines hold.
	fn masked_extends(&self, base: &Timeline, turns: &[(f32, f32)], start: f32) -> bool {
		let Some(&(first, _)) = turns.first() else {
			return false;
		};
		let before = |list: &[(f32, f32)]| list.last().is_none_or(|&(time, _)| time < first);
		first > start
			&& !self.time_scale.is_empty()
			&& !self.spawn_scale.is_empty()
			&& [&self.time_scale, &self.spawn_scale, &base.time_scale, &base.spawn_scale].into_iter().all(|list| before(list.as_slice()))
			&& turns.windows(2).all(|pair| pair[0].0 < pair[1].0)
			&& self.time_curve.valid_for(start)
			&& self.spawn_curve.valid_for(start)
	}

	/// This timeline, `base` [`masked`] by a view, taken on through the view's new turns `(from, seen)`
	/// ([`Timeline::masked_extends`]): what masking `base` by the whole view gives, bit for bit (each turn's scale its
	/// own `seen` times `base`'s, the curves summed on in the same order: [`ScaleCurve::extend`]), without going over
	/// the session again.
	fn extend_masked(&mut self, base: &Timeline, turns: &[(f32, f32)]) {
		let time_scale: Vec<(f32, f32)> = turns.iter().map(|&(from, seen)| (from, step_value(&base.time_scale, from) * seen)).collect();
		let spawn_scale: Vec<(f32, f32)> = turns.iter().map(|&(from, seen)| (from, step_value(&base.spawn_scale, from) * seen)).collect();
		self.time_curve.extend(&time_scale);
		self.spawn_curve.extend(&spawn_scale);
		self.time_scale.extend(time_scale);
		self.spawn_scale.extend(spawn_scale);
	}

	/// When an emitter on this timeline first sends particles out: its first Emit, or its first switch
	/// on while it has a Rate; None if never.
	fn first_emission(&self, rate: f32) -> Option<f32> {
		let emit = self.emits.first().map(|burst| burst.at);
		let on = if rate > 0.0 { self.enabled.iter().find(|(_, on)| *on).map(|&(time, _)| time) } else { None };
		match (emit, on) {
			(Some(emit), Some(on)) => Some(emit.min(on)),
			(emit, on) => emit.or(on),
		}
	}

	fn enabled_at(&self, t: f32) -> bool {
		if let Some(&(last_t, on)) = self.enabled.last()
			&& last_t <= t + 1e-6
		{
			return on;
		}
		let index = self.enabled.partition_point(|(time, _)| *time <= t + 1e-6);
		index > 0 && self.enabled[index - 1].1
	}

	/// Earliest enable event `(time, true)` strictly after `t + 1e-6`, if any.
	fn next_enabled_after(&self, t: f32) -> Option<f32> {
		let index = self.enabled.partition_point(|(time, _)| *time <= t + 1e-6);
		self.enabled[index..].iter().find(|(_, on)| *on).map(|&(time, _)| time)
	}

	/// Forced switches ([`Action::force`], in time order) win: from the first on only they switch it,
	/// and its emits while forced off are dropped.
	fn force(&mut self, switches: &[(f32, bool)]) {
		let Some(&(first, _)) = switches.first() else {
			return;
		};
		self.enabled.retain(|(time, _)| *time < first - 1e-6);
		self.enabled.extend_from_slice(switches);
		let off = |t: f32| {
			let index = switches.partition_point(|(time, _)| *time <= t + 1e-6);
			index > 0 && !switches[index - 1].1
		};
		self.emits.retain(|burst| !off(burst.at));
	}

	/// Out of the world (`spans`: (time, in the world) from the start, [`world_spans`]) a Roblox client runs
	/// nothing of an emitter: taken out, its particles are gone and it emits no more; parented back in it
	/// starts as one switched on in that frame (its Rate counted from there), and an Emit made while it was
	/// out leaves then (`fixtures/playback-timing.luau` "parentout", a 0.747 client on its exact frame
	/// clock: a Rate 10 emitter switched on, parented out after 9 frames and in after 21 showed only the
	/// particle of its seventh frame back, as its switched-on twin's first; one under a Model parented out
	/// and back alike; three emitted 3 frames after it was parented out, back in 3 frames later, left in
	/// that frame). Trails, Beams and the legacy Fire, Smoke and Sparkles alike (`fixtures/playback-timing.luau`
	/// "parentout2", the same client and clock, three sessions; [`world_runs`]): a Trail taken out, or its
	/// part's Model, keeps nothing of what it left and starts afresh where it is back (one switched off and on
	/// keeps both pieces); a Beam's TextureSpeed scroll starts again at 0 back in, as a beam switched on does
	/// (0.387 of its length behind its twin's, which had scrolled for 334 frames: 0.398 by that); a Fire, a
	/// Smoke and a Sparkles parented out and back hold what their twins switched on that frame hold (light
	/// 471 / 97 / 261 against 453 / 96 / 254; on throughout 544 / 1,394 / 572). Studio recordings hide what
	/// is not there with Enabled, so this decides hand-written playbacks.
	fn in_world(mut self, spans: &[(f32, bool)]) -> Self {
		let world_at = |t: f32| {
			let index = spans.partition_point(|(time, _)| *time <= t + 1e-6);
			index == 0 || spans[index - 1].1
		};
		let mut times: Vec<f32> = self.enabled.iter().map(|&(time, _)| time).chain(spans.iter().map(|&(time, _)| time)).collect();
		times.sort_by(f32::total_cmp);
		times.dedup();
		let mut enabled = Vec::new();
		for time in times {
			let on = self.enabled_at(time) && world_at(time);
			if enabled.last().is_none_or(|&(_, last)| last != on) {
				enabled.push((time, on));
			}
		}
		self.enabled = enabled;
		// gone with what the frame it leaves in spawned: out of the world it takes no step (a clear keeps its
		// own frame's births)
		for pair in spans.windows(2) {
			if pair[0].1 && !pair[1].1 {
				self.clears.push(pair[1].0 + 1e-5);
			}
		}
		self.emits = std::mem::take(&mut self.emits)
			.into_iter()
			.filter_map(|burst| {
				if world_at(burst.at) {
					return Some(burst);
				}
				spans.iter().find(|&&(time, inside)| inside && time > burst.at + 1e-6).map(|&(time, _)| Burst::at(time, burst.count))
			})
			.collect();
		self
	}

	/// An Explosion goes off each time it enters the world, as when it is first parented there, and once
	/// for what went off with it in a frame (a Roblox client, 0.747 on its exact frame clock: Explosions
	/// parented out 6 frames after going off were gone in the next capture, and back in 14 and 54 frames
	/// later went off again, as one first parented in then did; `fixtures/playback-timing.luau`
	/// "parentout3"). Out of the world it is gone ([`Timeline::in_world`]).
	fn goes_off_entering(mut self, spans: &[(f32, bool)]) -> Self {
		for pair in spans.windows(2) {
			if !pair[0].1 && pair[1].1 && !self.emits.iter().any(|burst| (burst.at - pair[1].0).abs() < 1e-5) {
				self.emits.push(Burst::at(pair[1].0, 1));
			}
		}
		self
	}

	fn last_clear(&self, t: f32) -> Option<f32> {
		if let Some(&last) = self.clears.last()
			&& last <= t + 1e-6
		{
			return Some(last);
		}
		let index = self.clears.partition_point(|&time| time <= t + 1e-6);
		(index > 0).then(|| self.clears[index - 1])
	}

	fn cleared_between(&self, previous: f32, frame: f32) -> bool {
		let Some(&last) = self.clears.last() else {
			return false;
		};
		if last <= previous {
			return false;
		}
		let index = self.clears.partition_point(|&clear| clear <= previous);
		self.clears.get(index).is_some_and(|&clear| clear <= frame + 1e-6)
	}

	/// Particle time at `t`: the integral of TimeScale from the start (TimeScale slows ageing and
	/// emission alike: notes/render.md "Particles").
	fn particle_time(&self, start: f32, t: f32) -> f32 {
		if self.time_curve.valid_for(start) {
			self.time_curve.at(t)
		} else {
			Self::integral(&self.time_scale, start, t)
		}
	}

	/// The spawning clock at `t`: as particle time, but a TimeScale set in a frame counts from the
	/// frame's next step.
	fn spawn_time(&self, start: f32, t: f32) -> f32 {
		if self.spawn_curve.valid_for(start) {
			self.spawn_curve.at(t)
		} else {
			Self::integral(&self.spawn_scale, start, t)
		}
	}

	fn integral(scales: &[(f32, f32)], start: f32, t: f32) -> f32 {
		let mut total = 0.0;
		let mut previous = start;
		let mut scale = scales.first().map(|(_, scale)| *scale).unwrap_or(1.0);
		for &(time, next) in scales {
			if time <= start {
				scale = next;
				continue;
			}
			if time >= t {
				break;
			}
			total += (time - previous) * scale;
			previous = time;
			scale = next;
		}
		total + (t - previous).max(0.0) * scale
	}
}

/// Emitter-constant terms of [`reach`], hoisted outside per-frame loops while preserving exact
/// floating-point evaluation order (`size.length() * 0.5 + a + b + c`).
fn reach_terms(emitter: &super::particles::ParticleEmitter) -> (f32, f32, f32) {
	let life = emitter.lifetime.0.max(emitter.lifetime.1).max(0.0);
	let speed = emitter.speed.0.abs().max(emitter.speed.1.abs());
	// the wind carries a particle at most its own speed for its life (WindAffectsDrag: render::particles::motion)
	let flight = if emitter.drag > 0.0 { (speed / (emitter.drag * std::f32::consts::LN_2)).min(speed * life) + emitter.wind.length() * life } else { speed * life };
	let pull = 0.5 * emitter.acceleration.length() * life * life;
	let largest = emitter.size_keys.iter().map(|&(_, value, envelope)| value + envelope.abs()).fold(0.0f32, f32::max);
	let stretch = 1.0 + emitter.squash.iter().map(|&(_, value, envelope)| value.abs() + envelope.abs()).fold(0.0f32, f32::max);
	(largest * stretch * std::f32::consts::SQRT_2, flight, pull)
}

/// Two step functions of time multiplied (each as [`Timeline::integral`] reads one: a value from its
/// time on, the first one before it too).
fn masked(scales: &[(f32, f32)], view: &[(f32, f32)]) -> Vec<(f32, f32)> {
	let mut times: Vec<f32> = scales.iter().chain(view).map(|&(time, _)| time).collect();
	times.sort_by(f32::total_cmp);
	times.dedup();
	times.into_iter().map(|t| (t, step_value(scales, t) * step_value(view, t))).collect()
}

/// A step function's value at `t` as [`masked`] reads one: from its time on, the first one before it too (1 where
/// there is none).
fn step_value(list: &[(f32, f32)], t: f32) -> f32 {
	match list.partition_point(|(time, _)| *time <= t) {
		0 => list.first().map_or(1.0, |&(_, value)| value),
		index => list[index - 1].1,
	}
}

/// What [`Resolved::apply_state`] changed in a document, to put back with [`Undo::restore`]: the
/// document then draws another moment without being read again (a video's frames).
#[derive(Default)]
pub struct Undo {
	changes: Vec<Was>,
	/// Each parent whose child list lost an instance, mapped once to its original child order before
	/// any reparenting in this frame (avoids O(N^2) order clones and O(N^3) restores when thousands
	/// of instances leave one container).
	parent_orders: std::collections::HashMap<Ref, Vec<Ref>>,
	/// First parent each reparented referent had before this frame, in first-seen order so restoring
	/// single-move batches preserves original child order on the first pass.
	reparented: Vec<(Ref, Ref)>,
	reparented_seen: std::collections::HashSet<Ref>,
}

/// One change [`Undo`] puts back.
enum Was {
	/// A property and what it held (None: unset).
	Property(Ref, rbx_dom_weak::Ustr, Option<Variant>),
	/// An instance's parent before this reparent.
	Parent(Ref, Ref),
}

/// One change a moment's state made to the file's ([`Undo::changes`]).
pub enum Change {
	/// A property of an instance
	Property(Ref, rbx_dom_weak::Ustr),
	/// An instance's parent, and the parent it had
	Parent(Ref, Ref),
}

impl Undo {
	/// What the state changed, in the order it changed it.
	pub fn changes(&self) -> impl Iterator<Item = Change> + '_ {
		self.changes.iter().map(|was| match was {
			Was::Property(referent, name, _) => Change::Property(*referent, *name),
			Was::Parent(referent, parent) => Change::Parent(*referent, *parent),
		})
	}

	/// Puts every change back as it was.
	pub fn restore(self, document: &mut Document) {
		for was in self.changes.into_iter().rev() {
			if let Was::Property(referent, name, old) = was
				&& let Some(instance) = document.dom.get_by_ref_mut(referent)
			{
				match old {
					Some(value) => {
						instance.properties.insert(name, value);
					}
					None => {
						instance.properties.remove(&name);
					}
				}
			}
		}
		// Restore reparented children in their original parent's saved child order first so bulk
		// restores append directly in original order (O(N)) even when detaches ran in reverse order.
		let mut original_parent: std::collections::HashMap<Ref, Ref, foldhash::fast::RandomState> =
			self.reparented.iter().copied().collect();
		for (parent, order) in &self.parent_orders {
			if !parent.is_some() {
				continue;
			}
			for &child in order {
				if original_parent.get(&child) == Some(parent) {
					document.dom.transfer_within(child, *parent);
					original_parent.remove(&child);
				}
			}
		}
		for (referent, parent) in self.reparented {
			if original_parent.remove(&referent).is_some() {
				document.dom.transfer_within(referent, parent);
			}
		}
		for (parent, order) in self.parent_orders {
			if !parent.is_some() {
				continue;
			}
			let prefix = match document.dom.get_by_ref(parent) {
				Some(instance) => {
					let current = instance.children();
					if current == order.as_slice() {
						continue;
					}
					current.iter().zip(&order).take_while(|(a, b)| a == b).count()
				}
				None => continue,
			};
			for child in &order[prefix..] {
				if document.dom.get_by_ref(*child).is_some_and(|instance| instance.parent() == parent) {
					document.dom.transfer_within(*child, parent);
				}
			}
		}
	}

	/// Sets a property of `referent`, keeping what it held.
	fn set(&mut self, document: &mut Document, referent: Ref, name: &str, value: Variant) {
		// a part moved or resized keeps the random draws of where it was loaded (Part::seed)
		if matches!(name, "CFrame" | "Size") {
			document.keep_seed(referent);
		}
		if let Some(instance) = document.dom.get_by_ref_mut(referent) {
			let name = rbx_dom_weak::ustr(name);
			if instance.properties.get(&name) == Some(&value) {
				return;
			}
			let old = instance.properties.insert(name, value);
			self.changes.push(Was::Property(referent, name, old));
		}
	}

	/// Parents `referent` to `parent` (none: out of the world), keeping where it was.
	fn reparent(&mut self, document: &mut Document, referent: Ref, parent: Ref) {
		let Some(old) = document.dom.get_by_ref(referent).map(|instance| instance.parent()) else {
			return;
		};
		if old == parent || (parent.is_some() && document.dom.get_by_ref(parent).is_none()) {
			return;
		}
		if old.is_some() {
			self.parent_orders.entry(old).or_insert_with(|| {
				document.dom.get_by_ref(old).map(|instance| instance.children().to_vec()).unwrap_or_default()
			});
		}
		if self.reparented_seen.insert(referent) {
			self.reparented.push((referent, old));
		}
		document.dom.transfer_within(referent, parent);
		self.changes.push(Was::Parent(referent, old));
	}
}

mod live;
mod live_emitters;
pub(crate) use live::{Changes, LiveState};

/// A property's name for as long as the process runs: a resolution keys its channels by it without
/// borrowing the playback ([`Resolved`] outlives the playback's growth in a live scene).
fn interned(name: &str) -> &'static str {
	rbx_dom_weak::ustr(name).as_str()
}

/// A motion key as its track holds it: its moment, the target's world CFrame then, its easing.
fn track_key(motion: &Motion, rest: Affine3A, key: &MotionKey) -> Result<(f32, Affine3A, Option<String>, Option<String>)> {
	let pose = if motion.relative { rest * affine(&key.cframe, Affine3A::IDENTITY)? } else { affine(&key.cframe, rest)? };
	Ok((key.at, pose, key.easing.clone(), key.direction.clone()))
}

/// An effect's timeline from the file's state, before the playback's events (None for what has none): an
/// emitter, trail or legacy effect enabled in the file runs from the start (the prewarm before it), at its TimeScale.
fn file_timeline(instance: &Instance, prewarm: f32) -> Option<Timeline> {
	let class = instance.class.as_str();
	if !matches!(class, "ParticleEmitter" | "Trail" | "Beam" | "Fire" | "Smoke" | "Sparkles" | "ForceField" | "Explosion") {
		return None;
	}
	let mut timeline = Timeline::default();
	// an Explosion is not switched on: it goes off (below); a ForceField's systems run on and it
	// shows while Visible, fading in when shown after the start ([`Resolved::forcefield_onset`])
	let on = match class {
		"Explosion" => false,
		"ForceField" => true,
		_ => props::bool(instance, "Enabled", true),
	};
	if on {
		timeline.enabled.push((-prewarm, true));
	}
	if timed(class) {
		timeline.time_scale.push((-prewarm, props::f32(instance, "TimeScale", 1.0)));
		timeline.spawn_scale.push((-prewarm, props::f32(instance, "TimeScale", 1.0)));
	}
	Some(timeline)
}

/// The keys of instances' Visible-like tracks out of the world, by instance (their timeline and its keys' moments and values)
type OutOfWorld = std::collections::HashMap<Ref, (Timeline, Vec<(f32, bool)>)>;
/// A reference property's keys: the instance, the property and each key's moment and referent
type RefKeys = (Ref, &'static str, Vec<(f32, Ref)>);

/// Where an action's effect events go: each effect's timeline, or, for an effect the playback takes out of the world
/// and back, the timeline before that (`raw`, a live scene's: [`Resolved::out_of_world`]); each one given events is
/// noted in `touched` with its lists' lengths before ([`Timeline::lens`]).
struct TimelineSink<'m> {
	timelines: &'m mut std::collections::HashMap<Ref, Timeline>,
	raw: Option<&'m mut OutOfWorld>,
	touched: Option<&'m mut std::collections::HashMap<Ref, [usize; 5]>>,
}

impl TimelineSink<'_> {
	fn get(&mut self, referent: Ref) -> Option<&mut Timeline> {
		let raw = self.raw.as_deref().is_some_and(|raw| raw.contains_key(&referent));
		let timeline = if raw { self.raw.as_deref_mut().and_then(|map| map.get_mut(&referent)).map(|(timeline, _)| timeline) } else { self.timelines.get_mut(&referent) }?;
		if let Some(touched) = self.touched.as_deref_mut() {
			touched.entry(referent).or_insert_with(|| timeline.lens());
		}
		Some(timeline)
	}
}

/// The instances at or under `target` an action reaches: all of them, or, for an action given again to instances that
/// came later (a live scene's: [`live`]), those (each at or under it).
fn reached<'r>(document: &Document, target: Ref, reach: Option<&'r [Ref]>) -> std::borrow::Cow<'r, [Ref]> {
	match reach {
		Some(reach) => std::borrow::Cow::Borrowed(reach),
		None => std::borrow::Cow::Owned(descendants(document, target)),
	}
}

/// What an action does to the effects at or under its target: their switches, TimeScales, bursts and clears (to those
/// of `reach` only when it is given: [`reached`]).
fn effect_events(action: &Action, document: &Document, paths: &Paths<'_>, grid: &[f32], sink: &mut TimelineSink<'_>, reach: Option<&[Ref]>) -> Result<()> {
	let at = quantize(grid, action.at);
	let by_attributes = match &action.emit {
		Some(Emit::Mode(mode)) => Some(ByAttributes::parse(mode)?),
		_ => None,
	};
	// where a count's burst leaves from, when the action says
	// an emit's `cframe` and `partSize` (where a recording saw the emitter at the call) are checked but
	// not used: a Roblox client spawns an Emit's particles at its next particle step, from where the
	// emitter is then ([`Action::cframe`])
	match &action.cframe {
		Some(_) if !matches!(action.emit, Some(Emit::Count(_))) => bail!("playback: {}: a cframe goes with an emit count", action.target),
		Some(components) if components.len() != 12 => bail!("playback: {}: an emit's cframe has 12 numbers, not {}", action.target, components.len()),
		_ => {}
	}
	// A set-only or parent-only action touches no effect timeline; skip the path lookup and subtree walk.
	if action.enabled.is_none() && action.time_scale.is_none() && action.emit.is_none() && !action.clear {
		return Ok(());
	}
	for target in paths.get(&action.target)? {
		for &referent in reached(document, target, reach).iter() {
			let Some(instance) = document.dom.get_by_ref(referent) else {
				continue;
			};
			if action.class.as_deref().is_some_and(|class| !props::is_a(instance, class)) {
				continue;
			}
			let class = instance.class.as_str();
			let does_enabled = action.enabled.is_some() && switchable(class);
			let does_scale = action.time_scale.is_some() && timed(class);
			let does_emit = (class == "Explosion" && action.emit.is_some())
				|| (class == "ParticleEmitter" && (matches!(action.emit, Some(Emit::Count(_))) || by_attributes.is_some()));
			if !does_enabled && !does_scale && !does_emit && !action.clear {
				continue;
			}
			let Some(timeline) = sink.get(referent) else {
				continue;
			};
			if let Some(enabled) = action.enabled
				&& does_enabled
			{
				timeline.enabled.push((at, enabled));
			}
			if let Some(scale) = action.time_scale
				&& does_scale
			{
				timeline.time_scale.push((quantize_step(grid, action.at), scale));
				timeline.spawn_scale.push((at, scale));
			}
			// an Explosion goes off at each emit (a copy of it parented then)
			if class == "Explosion" && action.emit.is_some() {
				timeline.emits.push(Burst::at(at, 1));
			}
			if class == "ParticleEmitter" {
				match (&action.emit, by_attributes) {
					(Some(Emit::Count(count)), _) => timeline.emits.push(Burst::at(at, *count)),
					(_, Some(by_attributes)) => by_attributes.schedule(instance, grid, action.at, timeline),
					_ => {}
				}
			}
			if action.clear {
				timeline.clears.push(at);
			}
		}
	}
	Ok(())
}

/// Every property set or switched and every instance parented elsewhere or given another reference, their events in
/// the actions' order (sorted by time after: [`Channel::finalize`]).
#[derive(Default)]
struct StateEvents {
	channels: Vec<Channel>,
	known: std::collections::HashMap<(Ref, &'static str), usize>,
	parents: Vec<(Ref, Vec<(f32, Ref)>)>,
	parent_by_ref: std::collections::HashMap<Ref, usize>,
	refs: Vec<RefKeys>,
	ref_by_key: std::collections::HashMap<(Ref, &'static str), usize>,
}

/// What [`StateEvents::add`] gave events (a live scene's take: [`live`]), each once or more.
#[derive(Default)]
struct StateTouched {
	channels: Vec<usize>,
	parents: Vec<usize>,
	refs: Vec<usize>,
}

impl StateEvents {
	/// The channel of a property of an instance, made when there is none.
	fn channel(&mut self, document: &Document, referent: Ref, property: &str) -> usize {
		// a content ID and the Content property that replaced it are one value in Roblox (`Image`
		// sets ImageContent): one channel under the Content name, which files hold and r-object draws
		let names = document.dom.get_by_ref(referent).and_then(|instance| super::load::content_names(instance.class.as_str(), property));
		let property: &'static str = match names {
			Some(names) => names.content,
			None => interned(property),
		};
		let channels = &mut self.channels;
		*self.known.entry((referent, property)).or_insert_with(|| {
			let initial = document.dom.get_by_ref(referent).and_then(|instance| authored(instance, property));
			channels.push(Channel { referent, property, alias: names.map(|names| names.legacy), initial, events: Vec::new(), keyframes: None, sorted_keyframes: Vec::new(), states: Vec::new(), done: 0, tweens: false });
			channels.len() - 1
		})
	}

	/// An action's sets, switches, new parents and references (to those of `reach` only when it is given: [`reached`]).
	fn add(&mut self, action: &Action, document: &Document, paths: &Paths<'_>, grid: &[f32], reach: Option<&[Ref]>, mut touched: Option<&mut StateTouched>) -> Result<()> {
		let at = quantize(grid, action.at);
		let mut targets = paths.get(&action.target)?;
		let own = if action.set.is_empty() && action.parent.is_none() {
			Vec::new()
		} else {
			match (reach, action.class.as_deref()) {
				(None, class) if action.enabled.is_none() => of_class(document, std::mem::take(&mut targets), class),
				(None, class) => of_class(document, targets.clone(), class),
				(Some(_), None) => Vec::new(),
				(Some(reach), Some(class)) => reach.iter().copied().filter(|&referent| document.dom.get_by_ref(referent).is_some_and(|instance| props::is_a(instance, class))).collect(),
			}
		};
		for &referent in &own {
			for (name, value) in &action.set {
				// an instance reference names an instance by its path (null: none), as a beam is given
				// its attachments after it appeared
				if document.dom.get_by_ref(referent).is_some_and(|instance| props::is_reference(instance, name)) {
					let named = match value {
						serde_json::Value::Null => Ref::none(),
						serde_json::Value::String(path) if path.trim().is_empty() || path.trim() == "nil" => Ref::none(),
						serde_json::Value::String(path) => paths.get(path)?.first().copied().with_context(|| format!("playback: {}.{name}: no instance {path:?}", path_of(document, referent)))?,
						other => bail!("playback: {}.{name} is an instance reference: the path of the instance it names, or null for none, not {}", path_of(document, referent), shown(other)),
					};
					let name = interned(name);
					let refs = &mut self.refs;
					let idx = *self.ref_by_key.entry((referent, name)).or_insert_with(|| {
						refs.push((referent, name, Vec::new()));
						refs.len() - 1
					});
					refs[idx].2.push((at, named));
					if let Some(touched) = touched.as_deref_mut() {
						touched.refs.push(idx);
					}
					continue;
				}
				let Some(value) = nonfinite::taken(document.dom.get_by_ref(referent), name, value) else {
					continue;
				};
				let index = self.channel(document, referent, name);
				self.channels[index].events.push((at, Event::Set(value)));
				if let Some(touched) = touched.as_deref_mut() {
					touched.channels.push(index);
				}
			}
		}
		if let Some(path) = &action.parent {
			let parent = paths.parent(path)?;
			for &referent in &own {
				if parent.is_some() && descendants(document, referent).contains(&parent) {
					bail!("playback: {} cannot go under {path:?}, which is in it", path_of(document, referent));
				}
				let parents = &mut self.parents;
				let idx = *self.parent_by_ref.entry(referent).or_insert_with(|| {
					parents.push((referent, Vec::new()));
					parents.len() - 1
				});
				parents[idx].1.push((at, parent));
				if let Some(touched) = touched.as_deref_mut() {
					touched.parents.push(idx);
				}
			}
		}
		if let Some(enabled) = action.enabled {
			for &target in &targets {
				for &referent in reached(document, target, reach).iter() {
					if document.dom.get_by_ref(referent).is_some_and(|instance| switches(action, instance, referent, &targets)) {
						let index = self.channel(document, referent, "Enabled");
						self.channels[index].events.push((at, Event::Set(serde_json::Value::Bool(enabled))));
						if let Some(touched) = touched.as_deref_mut() {
							touched.channels.push(index);
						}
					}
				}
			}
		}
		Ok(())
	}
}

/// What a [`Resolved`] reads of the playback it was resolved from, its own copy.
#[derive(Clone, Debug, Default)]
struct Settings {
	prewarm: f32,
	viewer: Vec<ViewerKey>,
	trail_eye: Option<[f32; 3]>,
	texture_streaming: f32,
	device: Option<String>,
	frames: Option<Vec<f32>>,
	/// A recording of play ([`Playback::play`])
	play: bool,
	/// Whether it has an action or a tween (events the grid times)
	events: bool,
	/// The latest of its actions' and tweens' moments, ten seconds on ([`Playback::latest`]); None without any
	events_latest: Option<f32>,
}

impl Settings {
	fn of(playback: &Playback) -> Self {
		let ats = playback.actions.iter().map(|action| action.at).chain(playback.tweens.iter().map(|tween| tween.at));
		let events_latest = ats.map(|at| at + 10.0).reduce(f32::max);
		Self {
			prewarm: playback.prewarm,
			viewer: playback.viewer.clone(),
			trail_eye: playback.trail_eye,
			texture_streaming: playback.texture_streaming,
			device: playback.device.clone(),
			frames: playback.frames.clone(),
			play: playback.play,
			events: !playback.actions.is_empty() || !playback.tweens.is_empty(),
			events_latest,
		}
	}

	/// [`Playback::latest`]
	fn latest(&self, time: f32) -> f32 {
		match self.events_latest {
			Some(latest) => time.max(latest),
			None => time,
		}
	}
}

/// Per-frame timing and substep counts from [`Resolved::apply_history_timed`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HistoryStats {
	pub particle_ms: f64,
	pub particle_substeps: u64,
	/// Before the particles (the trails and what comes first), and after them (beams, Roblox's own GUI)
	pub before_ms: f64,
	pub after_ms: f64,
	/// A live scene's emitters that went on from the frame before ([`live_emitters`])
	pub emitters_kept: u64,
}

/// A playback ready to apply to one document: targets resolved, events at their frames. Only the
/// moment drawn and the frames up to it depend on the time: [`Resolved::at`] moves it to another
/// moment of the same document (a clip's frames), which resolving again gave exactly (a barrage
/// recording's 6,021 actions took 42 ms a frame to resolve).
pub struct Resolved<'a> {
	/// What it reads of the playback it was resolved from: its own copy, which a live scene extends frame by frame
	playback: Settings,
	/// The moment drawn, seconds after the start
	time: f32,
	/// Every frame up to `latest`: the times events wait for
	grid: Vec<f32>,
	/// The last time `grid` covers: ten seconds past the last event, or the moment drawn after that
	latest: f32,
	tracks: Vec<Track>,
	/// The tracks each of the playback's motions made, in its order (a live scene adds keys to them: [`live`])
	motion_tracks: Vec<std::ops::Range<usize>>,
	/// First index in `tracks` for each track target referent, for O(1) lookup.
	track_by_ref: std::collections::HashMap<Ref, usize>,
	/// Per instance, the nearest moving target at or above it (index into `tracks`).
	moving: parking_lot::RwLock<std::collections::HashMap<Ref, Option<usize>>>,
	/// What `moving` holds before a moment's own lookups, kept apart (a live scene's: [`live`]); empty otherwise.
	moving_base: std::collections::HashMap<Ref, Option<usize>>,
	/// What the tracks move, found at the first moment's state (every moment starts from the file's:
	/// [`Undo::restore`]), so later moments need not walk the document again, and `moving` as that walk
	/// left it (what a moment's history then reads, as when each moment walked)
	movers: std::sync::OnceLock<Movers>,
	timelines: std::collections::HashMap<Ref, Timeline>,
	/// The effects the playback takes out of the world and back: their timelines before that, and when each is in the
	/// world ([`Timeline::in_world`])
	out_of_world: OutOfWorld,
	frames: Vec<f32>,
	/// Every property set, switched or tweened.
	channels: Vec<Channel>,
	/// Index in `channels` by `(referent, property)` for O(1) lookup.
	channel_by_key: std::collections::HashMap<(Ref, &'static str), usize>,
	/// Every instance parented elsewhere: (time, parent; none out of the world), in time order.
	parents: Vec<(Ref, Vec<(f32, Ref)>)>,
	/// Index in `parents` by moved referent for O(1) lookup.
	parent_by_ref: std::collections::HashMap<Ref, usize>,
	/// Every instance reference set (a beam given its attachments after it appeared): (instance,
	/// property, (time, the instance it names; none for null) in time order).
	refs: Vec<RefKeys>,
	/// Where the file has each of `parents`' instances, and what it has each of `refs`' references name.
	homes: Vec<Ref>,
	named: Vec<Ref>,
	/// The forced switches of every instance they reach ([`Action::force`]): (time, on), in time order.
	forced: std::collections::HashMap<Ref, Vec<(f32, bool)>>,
	/// Each Rate emitter's monotonic accumulator and live-birth ring through the last grid frame
	/// drawn ([`Resolved::apply_history_timed`]), keyed by `(referent, seed)` so multi-system
	/// legacy effects never collide.
	scans: parking_lot::Mutex<std::collections::HashMap<(Ref, u64, u64), RateScan>>,
	/// Each Trail's incremental grid scan up to the last frame drawn, so later moments append new
	/// grid points instead of replaying from `t = 0`.
	trails: parking_lot::Mutex<std::collections::HashMap<Ref, TrailScan>>,
	/// Each Beam's incremental grid scroll offset up to the last frame drawn.
	beams: parking_lot::Mutex<std::collections::HashMap<Ref, BeamScan>>,
	/// Each emitter's viewer-masked timeline (with precomputed [`ScaleCurve`]s) over the grid
	/// ([`Resolved::watched_timeline`]), worked out once per grid.
	views: parking_lot::Mutex<std::collections::HashMap<(Ref, u64, u64), std::sync::Arc<Timeline>>>,
	/// What Roblox's own GUI is read from over the recording, with the local player and the stats it was read
	/// for ([`Resolved::chrome_track`]).
	chrome: parking_lot::Mutex<Option<(ChromePlaces, std::sync::Arc<super::chrome::Track>)>>,
	/// What a live scene keeps from frame to frame beside ([`live`])
	live: Option<Box<live::Extra>>,
	/// The history's fast forms ([`history_fast`]), a live scene's only ([`Self::for_live`]); off, it works out every
	/// moment as before them
	fast: bool,
	#[cfg(test)]
	trail_full_scans: std::sync::atomic::AtomicUsize,
	#[cfg(test)]
	trail_frames_scanned: std::sync::atomic::AtomicUsize,
	/// (made from the playback; it reads nothing of it after: [`Settings`])
	_playback: std::marker::PhantomData<&'a Playback>,
}

/// The local player and its stats.
type ChromePlaces = (Option<Ref>, Vec<Ref>);

struct Movers {
	list: Vec<Mover>,
	at_rest: std::collections::HashMap<Ref, Option<usize>>,
	/// Exact time-invariant `tracks[index].rest.inverse() * part_rest` for moving parts carried by
	/// an ancestor track (`tracks[index].referent != part`), captured once on the rest document.
	part_in_track: std::collections::HashMap<Ref, (usize, Affine3A)>,
}

/// An instance a track moves ([`Resolved::apply_state`]): a part (its CFrame), a model (its pivot) or a
/// moving attachment (placed under its parent), with its nearest moving target.
#[derive(Clone, Copy)]
enum Mover {
	Part(Ref, usize),
	Model(Ref, usize),
	Attachment(Ref, usize),
}

/// Whether a live scene's history takes its fast forms ([`Resolved::for_live`]); `R_OBJECT_LIVE_HISTORY_FAST=0` puts back the
/// forms before them exactly. A scene drawn once (`r-object render`, `r-object video`) never takes them. On, a live scene works out
/// each emitter's history from the frame before where it is worked out the same way each frame
/// ([`live_emitters::LiveEmitters`]), and each trail's and beam's from theirs; what it hands the draw is what the forms
/// before hand it, bit for bit. So an emitter on a moving part is worked out again each frame as before: its particles
/// start at the track's pose at their frame times the pose's inverse at the moment drawn times the emitter's frame
/// drawn, which differs by a last bit from moment to moment. (Its exact place on the track, as a trail's attachment's
/// is, held from frame to frame but drew a few pixels a level apart in `r-object video`.) Its births keep the particles it
/// draws none of, as before: they take room under the 4,096 a Rate's births fill.
pub(crate) fn history_fast() -> bool {
	static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
	*FAST.get_or_init(|| !std::env::var("R_OBJECT_LIVE_HISTORY_FAST").is_ok_and(|value| value.trim() == "0"))
}

/// Whether a beam scrolls at its TextureSpeed as the file has it until a playback first changes it, keeping the scroll
/// built up when it drops to 0 (unless `R_OBJECT_BEAM_SCROLL_KEPT=0`: at the speed it has at the moment drawn all along, as
/// before, so a beam held at 0 drew unscrolled). [`Resolved::beam_scroll`]
fn beam_scroll_kept() -> bool {
	static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
	*ON.get_or_init(|| !std::env::var("R_OBJECT_BEAM_SCROLL_KEPT").is_ok_and(|value| value.trim() == "0"))
}

/// Whether a recording of play's beams scroll from its first frame after moment 0 (unless `R_OBJECT_BEAM_SCROLL_FIRST_DRAWN=0`:
/// from moment 0, as before). [`Resolved::drawn_frame`]
fn beam_scroll_first_drawn() -> bool {
	static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
	*ON.get_or_init(|| !std::env::var("R_OBJECT_BEAM_SCROLL_FIRST_DRAWN").is_ok_and(|value| value.trim() == "0"))
}

/// One birth recorded by [`RateScan`] so forward steps materialize still-living particles without
/// re-scanning already-processed grid frames.
#[derive(Clone, Copy)]
struct RateBirth {
	frame: f32,
	pt: f32,
	cur_s: f32,
	stream: u64,
}

/// An emitter's Rate accumulator after frame `index - 1` of the grid, made at the moment `time` for
/// this `rate` and longest lifetime. With non-negative `TimeScale`, births already expired at `time`
/// stay expired at every later moment, so forward steps drop expired entries from `live` and advance
/// only across newly-reached grid frames `index..frames.len()`.
#[derive(Clone)]
struct RateScan {
	/// The Rate spawns before each burst (in the timeline's emits' order) the scan has passed.
	burst_rates: Vec<u64>,
	time: f32,
	rate: f32,
	longest: f32,
	index: usize,
	accumulated: f64,
	deferred: f64,
	on: bool,
	previous: Option<f32>,
	stream: u64,
	live: std::collections::VecDeque<RateBirth>,
	capped: bool,
}

impl RateScan {
	/// A scan from the grid's first frame.
	fn new(time: f32, rate: f32, longest: f32) -> Self {
		Self { burst_rates: Vec::new(), time, rate, longest, index: 0, accumulated: 0.0, deferred: 0.0, on: false, previous: None, stream: 0, live: std::collections::VecDeque::new(), capped: false }
	}

	/// Steps Rate's accumulator through `frames` from `index` on (the playback's frames through the moment drawn; module
	/// docs of [`Resolved::emitter_history`]'s Rate). The births already dead at `now` leave the live ring first; a
	/// `monotonic` clock's births go into it, the others to `direct` (frame, particle time, spawn time, stream). The
	/// substeps taken.
	#[allow(clippy::too_many_arguments)]
	fn step(&mut self, frames: &[f32], timeline: &Timeline, start: f32, now: f32, cleared: f32, longest: f32, rate: f64, monotonic: bool, mut direct: impl FnMut(f32, f32, f32, u64)) -> u64 {
		while self.live.front().is_some_and(|birth| birth.frame < cleared || (now - birth.pt).max(0.0) > longest) {
			self.live.pop_front();
		}
		self.capped = false;
		let mut previous_spawn = self.previous.map(|prev| timeline.spawn_time(start, prev));
		let mut substeps = 0u64;
		let frame_count = frames.len();
		let mut index = self.index;
		while index < frame_count {
			let frame = frames[index];
			while self.burst_rates.len() < timeline.emits.len() && timeline.emits[self.burst_rates.len()].at <= frame + 1e-6 {
				self.burst_rates.push(self.stream);
			}
			let enabled = timeline.enabled_at(frame);
			// Contiguous disabled span: neither `on` nor `enabled` produces births or mutates
			// accumulator state; jump straight to the next enable event while keeping the exact
			// `previous` frame needed for its `deferred` head start.
			if !self.on && !enabled {
				match timeline.next_enabled_after(frame) {
					Some(next_on) => {
						let next_idx = frames.partition_point(|&f| f < next_on - 1e-6).max(index + 1);
						if next_idx >= frame_count {
							self.previous = Some(frames[frame_count - 1]);
							break;
						}
						self.previous = Some(frames[next_idx - 1]);
						previous_spawn = None;
						index = next_idx;
						continue;
					}
					None => {
						self.previous = Some(frames[frame_count - 1]);
						break;
					}
				}
			}
			substeps += 1;
			let mut frame_spawn = None;
			if self.on && let Some(prev) = self.previous {
				let prev_s = previous_spawn.unwrap_or_else(|| timeline.spawn_time(start, prev));
				let cur_s = timeline.spawn_time(start, frame);
				frame_spawn = Some(cur_s);
				let (counted, rest) = emission_step(cur_s - prev_s, frame - prev);
				self.accumulated += rate * (self.deferred + counted);
				self.deferred = rest;
				if self.accumulated > 1.0 + RATE_WHOLE {
					let pt = timeline.particle_time(start, frame);
					let age = (now - pt).max(0.0);
					while self.accumulated > 1.0 + RATE_WHOLE {
						self.accumulated -= 1.0;
						self.stream += 1;
						if frame >= cleared && age <= longest {
							if monotonic && !self.capped {
								if self.live.len() < 8192 {
									self.live.push_back(RateBirth { frame, pt, cur_s, stream: self.stream });
								} else {
									self.capped = true;
								}
							} else if !monotonic {
								direct(frame, pt, cur_s, self.stream);
							}
						}
					}
				}
			}
			if enabled && !self.on {
				self.accumulated = 0.0;
				// the enabling frame's own excess over 1/60 s, counted with the next frame
				self.deferred = match self.previous {
					Some(prev) => {
						let prev_s = previous_spawn.unwrap_or_else(|| timeline.spawn_time(start, prev));
						let cur_s = frame_spawn.unwrap_or_else(|| timeline.spawn_time(start, frame));
						frame_spawn = Some(cur_s);
						emission_step(cur_s - prev_s, frame - prev).1
					}
					None => 0.0,
				};
			}
			self.on = enabled;
			self.previous = Some(frame);
			previous_spawn = frame_spawn;
			index += 1;
		}
		self.index = frame_count;
		substeps
	}
}

/// Where an emitter emits from at the moment drawn ([`Resolved::emitter_place`]): the part, attachment or mount it
/// follows, that one's frame now, its moving target and how its frame follows that target over time.
struct EmitterPlace {
	parent: Ref,
	parent_now: Affine3A,
	track: Option<usize>,
	anchor: TrailAnchor,
	/// It stays where it is whatever moves (`parent_now` is its own frame): a legacy system with no mount, an emitter
	/// outside a part or an attachment
	fixed: bool,
}

/// How one endpoint of a Trail is anchored over time so [`TrailScan`] keys on exact, time-invariant
/// transform bits when the attachment rides a moving track (reusing cached points on every frame
/// without `pose(time)^-1` drift or rescans from `t = 0`).
#[derive(Clone, Copy)]
enum TrailAnchor {
	/// Attachment rides `tracks[track]` at a fixed local transform `local` relative to `pose(t)`.
	Tracked { track: usize, local: Affine3A },
	/// Fallback when a property channel or complex ancestry overrides the tracked frame.
	Dynamic { track: usize, inv: Affine3A, cframe: Affine3A },
	/// Attachment does not belong to any moving track.
	Static { cframe: Affine3A },
}

impl TrailAnchor {
	fn sample(&self, tracks: &[Track], t: f32) -> Affine3A {
		match *self {
			Self::Tracked { track, local } => tracks[track].pose(t) * local,
			Self::Dynamic { track, inv, cframe } => (tracks[track].pose(t) * inv) * cframe,
			Self::Static { cframe } => cframe,
		}
	}

	/// Like [`TrailAnchor::sample`], using a monotonic track key cursor across sorted `t`.
	fn sample_cursor(&self, tracks: &[Track], t: f32, cursor: &mut usize) -> Affine3A {
		match *self {
			Self::Tracked { track, local } => tracks[track].pose_cursor(t, cursor) * local,
			Self::Dynamic { track, inv, cframe } => (tracks[track].pose_cursor(t, cursor) * inv) * cframe,
			Self::Static { cframe } => cframe,
		}
	}

	fn bits_eq(&self, other: &Self) -> bool {
		match (self, other) {
			(Self::Tracked { track: t1, local: l1 }, Self::Tracked { track: t2, local: l2 }) => t1 == t2 && affine_bits_eq(l1, l2),
			(Self::Dynamic { track: t1, inv: i1, cframe: c1 }, Self::Dynamic { track: t2, inv: i2, cframe: c2 }) => t1 == t2 && affine_bits_eq(i1, i2) && affine_bits_eq(c1, c2),
			(Self::Static { cframe: c1 }, Self::Static { cframe: c2 }) => affine_bits_eq(c1, c2),
			_ => false,
		}
	}
}

/// A trail's grid-frame ribbon history through `self.frames[..index]`, before appending any
/// between-frame head or trimming expired / over-length tail points. Reused only when every
/// [`TrailAnchor`] bit matches identically so `MinLength` decisions never drift with frame order,
/// density, or thread scheduling while hitting the cache on every moving-part frame.
///
/// Of the points that expired it keeps the last one the moment drawn dropped, and the length of the
/// ribbon behind it (`dropped`): the points before that one are older than Lifetime at every later
/// moment too, and all they gave was that length, summed in their order. Every point a clip's trail
/// ever made stayed here before, copied twice a frame and walked again for its length: a frame's work
/// grew with the clip's length, not with the ribbon's. A Lifetime longer than one the history was cut
/// for (`cut_for`) would want those points back: the history is then made again from the first frame.
#[derive(Clone)]
struct TrailScan {
	time: f32,
	index: usize,
	attachment0: Ref,
	attachment1: Ref,
	anchor0: TrailAnchor,
	anchor1: TrailAnchor,
	min_length: f32,
	previous: f32,
	fresh: bool,
	points: Vec<TrailPoint>,
	/// The newest point while it still follows the attachments (MinLength over 0).
	pending: Option<TrailPoint>,
	/// The length of the ribbon behind `points[0]`: that of the expired points no longer kept
	dropped: f32,
	/// The shortest Lifetime points were let go for (infinite: none were)
	cut_for: f32,
}

/// A beam's accumulated `TextureSpeed` scroll through `self.frames[..index]` (excluding the
/// fractional trailing step to `self.time`).
#[derive(Clone, Copy)]
struct BeamScan {
	time: f32,
	index: usize,
	speed: f32,
	offset: f64,
	previous: Option<f32>,
}

fn affine_bits_eq(a: &Affine3A, b: &Affine3A) -> bool {
	a.translation.to_array().map(f32::to_bits) == b.translation.to_array().map(f32::to_bits)
		&& a.matrix3.x_axis.to_array().map(f32::to_bits) == b.matrix3.x_axis.to_array().map(f32::to_bits)
		&& a.matrix3.y_axis.to_array().map(f32::to_bits) == b.matrix3.y_axis.to_array().map(f32::to_bits)
		&& a.matrix3.z_axis.to_array().map(f32::to_bits) == b.matrix3.z_axis.to_array().map(f32::to_bits)
}

/// One continuous emitter still enabled past the playback's last event (never disabled or moved
/// out of the world). Its particle count climbs for `lifetime` seconds after `enabled_since`,
/// reaching steady state at `steady_state_at`.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopingEmitter {
	pub path: String,
	pub class: String,
	/// Enabled in the file before any playback action (starts empty at `t=0` unless `prewarm > 0`).
	pub file_enabled: bool,
	/// Start of the uninterrupted still-open enabled window (`-prewarm` when enabled from the file).
	pub enabled_since: f32,
	/// Effective maximum particle lifetime in seconds (`max_lifetime / TimeScale`, clamped to 20 s).
	pub lifetime: f32,
	/// Earliest non-negative time in seconds when steady state is reached.
	pub steady_state_at: f32,
}

/// Natural-end and looping-emitter provenance for a [`Playback`] on a [`Document`].
#[derive(Clone, Debug, PartialEq)]
pub struct NaturalEnd {
	/// Resolved end time in seconds (clamped to `[0.1, 120.0]`, fallback `2.0`).
	pub seconds: f32,
	/// Latest finite playback event (action + lifetime tail, tween, or motion keyframe), `0.0` if none.
	pub finite_end: f32,
	/// Short provenance tag: `"actions"`, `"tweens"`, `"infinite-tween"`, `"motion"`,
	/// `"looping-emitters"`, `"looping-emitters-and-playback"`, or `"fallback-empty"`.
	pub source: &'static str,
	/// Human-readable explanation of where `seconds` came from.
	pub detail: String,
	/// True when no playback events or looping emitters existed and the 2 s fallback ran.
	pub fallback: bool,
	/// True when at least one tween repeats forever (`repeatCount < 0`; sampled for 1 cycle).
	pub has_infinite_tween: bool,
	/// Continuous emitters still enabled past the playback's last event, in deterministic path order.
	pub looping_emitters: Vec<LoopingEmitter>,
	/// Earliest moment `>= 0` when all `looping_emitters` reach steady state (`None` if none).
	pub steady_state_at: Option<f32>,
}

impl Playback {
	/// Reads a playback JSON file from disk.
	pub fn load_file(path: &std::path::Path) -> Result<Self> {
		let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
		let mut playback: Self = serde_json::from_slice(&bytes).with_context(|| format!("--playback {}", path.display()))?;
		playback.device = path.parent().and_then(recorded_device);
		Ok(playback)
	}

	/// Applies CLI overrides (`--emit`, `--enable`, `--disable`, `--set`, `--tween`, `--parent`,
	/// `R_OBJECT_PARTICLE_SALT`, `--time`) on top of a playback loaded from a file.
	pub fn merge_overlay(&mut self, overlay: Playback, override_time: Option<f32>) {
		if let Some(time) = override_time {
			self.time = time;
		}
		if !overlay.salt.is_empty() {
			self.salt = overlay.salt;
		}
		if overlay.texture_streaming > 0.0 {
			self.texture_streaming = overlay.texture_streaming;
		}
		self.actions.extend(overlay.actions);
		self.tweens.extend(overlay.tweens);
		self.motion.extend(overlay.motion);
		if overlay.play {
			self.play = true;
		}
		if !overlay.viewer.is_empty() {
			self.viewer = overlay.viewer;
		}
		if overlay.frames.is_some() {
			self.frames = overlay.frames;
		}
		if overlay.prewarm != 0.0 {
			self.prewarm = overlay.prewarm;
		}
	}

	/// Resolves the effective playback for a job: inline `playback` (when supplied directly), else
	/// `playback_file` read from disk, with any `overlay` and explicit `time` override merged on top.
	pub fn resolve_source(playback: Option<&Playback>, file: Option<&std::path::Path>, overlay: Option<&Playback>, time: Option<f32>) -> Result<Option<Playback>> {
		if playback.is_none() && file.is_none() && overlay.is_none() && time.is_none() {
			return Ok(None);
		}
		let mut resolved = match (playback, file) {
			(Some(playback), _) => playback.clone(),
			(None, Some(path)) => Self::load_file(path)?,
			(None, None) => Playback::default(),
		};
		match overlay {
			Some(overlay) => resolved.merge_overlay(overlay.clone(), time),
			None => {
				if let Some(time) = time {
					resolved.time = time;
				}
			}
		}
		Ok(Some(resolved))
	}

	/// No motion, tweens, property sets, switching or parenting at any moment: only emits (and
	/// Clear, TimeScale), which the extracted scene's history carries ([`Resolved::apply_history`]).
	pub fn changes_nothing(&self) -> bool {
		self.motion.is_empty() && self.tweens.is_empty() && self.actions.iter().all(|action| action.set.is_empty() && action.enabled.is_none() && action.parent.is_none())
	}

	/// Whether it names the Lighting or the Terrain's Clouds (a target or a new parent under either): a
	/// model file is then given them for it to change ([`super::load::Document::give_lighting`]).
	/// Whether one path names Lighting, a child of Lighting, or Workspace.Terrain.Clouds.
	pub(crate) fn path_touches_lighting(path: &str) -> bool {
		let clouds = |segments: &[String]| segments.len() >= super::load::CLOUDS_PATH.len() && segments.iter().zip(super::load::CLOUDS_PATH).all(|(segment, name)| segment == name);
		super::load::split_path(path).is_ok_and(|segments| segments.first().is_some_and(|first| first == "Lighting") || clouds(&segments))
	}

	/// Whether one action touches Lighting or Workspace.Terrain.Clouds.
	pub(crate) fn action_touches_lighting(action: &Action) -> bool {
		Self::path_touches_lighting(&action.target) || action.parent.as_deref().is_some_and(Self::path_touches_lighting)
	}

	pub fn touches_lighting(&self) -> bool {
		self.actions.iter().any(Self::action_touches_lighting) || self.tweens.iter().any(|tween| Self::path_touches_lighting(&tween.target))
	}

	/// Resolves targets and events against `document` (before [`Playback::apply_state`]).
	pub fn resolve<'a>(&'a self, document: &Document) -> Result<Resolved<'a>> {
		self.resolve_at(document, self.time)
	}

	/// The last time a moment at `time` waits for frames up to: events up to some time after the
	/// moment drawn wait for frames too.
	fn latest(&self, time: f32) -> f32 {
		self.actions.iter().map(|action| action.at).chain(self.tweens.iter().map(|tween| tween.at)).map(|at| at + 10.0).fold(time, f32::max)
	}

	/// Natural end of the playback in seconds (for `r-object cost --duration auto`): the latest action
	/// (plus the maximum particle/trail lifetime tail, clamped to 10 s), tween finish (one cycle for
	/// infinite repeats), motion keyframe, or looping emitter steady-state window (`steady_state_at + 1 s`),
	/// falling back to 2 s and capped at 120 s.
	pub fn natural_end(&self, document: &Document) -> f32 {
		self.natural_end_info(document).seconds
	}

	/// Detailed natural-end and looping-emitter analysis of this playback against `document`.
	pub fn natural_end_info(&self, document: &Document) -> NaturalEnd {
		let mut action_end = 0.0f32;
		let mut tween_end = 0.0f32;
		let mut motion_end = 0.0f32;
		let mut has_infinite_tween = false;

		for action in &self.actions {
			let at = if action.at.is_finite() { action.at.max(0.0) } else { 0.0 };
			action_end = action_end.max(at);
			if action.emit.is_some() || action.enabled.is_some() {
				if let Ok(targets) = resolve(document, &action.target) {
					for target in targets {
						for referent in descendants(document, target) {
							let Some(instance) = document.dom.get_by_ref(referent) else {
								continue;
							};
							if action.class.as_deref().is_some_and(|class| !props::is_a(instance, class)) {
								continue;
							}
							let life = match instance.class.as_str() {
								"ParticleEmitter" => match props::get(instance, "Lifetime") {
									Some(Variant::NumberRange(range)) => range.min.max(range.max),
									_ => 10.0,
								},
								"Trail" => props::f32(instance, "Lifetime", 2.0),
								"Fire" => 1.5,
								"Smoke" => 4.0,
								"Sparkles" => 1.5,
								"Explosion" => 1.0,
								_ => continue,
							};
							let life = if life.is_finite() { life.clamp(0.0, 10.0) } else { 0.0 };
							let (delay, dur) = match &action.emit {
								Some(Emit::Mode(_)) => (
									attribute_number(instance, "EmitDelay").unwrap_or(0.0).max(0.0),
									attribute_number(instance, "EmitDuration").unwrap_or(0.0).max(0.0),
								),
								_ => (0.0, 0.0),
							};
							action_end = action_end.max(at + delay + dur + life);
						}
					}
				}
			}
		}
		for tween in &self.tweens {
			if !tween.keys.is_empty() {
				for key in &tween.keys {
					if key.at.is_finite() {
						tween_end = tween_end.max(key.at.max(0.0));
					}
				}
			} else if tween.to.is_some() {
				let at = if tween.at.is_finite() { tween.at.max(0.0) } else { 0.0 };
				let delay = if tween.delay.is_finite() { tween.delay.max(0.0) } else { 0.0 };
				let dur = if tween.duration.is_finite() { tween.duration.max(0.0) } else { 0.0 };
				let cycle = dur * if tween.reverses { 2.0 } else { 1.0 };
				let repeats = if tween.repeat_count < 0 {
					has_infinite_tween = true;
					1.0
				} else {
					tween.repeat_count as f32 + 1.0
				};
				tween_end = tween_end.max(at + delay + cycle * repeats);
			}
		}
		for motion in &self.motion {
			for key in &motion.keys {
				if key.at.is_finite() {
					motion_end = motion_end.max(key.at.max(0.0));
				}
			}
		}

		let finite_end = action_end.max(tween_end).max(motion_end);
		let looping_emitters = self.detect_looping_emitters(document);
		let steady_state_at = looping_emitters.iter().map(|e| e.steady_state_at).reduce(f32::max);
		let steady_window = steady_state_at.map(|t| t + 1.0);

		let finite_parts = || {
			let mut parts = Vec::new();
			if action_end > 0.0 {
				parts.push(format!("actions {:.2}s", action_end));
			}
			if tween_end > 0.0 {
				if has_infinite_tween {
					parts.push(format!("infinite tween 1 cycle {:.2}s", tween_end));
				} else {
					parts.push(format!("tweens {:.2}s", tween_end));
				}
			}
			if motion_end > 0.0 {
				parts.push(format!("motion {:.2}s", motion_end));
			}
			parts.join(", ")
		};

		let (raw_seconds, source, detail, fallback) = if let Some(steady_at) = steady_state_at {
			let target = steady_window.unwrap_or(steady_at + 1.0);
			let combined = finite_end.max(target);
			let count = looping_emitters.len();
			if finite_end > 0.0 {
				(
					combined,
					"looping-emitters-and-playback",
					format!(
						"{count} looping emitter{} (steady state at {steady_at:.2}s + 1.00s window) and playback ({})",
						if count == 1 { "" } else { "s" },
						finite_parts()
					),
					false,
				)
			} else {
				(
					combined,
					"looping-emitters",
					format!(
						"{count} looping emitter{} still running (steady state at {steady_at:.2}s + 1.00s steady window)",
						if count == 1 { "" } else { "s" }
					),
					false,
				)
			}
		} else if !finite_end.is_finite() || finite_end <= 0.0 {
			(
				2.0,
				"fallback-empty",
				"fallback 2.00s (no playback actions, tweens, motion, or looping emitters)".to_string(),
				true,
			)
		} else {
			let source = if tween_end >= action_end && tween_end >= motion_end {
				if has_infinite_tween { "infinite-tween" } else { "tweens" }
			} else if action_end >= motion_end {
				"actions"
			} else {
				"motion"
			};
			(finite_end, source, finite_parts(), false)
		};

		let seconds = if !raw_seconds.is_finite() || raw_seconds <= 0.0 {
			2.0
		} else {
			raw_seconds.clamp(0.1, 120.0)
		};

		NaturalEnd {
			seconds,
			finite_end: if finite_end.is_finite() { finite_end.max(0.0) } else { 0.0 },
			source,
			detail,
			fallback,
			has_infinite_tween,
			looping_emitters,
			steady_state_at,
		}
	}

	/// Continuous emitters (`ParticleEmitter` with `Rate > 0`, `Fire`, `Smoke`, `Sparkles`) that are
	/// in the world and still enabled after the playback's last event.
	fn detect_looping_emitters(&self, document: &Document) -> Vec<LoopingEmitter> {
		struct State {
			path: String,
			class: String,
			initial_in_world: bool,
			initial_enabled: bool,
			in_world: Vec<(f32, bool)>,
			enabled: Vec<(f32, bool)>,
			forced: Vec<(f32, bool)>,
			rate_events: Vec<(f32, f32)>,
			time_scale_events: Vec<(f32, f32)>,
			raw_life: f32,
		}

		let mut world_set: std::collections::HashSet<Ref> = std::collections::HashSet::new();
		for &root in &document.roots {
			world_set.extend(descendants(document, root));
		}

		let prewarm = if self.prewarm.is_finite() { self.prewarm.max(0.0) } else { 0.0 };
		let mut states: std::collections::HashMap<Ref, State> = std::collections::HashMap::new();
		for instance in document.dom.descendants() {
			let class = instance.class.as_str();
			if !matches!(class, "ParticleEmitter" | "Fire" | "Smoke" | "Sparkles") {
				continue;
			}
			let referent = instance.referent();
			let initial_in_world = world_set.contains(&referent);
			let initial_enabled = props::bool(instance, "Enabled", true);
			let initial_rate = if class == "ParticleEmitter" {
				props::f32(instance, "Rate", 20.0).max(0.0)
			} else {
				1.0
			};
			let initial_time_scale = props::f32(instance, "TimeScale", 1.0).max(0.0);
			let raw_life = match class {
				"ParticleEmitter" => match props::get(instance, "Lifetime") {
					Some(Variant::NumberRange(range)) => range.min.max(range.max),
					_ => 10.0,
				},
				"Fire" => 1.5,
				"Smoke" => 4.0,
				"Sparkles" => 1.5,
				_ => 0.0,
			};
			states.insert(
				referent,
				State {
					path: path_of(document, referent),
					class: class.to_string(),
					initial_in_world,
					initial_enabled,
					in_world: vec![(-prewarm, initial_in_world)],
					enabled: if initial_enabled { vec![(-prewarm, true)] } else { Vec::new() },
					forced: Vec::new(),
					rate_events: vec![(-prewarm, initial_rate)],
					time_scale_events: vec![(-prewarm, initial_time_scale)],
					raw_life,
				},
			);
		}
		if states.is_empty() {
			return Vec::new();
		}

		for action in &self.actions {
			let at = if action.at.is_finite() { action.at.max(0.0) } else { 0.0 };
			let Ok(targets) = resolve(document, &action.target) else {
				continue;
			};
			let by_attributes = match &action.emit {
				Some(Emit::Mode(mode)) => ByAttributes::parse(mode).ok(),
				_ => None,
			};
			for &target in &targets {
				for referent in descendants(document, target) {
					let Some(instance) = document.dom.get_by_ref(referent) else {
						continue;
					};
					let Some(state) = states.get_mut(&referent) else {
						continue;
					};
					if action.class.as_deref().is_some_and(|class| !props::is_a(instance, class)) {
						continue;
					}
					if let Some(on) = action.enabled {
						if action.force {
							state.forced.push((at, on));
						} else {
							state.enabled.push((at, on));
						}
					}
					if let Some(ts) = action.time_scale {
						state.time_scale_events.push((at, ts.max(0.0)));
					}
					if instance.class == "ParticleEmitter"
						&& let Some(mode) = by_attributes
					{
						let delay = attribute_number(instance, "EmitDelay").unwrap_or(0.0).max(0.0);
						let dur = attribute_number(instance, "EmitDuration").unwrap_or(0.0).max(0.0);
						match mode {
							ByAttributes::Attributes | ByAttributes::Immediate => {
								state.enabled.push((at, true));
								state.enabled.push((at + dur, false));
							}
							ByAttributes::Cutscene | ByAttributes::Delayed if dur > 0.0 => {
								state.enabled.push((at + delay, true));
								state.enabled.push((at + delay + dur, false));
							}
							_ => {}
						}
					}
				}
			}

			// Property sets (`set`) and parenting (`parent`) use `of_class` targeting.
			if !action.set.is_empty() || action.parent.is_some() {
				let own = of_class(document, targets, action.class.as_deref());
				if !action.set.is_empty() {
					for &referent in &own {
						let Some(state) = states.get_mut(&referent) else {
							continue;
						};
						if let Some(v) = action.set.get("Enabled").and_then(|v| v.as_bool()) {
							state.enabled.push((at, v));
						}
						if state.class == "ParticleEmitter"
							&& let Some(v) = action.set.get("Rate").and_then(|v| v.as_f64())
						{
							state.rate_events.push((at, (v as f32).max(0.0)));
						}
						if let Some(v) = action.set.get("TimeScale").and_then(|v| v.as_f64()) {
							state.time_scale_events.push((at, (v as f32).max(0.0)));
						}
					}
				}
				if let Some(path) = &action.parent {
					let trimmed = path.trim();
					let into_world = if trimmed.is_empty() || trimmed == "nil" {
						false
					} else if let Ok(parents) = resolve(document, trimmed) {
						parents.first().is_some_and(|p| world_set.contains(p) || document.roots.contains(p))
					} else {
						false
					};
					for &moved in &own {
						for descendant in descendants(document, moved) {
							if let Some(state) = states.get_mut(&descendant) {
								state.in_world.push((at, into_world));
							}
						}
					}
				}
			}
		}

		// Finite tweens on Rate / TimeScale can turn a looping emitter off.
		for tween in &self.tweens {
			if tween.repeat_count < 0 || tween.reverses {
				continue;
			}
			let prop = tween.property.as_str();
			if prop != "Rate" && prop != "TimeScale" {
				continue;
			}
			let Ok(targets) = resolve(document, &tween.target) else {
				continue;
			};
			let final_val = if let Some(last) = tween.keys.last() {
				last.value.as_f64().map(|v| (last.at, v as f32))
			} else if let Some(to) = tween.to.as_ref().and_then(|v| v.as_f64()) {
				let at = if tween.at.is_finite() { tween.at.max(0.0) } else { 0.0 };
				let delay = if tween.delay.is_finite() { tween.delay.max(0.0) } else { 0.0 };
				let dur = if tween.duration.is_finite() { tween.duration.max(0.0) } else { 0.0 };
				// each iteration after its delay ([`Running`])
				Some((at + (delay + dur) * (tween.repeat_count as f32 + 1.0), to as f32))
			} else {
				None
			};
			let Some((end_at, end_val)) = final_val else {
				continue;
			};
			for referent in of_class(document, targets, tween.class.as_deref()) {
				if let Some(state) = states.get_mut(&referent) {
					if prop == "Rate" && state.class == "ParticleEmitter" {
						state.rate_events.push((end_at, end_val.max(0.0)));
					} else if prop == "TimeScale" {
						state.time_scale_events.push((end_at, end_val.max(0.0)));
					}
				}
			}
		}

		let open_since = |events: &mut Vec<(f32, bool)>| -> Option<f32> {
			events.sort_by(|a, b| a.0.total_cmp(&b.0));
			if !events.last().is_some_and(|(_, on)| *on) {
				return None;
			}
			let mut since = events.last().unwrap().0;
			for &(t, on) in events.iter().rev() {
				if on {
					since = t;
				} else {
					break;
				}
			}
			Some(since)
		};

		let mut out = Vec::new();
		for mut state in states.into_values() {
			if !state.forced.is_empty() {
				state.forced.sort_by(|a, b| a.0.total_cmp(&b.0));
				let first = state.forced[0].0;
				state.enabled.retain(|(t, _)| *t < first - 1e-6);
				state.enabled.extend_from_slice(&state.forced);
			}
			let Some(in_world_since) = open_since(&mut state.in_world) else {
				continue;
			};
			let Some(enabled_since_raw) = open_since(&mut state.enabled) else {
				continue;
			};
			state.rate_events.sort_by(|a, b| a.0.total_cmp(&b.0));
			let final_rate = state.rate_events.last().map(|(_, r)| *r).unwrap_or(0.0);
			if final_rate <= 0.0 {
				continue;
			}
			state.time_scale_events.sort_by(|a, b| a.0.total_cmp(&b.0));
			let final_ts = state.time_scale_events.last().map(|(_, s)| *s).unwrap_or(1.0);
			if final_ts <= 0.0 {
				continue;
			}
			let enabled_since = enabled_since_raw.max(in_world_since);
			let lifetime = if state.raw_life.is_finite() {
				(state.raw_life.max(0.0) / final_ts).clamp(0.0, 20.0)
			} else {
				0.0
			};
			let steady_state_at = (enabled_since + lifetime).max(0.0);
			out.push(LoopingEmitter {
				path: state.path,
				class: state.class,
				file_enabled: state.initial_in_world && state.initial_enabled,
				enabled_since,
				lifetime,
				steady_state_at,
			});
		}
		out.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.class.cmp(&b.class)));
		out
	}

	/// [`Playback::resolve`] for the moment `time` (whatever `self.time` holds).
	pub fn resolve_at<'a>(&'a self, document: &Document, time: f32) -> Result<Resolved<'a>> {
		self.resolve_owned(document, time)
	}

	/// [`Playback::resolve_at`], holding nothing of the playback: a live scene keeps it while its recording grows
	/// ([`live`]).
	pub(crate) fn resolve_owned(&self, document: &Document, time: f32) -> Result<Resolved<'static>> {
		self.resolve_with(document, time, &Paths::new(document))
	}

	/// [`Playback::resolve_owned`] finding the targets with `paths`.
	fn resolve_with(&self, document: &Document, time: f32, paths: &Paths<'_>) -> Result<Resolved<'static>> {
		let latest = self.latest(time);
		let grid = frame_times(self.frames.as_deref(), latest, self.prewarm);
		let mut tracks = Vec::new();
		let mut motion_tracks = Vec::with_capacity(self.motion.len());
		for motion in &self.motion {
			let first = tracks.len();
			for referent in paths.get(&motion.target)? {
				if let Some(tag) = &motion.tagged {
					if !document.dom.get_by_ref(referent).is_some_and(|instance| super::follow::has_tag(instance, tag)) {
						continue;
					}
				}
				let rest = rest_cframe(document, referent).with_context(|| format!("playback: {} has no CFrame to move", motion.target))?;
				let mut keys = Vec::new();
				for key in &motion.keys {
					keys.push(track_key(motion, rest, key)?);
				}
				keys.sort_by(|a, b| a.0.total_cmp(&b.0));
				tracks.push(Track { referent, rest, keys, physics_from: motion.physics_from });
			}
			motion_tracks.push(first..tracks.len());
		}
		// every emitter, trail and legacy effect's events, from the file's state and the actions
		let mut timelines: std::collections::HashMap<Ref, Timeline> = std::collections::HashMap::new();
		for instance in document.dom.descendants() {
			if let Some(timeline) = file_timeline(instance, self.prewarm) {
				timelines.insert(instance.referent(), timeline);
			}
		}
		{
			let mut sink = TimelineSink { timelines: &mut timelines, raw: None, touched: None };
			for action in &self.actions {
				effect_events(action, document, paths, &grid, &mut sink, None)?;
			}
		}
		// an Explosion nothing emits goes off when the effect is placed in the world, at 0
		for instance in document.dom.descendants() {
			if instance.class == "Explosion"
				&& let Some(timeline) = timelines.get_mut(&instance.referent())
				&& timeline.emits.is_empty()
			{
				timeline.emits.push(Burst::at(quantize(&grid, 0.0), 1));
			}
		}
		// forced switches win over the playback's own
		let forced = self.forced_switches(document, paths, &grid)?;
		for (referent, switches) in &forced {
			if let Some(timeline) = timelines.get_mut(referent) {
				timeline.force(switches);
			}
		}
		let start = -self.prewarm;
		let mut timelines: std::collections::HashMap<Ref, Timeline> = timelines.into_iter().map(|(referent, timeline)| (referent, timeline.sorted(start))).collect();
		// every property set, switched or tweened, and every instance parented elsewhere, their events
		// in time order (an action's before a tween's at the same time)
		let mut state = StateEvents::default();
		for action in &self.actions {
			state.add(action, document, paths, &grid, None, None)?;
		}
		let tweens: Vec<std::sync::Arc<Tween>> = self.tweens.iter().cloned().map(std::sync::Arc::new).collect();
		for tween in &tweens {
			if tween.keys.is_empty() && tween.to.is_none() {
				bail!("playback: tween {}.{} has neither keys nor to", tween.target, tween.property);
			}
			// played in the frame at or after `at` (its delay is counted from there: [`Running`])
			let start = quantize(&grid, tween.at);
			for referent in of_class(document, paths.get(&tween.target)?, tween.class.as_deref()) {
				let index = state.channel(document, referent, &tween.property);
				if tween.keys.is_empty() {
					state.channels[index].events.push((start, Event::Tween(tween.clone())));
				} else {
					state.channels[index].keyframes = Some(tween.clone());
				}
			}
		}
		let StateEvents { mut channels, known, mut parents, parent_by_ref, mut refs, ref_by_key: _ } = state;
		for channel in &mut channels {
			channel.finalize(&grid);
		}
		for (_, events) in &mut parents {
			events.sort_by(|a, b| a.0.total_cmp(&b.0));
		}
		// what a Roblox client runs of an emitter, a trail, a beam or a legacy effect the playback takes out of
		// the world and back ([`Timeline::in_world`])
		let mut out_of_world = std::collections::HashMap::new();
		for (referent, spans) in world_spans(document, &parents, start, timelines.keys().copied().filter(|&referent| document.dom.get_by_ref(referent).is_some_and(|instance| world_runs(instance.class.as_str())))) {
			if let Some(timeline) = timelines.get_mut(&referent) {
				out_of_world.insert(referent, (timeline.clone(), spans.clone()));
				let moved = std::mem::take(timeline).in_world(&spans);
				let explosion = document.dom.get_by_ref(referent).is_some_and(|instance| instance.class == "Explosion");
				*timeline = if explosion { moved.goes_off_entering(&spans) } else { moved }.sorted(start);
			}
		}
		for (_, _, events) in &mut refs {
			events.sort_by(|a, b| a.0.total_cmp(&b.0));
		}
		let homes = parents.iter().map(|(referent, _)| document.dom.get_by_ref(*referent).map_or(Ref::none(), |instance| instance.parent())).collect();
		let named = refs.iter().map(|(referent, property, _)| document.dom.get_by_ref(*referent).and_then(|instance| props::reference(instance, property)).unwrap_or(Ref::none())).collect();
		let mut track_by_ref = std::collections::HashMap::with_capacity(tracks.len());
		for (index, track) in tracks.iter().enumerate() {
			track_by_ref.entry(track.referent).or_insert(index);
		}
		let end = grid.partition_point(|&frame| frame <= time + 1e-4);
		let frames = grid[..end].to_vec();
		Ok(Resolved {
			playback: Settings::of(self),
			time,
			grid,
			latest,
			tracks,
			motion_tracks,
			track_by_ref,
			moving: Default::default(),
			moving_base: Default::default(),
			movers: Default::default(),
			out_of_world,
			timelines,
			frames,
			channels,
			channel_by_key: known,
			parents,
			parent_by_ref,
			refs,
			homes,
			named,
			forced,
			scans: Default::default(),
			trails: Default::default(),
			beams: Default::default(),
			views: Default::default(),
			chrome: Default::default(),
			live: None,
			fast: false,
			#[cfg(test)]
			trail_full_scans: Default::default(),
			#[cfg(test)]
			trail_frames_scanned: Default::default(),
			_playback: std::marker::PhantomData,
		})
	}

	/// The forced switches ([`Action::force`]) of every switchable instance they reach: at or under
	/// the target in the file, and at or under whatever the playback parents under what they reach.
	fn forced_switches(&self, document: &Document, paths: &Paths<'_>, grid: &[f32]) -> Result<std::collections::HashMap<Ref, Vec<(f32, bool)>>> {
		let mut forced: std::collections::HashMap<Ref, Vec<(f32, bool)>> = std::collections::HashMap::new();
		if !self.actions.iter().any(|action| action.force && action.enabled.is_some()) {
			return Ok(forced);
		}
		// (instance, new parent) of every parenting into the world
		let mut moves: Vec<(Ref, Ref)> = Vec::new();
		for action in &self.actions {
			let Some(path) = &action.parent else {
				continue;
			};
			let parent = paths.parent(path)?;
			if parent.is_some() {
				moves.extend(of_class(document, paths.get(&action.target)?, action.class.as_deref()).into_iter().map(|referent| (referent, parent)));
			}
		}
		for action in self.actions.iter().filter(|action| action.force) {
			let Some(on) = action.enabled else {
				continue;
			};
			let at = quantize(grid, action.at);
			let targets = paths.get(&action.target)?;
			let mut reached: std::collections::HashSet<Ref> = std::collections::HashSet::new();
			for &target in &targets {
				reached.extend(descendants(document, target));
			}
			loop {
				let before = reached.len();
				for &(moved, parent) in &moves {
					if reached.contains(&parent) && !reached.contains(&moved) {
						reached.extend(descendants(document, moved));
					}
				}
				if reached.len() == before {
					break;
				}
			}
			for referent in reached {
				if document.dom.get_by_ref(referent).is_some_and(|instance| switches(action, instance, referent, &targets)) {
					forced.entry(referent).or_default().push((at, on));
				}
			}
		}
		for switches in forced.values_mut() {
			switches.sort_by(|a, b| a.0.total_cmp(&b.0));
		}
		Ok(forced)
	}
}

/// What a moment's history keeps for a later moment of a playback that only grows at its end (a recording drawn as it is
/// made: [`super::live`]): the emitters' Rate scans and the trails' and beams' scans through the frames drawn. A later
/// moment resolved anew takes them up ([`Resolved::resume`]) where its frames begin with the ones they covered, as
/// [`Resolved::at`] keeps them for a moment of the same resolution.
pub(crate) struct Scans {
	grid: Vec<f32>,
	scans: std::collections::HashMap<(Ref, u64, u64), RateScan>,
	trails: std::collections::HashMap<Ref, TrailScan>,
	beams: std::collections::HashMap<Ref, BeamScan>,
}

impl Resolved<'_> {
	/// What this moment's history keeps for a later one ([`Scans`]).
	pub(crate) fn into_scans(self) -> Scans {
		let mut scans = self.scans.into_inner();
		let mut beams = self.beams.into_inner();
		let mut trails = self.trails.into_inner();
		if let Some(live) = self.live {
			live.emitters.into_inner().into_scans(&mut scans, &mut beams, &mut trails);
		}
		Scans { grid: self.frames, scans, trails, beams }
	}

	/// Marks this as a live scene's, whether it keeps its history from frame to frame or works it out anew at each
	/// (a live scene's Anew and Check modes): it takes the history's fast forms where `fast` ([`history_fast`] but in tests).
	pub(crate) fn for_live(&mut self, fast: bool) {
		self.fast = fast;
	}

	/// Takes up what an earlier moment's history kept, when this one's frames begin with the frames it covered (as
	/// [`Resolved::at`] keeps a resolution's scans while its grid only grows); none of it otherwise.
	pub(crate) fn resume(&mut self, kept: Scans) {
		let prefix = kept.grid.len() <= self.frames.len() && kept.grid.iter().zip(&self.frames).all(|(a, b)| a.to_bits() == b.to_bits());
		if !prefix {
			return;
		}
		*self.scans.get_mut() = kept.scans;
		*self.trails.get_mut() = kept.trails;
		*self.beams.get_mut() = kept.beams;
	}
}

impl Resolved<'_> {
	/// The moment this resolved playback currently stands at.
	pub fn time(&self) -> f32 {
		self.time
	}

	/// The frame the moment shows: the last of the playback's frames at or before it, as its events wait for them (a
	/// moment a few microseconds before a frame, its time rounded, still shows the frame before).
	pub fn frame_time(&self) -> f32 {
		match self.grid.partition_point(|&frame| frame <= self.time + 1e-6) {
			0 => self.time,
			count => self.grid[count - 1],
		}
	}

	/// The kind of device the recorded client ran on (a desktop's unless its recording says otherwise).
	pub fn device(&self) -> super::chrome::Device {
		match self.playback.device.as_deref() {
			Some("touch" | "phone" | "tablet") => super::chrome::Device::Touch,
			Some("gamepad" | "console") => super::chrome::Device::Gamepad,
			_ => super::chrome::Device::Desktop,
		}
	}

	/// Moves to the moment `time` of the same document, as resolving it there gives, when its frames
	/// are those this one waits for (false: resolve again).
	pub fn at(&mut self, time: f32) -> bool {
		let latest = self.playback.latest(time);
		if latest.to_bits() != self.latest.to_bits() {
			// with no action or tween nothing is timed by the grid: resolving again gives this but for
			// the grid's end (a map clip without a playback resolved its whole document every frame)
			if self.playback.events {
				return false;
			}
			let new_grid = frame_times(self.playback.frames.as_deref(), latest, self.playback.prewarm);
			let extends_prefix = new_grid.len() >= self.grid.len() && self.grid.iter().zip(&new_grid).all(|(a, b)| a.to_bits() == b.to_bits());
			self.grid = new_grid;
			self.latest = latest;
			self.views.get_mut().clear();
			if !extends_prefix || !self.playback.viewer.is_empty() {
				self.scans.get_mut().clear();
			}
			if !extends_prefix {
				self.trails.get_mut().clear();
				self.beams.get_mut().clear();
			}
		}
		self.time = time;
		let end = self.grid.partition_point(|&frame| frame <= time + 1e-4);
		self.frames.clear();
		self.frames.extend_from_slice(&self.grid[..end]);
		// what moves each instance follows the parents of the moment drawn
		self.moving.get_mut().clear();
		true
	}

	/// The nearest moving target at or above an instance.
	fn track_of(&self, document: &Document, referent: Ref) -> Option<usize> {
		if let Some(known) = self.moving.read().get(&referent) {
			return *known;
		}
		if let Some(known) = self.moving_base.get(&referent) {
			return *known;
		}
		let found = match self.track_by_ref.get(&referent).copied() {
			Some(index) => Some(index),
			None => {
				let parent = document.dom.get_by_ref(referent).map(|instance| instance.parent()).filter(|parent| parent.is_some());
				parent.and_then(|parent| self.track_of(document, parent))
			}
		};
		self.moving.write().insert(referent, found);
		found
	}

	/// An emitter's viewer-masked timeline over the grid ([`Playback::viewer`]), none without a
	/// viewer: from each frame of the grid's previous one on, 1 where the viewer's camera at that
	/// frame could draw the emitter's particles (a ball about where it emits as far as they reach),
	/// else 0, masked into `time_scale` and `spawn_scale` with precomputed [`ScaleCurve`]s. Worked
	/// out once per grid.
	fn watched_timeline(&self, referent: Ref, base: &Timeline, emitter: &super::particles::ParticleEmitter, anchor: &TrailAnchor, size_channel: Option<&Channel>) -> Option<std::sync::Arc<Timeline>> {
		let viewer = &self.playback.viewer;
		if viewer.is_empty() {
			return None;
		}
		if let Some(live) = &self.live {
			return Some(self.watched_live(live, referent, base, emitter, anchor, size_channel));
		}
		// a legacy effect's systems that share a random stream (Sparkles' stars and their white cores) share
		// its seed, so the key tells them apart by path
		let view_key = (referent, emitter.seed, path_key(&emitter.path));
		if let Some(cached) = self.views.lock().get(&view_key) {
			return Some(cached.clone());
		}
		let (reach_a, reach_b, reach_c) = reach_terms(emitter);
		let mut view: Vec<(f32, f32)> = Vec::new();
		let mut viewer_idx = 0usize;
		let static_emitter = matches!(anchor, TrailAnchor::Static { .. }) && size_channel.is_none();
		let static_center = match anchor {
			TrailAnchor::Static { cframe } => Vec3::from(cframe.translation),
			_ => Vec3::ZERO,
		};
		// a Cylinder past ShapePartial 1 or below 0 starts particles past its part's ends (0 for the rest)
		let static_radius = emitter.size.length() * 0.5 + emitter.spawn_spill(emitter.size) + reach_a + reach_b + reach_c;
		let mut last_viewer_idx = usize::MAX;
		let mut last_seen = 0.0f32;
		for (index, &frame) in self.grid.iter().enumerate() {
			while viewer_idx + 1 < viewer.len() && viewer[viewer_idx + 1].at <= frame + 1e-4 {
				viewer_idx += 1;
			}
			let seen = if static_emitter {
				if viewer_idx != last_viewer_idx {
					last_viewer_idx = viewer_idx;
					last_seen = if viewer[viewer_idx].sees(static_center, static_radius) { 1.0 } else { 0.0 };
				}
				last_seen
			} else {
				let center = match anchor {
					TrailAnchor::Static { .. } => static_center,
					moving => Vec3::from(moving.sample(&self.tracks, frame).translation),
				};
				let size = size_channel.and_then(|channel| channel.at_vec3(frame)).unwrap_or(emitter.size);
				let radius = size.length() * 0.5 + emitter.spawn_spill(size) + reach_a + reach_b + reach_c;
				if viewer[viewer_idx].sees(center, radius) { 1.0 } else { 0.0 }
			};
			let from = if index == 0 { f32::NEG_INFINITY } else { self.grid[index - 1] };
			if view.last().is_none_or(|&(_, last)| last != seen) {
				view.push((from, seen));
			}
		}
		let masked_timeline = std::sync::Arc::new(
			Timeline {
				enabled: base.enabled.clone(),
				time_scale: masked(&base.time_scale, &view),
				spawn_scale: masked(&base.spawn_scale, &view),
				emits: base.emits.clone(),
				clears: base.clears.clone(),
				time_curve: ScaleCurve::default(),
				spawn_curve: ScaleCurve::default(),
			}
			.with_curves(-self.playback.prewarm),
		);
		self.views.lock().insert(view_key, masked_timeline.clone());
		Some(masked_timeline)
	}

	/// An instance's world CFrame at `t`, from `now`, its world CFrame at the moment drawn: moved as its
	/// nearest moving target moves between then and `t`.
	pub fn world_at(&self, document: &Document, referent: Ref, now: Affine3A, t: f32) -> Affine3A {
		self.moved(self.track_of(document, referent), now, t)
	}

	/// [`Resolved::world_at`] of an instance whose nearest moving target is `track`.
	fn moved(&self, track: Option<usize>, now: Affine3A, t: f32) -> Affine3A {
		match track {
			Some(index) => {
				let track = &self.tracks[index];
				track.pose(t) * track.pose(self.time).inverse() * now
			}
			None => now,
		}
	}

	/// Sets the model's state at the moment drawn: every moving part's CFrame and every moving
	/// attachment's (relative to its parent), the actions' `set`s and Enabled, and the tweens. What it
	/// changed comes back to undo.
	pub fn apply_state(&self, document: &mut Document) -> Result<Undo> {
		let mut undo = Undo::default();
		let time = self.time;
		// motion: parts follow their nearest moving target, moving attachments are placed, and models'
		// pivots go along as PivotTo carries them (an attachment under a model is relative to its pivot:
		// an effect's pieces fly with the attachments under their models)
		let mut moves: Vec<(Ref, Affine3A)> = Vec::new();
		let mut pivots: Vec<(Ref, Affine3A)> = Vec::new();
		if !self.tracks.is_empty() {
			let mut first = false;
			let Movers { list: movers, at_rest, .. } = self.movers.get_or_init(|| {
				first = true;
				let mut list = Vec::new();
				let mut part_in_track = std::collections::HashMap::new();
				for instance in document.dom.descendants() {
					let referent = instance.referent();
					if props::is_a(instance, "BasePart") {
						if let Some(index) = self.track_of(document, referent) {
							list.push(Mover::Part(referent, index));
							if self.tracks[index].referent != referent
								&& let Some(rest) = props::cframe(instance, "CFrame")
							{
								part_in_track.insert(referent, (index, self.tracks[index].rest.inverse() * rest));
							}
						}
					} else if props::is_a(instance, "Model") {
						list.extend(self.track_of(document, referent).map(|index| Mover::Model(referent, index)));
					} else if props::is_a(instance, "Attachment")
						&& let Some(&index) = self.track_by_ref.get(&referent)
					{
						list.push(Mover::Attachment(referent, index));
					}
				}
				Movers { list, at_rest: self.moving.read().clone(), part_in_track }
			});
			// (a moment moved to with `at` starts from what the walk left, as the walk itself did)
			if !first {
				let mut moving = self.moving.write();
				for (&referent, &found) in at_rest {
					moving.insert(referent, found);
				}
			}
			for &mover in movers {
				// a track's own target goes where its keys put it; what hangs under it follows by the delta
				// (pose times rest inverse times rest: exact in theory, but a part parked far away, as the
				// game's part pools park theirs 9e9 studs out, loses its place to f32 rounding that way)
				match mover {
					Mover::Part(referent, index) => {
						if let Some(rest) = document.dom.get_by_ref(referent).and_then(|instance| props::cframe(instance, "CFrame")) {
							let track = &self.tracks[index];
							moves.push((referent, if track.referent == referent { track.pose(time) } else { track.delta(time) * rest }));
						}
					}
					Mover::Model(referent, index) => {
						if let Some(rest) = document.dom.get_by_ref(referent).and_then(|instance| props::cframe(instance, "WorldPivotData")) {
							let track = &self.tracks[index];
							pivots.push((referent, if track.referent == referent { track.pose(time) } else { track.delta(time) * rest }));
						}
					}
					Mover::Attachment(referent, index) => {
						// placed relative to the parent it has by then (the playback may move it out of its
						// model in this moment: the parents are set below), in the frame its world CFrame is
						// read from there (beams::parent_frame: a part's CFrame, a model's pivot, the world's
						// above a Folder), so it stands where its track puts it
						let parent = self
							.parent_by_ref
							.get(&referent)
							.and_then(|&pidx| {
								let events = &self.parents[pidx].1;
								let pos = events.partition_point(|(at, _)| *at <= time + 1e-6);
								(pos > 0).then(|| events[pos - 1].1)
							})
							.unwrap_or_else(|| document.dom.get_by_ref(referent).map(|instance| instance.parent()).unwrap_or_else(Ref::none));
						let parent_now = match (super::beams::parent_frame(document, parent), self.track_of(document, parent)) {
							(Some(rest), Some(moving)) => self.tracks[moving].delta(time) * rest,
							(Some(rest), None) => rest,
							_ => Affine3A::IDENTITY,
						};
						moves.push((referent, parent_now.inverse() * self.tracks[index].pose(time)));
					}
				}
			}
		}
		for (referent, cframe) in moves {
			undo.set(document, referent, "CFrame", crate::scene::build::cframe(cframe).into());
		}
		for (referent, pivot) in pivots {
			undo.set(document, referent, "WorldPivotData", Variant::OptionalCFrame(Some(crate::scene::build::cframe(pivot))));
		}
		// every property as its sets, switches and tweens leave it by then
		for channel in &self.channels {
			if channel.keyframes.is_none() {
				let index = channel.states.partition_point(|(at, _)| *at <= time + 1e-6);
				if index == 0 {
					continue;
				}
				if let ChannelState::Value { json, primary, alias } = &channel.states[index - 1].1 {
					let Some(value) = json.as_ref() else {
						continue;
					};
					let converted = match primary.get() {
						Some(cached) => cached.clone(),
						None => {
							let existing = document.dom.get_by_ref(channel.referent).and_then(|instance| props::get(instance, channel.property).cloned());
							let converted = variant(value, existing.as_ref()).with_context(|| format!("playback: {}.{}", path_of(document, channel.referent), channel.property))?;
							// (a relative local path set is read where the document's are)
							let converted = document.local_content(converted);
							let _ = primary.set(converted.clone());
							converted
						}
					};
					undo.set(document, channel.referent, channel.property, converted);
					if let Some(alias_name) = channel.alias {
						let converted = match alias.get() {
							Some(cached) => cached.clone(),
							None => {
								let computed = match document.dom.get_by_ref(channel.referent).and_then(|instance| instance.properties.get(&rbx_dom_weak::ustr(alias_name)).cloned()) {
									Some(old) => {
										let converted = variant(value, Some(&old)).with_context(|| format!("playback: {}.{alias_name}", path_of(document, channel.referent)))?;
										Some(document.local_content(converted))
									}
									None => None,
								};
								let _ = alias.set(computed.clone());
								computed
							}
						};
						if let Some(converted) = converted {
							undo.set(document, channel.referent, alias_name, converted);
						}
					}
					continue;
				}
			}
			let Some(value) = channel.at(time) else {
				continue;
			};
			let existing = document.dom.get_by_ref(channel.referent).and_then(|instance| props::get(instance, channel.property).cloned());
			let converted = variant(&value, existing.as_ref()).with_context(|| format!("playback: {}.{}", path_of(document, channel.referent), channel.property))?;
			// (a relative local path set is read where the document's are)
			let converted = document.local_content(converted);
			undo.set(document, channel.referent, channel.property, converted);
			// the content ID's own name too where the instance holds it, which would draw otherwise
			if let Some(alias) = channel.alias
				&& let Some(old) = document.dom.get_by_ref(channel.referent).and_then(|instance| instance.properties.get(&rbx_dom_weak::ustr(alias)).cloned())
			{
				let converted = variant(&value, Some(&old)).with_context(|| format!("playback: {}.{alias}", path_of(document, channel.referent)))?;
				let converted = document.local_content(converted);
				undo.set(document, channel.referent, alias, converted);
			}
		}
		// and every instance under the parent it has by then (a post effect in the Lighting).
		// Apply non-null reparents in forward order (preserving arrival order under new parents)
		// and detaches (parent = none) in reverse order so bulk removal from a large container
		// pops from the back in O(N) rather than shifting its child Vec in O(N^2).
		let mut detaches: Vec<Ref> = Vec::new();
		for (referent, events) in &self.parents {
			let pos = events.partition_point(|(at, _)| *at <= time + 1e-6);
			if pos > 0 {
				let target = events[pos - 1].1;
				if target.is_some() {
					undo.reparent(document, *referent, target);
				} else {
					detaches.push(*referent);
				}
			}
		}
		for referent in detaches.into_iter().rev() {
			undo.reparent(document, referent, Ref::none());
		}
		// every instance reference as its sets leave it (a beam's attachments)
		for (referent, property, events) in &self.refs {
			let pos = events.partition_point(|(at, _)| *at <= time + 1e-6);
			if pos > 0 {
				undo.set(document, *referent, property, Variant::Ref(events[pos - 1].1));
			}
		}
		// forced switches over whatever switched, set or tweened Enabled
		for (referent, switches) in &self.forced {
			let pos = switches.partition_point(|(at, _)| *at <= time + 1e-6);
			if pos > 0 {
				undo.set(document, *referent, "Enabled", Variant::Bool(switches[pos - 1].1));
			}
		}
		Ok(undo)
	}

	/// Every instance whose state it changes at some moment: the moving targets (what hangs under
	/// them moves with them), every property's instance, every instance parented elsewhere and each
	/// of its new parents, every forced switch's instance, every instance whose references it sets.
	/// What it leaves alone is as in the file at every moment (video.rs: a root none of these is at,
	/// under or above is extracted once).
	pub fn touched(&self) -> Vec<Ref> {
		let mut touched: Vec<Ref> = self.tracks.iter().map(|track| track.referent).collect();
		touched.extend(self.channels.iter().map(|channel| channel.referent));
		for (referent, events) in &self.parents {
			touched.push(*referent);
			touched.extend(events.iter().map(|(_, parent)| *parent).filter(|parent| parent.is_some()));
		}
		touched.extend(self.forced.keys().copied());
		touched.extend(self.refs.iter().map(|(referent, ..)| *referent));
		touched
	}

	/// The channel of one property of one instance, if anything changes it.
	fn channel(&self, referent: Ref, property: &str) -> Option<&Channel> {
		self.channel_by_key.get(&(referent, property)).map(|&index| &self.channels[index])
	}

	/// What the playback last set or tweened a property to by `time` (events of the frame at `time` included); `None`
	/// before its first change, or when the playback never changes it.
	pub fn changed_value(&self, referent: Ref, property: &str, time: f32) -> Option<serde_json::Value> {
		self.channel(referent, property)?.at(time)
	}

	/// Every value the playback sets a property to, with its time, oldest first (a tween's pieces left out).
	pub fn change_times(&self, referent: Ref, property: &str) -> Vec<(f32, serde_json::Value)> {
		let states = self.channel(referent, property).map(|channel| channel.states.as_slice()).unwrap_or_default();
		states
			.iter()
			.filter_map(|(time, state)| match state {
				ChannelState::Value { json: Some(value), .. } => Some((*time, value.clone())),
				_ => None,
			})
			.collect()
	}

	/// What a property is at the playback's frames: each value it changes to, with the frame's time, oldest first. A
	/// keyframe tween's are its own values at its keys' frames (their times are rounded to 10 microseconds in a recording)
	/// and between them where each frame stands.
	pub(super) fn steps(&self, referent: Ref, property: &str) -> Vec<(f32, serde_json::Value)> {
		let Some(channel) = self.channel(referent, property) else {
			return Vec::new();
		};
		let keyed = &channel.sorted_keyframes;
		if channel.keyframes.is_none() && !channel.states.iter().any(|(_, state)| matches!(state, ChannelState::Tween { .. })) {
			return self.change_times(referent, property);
		}
		let last = self.grid.last().copied().unwrap_or(0.0);
		let end = keyed.last().map_or(last, |key| key.0);
		let further = (1..).map(|index| last + index as f32 / FRAME_RATE).take_while(|&frame| frame <= end + 1.0 / FRAME_RATE);
		let mut steps: Vec<(f32, serde_json::Value)> = Vec::new();
		for frame in self.grid.iter().copied().filter(|&frame| frame >= 0.0).chain(further) {
			let at = keyed.partition_point(|key| key.0 < frame - 2e-5);
			let value = match keyed.get(at).filter(|key| key.0 <= frame + 2e-5) {
				Some(key) => Some(key.1.clone()),
				None => channel.at(frame),
			};
			if let Some(value) = value
				&& steps.last().is_none_or(|(_, before)| *before != value)
			{
				steps.push((frame, value));
			}
		}
		steps
	}

	/// The playback's frames, to ten seconds past its last event.
	pub(super) fn frames_to_come(&self) -> &[f32] {
		&self.grid
	}

	/// What the file has a reference of an instance's name, and what the playback sets it to (time, instance: none for
	/// null), oldest first; `None` when it never sets it.
	pub(super) fn reference_steps(&self, referent: Ref, property: &str) -> Option<(Ref, &[(f32, Ref)])> {
		let index = self.refs.iter().position(|(of, name, _)| *of == referent && *name == property)?;
		Some((self.named[index], &self.refs[index].2))
	}

	/// Every instance the playback parents elsewhere: where the file has it, and where it is put (none: out of the world),
	/// oldest first.
	pub(super) fn parent_steps(&self) -> impl Iterator<Item = (Ref, Ref, &[(f32, Ref)])> {
		self.parents.iter().zip(&self.homes).map(|((referent, changes), home)| (*referent, *home, changes.as_slice()))
	}

	/// What Roblox's own GUI is read from over the recording, made once for a local player and its stats.
	pub(super) fn chrome_track(&self, places: ChromePlaces, make: impl FnOnce() -> super::chrome::Track) -> std::sync::Arc<super::chrome::Track> {
		let mut kept = self.chrome.lock();
		match kept.as_ref() {
			Some((of, track)) if *of == places => track.clone(),
			_ => {
				let track = std::sync::Arc::new(make());
				*kept = Some((places, track.clone()));
				track
			}
		}
	}

	/// The value a property the playback changes holds in the file (or its class's default, when the file has none).
	pub fn file_value(&self, referent: Ref, property: &str) -> Option<serde_json::Value> {
		self.channel(referent, property)?.initial.clone()
	}

	/// Whether all it changes over time is the Lighting, what is in it, the Terrain's Clouds, and the
	/// post effects, Skies and Atmospheres it moves (which draw nothing in the world): what is drawn stays
	/// as in the file, and each moment needs only its Lighting read again (video.rs).
	pub fn changes_only_lighting(&self, document: &Document) -> bool {
		let clouds = document.clouds();
		let lit = |referent: Ref| -> bool {
			if document.dom.get_by_ref(referent).is_some_and(|instance| environment_class(instance.class.as_str())) {
				return true;
			}
			let mut current = referent;
			while let Some(instance) = document.dom.get_by_ref(current) {
				if Some(current) == document.lighting || Some(current) == clouds {
					return true;
				}
				current = instance.parent();
			}
			false
		};
		self.tracks.is_empty() && self.channels.iter().all(|channel| lit(channel.referent)) && self.parents.iter().all(|(referent, _)| lit(*referent)) && self.refs.iter().all(|(referent, ..)| lit(*referent))
	}

	/// Fills the extracted scene's history: each trail's points and each emitter's particles (when
	/// and where it emitted them). `document` is the model at the moment drawn (after `apply_state`),
	/// the scene extracted from it.
	pub fn apply_history(&self, document: &Document, scene: &mut Scene) {
		let _ = self.apply_history_timed(document, scene);
	}

	/// The share of its opacity a ForceField shows at `time` when it was shown after the playback's start
	/// (parented into the world, or set Visible, whichever came last), `None` for anything else: a Roblox
	/// client fades a ForceField in as a whole, its shield, rings and stars alike, one first parented in,
	/// one parented out and back and one set Visible again alike (0.747 on its exact frame clock,
	/// `fixtures/playback-timing.luau` "parentout3": its light 0.006 / 0.067 / 0.218 / 0.484 / 0.753 /
	/// 0.964 / 1.0 of its twin's 12 / 25 / 40 / 60 / 80 / 100 / 150 frames after, two sessions within
	/// 0.006). Its systems' opacity times smoothstep((t + 0.055) / 1.895) gives that light through r-object's
	/// blending and bloom (a shield's light grows as about the 1.4th power of its opacity) within 0.025 at
	/// 18 moments, 0.013 rms.
	fn forcefield_onset(&self, document: &Document, referent: Ref, time: f32) -> Option<f32> {
		const FROM: f32 = -0.055;
		const SPAN: f32 = 1.895;
		if document.dom.get_by_ref(referent).is_none_or(|instance| instance.class != "ForceField") {
			return None;
		}
		let start = -self.playback.prewarm;
		// the start of its present run in the world and of its present run of Visible
		let mut since = f32::NEG_INFINITY;
		for (_, spans) in world_spans(document, &self.parents, start, std::iter::once(referent)) {
			for pair in spans.windows(2) {
				if !pair[0].1 && pair[1].1 && pair[1].0 <= time + 1e-6 {
					since = since.max(pair[1].0);
				}
			}
		}
		if let Some(channel) = self.channel(referent, "Visible") {
			let visible = |t: f32| channel.at(t).or_else(|| channel.initial.clone()).and_then(|value| value.as_bool()).unwrap_or(true);
			for &(at, _) in &channel.events {
				if at <= time + 1e-6 && at > start && !visible(at - 1e-4) && visible(at) {
					since = since.max(at);
				}
			}
		}
		if since <= start {
			return None;
		}
		let x = ((time - since - FROM) / SPAN).clamp(0.0, 1.0);
		Some(x * x * (3.0 - 2.0 * x))
	}

	/// Where an emitter's particles start over time: the pose at `t` of the track that moves it times the pose's inverse at
	/// the moment drawn times the frame it emits from then (`parent_now`), with every history form ([`history_fast`]);
	/// that frame where nothing moves it.
	fn emitter_anchor(&self, track: Option<usize>, parent_now: Affine3A, time: f32) -> TrailAnchor {
		match track {
			None => TrailAnchor::Static { cframe: parent_now },
			Some(index) => TrailAnchor::Dynamic { track: index, inv: self.tracks[index].pose(time).inverse(), cframe: parent_now },
		}
	}

	/// Exact anchor for one Trail attachment at `time`: when the attachment rides a moving track
	/// without an overriding `CFrame` property channel, computes its time-invariant local transform
	/// relative to `tracks[index].pose(t)` directly from `document` (and `movers.part_in_track` for
	/// parts inside moving models) so [`TrailScan`] matches exact bits and hits the cache every frame.
	fn trail_anchor(&self, document: &Document, attachment: Ref, cframe: Affine3A, track: Option<usize>, time: f32) -> TrailAnchor {
		let Some(index) = track else {
			return TrailAnchor::Static { cframe };
		};
		let track_ref = self.tracks[index].referent;
		if self.channel(track_ref, "CFrame").is_none() {
			let mut cur = attachment;
			let mut local = Affine3A::IDENTITY;
			while let Some(instance) = document.dom.get_by_ref(cur) {
				if cur == track_ref {
					// Only `BasePart` and `Attachment` tracks share `tracks[index].pose(t)` as the
					// parent frame (`beams::world_cframe`); a `Model` track moves its `WorldPivotData`,
					// which frames its attachments only without a `PrimaryPart` (`beams::model_pivot`).
					if props::is_a(instance, "BasePart") || props::is_a(instance, "Attachment") {
						return TrailAnchor::Tracked { track: index, local };
					}
					break;
				}
				if props::is_a(instance, "Attachment") {
					local = props::cframe(instance, "CFrame").unwrap_or(Affine3A::IDENTITY) * local;
					cur = instance.parent();
					continue;
				}
				if props::is_a(instance, "BasePart") {
					if self.channel(cur, "CFrame").is_none()
						&& let Some(movers) = self.movers.get()
						&& let Some(&(part_track, part_offset)) = movers.part_in_track.get(&cur)
						&& part_track == index
					{
						return TrailAnchor::Tracked { track: index, local: part_offset * local };
					}
					break;
				}
				break;
			}
		}
		TrailAnchor::Dynamic { track: index, inv: self.tracks[index].pose(time).inverse(), cframe }
	}

	/// Where an emitter emits from at the moment drawn ([`EmitterPlace`]); None where its part has no frame.
	fn emitter_place(&self, document: &Document, emitter: &super::particles::ParticleEmitter, referent: Ref) -> Option<EmitterPlace> {
		// a legacy effect's system follows its mount (an Explosion's stays where it went off)
		let parent = emitter.mount.unwrap_or_else(|| document.dom.get_by_ref(referent).map(|instance| instance.parent()).unwrap_or_else(Ref::none));
		// an emitter outside a part or an attachment stays at the world's origin whatever moves
		// (vfx-model-emitter)
		let orphan = emitter.mount.is_none() && document.dom.get_by_ref(parent).is_none_or(|instance| !props::is_a(instance, "BasePart") && !props::is_a(instance, "Attachment"));
		let fixed = emitter.mount.is_some_and(|mount| mount.is_none()) || orphan;
		let parent_now = if fixed {
			emitter.cframe
		} else {
			let frame = rest_cframe(document, parent)?;
			// a legacy effect's system keeps its own frame on the mount (its offset along the effect's up
			// axis, the turn a system emitting outwards takes): scene::legacy made it from the same rest
			if emitter.mount.is_some() { emitter.cframe } else { frame }
		};
		let track = if fixed { None } else { self.track_of(document, parent) };
		let anchor = self.emitter_anchor(track, parent_now, self.time);
		Some(EmitterPlace { parent, parent_now, track, anchor, fixed })
	}

	/// One emitter's particles at the moment drawn ([`Resolved::apply_history_timed`]), and the substeps its Rate's
	/// scan took. A live scene's emitter with the fast forms keeps its own scan and view and what this worked out
	/// (`kept`: [`live_emitters::Kept`]); otherwise the resolution's maps hold them.
	fn emitter_history(&self, document: &Document, emitter: &mut super::particles::ParticleEmitter, mut kept: Option<&mut live_emitters::Kept>) -> u64 {
		let time = self.time;
		let empty_timeline = Timeline::default();
		let Some(referent) = emitter.referent else {
			return 0;
		};
		// (only legacy effects' systems have a mount)
		if emitter.mount.is_some()
			&& let Some(shown) = self.forcefield_onset(document, referent, time)
		{
			for key in &mut emitter.transparency {
				key.1 = 1.0 - shown * (1.0 - key.1);
				key.2 *= shown;
			}
		}
		let base_timeline = self.timelines.get(&referent).unwrap_or(&empty_timeline);
		let Some(EmitterPlace { parent, parent_now, track, anchor, fixed }) = self.emitter_place(document, emitter, referent) else {
			return 0;
		};
		let frame_at = |t: f32| anchor.sample(&self.tracks, t);
		// LockedToPart particles stay behind once physics moves the part (Motion::physics_from)
		let physics = track.and_then(|index| self.tracks[index].physics_from).filter(|&from| emitter.locked_to_part && time > from);
		let follow_of = |born: f32| physics.map(|from| frame_at(born.max(from)));
		// a part emitter spawns over the part's size at the time (an attack run: a burst at 0 from
		// parts tweened from 0.001 to 20 studs leaves from their centre); a legacy effect's own size
		let size_index = if emitter.mount.is_none() { self.channel_by_key.get(&(parent, "Size")).copied() } else { None };
		let size_channel = size_index.map(|index| &self.channels[index]);
		let size_at = |t: f32| -> Vec3 { size_channel.and_then(|channel| channel.at_vec3(t)).unwrap_or(emitter.size) };
		let velocity_at = |t: f32| (Vec3::from(frame_at(t + 1.0 / 120.0).translation) - Vec3::from(frame_at(t - 1.0 / 120.0).translation)) * 60.0;
		// out of the viewer's view the emitter's clock stands still: it neither emits nor ages
		let watched_tl = match kept.as_deref_mut() {
			Some(kept) if !self.playback.viewer.is_empty() => {
				let live = self.live.as_deref().expect("a kept emitter is a live scene's");
				let version = live.version(referent);
				let key = live::view_key(self, emitter, &anchor, size_channel);
				// (one that left the scene and came back goes on from the scan it left: [`live_emitters::LiveEmitters::align`])
				let view = kept.view.get_or_insert_with(|| live.views.lock().remove(&(referent, emitter.seed, path_key(&emitter.path))).unwrap_or_else(live::ViewScan::new));
				Some(view.advance(self, live, || base_timeline, emitter, &anchor, size_channel, Some(key), version))
			}
			_ => self.watched_timeline(referent, base_timeline, emitter, &anchor, size_channel),
		};
		let timeline = watched_tl.as_deref().unwrap_or(base_timeline);
		let start = -self.playback.prewarm;
		let now = timeline.particle_time(start, time);
		let spawn_now = timeline.spawn_time(start, time);
		let cleared = timeline.last_clear(time).unwrap_or(f32::NEG_INFINITY);
		let longest = emitter.lifetime.0.max(emitter.lifetime.1);
		let mut births = Vec::new();
		// (each birth's frame, and for Dynamic anchors its cached track poses [t, t+1/120, t-1/120], for a kept emitter)
		let mut birth_frames: Vec<f32> = Vec::new();
		let mut birth_poses: Vec<[Affine3A; 3]> = Vec::new();
		let keeping = kept.is_some();
		let keeping_dynamic = keeping && matches!(anchor, TrailAnchor::Dynamic { .. });
		let sample_birth = |at: f32| -> (Affine3A, Vec3, Option<[Affine3A; 3]>) {
			if keeping_dynamic && let TrailAnchor::Dynamic { track, inv, cframe } = anchor {
				let p0 = self.tracks[track].pose(at);
				let p1 = self.tracks[track].pose(at + 1.0 / 120.0);
				let p2 = self.tracks[track].pose(at - 1.0 / 120.0);
				let cf = (p0 * inv) * cframe;
				let vel = (Vec3::from(((p1 * inv) * cframe).translation) - Vec3::from(((p2 * inv) * cframe).translation)) * 60.0;
				(cf, vel, Some([p0, p1, p2]))
			} else {
				(frame_at(at), velocity_at(at), None)
			}
		};
		// each particle's place among the emitter's spawns: the burst particles before a burst, and (once
		// Rate's scan has passed it) the Rate spawns before it
		let per_burst = emitter.emit_count.unwrap_or(1) as u64;
		let mut bursts_before = Vec::with_capacity(timeline.emits.len() + 1);
		bursts_before.push(0u64);
		for emitted in &timeline.emits {
			bursts_before.push(bursts_before[bursts_before.len() - 1] + emitted.count as u64 * per_burst);
		}
		let mut burst_births: Vec<(usize, usize)> = Vec::new();
		for (burst, emitted) in timeline.emits.iter().enumerate() {
			let (at, count) = (emitted.at, emitted.count);
			if at > time + 1e-6 || at < cleared {
				continue;
			}
			let pt = timeline.particle_time(start, at);
			let spawned = timeline.spawn_time(start, at);
			// where its part or attachment is at the burst's frame, whatever moved it between Emit calls
			// in that frame: a Roblox client spawns an Emit's particles at its next particle step
			// ([`Action::cframe`])
			let (cframe, velocity, poses) = sample_birth(at);
			let size = size_at(at);
			for index in 0..count * emitter.emit_count.unwrap_or(1) {
				burst_births.push((births.len(), burst));
				births.push(Birth { born: pt, spawned, cframe, velocity, stream: (1 << 40) + ((burst as u64) << 20) + index as u64, index: bursts_before[burst] + index as u64, size, follow: follow_of(at) });
				if keeping {
					birth_frames.push(at);
					if let Some(p) = poses {
						birth_poses.push(p);
					}
				}
			}
		}
		let burst_count = births.len();
		let mut substeps_taken = 0u64;
		let mut scanned: Option<(bool, bool)> = None;
		// Rate: Studio's per-frame accumulator, in step across emitters (particle-emission rate,
		// particle-moving stream: the particles sit where the emitter was at frames). Each frame's
		// step spawns with the state of the frame before: an emitter enabled in a frame adds Rate times
		// each later step's particle time and emits a particle at that frame for every whole one, the
		// frame it is disabled in still counts, and a TimeScale set in a frame spawns at the old one
		// for that step (particle-rate-edges: Rate 4 enabled at 0.37 s emits in the frame of its
		// disabling at 1.62 s; frozen emitters still spawn in the freezing frame). A step counts up to
		// 1/60 s in its own frame and the rest with the next frame (particle-rate-start: Rates 2-18
		// from the first frame and from 0.3 s, 22 ms frames: Studio's particles a frame younger where a
		// long frame crossed a whole one by less than its excess over 1/60 s; 155 of 166 ages, 109
		// before). That rest is the frame's, not the emitter's: an emitter enabled in a long frame
		// counts the frame's excess with the next one too (particle-rate-fast: Rates 4-65 enabled at 0.2
		// s in three captures; their particles' ages fit a head start of the enabling frame's excess
		// over 1/60 s, 0 / 5.1 / 7.0 ms there, 102 of 112 against 90 without it). The first frame's
		// own step is not recorded, so emitters enabled in it (from the file, or by an action at 0)
		// start without one: Studio's there fit head starts of 8, 0 and 21 ms in the three captures
		if emitter.rate > 0.0 {
			// births already dead at the moment drawn take no room under the cap: counted from 0, Rate
			// 400 filled it with particles long gone by 10.2 s and the emitter stopped (map
			// clips from 10 s: a map's Specks thinned to none, 4,718 particles to 1,464)
			let monotonic = timeline.time_curve.valid_for(start) && timeline.time_curve.monotonic;
			let scan_key = || (referent, emitter.seed, path_key(&emitter.path));
			// Advance strictly forward from the previous moment's live-birth ring when valid,
			// so already-scanned grid frames are never replayed.
			let resume = if monotonic {
				let scan = match kept.as_deref_mut() {
					// (or the one a resolution made anew took up: [`Resolved::resume`])
					Some(kept) => kept.rate.take().or_else(|| self.scans.lock().remove(&scan_key())),
					None => self.scans.lock().remove(&scan_key()),
				};
				scan.filter(|scan| {
					!scan.capped
						&& scan.time <= time
						&& scan.rate.to_bits() == emitter.rate.to_bits()
						&& scan.longest.to_bits() == longest.to_bits()
						&& scan.index <= self.frames.len()
				})
			} else {
				None
			};
			let mut scan = resume.unwrap_or_else(|| RateScan::new(time, emitter.rate, longest));
			// the bursts at or before a frame come before its Rate spawns
			let through = |frame: f32| bursts_before[timeline.emits.partition_point(|emitted| emitted.at <= frame + 1e-6)];
			let substeps = scan.step(&self.frames, timeline, start, now, cleared, longest, f64::from(emitter.rate), monotonic, |frame, pt, cur_s, stream| {
				if births.len() < 4096 {
					births.push(Birth {
						born: pt,
						spawned: cur_s,
						cframe: frame_at(frame),
						velocity: velocity_at(frame),
						stream,
						index: stream - 1 + through(frame),
						size: size_at(frame),
						follow: follow_of(frame),
					});
				}
			});
			let capped = scan.capped;
			if monotonic {
				for birth in &scan.live {
					if births.len() >= 4096 {
						break;
					}
					let (cframe, velocity, poses) = sample_birth(birth.frame);
					births.push(Birth {
						born: birth.pt,
						spawned: birth.cur_s,
						cframe,
						velocity,
						stream: birth.stream,
						index: birth.stream - 1 + through(birth.frame),
						size: size_at(birth.frame),
						follow: follow_of(birth.frame),
					});
					if keeping {
						birth_frames.push(birth.frame);
						if let Some(p) = poses {
							birth_poses.push(p);
						}
					}
				}
			}
			// a burst the scan has not reached comes after every Rate spawn so far
			for (at_birth, burst) in burst_births.drain(..) {
				births[at_birth].index += scan.burst_rates.get(burst).copied().unwrap_or(scan.stream);
			}
			if monotonic {
				(scan.time, scan.rate, scan.longest) = (time, emitter.rate, longest);
				match kept.as_deref_mut() {
					Some(kept) => kept.rate = Some(scan),
					None => {
						self.scans.lock().insert(scan_key(), scan);
					}
				}
			}
			substeps_taken = substeps;
			scanned = Some((monotonic, capped));
		}
		emitter.cframe = parent_now;
		emitter.clocks = (now, spawn_now);
		if let Some(kept) = kept {
			// (it goes on from here next frame whenever Rate's scan goes on and the clock never runs back,
			// including Dynamic moving emitters which refresh living births with exact `(pose * inv) * cframe` arithmetic)
			let incremental = self.fast
				&& emitter.mount.is_none()
				&& physics.is_none()
				&& scanned.is_none_or(|(monotonic, capped)| monotonic && !capped)
				&& timeline.time_curve.valid_for(start)
				&& timeline.time_curve.monotonic;
			kept.worked = Some(live_emitters::Worked {
				props: live_emitters::signature(emitter),
				parent,
				fixed,
				track,
				anchor,
				chain: live_emitters::place_chain(document, parent, track.map(|index| self.tracks[index].referent)),
				size_index,
				version: self.live.as_deref().map_or(0, |live| live.version(referent)),
				cleared,
				longest,
				incremental,
				bursts: burst_count,
				burst_next: timeline.emits.partition_point(|emitted| emitted.at <= time + 1e-6),
				frames: birth_frames.into(),
				poses: birth_poses.into(),
				bursts_before,
				stream: kept.rate.as_ref().map_or(0, |scan| scan.stream),
			});
		}
		emitter.births = Some(std::sync::Arc::new(births.into()));
		substeps_taken
	}

	/// Where a trail's two attachments are over time ([`Resolved::trail_anchor`]).
	fn trail_anchors(&self, document: &Document, trail: &super::trails::Trail) -> (TrailAnchor, TrailAnchor) {
		let track0 = self.track_of(document, trail.attachment0);
		let track1 = self.track_of(document, trail.attachment1);
		(self.trail_anchor(document, trail.attachment0, trail.cframe0, track0, self.time), self.trail_anchor(document, trail.attachment1, trail.cframe1, track1, self.time))
	}

	/// A trail's points at the moment drawn ([`Resolved::apply_history_timed`]), its attachments anchored so: its scan
	/// (`kept`, where it holds) taken on through the frames not scanned yet, and what the next moment goes on from.
	fn trail_history(&self, trail: &mut super::trails::Trail, anchor0: TrailAnchor, anchor1: TrailAnchor, kept: Option<TrailScan>, next_frame: Option<f32>) -> TrailScan {
		let time = self.time;
		let empty_timeline = Timeline::default();
		let timeline = self.timelines.get(&trail.referent).unwrap_or(&empty_timeline);
		let sample = |t: f32| -> TrailPoint {
			let cframe0 = anchor0.sample(&self.tracks, t);
			let cframe1 = anchor1.sample(&self.tracks, t);
			TrailPoint {
				time: t,
				position0: Vec3::from(cframe0.translation),
				position1: Vec3::from(cframe1.translation),
				starts_strip: false,
			}
		};
		let middle = |point: &TrailPoint| (point.position0 + point.position1) * 0.5;
		let min_length = trail.min_length.max(1e-4);
		// With MinLength over 0 the newest point follows the attachments, keeping the time it was made,
		// until it is MinLength from the point before (or there is none): then it stays, and the next
		// frame makes a new one where the attachments are, checked at once. So a point is as old as the
		// frame after the one before it was left: a frame older than its place where MinLength is two
		// frames of the motion, three where it is four, none where it is under a frame's. Far off the
		// spacing grows as the effects' level of detail falls, MinLength / max(lod, 0.1) by the distance
		// from the camera (trail-minlength, trail-lod: Studio's trails 40 to 2,365 studs off read so,
		// rms 0.017-0.030 of their opacity along them where r-object's points at their own frames read 0.044
		// near and 0.40 far, the far ones' heads already half opaque and their tails cut short;
		// `fixtures/draw-order.luau` "minlength" in a Roblox client: MinLength 2 and 4 at 60 studs 0.024-
		// 0.034 against 0.055-0.11, MinLength 6 at 600 studs, spaced twice it, 0.027-0.031 against 0.12,
		// MinLength 0.05 and 0 as before). MinLength 0 keeps a point each frame the attachments moved.
		let dragged = trail.min_length > 0.0;
		let viewer = &self.playback.viewer;
		let trail_eye = self.playback.trail_eye.map(Vec3::from);
		let spacing = |point: &TrailPoint, frame: f32| -> f32 {
			let eye = if viewer.is_empty() {
				trail_eye
			} else {
				let c = &viewer[viewer.partition_point(|key| key.at <= frame + 1e-4).saturating_sub(1)].cframe;
				Some(Vec3::new(c[0], c[1], c[2]))
			};
			eye.map_or(min_length, |eye| min_length / crate::render::distance_lod(eye.distance(middle(point))).max(TRAIL_LOD_FLOOR))
		};
		let lifetime = trail.lifetime.max(0.0);
		let (mut points, mut previous, mut fresh, mut pending, first, mut dropped_before, mut cut_for) = match kept {
			Some(scan)
				if scan.time <= time
					&& scan.index <= self.frames.len()
					&& scan.attachment0 == trail.attachment0
					&& scan.attachment1 == trail.attachment1
					&& scan.min_length.to_bits() == trail.min_length.to_bits()
					&& scan.anchor0.bits_eq(&anchor0)
					&& scan.anchor1.bits_eq(&anchor1)
					// (the points it let go of are expired under this Lifetime too)
					&& lifetime <= scan.cut_for =>
			{
				(scan.points, scan.previous, scan.fresh, scan.pending, scan.index, scan.dropped, scan.cut_for)
			}
			_ => (Vec::new(), f32::NEG_INFINITY, true, None, 0usize, 0.0f32, f32::INFINITY),
		};
		#[cfg(test)]
		if first == 0 {
			self.trail_full_scans.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
		}
		let mut idx = first;
		while idx < self.frames.len() {
			#[cfg(test)]
			self.trail_frames_scanned.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
			let frame = self.frames[idx];
			// Clear() drops what the trail left so far
			if timeline.cleared_between(previous, frame) {
				points.clear();
				pending = None;
				(dropped_before, cut_for) = (0.0, f32::INFINITY);
			}
			previous = frame;
			if !timeline.enabled_at(frame) {
				fresh = true;
				// a disabled trail keeps the point that was following its attachments where it was
				if let Some(point) = pending.take() {
					points.push(point);
				}
				// Fast-skip contiguous disabled spans while keeping Clear() state exact.
				let next_idx = match timeline.next_enabled_after(frame) {
					Some(next_on) => idx + 1 + self.frames[idx + 1..].partition_point(|&f| f < next_on - 1e-6),
					None => self.frames.len(),
				};
				if next_idx > idx + 1 {
					let last_skipped = self.frames[next_idx - 1];
					if timeline.cleared_between(previous, last_skipped) {
						points.clear();
						(dropped_before, cut_for) = (0.0, f32::INFINITY);
					}
					previous = last_skipped;
				}
				idx = next_idx;
				continue;
			}
			idx += 1;
			let mut point = sample(frame);
			if dragged {
				// the point following the attachments moves with them, or a new one starts there
				let point = match pending.take() {
					Some(following) => TrailPoint { position0: point.position0, position1: point.position1, ..following },
					None => TrailPoint { starts_strip: fresh, ..point },
				};
				fresh = false;
				if point.starts_strip || points.last().is_none_or(|last| middle(&point).distance(middle(last)) >= spacing(&point, frame)) {
					points.push(point);
				} else {
					pending = Some(point);
				}
				continue;
			}
			// a new point once the attachments moved MinLength from the last one (their midpoint;
			// trail-shape minlength: the circle's corners match)
			if !fresh
				&& let Some(last) = points.last()
				&& middle(&point).distance(middle(last)) < min_length
			{
				continue;
			}
			point.starts_strip = fresh;
			fresh = false;
			points.push(point);
		}
		// (the history kept for the next frame: these, less what this moment drops below)
		let scanned = points.len();
		// the head follows the attachments while enabled, unless the very next grid frame disables or
		// clears the trail (a pooled part parked offscreen on its disable frame must not pull the head
		// partway to the park position at moments just before that frame)
		let stopping = next_frame.is_some_and(|next| !timeline.enabled_at(next) || timeline.cleared_between(previous, next));
		if let Some(mut following) = pending {
			// the point following the attachments is the head, as old as when it was made
			if timeline.enabled_at(time) && !stopping {
				let now = sample(time);
				following.position0 = now.position0;
				following.position1 = now.position1;
			}
			points.push(following);
		} else if timeline.enabled_at(time)
			&& !stopping
			&& let Some(last) = points.last()
			&& last.time < time - 1e-6
		{
			let head = sample(time);
			if middle(&head).distance(middle(last)) > 1e-4 {
				points.push(head);
			}
		}
		// points older than Lifetime are gone
		let mut dropped = dropped_before;
		let mut drop_count = 0usize;
		// the last of the history's points dropped here, and the ribbon's length behind it: the history
		// starts there from now on (TrailScan). Its own length to the point after it is not kept: that
		// point may be the head, which moves
		let mut kept_from = (0usize, dropped_before);
		while points.len() - drop_count > 1 && time - points[drop_count].time > lifetime {
			if drop_count < scanned {
				kept_from = (drop_count, dropped);
			}
			let gone = &points[drop_count];
			let next = &points[drop_count + 1];
			if !next.starts_strip {
				dropped += middle(gone).distance(middle(next));
			}
			drop_count += 1;
		}
		if kept_from.0 > 0 {
			cut_for = cut_for.min(lifetime);
		}
		let scan = TrailScan {
			time,
			index: self.frames.len(),
			attachment0: trail.attachment0,
			attachment1: trail.attachment1,
			anchor0,
			anchor1,
			min_length: trail.min_length,
			previous,
			fresh,
			points: points[kept_from.0..scanned].to_vec(),
			pending,
			dropped: kept_from.1,
			cut_for,
		};
		if drop_count > 0 {
			points.drain(..drop_count);
			points[0].starts_strip = true;
		}
		if points.len() == 1 && time - points[0].time > lifetime {
			points.clear();
		}
		// MaxLength keeps the newest points within that many studs of the head, whole points
		// (trail-shape maxlength: 3 studs of 0.267-stud steps leave 11 of them, 2.935 studs)
		if trail.max_length > 0.0 {
			let mut length = 0.0;
			for index in (1..points.len()).rev() {
				if points[index].starts_strip {
					continue;
				}
				let step = middle(&points[index]).distance(middle(&points[index - 1]));
				if length + step > trail.max_length + 1e-4 {
					dropped += points[..index].windows(2).filter(|pair| !pair[1].starts_strip).map(|pair| middle(&pair[0]).distance(middle(&pair[1]))).sum::<f32>() + step;
					points.drain(..index);
					points[0].starts_strip = true;
					break;
				}
				length += step;
			}
		}
		trail.points = points;
		trail.time = time;
		trail.dropped_length = dropped;
		scan
	}

	/// Whether a beam's scroll counts `frame` as a frame drawn: a recording of play's moment 0 is its script's build,
	/// which a client never draws (it first draws the world a RenderStepped later), and a beam scrolls from the first
	/// frame drawn (a Roblox client 0.747, the scene board's beams a case's script holds after k RenderSteppeds: the
	/// texture moved by the speed times (k - 2) / 60 s at k = 10, 30 and 45, within 0.004 s, where r-object's moved by (k - 1)
	/// / 60 s). `R_OBJECT_BEAM_SCROLL_FIRST_DRAWN=0`: from moment 0.
	fn drawn_frame(&self, frame: f32) -> bool {
		!(self.playback.play && frame <= 0.0 && beam_scroll_first_drawn())
	}

	/// A beam's TextureSpeed scroll at the moment drawn ([`Resolved::apply_history_timed`]): its scan (`kept`, where it
	/// holds) taken on through the frames not scanned yet, and the texture's offset now. Before the playback first changes
	/// the speed, the beam scrolls at the file's (the channel's initial value): a beam held at TextureSpeed 0 keeps the
	/// scroll it built up, as a Roblox client's does (the scene board's animated-textures beams, held and slowed to
	/// 0.0001 alike). Before, that speed was the one drawn, 0, and every held beam drew unscrolled.
	fn beam_scroll(&self, beam: &super::beams::Beam, kept: Option<BeamScan>) -> (BeamScan, f32) {
		let time = self.time;
		let empty_timeline = Timeline::default();
		let timeline = self.timelines.get(&beam.referent).unwrap_or(&empty_timeline);
		let speed_channel = self.channel(beam.referent, "TextureSpeed");
		let speed = beam.texture_speed;
		let initial = speed_channel.filter(|_| beam_scroll_kept()).and_then(|channel| channel.initial.as_ref()).and_then(|value| value.as_f64()).map(|value| value as f32);
		let speed_at = |t: f32| -> f32 { speed_channel.and_then(|channel| channel.at_f32(t)).or(initial).unwrap_or(speed) };
		let (mut offset, mut previous, first) = match kept {
			Some(scan) if scan.time <= time && scan.index <= self.frames.len() && scan.speed.to_bits() == speed.to_bits() => (scan.offset, scan.previous, scan.index),
			_ => (0.0f64, None, 0usize),
		};
		for &frame in &self.frames[first..] {
			if !self.drawn_frame(frame) {
				continue;
			}
			if !timeline.enabled_at(frame) {
				offset = 0.0;
				previous = None;
				continue;
			}
			if let Some(prev) = previous
				&& frame > prev
			{
				offset += (speed_at(frame) * (frame - prev)) as f64;
			}
			previous = Some(frame);
		}
		let scan = BeamScan { time, index: self.frames.len(), speed, offset, previous };
		// Fractional trailing step from the last grid frame to `time` (not cached in BeamScan).
		let mut final_offset = offset;
		if !timeline.enabled_at(time) {
			final_offset = 0.0;
		} else if let Some(prev) = previous
			&& time > prev
		{
			final_offset += (speed_at(time) * (time - prev)) as f64;
		}
		(scan, final_offset.rem_euclid(1.0) as f32)
	}

	/// [`Resolved::apply_history`], returning particle stepping time and evaluated emission substeps
	/// for per-frame reporting.
	pub fn apply_history_timed(&self, document: &Document, scene: &mut Scene) -> HistoryStats {
		let history_start = std::time::Instant::now();
		let time = self.time;
		// the moment drawn, which the stars twinkle by (Environment::twinkle_at)
		scene.time = time;
		// the model is placed at the start, its lights with it
		for light in &mut scene.lights {
			light.placed = true;
		}
		let next_frame = self.grid.get(self.grid.partition_point(|&frame| frame <= time + 1e-6)).copied();
		match self.live.as_deref() {
			// a live scene's trails go on from the frame before ([`live_emitters`])
			Some(live) if self.fast => self.live_trails(live, document, &mut scene.trails, next_frame),
			_ => {
				for trail in &mut scene.trails {
					let (anchor0, anchor1) = self.trail_anchors(document, trail);
					let kept = self.trails.lock().get(&trail.referent).cloned();
					let scan = self.trail_history(trail, anchor0, anchor1, kept, next_frame);
					self.trails.lock().insert(trail.referent, scan);
				}
			}
		}
		// each emitter's particles on every core: what one emits depends on no other
		let particle_start = std::time::Instant::now();
		let before_ms = (particle_start - history_start).as_secs_f64() * 1000.0;
		let particle_substeps = std::sync::atomic::AtomicU64::new(0);
		let play = |emitter: &mut super::particles::ParticleEmitter| {
			let substeps = self.emitter_history(document, emitter, None);
			if substeps > 0 {
				particle_substeps.fetch_add(substeps, std::sync::atomic::Ordering::Relaxed);
			}
		};
		let mut emitters_kept = 0;
		match self.live.as_deref() {
			// a live scene's emitters go on from the frame before ([`live_emitters`])
			Some(live) if self.fast => {
				let (substeps, kept) = self.live_particles(live, document, &mut scene.particles);
				particle_substeps.fetch_add(substeps, std::sync::atomic::Ordering::Relaxed);
				emitters_kept = kept;
			}
			_ => {
				if crate::par::spread(scene.particles.len(), crate::par::CLIP_EMITTERS) {
					scene.particles.par_iter_mut().for_each(play);
				} else {
					scene.particles.iter_mut().for_each(play);
				}
			}
		}
		if self.playback.texture_streaming > 0.0 {
			let firsts: Vec<Option<f32>> = scene
				.particles
				.iter()
				.map(|emitter| emitter.referent.and_then(|referent| self.timelines.get(&referent)).and_then(|timeline| timeline.first_emission(emitter.rate)))
				.collect();
			streamed_textures(&mut scene.particles, &firsts, time, self.playback.texture_streaming);
		}
		let particle_ms = particle_start.elapsed().as_secs_f64() * 1000.0;
		let after_start = std::time::Instant::now();
		// beams: TextureSpeed scrolls the texture frame by frame, each frame by its step times the speed
		// set in that frame, from the frame the beam is enabled in; a disabled beam starts again at 0
		// (beam-scroll: within 0.003 of a repeat in every mode, late, toggle and tween)
		match self.live.as_deref() {
			// a live scene's beams go on from the frame before ([`live_emitters`])
			Some(live) if self.fast => self.live_beams(live, &mut scene.beams),
			_ => {
				for beam in &mut scene.beams {
					let kept = self.beams.lock().get(&beam.referent).copied();
					let (scan, offset) = self.beam_scroll(beam, kept);
					self.beams.lock().insert(beam.referent, scan);
					beam.texture_offset = offset;
				}
			}
		}
		// a client's own GUI over the game's, last of the GUIs (a recording of play: a client's view)
		if !self.live.as_ref().is_some_and(|live| live.no_chrome)
			&& let Some(chrome) = super::chrome::read(document, self, self.device())
		{
			scene.guis.push(super::guis::chrome(chrome));
		}
		HistoryStats { particle_ms, particle_substeps: particle_substeps.load(std::sync::atomic::Ordering::Relaxed), before_ms, after_ms: after_start.elapsed().as_secs_f64() * 1000.0, emitters_kept }
	}
}

/// The command line's forms of playback events (`r-object render` and `r-object video` --set, --tween,
/// --parent). `<path>.<Property>` names a property: the instance path dotted from the file's root
/// (`Lighting.Grade`, `Lighting.*`, `Effect["A.B"]`) and the property last.
pub mod spec {
	use anyhow::{Context, Result, bail};

	use super::{Action, Tween};

	/// A value: true / false, a number, `#rrggbb` (a colour), numbers with commas (a vector, or a
	/// colour 0-1), a JSON array as a playback file writes one (`[0.3, 0, 0.3, 0]` a UDim2, `[[0, 1, 0],
	/// [1, 0, 0]]` a NumberSequence), `initial` (the property's value in the file), else text.
	pub fn value(text: &str) -> serde_json::Value {
		let text = text.trim();
		match text {
			"true" => return serde_json::json!(true),
			"false" => return serde_json::json!(false),
			"initial" => return serde_json::json!({"initial": true}),
			_ => {}
		}
		if let Ok(number) = text.parse::<f64>() {
			return serde_json::json!(number);
		}
		// a playback file's arrays, which the commas below would leave as text ("[0.3" is no number)
		if text.starts_with('[')
			&& let Ok(array @ serde_json::Value::Array(_)) = serde_json::from_str(text)
		{
			return array;
		}
		if let Some(hex) = text.strip_prefix('#')
			&& hex.len() == 6
			&& let Ok(rgb) = u32::from_str_radix(hex, 16)
		{
			return serde_json::json!([((rgb >> 16) & 255) as f64 / 255.0, ((rgb >> 8) & 255) as f64 / 255.0, (rgb & 255) as f64 / 255.0]);
		}
		match text.split(',').map(|part| part.trim().parse::<f64>().ok()).collect::<Option<Vec<f64>>>() {
			Some(numbers) if numbers.len() > 1 => serde_json::json!(numbers),
			_ => serde_json::json!(text),
		}
	}

	/// An instance path from its segments, quoting those that hold a dot.
	fn join_path(segments: &[String]) -> String {
		let mut path = String::new();
		for segment in segments {
			if segment.contains(['.', '[', ']']) {
				let quote = if segment.contains('"') { '\'' } else { '"' };
				path.push_str(&format!("[{quote}{segment}{quote}]"));
			} else {
				if !path.is_empty() {
					path.push('.');
				}
				path.push_str(segment);
			}
		}
		path
	}

	/// `<path>.<Property>[+|-]=<value>`: the instance path, the property and the value (with `+=` or
	/// `-=`, added to the property's value then).
	fn assignment(text: &str) -> Result<(String, String, serde_json::Value)> {
		let equals = text.find('=').with_context(|| format!("{text:?}: <path>.<Property>=<value>"))?;
		let (left, right) = (&text[..equals], &text[equals + 1..]);
		let (left, sign) = match left.strip_suffix('+') {
			Some(left) => (left, Some(1.0)),
			None => match left.strip_suffix('-') {
				Some(left) => (left, Some(-1.0)),
				None => (left, None),
			},
		};
		let mut segments = crate::scene::load::split_path(left)?;
		if segments.len() < 2 {
			bail!("{text:?}: name the instance and the property, <path>.<Property>");
		}
		let property = segments.pop().unwrap_or_default();
		let value = match sign {
			Some(sign) => serde_json::json!({ "add": scaled(&value(right), sign) }),
			None => value(right),
		};
		Ok((join_path(&segments), property, value))
	}

	fn scaled(value: &serde_json::Value, by: f64) -> serde_json::Value {
		match value {
			serde_json::Value::Number(number) => serde_json::json!(number.as_f64().unwrap_or_default() * by),
			serde_json::Value::Array(items) => serde_json::Value::Array(items.iter().map(|item| scaled(item, by)).collect()),
			other => other.clone(),
		}
	}

	/// `text`'s `@<seconds>` at its end, if it has one.
	fn at(text: &str) -> Result<(&str, f32)> {
		match text.rsplit_once('@') {
			Some((rest, seconds)) => Ok((rest, seconds.trim().parse().with_context(|| format!("{text:?}: the seconds after @"))?)),
			None => Ok((text, 0.0)),
		}
	}

	/// `--set <path>.<Property>[+|-]=<value>[@<seconds>]`.
	pub fn set(text: &str) -> Result<Action> {
		let (rest, seconds) = at(text)?;
		let (target, property, value) = assignment(rest)?;
		Ok(Action { at: seconds, target, set: [(property, value)].into(), ..Default::default() })
	}

	/// `--tween <path>.<Property>[+|-]=<value>[@<start>[+<duration>]][:<EasingStyle>][:<EasingDirection>]
	/// [:reverses][:repeat=<n>][:delay=<s>][:class=<Class>]`: TweenService from the property's value
	/// at the start (TweenInfo's 1 s, Quad, Out unless given).
	pub fn tween(text: &str) -> Result<Tween> {
		let mut tokens = text.split(':');
		let head = tokens.next().unwrap_or_default();
		let (rest, timing) = head.rsplit_once('@').unwrap_or((head, ""));
		let (target, property, to) = assignment(rest)?;
		let mut tween = Tween { target, property, to: Some(to), duration: 1.0, ..Default::default() };
		if !timing.is_empty() {
			let (start, duration) = timing.split_once('+').unwrap_or((timing, ""));
			tween.at = start.trim().parse().with_context(|| format!("{text:?}: the start after @"))?;
			if !duration.is_empty() {
				tween.duration = duration.trim().parse().with_context(|| format!("{text:?}: the duration after +"))?;
			}
		}
		const STYLES: [&str; 11] = ["Linear", "Sine", "Quad", "Cubic", "Quart", "Quint", "Exponential", "Circular", "Back", "Elastic", "Bounce"];
		for token in tokens.map(str::trim).filter(|token| !token.is_empty()) {
			let (key, setting) = token.split_once('=').unwrap_or((token, ""));
			match (key.to_ascii_lowercase().as_str(), setting) {
				("in", "") => tween.direction = Some("In".into()),
				("out", "") => tween.direction = Some("Out".into()),
				("inout", "") => tween.direction = Some("InOut".into()),
				("reverses", "") => tween.reverses = true,
				("repeat", count) => tween.repeat_count = count.trim().parse().with_context(|| format!("{text:?}: repeat=<times again, -1 for ever>"))?,
				("delay", seconds) => tween.delay = seconds.trim().parse().with_context(|| format!("{text:?}: delay=<seconds>"))?,
				("class", class) if !class.is_empty() => tween.class = Some(class.trim().to_string()),
				(style, "") if STYLES.iter().any(|name| name.eq_ignore_ascii_case(style)) => tween.easing = STYLES.iter().find(|name| name.eq_ignore_ascii_case(style)).map(|name| name.to_string()),
				_ => bail!("{text:?}: {token:?} is not an easing style ({}), a direction (In, Out, InOut), reverses, repeat=<n>, delay=<s> or class=<Class>", STYLES.join(", ")),
			}
		}
		Ok(tween)
	}

	/// `--parent <path>=<new parent path>[@<seconds>]` ("" or nil: out of the world).
	pub fn parent(text: &str) -> Result<Action> {
		let (rest, seconds) = at(text)?;
		let (target, parent) = rest.split_once('=').with_context(|| format!("{text:?}: <path>=<new parent path>[@<seconds>]"))?;
		Ok(Action { at: seconds, target: target.trim().to_string(), parent: Some(parent.trim().to_string()), ..Default::default() })
	}
}

#[cfg(test)]
mod moments {
	use super::*;

	/// A clip's frames drawn from one resolution moved from moment to moment ([`Resolved::at`]) are
	/// the scenes resolving each moment gave: motion, emits, switches, sets, tweens and parenting,
	/// past the last event's ten seconds too.
	#[test]
	fn moving_a_resolution_matches_resolving_again() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;
		let mut model = ModelBuilder::new("Sim");
		let streak = model.part(&PartSpec { name: "Streak".into(), transparency: 1.0, ..PartSpec::default() });
		let a0 = model.child(streak, InstanceBuilder::new("Attachment").with_name("A0"));
		let a1 = model.child(streak, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", cframe(Affine3A::from_translation(Vec3::new(4.0, 0.0, 0.0)))));
		model.child(streak, InstanceBuilder::new("Beam").with_name("Ray").with_property("Enabled", false).with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)));
		model.child(a0, InstanceBuilder::new("ParticleEmitter").with_name("Sparks").with_property("Enabled", false).with_property("Rate", 20.0f32));
		let blade = model.part(&PartSpec { name: "Blade".into(), transparency: 0.5, ..PartSpec::default() });
		model.child(blade, InstanceBuilder::new("ParticleEmitter").with_name("Glint").with_property("Rate", 20.0f32));
		model.child(blade, InstanceBuilder::new("Trail").with_name("Wake"));
		let mut document = model.into_document();
		let moved = |x: f32| cframe_json(Affine3A::from_translation(Vec3::new(x, 1.0, 0.0))).as_array().unwrap().iter().map(|value| value.as_f64().unwrap() as f32).collect::<Vec<f32>>();
		let playback = Playback {
			actions: vec![
				spec::parent("Sim.Streak=nil@0").unwrap(),
				spec::parent("Sim.Streak=Sim@0.5").unwrap(),
				Action { at: 0.5, target: "Sim.Streak.Ray".into(), enabled: Some(true), ..Default::default() },
				Action { at: 0.6, target: "Sim.Streak.A0.Sparks".into(), enabled: Some(true), ..Default::default() },
				Action { at: 0.8, target: "Sim.Streak.A0.Sparks".into(), emit: Some(Emit::Count(12)), ..Default::default() },
				spec::set("Sim.Blade.Transparency=0.2@1").unwrap(),
				spec::parent("Sim.Blade=Sim.Streak@1.2").unwrap(),
				Action { at: 1.5, target: "Sim.Streak.A0.Sparks".into(), enabled: Some(false), ..Default::default() },
			],
			tweens: vec![spec::tween("Sim.Streak.Ray.Width0=3@0.5+1").unwrap()],
			motion: vec![Motion { target: "Sim.Streak".into(), keys: vec![MotionKey { at: 0.0, cframe: moved(0.0), easing: None, direction: None }, MotionKey { at: 2.0, cframe: moved(6.0), easing: None, direction: None }], relative: false, tagged: None, physics_from: None }],
			..Default::default()
		};
		let draw = |resolved: &Resolved, document: &mut Document| {
			let undo = resolved.apply_state(document).unwrap();
			let mut scene = crate::scene::extract::extract(document);
			resolved.apply_history(document, &mut scene);
			undo.restore(document);
			// in name order: a HashMap's own differs from map to map
			let lineage: std::collections::BTreeMap<_, _> = std::mem::take(&mut scene.lineage).into_iter().collect();
			format!("{scene:?} {lineage:?}")
		};
		let mut kept = playback.resolve_at(&document, 0.0).unwrap();
		let (mut moves, mut fresh_resolves) = (0, 0);
		for step in 0..=150 {
			let time = step as f32 / 12.0;
			let fresh = playback.resolve_at(&document, time).unwrap();
			let expected = draw(&fresh, &mut document);
			if kept.at(time) {
				moves += 1;
				assert_eq!(draw(&kept, &mut document), expected, "at {time}");
			} else {
				fresh_resolves += 1;
				kept = fresh;
			}
		}
		// up to 11.5 s (the last event at 1.5 s and ten seconds) one resolution serves; after, each
		// moment its own
		assert!(moves > 130 && fresh_resolves > 0, "{moves} moves, {fresh_resolves} resolutions");
	}
}

#[cfg(test)]
mod skewed_cframes {
	use super::*;

	/// A window camera's skewed CFrame tweened from key to key stays skewed: its numbers are lerped,
	/// where an upright CFrame's rotation is slerped (which squares the axes).
	#[test]
	fn a_skewed_cframe_tween_keeps_its_skew() {
		let a = serde_json::json!([1.0, 2.0, 3.0, -0.85, 0.0, 0.0, 0.0, 0.75, 0.0, -0.014, -0.11, -1.0]);
		let b = serde_json::json!([3.0, 2.0, 3.0, -0.71, 0.0, 0.0, 0.0, 0.65, 0.0, -0.005, -0.09, -1.0]);
		let numbers = |value: &serde_json::Value| -> Vec<f64> { value.as_array().unwrap().iter().map(|n| n.as_f64().unwrap()).collect() };
		assert_eq!(numbers(&lerp_value(&a, &b, 0.0)), numbers(&a));
		let half = numbers(&lerp_value(&a, &b, 0.5));
		assert!((half[3] + 0.78).abs() < 1e-6 && (half[7] - 0.7).abs() < 1e-6 && (half[0] - 2.0).abs() < 1e-6, "{half:?}");
		let upright = serde_json::json!([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
		assert!(!skewed(&affine(&numbers(&upright).iter().map(|&n| n as f32).collect::<Vec<_>>(), Affine3A::IDENTITY).unwrap()));
		assert!(skewed(&affine(&numbers(&a).iter().map(|&n| n as f32).collect::<Vec<_>>(), Affine3A::IDENTITY).unwrap()));
	}
}

/// An emitter's path as a cache key (FNV-1a): a legacy effect's systems sharing one seed differ by it.
fn path_key(path: &str) -> u64 {
	path.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| (hash ^ byte as u64).wrapping_mul(0x100_0000_01b3))
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn easing_matches_tweenservice() {
		assert_eq!(ease(0.5, None, None), 0.5);
		assert!((ease(0.5, Some("Quad"), Some("In")) - 0.25).abs() < 1e-6);
		assert!((ease(0.5, Some("Quad"), Some("Out")) - 0.75).abs() < 1e-6);
		assert!((ease(0.25, Some("Cubic"), Some("InOut")) - 0.0625).abs() < 1e-6);
		assert!((ease(1.0, Some("Elastic"), Some("Out")) - 1.0).abs() < 1e-6);
	}

	#[test]
	fn particle_time_follows_timescale() {
		let timeline = Timeline { time_scale: vec![(0.0, 1.0), (1.0, 0.5), (2.0, 0.0)], ..Default::default() };
		assert!((timeline.particle_time(0.0, 0.5) - 0.5).abs() < 1e-6);
		assert!((timeline.particle_time(0.0, 1.5) - 1.25).abs() < 1e-6);
		assert!((timeline.particle_time(0.0, 5.0) - 1.5).abs() < 1e-6);
	}

	#[test]
	fn sequences_and_ranges_play_back() {
		use rbx_dom_weak::types::{ColorSequence, NumberRange, NumberSequence};
		let existing: Variant = NumberSequence { keypoints: vec![] }.into();
		let Variant::NumberSequence(sequence) = variant(&serde_json::json!([[0, 1, 0], [1, 2, 0.5]]), Some(&existing)).unwrap() else {
			panic!("not a NumberSequence");
		};
		assert_eq!(sequence.keypoints.len(), 2);
		assert_eq!(sequence.keypoints[1].envelope, 0.5);
		let existing: Variant = ColorSequence { keypoints: vec![] }.into();
		let Variant::ColorSequence(colors) = variant(&serde_json::json!([[0, 1, 0, 0], [1, 0, 0, 1]]), Some(&existing)).unwrap() else {
			panic!("not a ColorSequence");
		};
		assert_eq!(colors.keypoints[1].color.b, 1.0);
		let existing: Variant = NumberRange::new(0.0, 0.0).into();
		assert_eq!(variant(&serde_json::json!([2, 3]), Some(&existing)).unwrap(), NumberRange::new(2.0, 3.0).into());
		// sequences of one shape tween key by key
		assert_eq!(lerp_value(&serde_json::json!([[0, 1, 0]]), &serde_json::json!([[0, 3, 0]]), 0.5), serde_json::json!([[0.0, 2.0, 0.0]]));
	}

	#[test]
	fn gui_values_play_back() {
		use rbx_dom_weak::types::{Rect, UDim, UDim2, Vector2};
		let existing: Variant = UDim2::new(UDim::new(0.0, 0), UDim::new(0.0, 0)).into();
		assert_eq!(variant(&serde_json::json!([0.5, 10, 1, -4.6]), Some(&existing)).unwrap(), UDim2::new(UDim::new(0.5, 10), UDim::new(1.0, -5)).into());
		let existing: Variant = UDim::new(0.0, 0).into();
		assert_eq!(variant(&serde_json::json!([1, 0]), Some(&existing)).unwrap(), UDim::new(1.0, 0).into());
		let existing: Variant = Rect::new(Vector2::new(0.0, 0.0), Vector2::new(0.0, 0.0)).into();
		assert_eq!(variant(&serde_json::json!([1, 2, 3, 4]), Some(&existing)).unwrap(), Rect::new(Vector2::new(1.0, 2.0), Vector2::new(3.0, 4.0)).into());
		// a UDim2 tweens component by component from its value in the file
		let dom = rbx_dom_weak::WeakDom::new(rbx_dom_weak::InstanceBuilder::new("ImageLabel").with_property("Size", UDim2::new(UDim::new(0.2, 4), UDim::new(0.2, 4))));
		assert_eq!(authored(dom.root(), "Size"), Some(serde_json::json!([0.2f32, 4, 0.2f32, 4])));
		assert_eq!(lerp_value(&serde_json::json!([0.0, 0, 0.0, 0]), &serde_json::json!([1.0, 10, 1.0, 10]), 0.5), serde_json::json!([0.5, 5.0, 0.5, 5.0]));
	}

	/// A recording says the device its client ran on in its summary.json (a client profile's `device.kind`); the playback is
	/// read with it, for the pieces of Roblox's own GUI a touch screen or a gamepad shows.
	#[test]
	fn a_recordings_device_is_read_from_its_summary() {
		use super::super::chrome::Device;
		let folder = std::env::temp_dir().join(format!("r-object-device-{}", std::process::id()));
		std::fs::create_dir_all(&folder).unwrap();
		std::fs::write(folder.join("playback.json"), br#"{"play": true, "actions": []}"#).unwrap();
		for (summary, device) in [
			(None, Device::Desktop),
			(Some(r#"{"clientProfile": {"profile": {"device": {"kind": "touch"}}}}"#), Device::Touch),
			(Some(r#"{"clientProfile": {"profile": {"device": {"kind": "gamepad"}}}}"#), Device::Gamepad),
			(Some(r#"{"frames": 3}"#), Device::Desktop),
			(Some("not json"), Device::Desktop),
		] {
			match summary {
				Some(text) => std::fs::write(folder.join("summary.json"), text).unwrap(),
				None => {
					let _ = std::fs::remove_file(folder.join("summary.json"));
				}
			}
			let playback = Playback::load_file(&folder.join("playback.json")).unwrap();
			assert_eq!(playback.resolve_at(&crate::scene::build::ModelBuilder::new("Scene").into_document(), 0.0).unwrap().device(), device, "{summary:?}");
		}
		let _ = std::fs::remove_dir_all(&folder);
	}

	#[test]
	fn a_property_keeps_its_type() {
		use rbx_dom_weak::types::{CFrame, EnumItem, UDim, UDim2, Vector3};
		// text, a number, three numbers or a bool is no UDim2: an error naming the forms it takes, where
		// the text was stored before and the SurfaceGui holding it could not be written for r-interface
		let size: Variant = UDim2::new(UDim::new(0.0, 0), UDim::new(0.0, 0)).into();
		let error = |value: serde_json::Value, existing: &Variant| variant(&value, Some(existing)).err().map(|error| error.to_string()).unwrap_or_default();
		assert_eq!(error(serde_json::json!("[0.3,0,0.3"), &size), "\"[0.3,0,0.3\" is not a UDim2 ([xScale, xOffset, yScale, yOffset])");
		assert_eq!(error(serde_json::json!(0.3), &size), "0.3 is not a UDim2 ([xScale, xOffset, yScale, yOffset])");
		assert_eq!(error(serde_json::json!([0.3, 0, 0.3]), &size), "[0.3,0,0.3] is not a UDim2 ([xScale, xOffset, yScale, yOffset])");
		assert_eq!(error(serde_json::json!(true), &Variant::Float32(0.0)), "true is not a number");
		// a team's colour, as a client's recording writes it (its Color3) or a BrickColor's number
		use rbx_dom_weak::types::BrickColor;
		let brick = Variant::BrickColor(BrickColor::MediumStoneGrey);
		let converted = |value: serde_json::Value| match variant(&value, Some(&brick)).unwrap() {
			Variant::BrickColor(color) => color,
			other => panic!("{other:?}"),
		};
		assert_eq!(converted(serde_json::json!([0.76863, 0.15686, 0.1098])), BrickColor::BrightRed);
		assert_eq!(converted(serde_json::json!([0.05098, 0.41176, 0.67451])), BrickColor::BrightBlue);
		assert_eq!(converted(serde_json::json!(23)), BrickColor::BrightBlue);
		assert!(error(serde_json::json!(99999), &brick).contains("not a BrickColor number"), "{}", error(serde_json::json!(99999), &brick));
		assert_eq!(error(serde_json::json!("Neon"), &rbx_dom_weak::types::Enum::from_u32(256).into()), "\"Neon\" is not an enum (its item's number)");
		assert_eq!(error(serde_json::json!(1), &Vector3::new(0.0, 0.0, 0.0).into()), "1 is not a Vector3 ([x, y, z])");
		assert_eq!(error(serde_json::json!([1, 2, 3, 4]), &Vector3::new(0.0, 0.0, 0.0).into()), "[1,2,3,4] is not a Vector3 ([x, y, z])");
		assert_eq!(error(serde_json::json!([1]), &Variant::String(String::new())), "[1] is not text");
		// what each type takes still converts: a number given to text is its digits, as Luau writes
		// it; an enum item keeps its enum; a model's pivot is an optional CFrame
		assert_eq!(variant(&serde_json::json!(5.0), Some(&Variant::String(String::new()))).unwrap(), Variant::String("5".into()));
		assert_eq!(variant(&serde_json::json!(0.25), Some(&Variant::String(String::new()))).unwrap(), Variant::String("0.25".into()));
		let item: Variant = EnumItem { ty: "Material".into(), value: 256 }.into();
		assert_eq!(variant(&serde_json::json!(288), Some(&item)).unwrap(), EnumItem { ty: "Material".into(), value: 288 }.into());
		let pivot = variant(&cframe_json(Affine3A::from_translation(Vec3::new(1.0, 2.0, 3.0))), Some(&Variant::OptionalCFrame(None))).unwrap();
		assert!(matches!(&pivot, Variant::OptionalCFrame(Some(CFrame { position, .. })) if *position == Vector3::new(1.0, 2.0, 3.0)), "{pivot:?}");
		// with nothing to go by (a property no class gives), as before
		assert_eq!(variant(&serde_json::json!("big"), None).unwrap(), Variant::String("big".into()));
	}

	/// An effect as effect bundles carry one: a part with a PointLight and an emitter, and a
	/// ColorCorrection its code parents into Lighting; given r-object's default Lighting.
	fn effect() -> Document {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		let mut model = ModelBuilder::new("Hit");
		let core = model.part(&PartSpec { name: "Core".into(), ..PartSpec::default() });
		model.child(core, InstanceBuilder::new("PointLight").with_property("Brightness", 6.0f32));
		let attachment = model.child(core, InstanceBuilder::new("Attachment"));
		model.child(attachment, InstanceBuilder::new("ParticleEmitter").with_name("Burst").with_property("Rate", 20.0f32));
		let root = model.model;
		model.child(root, InstanceBuilder::new("ColorCorrectionEffect").with_name("Impact").with_property("Contrast", 1.0f32));
		let mut document = model.into_document();
		document.give_lighting(None);
		document
	}

	fn number(document: &Document, path: &str, property: &str) -> f32 {
		let referent = resolve(document, path).unwrap()[0];
		props::f32(document.dom.get_by_ref(referent).unwrap(), property, f32::NAN)
	}

	/// `playback`'s state at `time` applied to `document`.
	fn state_at(playback: &Playback, document: &mut Document, time: f32) -> Undo {
		let playback = Playback { time, ..playback.clone() };
		playback.resolve(document).unwrap().apply_state(document).unwrap()
	}

	#[test]
	fn playback_limits_instance_field_of_view() {
		use crate::scene::build::ModelBuilder;
		use rbx_dom_weak::InstanceBuilder;
		for (class, property) in [("Camera", "FieldOfView"), ("ViewportFrame", "CameraFieldOfView")] {
			let mut model = ModelBuilder::new("Scene");
			model.child(model.model, InstanceBuilder::new(class).with_name("View").with_property(property, 40.0f32));
			let mut document = model.into_document();
			let values = serde_json::json!([130, {"add": -1}, 0.5, 70, "nan", "inf", "-inf"]);
			let actions = values.as_array().unwrap().iter().enumerate().map(|(i, value)| Action {
				at: i as f32,
				target: "Scene.View".into(),
				set: [(property.into(), value.clone())].into(),
				..Default::default()
			}).collect();
			let playback = Playback { actions, ..Default::default() };
			for (i, expected) in [120.0, 119.0, 1.0, 70.0, 70.0, 120.0, 1.0].into_iter().enumerate() {
				let time = i as f32;
				let undo = state_at(&playback, &mut document, time);
				assert_eq!(number(&document, "Scene.View", property), expected);
				undo.restore(&mut document);
			}
		}
	}

	#[test]
	fn tweens_go_from_where_the_property_is() {
		let mut document = effect();
		// an attack's flash: exposure += 4 at 0.2 s, tweened back to what it was over 0.5 s (Quad, Out)
		let playback = Playback {
			actions: vec![spec::set("Lighting.ExposureCompensation+=4@0.2").unwrap()],
			tweens: vec![spec::tween("Lighting.ExposureCompensation=initial@0.2+0.5").unwrap()],
			..Default::default()
		};
		// (a tween takes its first step, 1/60 s, in the frame it is played in: 0.2 s draws it a step in)
		for (time, expected) in [(0.1, 0.0), (0.2, 4.0 * (1.0 - ease(1.0 / 30.0, Some("Quad"), Some("Out")))), (0.45, 4.0 * (1.0 - ease((0.45 - 11.0 / 60.0) / 0.5, Some("Quad"), Some("Out")))), (1.0, 0.0)] {
			let undo = state_at(&playback, &mut document, time);
			let value = number(&document, "Lighting", "ExposureCompensation");
			assert!((value - expected).abs() < 1e-4, "at {time} s: {value}, not {expected}");
			undo.restore(&mut document);
		}
		assert_eq!(number(&document, "Lighting", "ExposureCompensation"), 0.0, "put back");
		// a later tween takes over from what the one before drew in the frame before; a set while one runs is
		// lost
		let playback = Playback {
			actions: vec![spec::set("Lighting.Brightness=5@0.25").unwrap()],
			tweens: vec![spec::tween("Lighting.Brightness=0@0+1:Linear").unwrap(), spec::tween("Lighting.Brightness=4@0.5+0.5:Linear").unwrap()],
			..Default::default()
		};
		for (time, expected) in [(0.25, 2.0 * (1.0 - 16.0 / 60.0)), (0.5, 1.1), (0.75, 1.0 + 3.0 * (0.75 - 29.0 / 60.0) / 0.5), (2.0, 4.0)] {
			let undo = state_at(&playback, &mut document, time);
			assert!((number(&document, "Lighting", "Brightness") - expected).abs() < 1e-4, "at {time} s");
			undo.restore(&mut document);
		}
		// there and back, twice: the second from the frame the first ended in (59/60 s)
		let playback = Playback { tweens: vec![spec::tween("Lighting.Brightness=4@0+0.5:Linear:reverses:repeat=1").unwrap()], ..Default::default() };
		for (time, expected) in [(0.25, 2.0 + 2.0 * (16.0 / 60.0) / 0.5), (0.5, 2.0 + 2.0 * (2.0 - (31.0 / 60.0) / 0.5)), (0.75, 2.0 + 2.0 * (2.0 - (46.0 / 60.0) / 0.5)), (1.25, 2.0 + 2.0 * (1.25 - 59.0 / 60.0) / 0.5), (2.5, 2.0)] {
			let undo = state_at(&playback, &mut document, time);
			assert!((number(&document, "Lighting", "Brightness") - expected).abs() < 1e-4, "at {time} s");
			undo.restore(&mut document);
		}
	}

	/// TweenService tweens and sets against a Roblox client (a headless client's frames, deltaTime 1/60 s,
	/// each case its own NumberValue, five sessions alike; rendered sessions draw each frame the value after
	/// its step, a set in Heartbeat never): what each frame drew, frames 9 to 71, plays and sets in a
	/// render-step binding at the case's frames (`hb`: in a Heartbeat handler, after the frame's render).
	/// The client's frame 10 is 0.5 s here.
	#[test]
	fn tweens_step_as_a_roblox_client_steps_them() {
		use crate::scene::build::ModelBuilder;
		use rbx_dom_weak::InstanceBuilder;
		const CLIENT: [(&str, [f32; 63]); 17] = [
			("play-rs", [0.0, 0.1667, 0.3333, 0.5, 0.6667, 0.8333, 1.0, 1.1667, 1.3333, 1.5, 1.6667, 1.8333, 2.0, 2.1667, 2.3333, 2.5, 2.6667, 2.8333, 3.0, 3.1667, 3.3333, 3.5, 3.6667, 3.8333, 4.0, 4.1667, 4.3333, 4.5, 4.6667, 4.8333, 5.0, 5.1667, 5.3333, 5.5, 5.6667, 5.8333, 6.0, 6.1667, 6.3333, 6.5, 6.6667, 6.8333, 7.0, 7.1667, 7.3333, 7.5, 7.6667, 7.8333, 8.0, 8.1667, 8.3333, 8.5, 8.6667, 8.8333, 9.0, 9.1667, 9.3333, 9.5, 9.6667, 9.8333, 10.0, 10.0, 10.0]),
			("play-hb", [0.0, 0.0, 0.1667, 0.3333, 0.5, 0.6667, 0.8333, 1.0, 1.1667, 1.3333, 1.5, 1.6667, 1.8333, 2.0, 2.1667, 2.3333, 2.5, 2.6667, 2.8333, 3.0, 3.1667, 3.3333, 3.5, 3.6667, 3.8333, 4.0, 4.1667, 4.3333, 4.5, 4.6667, 4.8333, 5.0, 5.1667, 5.3333, 5.5, 5.6667, 5.8333, 6.0, 6.1667, 6.3333, 6.5, 6.6667, 6.8333, 7.0, 7.1667, 7.3333, 7.5, 7.6667, 7.8333, 8.0, 8.1667, 8.3333, 8.5, 8.6667, 8.8333, 9.0, 9.1667, 9.3333, 9.5, 9.6667, 9.8333, 10.0, 10.0]),
			("takeover", [0.0, 0.1667, 0.3333, 0.5, 0.6667, 0.8333, 1.0, 1.1667, 1.3333, 1.5, 1.6667, 1.8333, 2.0, 2.1667, 2.3333, 2.5, 2.6667, 2.8333, 3.0, 3.1667, 3.3333, 3.5, 3.6667, 3.8333, 4.0, 4.1667, 4.3333, 4.5, 4.6667, 4.8333, 5.0, 4.75, 4.5, 4.25, 4.0, 3.75, 3.5, 3.25, 3.0, 2.75, 2.5, 2.25, 2.0, 1.75, 1.5, 1.25, 1.0, 0.75, 0.5, 0.25, 0.0, -0.25, -0.5, -0.75, -1.0, -1.25, -1.5, -1.75, -2.0, -2.25, -2.5, -2.75, -3.0]),
			("set-during", [0.0, 0.1667, 0.3333, 0.5, 0.6667, 0.8333, 1.0, 1.1667, 1.3333, 1.5, 1.6667, 1.8333, 2.0, 2.1667, 2.3333, 2.5, 2.6667, 2.8333, 3.0, 3.1667, 3.3333, 3.5, 3.6667, 3.8333, 4.0, 4.1667, 4.3333, 4.5, 4.6667, 4.8333, 5.0, 5.1667, 5.3333, 5.5, 5.6667, 5.8333, 6.0, 6.1667, 6.3333, 6.5, 6.6667, 6.8333, 7.0, 7.1667, 7.3333, 7.5, 7.6667, 7.8333, 8.0, 8.1667, 8.3333, 8.5, 8.6667, 8.8333, 9.0, 9.1667, 9.3333, 9.5, 9.6667, 9.8333, 10.0, 10.0, 10.0]),
			("set-end", [0.0, 0.6667, 1.3333, 2.0, 2.6667, 3.3333, 4.0, 4.6667, 5.3333, 6.0, 6.6667, 7.3333, 8.0, 8.6667, 9.3333, 10.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0, 51.0]),
			("delay", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.2333, 3.4667, 3.7, 3.9333, 4.1667, 4.4, 4.6333, 4.8667, 5.1, 5.3333, 5.5667, 5.8, 6.0333, 6.2667, 6.5, 6.7333, 6.9667, 7.2, 7.4333, 7.6667, 7.9, 8.1333, 8.3667, 8.6, 8.8333, 9.0667, 9.3, 9.5333, 9.7667, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
			("delay-odd", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3333, 0.6667, 1.0, 1.3333, 1.6667, 2.0, 2.3333, 2.6667, 3.0, 3.3333, 3.6667, 4.0, 4.3333, 4.6667, 5.0, 5.3333, 5.6667, 6.0, 6.3333, 6.6667, 7.0, 7.3333, 7.6667, 8.0, 8.3333, 8.6667, 9.0, 9.3333, 9.6667, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
			("delay-takeover", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.3333, -0.6667, -1.0, -1.3333, -1.6667, -2.0, -2.3333, -2.6667, -3.0, -3.3333, -3.6667, -4.0, -4.3333, -4.6667, -5.0, -5.3333, -5.6667, -6.0, -6.3333, -6.6667, -7.0, -7.3333, -7.6667, -8.0, -8.3333, -8.6667, -9.0, -9.3333, -9.6667, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0]),
			("delay-under", [0.0, -0.1667, -0.3333, -0.5, -0.6667, -0.8333, -1.0, -1.1667, -1.3333, -1.5, -1.6667, -1.8333, -2.0, -2.1667, -2.3333, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -2.0833, -1.6667, -1.25, -0.8333, -0.4167, -0.0, 0.4167, 0.8333, 1.25, 1.6667, 2.0833, 2.5, 2.9167, 3.3333, 3.75, 4.1667, 4.5833, 5.0, 5.4167, 5.8333, 6.25, 6.6667, 7.0833, 7.5, 7.9167, 8.3333, 8.75, 9.1667, 9.5833, 10.0, 10.0, 10.0]),
			("reverses", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6667, 1.3333, 2.0, 2.6667, 3.3333, 4.0, 4.6667, 5.3333, 6.0, 6.6667, 7.3333, 8.0, 8.6667, 9.3333, 10.0, 9.3333, 8.6667, 8.0, 7.3333, 6.6667, 6.0, 5.3333, 4.6667, 4.0, 3.3333, 2.6667, 2.0, 1.3333, 0.6667, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6667, 1.3333, 2.0, 2.6667, 3.3333, 4.0, 4.6667, 5.3333, 6.0, 6.6667, 7.3333, 8.0, 8.6667, 9.3333, 10.0, 9.3333, 8.6667, 8.0, 7.3333, 6.6667]),
			("repeat-odd", [0.0, 0.0, 0.0, 0.6536, 1.3072, 1.9608, 2.6144, 3.268, 3.9216, 4.5752, 5.2288, 5.8824, 6.5359, 7.1895, 7.8431, 8.4967, 9.1503, 9.8039, 10.0, 10.0, 10.0, 0.6536, 1.3072, 1.9608, 2.6144, 3.268, 3.9216, 4.5752, 5.2288, 5.8824, 6.5359, 7.1895, 7.8431, 8.4967, 9.1503, 9.8039, 10.0, 10.0, 10.0, 0.6536, 1.3072, 1.9608, 2.6144, 3.268, 3.9216, 4.5752, 5.2288, 5.8824, 6.5359, 7.1895, 7.8431, 8.4967, 9.1503, 9.8039, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
			("rev-odd", [0.0, 0.6536, 1.3072, 1.9608, 2.6144, 3.268, 3.9216, 4.5752, 5.2288, 5.8824, 6.5359, 7.1895, 7.8431, 8.4967, 9.1503, 9.8039, 9.5425, 8.8889, 8.2353, 7.5817, 6.9281, 6.2745, 5.6209, 4.9673, 4.3137, 3.6601, 3.0065, 2.3529, 1.6993, 1.0457, 0.3921, 0.0, 0.6536, 1.3072, 1.9608, 2.6144, 3.268, 3.9216, 4.5752, 5.2288, 5.8824, 6.5359, 7.1895, 7.8431, 8.4967, 9.1503, 9.8039, 9.5425, 8.8889, 8.2353, 7.5817, 6.9281, 6.2745, 5.6209, 4.9673, 4.3137, 3.6601, 3.0065, 2.3529, 1.6993, 1.0457, 0.3921, 0.0]),
			("gap-set", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6667, 1.3333, 2.0, 2.6667, 3.3333, 4.0, 4.6667, 5.3333, 6.0, 6.6667, 7.3333, 8.0, 8.6667, 9.3333, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0, 0.6667, 1.3333, 2.0, 2.6667, 3.3333, 4.0, 4.6667, 5.3333, 6.0, 6.6667, 7.3333, 8.0, 8.6667, 9.3333, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
			("takeover-set", [0.0, 0.1667, 0.3333, 0.5, 0.6667, 0.8333, 1.0, 1.1667, 1.3333, 1.5, 1.6667, 1.8333, 2.0, 2.1667, 2.3333, 2.5, 2.6667, 2.8333, 3.0, 3.1667, 3.3333, 3.5, 3.6667, 3.8333, 4.0, 4.1667, 4.3333, 4.5, 4.6667, 4.8333, 5.0, 29.3333, 28.6667, 28.0, 27.3333, 26.6667, 26.0, 25.3333, 24.6667, 24.0, 23.3333, 22.6667, 22.0, 21.3333, 20.6667, 20.0, 19.3333, 18.6667, 18.0, 17.3333, 16.6667, 16.0, 15.3333, 14.6667, 14.0, 13.3333, 12.6667, 12.0, 11.3333, 10.6667, 10.0, 9.3333, 8.6667]),
			("end-takeover", [0.0, 0.6667, 1.3333, 2.0, 2.6667, 3.3333, 4.0, 4.6667, 5.3333, 6.0, 6.6667, 7.3333, 8.0, 8.6667, 9.3333, 9.0111, 8.6889, 8.3667, 8.0444, 7.7222, 7.4, 7.0778, 6.7556, 6.4333, 6.1111, 5.7889, 5.4667, 5.1444, 4.8222, 4.5, 4.1778, 3.8556, 3.5333, 3.2111, 2.8889, 2.5667, 2.2444, 1.9222, 1.6, 1.2778, 0.9556, 0.6333, 0.3111, -0.0111, -0.3333, -0.6556, -0.9778, -1.3, -1.6222, -1.9444, -2.2667, -2.5889, -2.9111, -3.2333, -3.5556, -3.8778, -4.2, -4.5222, -4.8444, -5.1667, -5.4889, -5.8111, -6.1333]),
			("zero", [0.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
			("play-then-set", [0.0, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5.0, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 6.0, 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8, 6.9, 7.0, 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9, 8.0, 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7, 8.8, 8.9, 9.0, 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.8, 9.9, 10.0, 10.0, 10.0]),
		];
		let mut model = ModelBuilder::new("Fx");
		let root = model.model;
		for (name, _) in &CLIENT {
			model.child(root, InstanceBuilder::new("NumberValue").with_name(*name).with_property("Value", 0.0f64));
		}
		let mut document = model.into_document();
		let frame = |f: f32| 0.5 + (f - 10.0) / 60.0;
		// a Heartbeat handler's event: after the frame's render, so in the next frame
		let hb = |f: f32| frame(f) + 0.001;
		let tween = |name: &str, at: f32, to: f32, duration: f32, delay: f32, repeat_count: i32, reverses: bool| Tween {
			target: format!("Fx.{name}"),
			property: "Value".into(),
			to: Some(serde_json::json!(to)),
			at,
			duration,
			easing: Some("Linear".into()),
			direction: Some("Out".into()),
			repeat_count,
			reverses,
			delay,
			..Default::default()
		};
		let set = |name: &str, at: f32, value: f32| Action { at, target: format!("Fx.{name}"), set: [("Value".to_string(), serde_json::json!(value))].into_iter().collect(), ..Default::default() };
		let tweens = vec![
			tween("play-rs", frame(10.0), 10.0, 1.0, 0.0, 0, false),
			tween("play-hb", hb(10.0), 10.0, 1.0, 0.0, 0, false),
			tween("takeover", frame(10.0), 10.0, 1.0, 0.0, 0, false),
			tween("takeover", frame(40.0), -10.0, 1.0, 0.0, 0, false),
			tween("set-during", frame(10.0), 10.0, 1.0, 0.0, 0, false),
			tween("set-end", frame(10.0), 10.0, 0.25, 0.0, 0, false),
			tween("delay", frame(10.0), 10.0, 0.5, 0.25, 0, false),
			tween("delay-odd", frame(10.0), 10.0, 0.5, 0.26, 0, false),
			tween("delay-takeover", frame(10.0), 10.0, 0.5, 0.5, 0, false),
			tween("delay-takeover", frame(25.0), -10.0, 0.5, 0.0, 0, false),
			tween("delay-under", frame(10.0), -10.0, 1.0, 0.0, 0, false),
			tween("delay-under", frame(25.0), 10.0, 0.5, 0.25, 0, false),
			tween("reverses", frame(10.0), 10.0, 0.25, 0.1, 1, true),
			tween("repeat-odd", frame(10.0), 10.0, 0.255, 0.03, 2, false),
			tween("rev-odd", frame(10.0), 10.0, 0.255, 0.0, 1, true),
			tween("gap-set", frame(10.0), 10.0, 0.25, 0.1, 1, false),
			tween("takeover-set", frame(10.0), 10.0, 1.0, 0.0, 0, false),
			tween("takeover-set", frame(40.0), -10.0, 1.0, 0.0, 0, false),
			tween("end-takeover", frame(10.0), 10.0, 0.25, 0.0, 0, false),
			tween("end-takeover", frame(24.0), -10.0, 1.0, 0.0, 0, false),
			tween("zero", frame(10.0), 10.0, 0.0, 0.0, 0, false),
			tween("play-then-set", frame(10.0), 10.0, 1.0, 0.0, 0, false),
		];
		let actions = vec![
			// lost: the tween writes in that frame (in the binding and after the render alike)
			set("set-during", frame(30.0), 50.0),
			set("set-during", hb(40.0), 60.0),
			// the tween's last frame writes its end over a set; the frame after keeps it
			set("set-end", frame(24.0), 50.0),
			set("set-end", frame(25.0), 51.0),
			// a set while the delay counts is the value the tween goes from
			set("delay", frame(15.0), 3.0),
			// between iterations the delay writes nothing; the next iteration goes from the first start
			set("gap-set", frame(33.0), 20.0),
			// a set in the frame a later tween is played in reaches it
			set("takeover-set", frame(40.0), 30.0),
			set("play-then-set", frame(10.0), 4.0),
		];
		let playback = Playback { actions, tweens, ..Default::default() };
		for step in 9..=71 {
			let undo = state_at(&playback, &mut document, frame(step as f32));
			for (name, values) in &CLIENT {
				let value = number(&document, &format!("Fx.{name}"), "Value");
				let client = values[step - 9];
				assert!((value - client).abs() < 2e-3, "{name} at the client's frame {step}: {value}, the client drew {client}");
			}
			undo.restore(&mut document);
		}
	}

	#[test]
	fn post_effects_go_into_the_lighting_and_out() {
		let mut document = effect();
		let lighting = document.lighting.unwrap();
		let children = |document: &Document| document.dom.get_by_ref(document.roots[0]).unwrap().children().to_vec();
		let before = children(&document);
		// an impact frame in the Lighting from 0.3 s, destroyed at 0.5 s; every light fading meanwhile
		let playback = Playback {
			actions: vec![spec::parent("Hit.Impact=Lighting@0.3").unwrap(), spec::parent("Hit.Impact=nil@0.5").unwrap()],
			tweens: vec![spec::tween("Hit.Brightness=0@0+1:Linear:class=Light").unwrap()],
			..Default::default()
		};
		let undo = state_at(&playback, &mut document, 0.4);
		let impact = resolve(&document, "Lighting.Impact").unwrap()[0];
		assert_eq!(document.dom.get_by_ref(impact).unwrap().parent(), lighting);
		let environment = crate::scene::extract::environment(&document).unwrap();
		assert!(environment.effects.iter().any(|effect| matches!(effect, crate::scene::environment::PostEffect::ColorCorrection { contrast, .. } if *contrast == 1.0)));
		// (6 to 0 over 1 s from its first step, in the frame at 0)
		assert!((number(&document, "Hit.Core.PointLight", "Brightness") - 6.0 * (1.0 - (0.4 + 1.0 / 60.0))).abs() < 1e-4);
		undo.restore(&mut document);
		assert_eq!(children(&document), before, "back in its place among its siblings");
		let undo = state_at(&playback, &mut document, 0.6);
		assert!(resolve(&document, "Hit.Impact").is_err() && resolve(&document, "Lighting.Impact").is_err(), "out of the world");
		undo.restore(&mut document);
		assert_eq!(children(&document), before);
		// every child of a Lighting with none is nothing, not a mistake; a name not there is one
		assert!(resolve(&document, "Lighting.*").unwrap().is_empty());
		assert!(resolve(&document, "Lighting.Sky").is_err());
		// only the Lighting and what moves into it changes: a clip reads its Lighting alone each frame
		let resolved = playback.resolve(&document).unwrap();
		assert!(!resolved.changes_only_lighting(&document), "the light fades too");
		let lighting_only = Playback { actions: playback.actions.clone(), tweens: vec![spec::tween("Lighting.Ambient=1,0,0").unwrap()], ..Default::default() };
		assert!(lighting_only.touches_lighting() && lighting_only.resolve(&document).unwrap().changes_only_lighting(&document));
	}

	/// `--disable ""` takes every effect out, not the look they play in: a post effect, Sky or Atmosphere
	/// is switched only when its path or class is named (a cutscene's own Sky drew r-object's default one)
	#[test]
	fn a_broad_disable_leaves_the_lighting_alone() {
		let mut document = effect();
		let corrected = |playback: &Playback, document: &mut Document| {
			let undo = state_at(playback, document, 0.4);
			let environment = crate::scene::extract::environment(document).unwrap();
			undo.restore(document);
			environment.effects.iter().any(|effect| matches!(effect, crate::scene::environment::PostEffect::ColorCorrection { .. }))
		};
		let disabled = |target: &str, class: Option<&str>| Playback {
			actions: vec![spec::parent("Hit.Impact=Lighting@0.3").unwrap(), Action { target: target.into(), enabled: Some(false), force: true, class: class.map(str::to_string), ..Default::default() }],
			..Default::default()
		};
		assert!(corrected(&disabled("", None), &mut document), "everything disabled: the impact frame still grades the frame");
		assert!(corrected(&disabled("Hit", None), &mut document), "its effect disabled: the same");
		assert!(!corrected(&disabled("Hit.Impact", None), &mut document), "named, it is switched off");
		assert!(!corrected(&disabled("Hit", Some("ColorCorrectionEffect")), &mut document), "its class named, the same");
	}

	#[test]
	fn command_line_events() {
		let action = spec::set("Lighting.Grade.TintColor=#ff8000@0.5").unwrap();
		assert_eq!((action.at, action.target.as_str()), (0.5, "Lighting.Grade"));
		assert_eq!(action.set["TintColor"], serde_json::json!([1.0, 128.0 / 255.0, 0.0]));
		assert_eq!(spec::set("Lighting.ExposureCompensation-=2").unwrap().set["ExposureCompensation"], serde_json::json!({"add": -2.0}));
		assert_eq!(spec::set("Effect[\"A.B\"].Enabled=false").unwrap().target, "Effect[\"A.B\"]");
		assert!(spec::set("Brightness=2").is_err(), "an instance and its property");
		// JSON arrays as a playback file writes them: a UDim2, a NumberSequence; bare commas as before,
		// and what is no JSON stays text
		assert_eq!(spec::set("Live.FloorRings.Ring1.Size=[0.3,0,0.3,0]").unwrap().set["Size"], serde_json::json!([0.3, 0, 0.3, 0]));
		assert_eq!(spec::value("[[0, 1, 0], [1, 0, 0]]"), serde_json::json!([[0, 1, 0], [1, 0, 0]]));
		assert_eq!(spec::value("0.3,0,0.3,0"), serde_json::json!([0.3, 0.0, 0.3, 0.0]));
		assert_eq!(spec::value("[0.3,0,0.3"), serde_json::json!("[0.3,0,0.3"));
		assert_eq!(spec::set("Ring.Size+=[0.1,0,0.1,0]").unwrap().set["Size"], serde_json::json!({"add": [0.1, 0.0, 0.1, 0.0]}));
		let tween = spec::tween("Lighting.Ambient=0.2,0,0@1+0.25:Exponential:In:reverses:repeat=2:delay=0.1:class=Light").unwrap();
		assert_eq!((tween.at, tween.duration, tween.delay, tween.repeat_count, tween.reverses), (1.0, 0.25, 0.1, 2, true));
		assert_eq!((tween.easing.as_deref(), tween.direction.as_deref(), tween.class.as_deref()), (Some("Exponential"), Some("In"), Some("Light")));
		assert_eq!(tween.to, Some(serde_json::json!([0.2, 0.0, 0.0])));
		let plain = spec::tween("Lighting.Brightness=0").unwrap();
		assert_eq!((plain.at, plain.duration, plain.easing.as_deref()), (0.0, 1.0, None));
		assert!(spec::tween("Lighting.Brightness=0:Wobbly").is_err());
		let parent = spec::parent("Hit.Impact=Lighting@0.3").unwrap();
		assert_eq!((parent.target.as_str(), parent.parent.as_deref(), parent.at), ("Hit.Impact", Some("Lighting"), 0.3));
	}

	/// The command line's --disable / --enable (forced switches) win over what a recording switches,
	/// sets and parents for everything they reach, what it parents under them included; a later
	/// forced switch takes over
	#[test]
	fn forced_switches_win_over_the_playback() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		let mut model = ModelBuilder::new("Sim");
		let streak = model.part(&PartSpec { name: "Streak".into(), transparency: 1.0, ..PartSpec::default() });
		let a0 = model.child(streak, InstanceBuilder::new("Attachment").with_name("A0"));
		let a1 = model.child(streak, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(4.0, 0.0, 0.0)))));
		model.child(streak, InstanceBuilder::new("Beam").with_name("Ray").with_property("Enabled", false).with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)));
		model.child(a0, InstanceBuilder::new("ParticleEmitter").with_name("Sparks").with_property("Enabled", false).with_property("Rate", 20.0f32));
		let blade = model.part(&PartSpec { name: "Blade".into(), transparency: 1.0, ..PartSpec::default() });
		model.child(blade, InstanceBuilder::new("ParticleEmitter").with_name("Glint").with_property("Rate", 20.0f32));
		let mut document = model.into_document();
		let sparks = resolve(&document, "Sim.Streak.A0.Sparks").unwrap()[0];
		let glint = resolve(&document, "Sim.Blade.Glint").unwrap()[0];
		let switch = |at: f32, target: &str, on: bool, force: bool| Action { at, target: target.into(), enabled: Some(on), force, ..Default::default() };
		// as r-engine records an effect: out of the world at 0, parented in and switched on when it appears
		let recording = Playback {
			actions: vec![
				spec::parent("Sim.Streak=nil@0").unwrap(),
				spec::parent("Sim.Streak=Sim@1").unwrap(),
				switch(1.0, "Sim.Streak.Ray", true, false),
				switch(1.0, "Sim.Streak.A0.Sparks", true, false),
				spec::set("Sim.Streak.Ray.Enabled=true@1.1").unwrap(),
				Action { at: 1.2, target: "Sim.Streak.A0.Sparks".into(), emit: Some(Emit::Count(10)), ..Default::default() },
				spec::parent("Sim.Blade=Sim.Streak@1").unwrap(),
			],
			..Default::default()
		};
		let enabled = |document: &Document, path: &str| props::bool(document.dom.get_by_ref(resolve(document, path).unwrap()[0]).unwrap(), "Enabled", true);
		let at = |playback: &Playback, document: &mut Document, time: f32| -> (bool, bool, bool, usize, usize) {
			let playback = Playback { time, ..playback.clone() };
			let resolved = playback.resolve(document).unwrap();
			let undo = resolved.apply_state(document).unwrap();
			let state = (enabled(document, "Sim.Streak.Ray"), enabled(document, "Sim.Streak.A0.Sparks"), resolved.timelines[&sparks].enabled_at(time) || resolved.timelines[&glint].enabled_at(time), resolved.timelines[&sparks].emits.len(), crate::scene::extract::extract(document).beams.len());
			undo.restore(document);
			state
		};
		assert_eq!(at(&recording, &mut document, 1.5), (true, true, true, 1, 1), "the recording alone");

		let mut disabled = recording.clone();
		disabled.actions.push(switch(0.0, "Sim.Streak", false, true));
		assert_eq!(at(&disabled, &mut document, 1.5), (false, false, false, 0, 0), "disabled from 0: nothing switches it on, sets it or emits");
		assert!(!enabled(&{
			let playback = Playback { time: 1.5, ..disabled.clone() };
			playback.resolve(&document).unwrap().apply_state(&mut document).unwrap();
			document
		}, "Sim.Streak.Blade.Glint"), "what the recording parents under it is disabled too");

		let mut document = {
			let mut model = ModelBuilder::new("Sim");
			let streak = model.part(&PartSpec { name: "Streak".into(), transparency: 1.0, ..PartSpec::default() });
			let a0 = model.child(streak, InstanceBuilder::new("Attachment").with_name("A0"));
			let a1 = model.child(streak, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(4.0, 0.0, 0.0)))));
			model.child(streak, InstanceBuilder::new("Beam").with_name("Ray").with_property("Enabled", false).with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)));
			model.into_document()
		};
		let mut bisected = Playback { actions: vec![switch(1.0, "Sim.Streak.Ray", true, false), switch(0.0, "Sim.Streak", false, true), switch(1.3, "Sim.Streak.Ray", true, true), switch(2.0, "Sim.Streak.Ray", false, false)], ..Default::default() };
		let ray = |playback: &Playback, document: &mut Document, time: f32| {
			let undo = state_at(playback, document, time);
			let on = crate::scene::extract::extract(document).beams.len() == 1;
			undo.restore(document);
			on
		};
		assert!(!ray(&bisected, &mut document, 1.2), "still forced off");
		assert!(ray(&bisected, &mut document, 1.5) && ray(&bisected, &mut document, 2.5), "forced on from 1.3, whatever the playback switches after");
		bisected.actions.iter_mut().for_each(|action| action.force = false);
		assert!(!ray(&bisected, &mut document, 2.5), "unforced, the last switch wins");
	}

	#[test]
	fn a_cframe_turns_on_the_way() {
		let quarter = cframe_json(Affine3A::from_rotation_y(std::f32::consts::FRAC_PI_2) * Affine3A::from_translation(Vec3::ZERO));
		let halfway = lerp_value(&cframe_json(Affine3A::IDENTITY), &quarter, 0.5);
		let numbers: Vec<f32> = halfway.as_array().unwrap().iter().map(|value| value.as_f64().unwrap() as f32).collect();
		let turned = affine(&numbers, Affine3A::IDENTITY).unwrap();
		// an eighth of a turn, still a rotation (lerping its numbers would shrink it)
		assert!((Vec3::from(turned.matrix3.x_axis).length() - 1.0).abs() < 1e-4);
		assert!((turned.matrix3.x_axis.x - std::f32::consts::FRAC_PI_4.cos()).abs() < 1e-4);
	}

	#[test]
	fn a_held_key_stays_put() {
		// one of the rock clip's recorded keys (its rotation as the recording rounds it), held for a
		// second between equal keys, then a rise of a stud
		let key = [198.40267944335938, -3.4036407470703125, 202.14102172851562, -0.9160308837890625, -0.1452178955078125, 0.373870849609375, -0.0574798583984375, 0.970062255859375, 0.2359619140625, -0.3969573974609375, 0.1946563720703125, -0.8969573974609375];
		let key = affine(&key, Affine3A::IDENTITY).unwrap();
		let risen = Affine3A::from_translation(Vec3::Y) * key;
		let track = Track { referent: Ref::none(), rest: key, keys: vec![(0.0, key, None, None), (1.0, key, None, None), (1.5, risen, None, None)], physics_from: None };
		for frame in 0..=60 {
			assert_eq!(track.pose(frame as f32 / 60.0), key, "frame {frame}");
		}
		let halfway = Vec3::from(track.pose(1.25).translation) - Vec3::from(key.translation);
		assert!((halfway - Vec3::Y * 0.5).length() < 1e-4, "rises from it: {halfway}");
	}

	#[test]
	fn a_moving_part_keeps_its_random_draws() {
		// Studio draws a part's material offsets once per part and load, not again as it moves; r-object
		// draws them from the part's seed, which stays the one of where it was loaded whatever a
		// moment's motion, resizing or rounding makes of it. CrackedLava rocks held still between equal
		// keys changed their cracks from frame to frame: the lerp between the keys lands a bit off them
		// at some moments, and the offsets were drawn from that position.
		use crate::scene::build::{ModelBuilder, PartSpec};
		use crate::scene::extract::extract;
		let held = Vec3::new(198.40268, -3.4036407, 202.14102);
		let mut model = ModelBuilder::new("Rocks");
		model.part(&PartSpec { name: "Rock".into(), cframe: Affine3A::from_translation(held), material: 804, ..PartSpec::default() });
		let mut document = model.into_document();
		let at_rest = extract(&document).parts[0].clone();
		assert_eq!(at_rest.seed, crate::scene::part_seed(held, at_rest.size), "a still part's from where it is");
		// it rises 10 studs, growing, then stays between equal keys
		let key = |at: f32, position: Vec3| MotionKey { at, cframe: position.to_array().to_vec(), easing: None, direction: None };
		let playback = Playback {
			motion: vec![Motion { target: "Rocks.Rock".into(), keys: vec![key(0.0, held - Vec3::Y * 10.0), key(0.5, held), key(2.0, held)], relative: false, tagged: None, physics_from: None }],
			tweens: vec![spec::tween("Rocks.Rock.Size=4,2,2@0+0.5:Linear").unwrap()],
			..Default::default()
		};
		let mut moved = 0;
		for frame in 0..=120 {
			let time = frame as f32 / 60.0;
			let undo = state_at(&playback, &mut document, time);
			let part = extract(&document).parts[0].clone();
			assert_eq!(part.seed, at_rest.seed, "at {time} s");
			moved += (part.cframe != at_rest.cframe || part.size != at_rest.size) as usize;
			undo.restore(&mut document);
		}
		assert!(moved > 30, "it moved ({moved} frames)");
		// and in copies of the document (a clip's threads each change one), made before or while it moves
		let mut before = document.copy();
		let _ = state_at(&playback, &mut before, 0.25);
		assert_eq!(extract(&before).parts[0].seed, at_rest.seed);
		let undo = state_at(&playback, &mut document, 0.25);
		let during = document.copy();
		undo.restore(&mut document);
		assert_eq!(extract(&during).parts[0].seed, at_rest.seed);
	}

	#[test]
	fn a_tagged_motion_moves_only_the_tagged_sibling() {
		// a path names every same-named sibling: a map's "Models.Part" is one CameraFollow
		// mist host and 49 floors, and a clip's follower motion moved the floors to the camera too
		use crate::scene::build::{ModelBuilder, PartSpec};
		let mut model = ModelBuilder::new("Map");
		let host = model.part(&PartSpec { name: "Part".into(), transparency: 1.0, ..PartSpec::default() });
		let floor = model.part(&PartSpec { name: "Part".into(), cframe: Affine3A::from_translation(Vec3::new(50.0, 0.0, 0.0)), ..PartSpec::default() });
		let mut document = model.into_document();
		document.dom.get_by_ref_mut(host).unwrap().properties.insert(rbx_dom_weak::ustr("Tags"), Variant::Tags(rbx_dom_weak::types::Tags::from(vec!["CameraFollow".to_string()])));
		let key = |at: f32| MotionKey { at, cframe: vec![0.0, 100.0, 0.0], easing: None, direction: None };
		let playback = Playback { motion: vec![Motion { target: "Map.Part".into(), keys: vec![key(0.0), key(1.0)], relative: false, tagged: Some(super::super::follow::TAG.to_string()), physics_from: None }], ..Default::default() };
		let undo = state_at(&playback, &mut document, 0.5);
		assert_eq!(rest_cframe(&document, host).unwrap().translation.y, 100.0, "the tagged host moves");
		assert_eq!(Vec3::from(rest_cframe(&document, floor).unwrap().translation), Vec3::new(50.0, 0.0, 0.0), "its untagged sibling stays");
		undo.restore(&mut document);
	}

	/// What every reader of a content value draws (`props::content` over both its names).
	fn drawn(document: &Document, path: &str, property: &str) -> Option<String> {
		let instance = document.dom.get_by_ref(resolve(document, path).unwrap()[0]).unwrap();
		let names = crate::scene::load::content_names(instance.class.as_str(), property).unwrap();
		props::content(instance, &[names.content, names.legacy])
	}

	/// An effect as a file brings it: saved and read back, its images and meshes under their Content
	/// names alone (TextureContent, ImageContent, MeshContent).
	fn saved_effect() -> Document {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Content;
		let uri = |id: u32| Content::from_uri(format!("rbxassetid://{id}"));
		let mut model = ModelBuilder::new("Crater");
		let plane = model.part(&PartSpec { name: "Plane".into(), ..PartSpec::default() });
		model.child(plane, InstanceBuilder::new("Decal").with_name("Veins").with_property("TextureContent", uri(1)));
		model.child(plane, InstanceBuilder::new("Texture").with_name("Cracks").with_property("TextureContent", uri(2)));
		let a0 = model.child(plane, InstanceBuilder::new("Attachment").with_name("A0"));
		let a1 = model.child(plane, InstanceBuilder::new("Attachment").with_name("A1"));
		model.child(a0, InstanceBuilder::new("ParticleEmitter").with_name("Embers").with_property("TextureContent", uri(3)));
		model.child(plane, InstanceBuilder::new("Beam").with_name("Arc").with_property("Attachment0", a0).with_property("Attachment1", a1).with_property("TextureContent", uri(4)));
		model.child(plane, InstanceBuilder::new("Trail").with_name("Streak").with_property("Attachment0", a0).with_property("Attachment1", a1).with_property("TextureContent", uri(5)));
		let rock = model.part(&PartSpec { class: "MeshPart", name: "Rock".into(), ..PartSpec::default() });
		model.set(rock, "MeshContent", uri(6));
		model.set(rock, "TextureContent", uri(7));
		let gui = model.child(plane, InstanceBuilder::new("SurfaceGui").with_name("Sign"));
		model.child(gui, InstanceBuilder::new("ImageLabel").with_name("Icon").with_property("ImageContent", uri(8)));
		crate::scene::load::read_bytes(&model.to_rbxm().unwrap()).unwrap()
	}

	#[test]
	fn a_content_id_sets_the_content_drawn() {
		// a reused crater plane's Decal swapped to ember veins with `set {"Texture": ...}` kept its
		// old image: the set landed on a Texture property beside the TextureContent r-object draws from
		let mut document = saved_effect();
		let swaps = [
			("Crater.Plane.Veins", "Texture", 11),
			("Crater.Plane.Cracks", "Texture", 12),
			("Crater.Plane.A0.Embers", "Texture", 13),
			("Crater.Plane.Arc", "Texture", 14),
			("Crater.Plane.Streak", "Texture", 15),
			("Crater.Rock", "MeshId", 16),
			("Crater.Rock", "TextureID", 17),
			("Crater.Plane.Sign.Icon", "Image", 18),
		];
		let before: Vec<Option<String>> = swaps.iter().map(|(path, property, _)| drawn(&document, path, property)).collect();
		let playback = Playback {
			actions: swaps.iter().map(|(path, property, id)| Action { at: 0.2, target: path.to_string(), set: [(property.to_string(), serde_json::json!(format!("rbxassetid://{id}")))].into(), ..Default::default() }).collect(),
			..Default::default()
		};
		let undo = state_at(&playback, &mut document, 0.3);
		for (path, property, id) in swaps {
			assert_eq!(drawn(&document, path, property), Some(format!("rbxassetid://{id}")), "{path}.{property}");
		}
		// and what the scene takes from them: the emitter's, beam's and trail's textures, the GUI r-interface draws
		let scene = crate::scene::extract::extract(&document);
		assert_eq!(scene.particles.iter().find(|emitter| emitter.path.ends_with("Embers")).unwrap().texture.as_deref(), Some("rbxassetid://13"));
		assert_eq!(scene.beams[0].texture.as_deref(), Some("rbxassetid://14"));
		assert_eq!(scene.trails[0].texture.as_deref(), Some("rbxassetid://15"));
		let gui = crate::scene::load::read_bytes(&scene.guis[0].content).unwrap();
		assert_eq!(drawn(&gui, "Sign.Icon", "Image").as_deref(), Some("rbxassetid://18"));
		// the old names stay out of the file's instances, and everything goes back
		let legacy = ["Texture", "TextureID", "MeshId", "Image"].map(rbx_dom_weak::ustr);
		assert!(document.dom.descendants().all(|instance| legacy.iter().all(|name| !instance.properties.contains_key(name))));
		undo.restore(&mut document);
		let after: Vec<Option<String>> = swaps.iter().map(|(path, property, _)| drawn(&document, path, property)).collect();
		assert_eq!(after, before);
	}

	#[test]
	fn either_name_of_a_content_value_plays_back() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::ContentId;
		// the Content name on a file's instance; the old name and the Content name are one timeline
		let mut document = saved_effect();
		let set = |at: f32, property: &str, value: serde_json::Value| Action { at, target: "Crater.Plane.Sign.Icon".into(), set: [(property.to_string(), value)].into(), ..Default::default() };
		let playback = Playback {
			actions: vec![
				set(0.2, "ImageContent", serde_json::json!("rbxassetid://21")),
				set(0.4, "Image", serde_json::json!("rbxassetid://22")),
				set(0.6, "ImageContent", serde_json::json!({"initial": true})),
				set(0.8, "Image", serde_json::json!("")),
			],
			..Default::default()
		};
		for (time, expected) in [(0.1, Some("rbxassetid://8")), (0.3, Some("rbxassetid://21")), (0.5, Some("rbxassetid://22")), (0.7, Some("rbxassetid://8")), (0.9, None)] {
			let undo = state_at(&playback, &mut document, time);
			assert_eq!(drawn(&document, "Crater.Plane.Sign.Icon", "Image").as_deref(), expected, "at {time} s");
			undo.restore(&mut document);
		}
		// a flipbook: keys under the old name switch the image at each key
		let flipbook = Playback {
			tweens: vec![Tween {
				target: "Crater.Plane.Veins".into(),
				property: "Texture".into(),
				keys: (0..3).map(|frame| TweenKey { at: frame as f32 * 0.1, value: serde_json::json!(format!("rbxassetid://{}", 30 + frame)), ..Default::default() }).collect(),
				..Default::default()
			}],
			..Default::default()
		};
		for (time, frame) in [(0.0, 30), (0.15, 31), (0.2, 32), (0.5, 32)] {
			let undo = state_at(&flipbook, &mut document, time);
			assert_eq!(drawn(&document, "Crater.Plane.Veins", "Texture"), Some(format!("rbxassetid://{frame}")), "at {time} s");
			undo.restore(&mut document);
		}
		// a model built in code under the old name alone (Lune's way): the Content name sets it, both
		// names hold the new value, and an empty one draws none
		let mut model = ModelBuilder::new("Built");
		let part = model.part(&PartSpec { name: "Plane".into(), ..PartSpec::default() });
		model.child(part, InstanceBuilder::new("Decal").with_name("Veins").with_property("Texture", ContentId::from("rbxassetid://1")));
		let mut built = model.into_document();
		let playback = Playback {
			actions: vec![
				Action { at: 0.1, target: "Built.Plane.Veins".into(), set: [("TextureContent".to_string(), serde_json::json!("rbxassetid://2"))].into(), ..Default::default() },
				Action { at: 0.3, target: "Built.Plane.Veins".into(), set: [("Texture".to_string(), serde_json::json!(""))].into(), ..Default::default() },
			],
			..Default::default()
		};
		assert_eq!(drawn(&built, "Built.Plane.Veins", "Texture").as_deref(), Some("rbxassetid://1"));
		let undo = state_at(&playback, &mut built, 0.2);
		assert_eq!(drawn(&built, "Built.Plane.Veins", "Texture").as_deref(), Some("rbxassetid://2"));
		let decal = built.dom.get_by_ref(resolve(&built, "Built.Plane.Veins").unwrap()[0]).unwrap();
		assert_eq!(decal.properties.get(&rbx_dom_weak::ustr("Texture")), Some(&Variant::ContentId(ContentId::from("rbxassetid://2"))));
		undo.restore(&mut built);
		let undo = state_at(&playback, &mut built, 0.4);
		assert_eq!(drawn(&built, "Built.Plane.Veins", "Texture"), None);
		undo.restore(&mut built);
		assert_eq!(drawn(&built, "Built.Plane.Veins", "Texture").as_deref(), Some("rbxassetid://1"));
	}

	/// A relative local path, the file's or one a playback sets, is read from the folder the document
	/// names ([`Document::read_relative_to`]: a job's caller's working directory), never the
	/// process's (a service's state dir): `file://` and the absolute path, `%` escaped for its readers,
	/// a `#` fragment kept. Assets and absolute paths stay as they are.
	#[test]
	fn relative_local_paths_are_read_from_the_documents_folder() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{Content, ContentId};
		let folder = std::env::temp_dir().join(format!("r-object-relative-{}-100%", std::process::id()));
		std::fs::create_dir_all(&folder).unwrap();
		std::fs::write(folder.join("Loose.png"), b"").unwrap();
		let absolute = folder.join("Absolute.png").display().to_string();
		let mut model = ModelBuilder::new("Built");
		let plane = model.part(&PartSpec { name: "Plane".into(), ..PartSpec::default() });
		let decals = [("Path", "output/a.png"), ("Uri", "file://output/b.png"), ("Lod", "./c.mesh#lod=2"), ("Loose", "Loose.png"), ("Asset", "rbxassetid://5"), ("Absolute", absolute.as_str()), ("Unknown", "Nothing.png")];
		for (name, uri) in decals {
			model.child(plane, InstanceBuilder::new("Decal").with_name(name).with_property("TextureContent", Content::from_uri(uri)));
		}
		model.child(plane, InstanceBuilder::new("Decal").with_name("Legacy").with_property("Texture", ContentId::from("output/d.png")));
		let mut document = model.into_document();
		assert_eq!(document.read_relative_to(&folder), 5);
		let file = |relative: &str| format!("file://{}", std::path::absolute(folder.join(relative)).unwrap().display().to_string().replace('%', "%25"));
		for (name, expected) in [
			("Path", file("output/a.png")),
			("Uri", file("output/b.png")),
			("Lod", format!("{}#lod=2", file("c.mesh"))),
			("Loose", file("Loose.png")),
			("Asset", "rbxassetid://5".into()),
			("Absolute", absolute.clone()),
			("Unknown", "Nothing.png".into()),
			("Legacy", file("output/d.png")),
		] {
			assert_eq!(drawn(&document, &format!("Built.Plane.{name}"), "Texture"), Some(expected), "{name}");
		}
		// as the renderers read it back: the folder's own path, `%` and all
		let read = drawn(&document, "Built.Plane.Path", "Texture").unwrap();
		assert_eq!(r_object_assets::ContentId::parse(&read).unwrap(), r_object_assets::ContentId::File(std::path::absolute(folder.join("output/a.png")).unwrap()));
		// a playback's set is read from there too
		let playback = Playback { actions: vec![Action { at: 0.1, target: "Built.Plane.Asset".into(), set: [("TextureContent".to_string(), serde_json::json!("output/later.png"))].into(), ..Default::default() }], ..Default::default() };
		let undo = state_at(&playback, &mut document, 0.2);
		assert_eq!(drawn(&document, "Built.Plane.Asset", "Texture"), Some(file("output/later.png")));
		undo.restore(&mut document);
		assert_eq!(drawn(&document, "Built.Plane.Asset", "Texture").as_deref(), Some("rbxassetid://5"));
		let _ = std::fs::remove_dir_all(&folder);
	}

	/// A mirror effect's floor rings as its recording brings them: a SurfaceGui on the top of a
	/// clear plate it is adorned to, its rings hidden and 0 in size in the file, a pool of light shown
	/// from the start; saved and read back, as a recording tool hands r-object a recording's scene.
	fn floor_rings() -> Document {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{Content, Enum, UDim, UDim2, Vector2};
		let square = |scale: f32| UDim2::new(UDim::new(scale, 0), UDim::new(scale, 0));
		let image = |name: &str, visible: bool, size: f32| {
			InstanceBuilder::new("ImageLabel")
				.with_name(name)
				.with_property("Visible", visible)
				.with_property("Size", square(size))
				.with_property("Position", square(0.5))
				.with_property("AnchorPoint", Vector2::new(0.5, 0.5))
				.with_property("BackgroundTransparency", 1.0f32)
				.with_property("ImageContent", Content::from_uri("rbxassetid://123456789"))
		};
		let mut model = ModelBuilder::new("Live");
		let plate = model.part(&PartSpec { name: "HeartFloor".into(), size: Vec3::new(26.0, 0.1, 26.0), transparency: 1.0, ..PartSpec::default() });
		let root = model.model;
		let gui = InstanceBuilder::new("SurfaceGui").with_name("FloorRings").with_property("Adornee", Variant::Ref(plate)).with_property("Face", Enum::from_u32(1)).with_property("SizingMode", Enum::from_u32(1)).with_property("PixelsPerStud", 24.0f32);
		let gui = model.child(root, gui);
		for (name, visible, size) in [("Ring1", false, 0.0), ("Ring2", false, 0.0), ("Pool", true, 0.75)] {
			model.child(gui, image(name, visible, size));
		}
		crate::scene::load::read_bytes(&model.to_rbxm().unwrap()).unwrap()
	}

	#[test]
	fn a_surface_guis_content_follows_the_playback() {
		// the recording's ring: shown and turned at 0.88 s, its Size, ImageTransparency and ImageColor3
		// keyed. A render of it at 1.2 s that came out as at 0 s (a caller's render took --time,
		// not --at) was taken for a GUI the playback cannot animate; its content is read again at every
		// moment, so r-interface draws a new image whenever the playback changes it
		let mut document = floor_rings();
		let recording: Playback = serde_json::from_value(serde_json::json!({
			"actions": [
				{"at": 0.88333, "target": "Live.FloorRings.Ring1", "set": {"Rotation": 345.0}},
				{"at": 0.88333, "target": "Live.FloorRings.Ring1", "set": {"Visible": true}}
			],
			"tweens": [
				{"target": "Live.FloorRings.Ring1", "property": "Size", "keys": [
					{"at": 0.86667, "value": [0.0, 0, 0.0, 0]}, {"at": 1.16667, "value": [0.17, 0, 0.17, 0]}, {"at": 2.0, "value": [0.33767, 0, 0.33767, 0]}]},
				{"target": "Live.FloorRings.Ring1", "property": "ImageTransparency", "keys": [
					{"at": 0.86667, "value": 0.0}, {"at": 0.88333, "value": 0.15}, {"at": 2.0, "value": 0.56402}]},
				{"target": "Live.FloorRings.Ring1", "property": "ImageColor3", "keys": [
					{"at": 0.86667, "value": [1.0, 1.0, 1.0]}, {"at": 2.0, "value": [1.0, 0.67827, 0.31087]}]}
			]
		}))
		.unwrap();
		// the GUI r-interface draws at a moment (read back as a model of its own), its content hash and the
		// scene's warnings
		let drawn = |playback: &Playback, document: &mut Document, time: f32| -> (Document, u64, Vec<String>) {
			let undo = state_at(playback, document, time);
			let scene = crate::scene::extract::extract(document);
			undo.restore(document);
			assert_eq!(scene.guis.len(), 1, "at {time} s: {:?}", scene.warnings);
			(crate::scene::load::read_bytes(&scene.guis[0].content).unwrap(), scene.guis[0].content_hash, scene.warnings)
		};
		let label = |gui: &Document, name: &str| {
			let instance = gui.dom.get_by_ref(resolve(gui, &format!("FloorRings.{name}")).unwrap()[0]).unwrap();
			(props::bool(instance, "Visible", true), props::udim2(instance, "Size").unwrap(), props::f32(instance, "ImageTransparency", f32::NAN), props::f32(instance, "Rotation", f32::NAN))
		};
		let as_authored = crate::scene::extract::extract(&document).guis[0].content_hash;
		let (before, hash_before, _) = drawn(&recording, &mut document, 0.5);
		assert_eq!(label(&before, "Ring1"), (false, [0.0; 4], 0.0, 0.0), "hidden before 0.88 s");
		assert!(label(&before, "Pool").0);
		assert_eq!(drawn(&recording, &mut document, 0.2).1, hash_before, "one image while nothing changes");
		let (after, hash_after, warnings) = drawn(&recording, &mut document, 1.2);
		let (visible, size, transparency, rotation) = label(&after, "Ring1");
		assert!(visible && rotation == 345.0, "shown and turned at 1.2 s");
		// 0.04 of the way from 0.17 to 0.33767 (4.6 studs of the 26-stud plate), from 0.15 to 0.56402
		assert!((size[0] - 0.176707).abs() < 1e-4 && size[0] == size[2] && size[1] == 0.0 && size[3] == 0.0, "{size:?}");
		assert!((transparency - 0.267406).abs() < 1e-4, "{transparency}");
		assert_ne!(hash_after, hash_before, "a new image for r-interface");
		assert!(warnings.is_empty(), "{warnings:?}");
		assert_eq!(crate::scene::extract::extract(&document).guis[0].content_hash, as_authored, "put back");

		// the command line's JSON arrays, as a playback file writes them: --set's [0.3,0,0.3,0] was text,
		// which the UDim2 Size took, and the SurfaceGui could not be written for r-interface (not drawn)
		let mut shown = recording.clone();
		shown.actions.extend([spec::set("Live.FloorRings.Ring2.Visible=true@0.5").unwrap(), spec::set("Live.FloorRings.Ring2.Size=[0.3,0,0.3,0]@0.5").unwrap()]);
		let (gui, _, warnings) = drawn(&shown, &mut document, 1.2);
		let (visible, size, ..) = label(&gui, "Ring2");
		assert!(visible && size == [0.3, 0.0, 0.3, 0.0], "{size:?}");
		assert!(warnings.is_empty(), "{warnings:?}");
		// a value no UDim2 takes is an error naming the property and the forms it takes
		let mut wrong = recording.clone();
		wrong.actions.push(spec::set("Live.FloorRings.Ring2.Size=big@0.5").unwrap());
		let error = Playback { time: 1.2, ..wrong }.resolve(&document).unwrap().apply_state(&mut document).err().map(|error| format!("{error:#}"));
		assert_eq!(error.as_deref(), Some("playback: Live.FloorRings.Ring2.Size: \"big\" is not a UDim2 ([xScale, xOffset, yScale, yOffset])"));
	}

	/// Emitters as effects carry them: EmitCount / EmitDelay / EmitDuration attributes, one
	/// streaming from the file.
	fn attributed_effect() -> Document {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Attributes;
		let mut model = ModelBuilder::new("Hit");
		let core = model.part(&PartSpec { name: "Core".into(), ..PartSpec::default() });
		let emitter = |name: &str, enabled: bool, attributes: &[(&str, f64)]| {
			let attributes = attributes.iter().fold(Attributes::new(), |all, (name, value)| all.with(*name, Variant::Float64(*value)));
			InstanceBuilder::new("ParticleEmitter").with_name(name).with_property("Enabled", enabled).with_property("Rate", 30.0f32).with_property("Attributes", attributes)
		};
		model.child(core, emitter("Both", false, &[("EmitCount", 3.0), ("EmitDelay", 0.2), ("EmitDuration", 0.3)]));
		model.child(core, emitter("Plain", false, &[]));
		model.child(core, emitter("Late", false, &[("EmitDelay", 0.2)]));
		model.child(core, emitter("Held", false, &[("EmitDuration", 0.4)]));
		model.child(core, emitter("Stream", true, &[]));
		model.into_document()
	}

	/// Per emitter, its bursts (time, count) and whether it is enabled at each moment asked.
	type Timing = BTreeMap<String, (Vec<(f32, u32)>, Vec<bool>)>;

	/// Each emitter's [`Timing`] at `moments` for an emit of `mode` at `at`.
	fn emit_timing(document: &Document, mode: &str, at: f32, moments: &[f32]) -> Timing {
		let playback = Playback { time: 1.0, actions: vec![Action { at, target: "Hit".into(), emit: Some(Emit::Mode(mode.into())), ..Default::default() }], ..Default::default() };
		let resolved = playback.resolve(document).unwrap();
		let mut timing = BTreeMap::new();
		for name in ["Both", "Plain", "Late", "Held", "Stream"] {
			let timeline = &resolved.timelines[&resolve(document, &format!("Hit.Core.{name}")).unwrap()[0]];
			let bursts = timeline.emits.iter().map(|burst| ((burst.at * 60.0).round() / 60.0, burst.count)).collect();
			timing.insert(name.to_string(), (bursts, moments.iter().map(|&moment| timeline.enabled_at(moment)).collect()));
		}
		timing
	}

	#[test]
	fn emits_by_attributes_follow_the_games_helpers() {
		let document = attributed_effect();
		let moments = [0.1, 0.25, 0.35, 0.45, 0.6];
		type Row<'a> = (&'a str, Vec<(f32, u32)>, [bool; 5]);
		let expect = |rows: [Row; 5]| -> Timing { rows.into_iter().map(|(name, bursts, enabled)| (name.to_string(), (bursts, enabled.to_vec()))).collect() };
		let (off, on) = (false, true);
		// "attributes": EmitCount after EmitDelay; Enabled from the call
		// until EmitDuration after it, 0 without one, the file's stream too
		assert_eq!(
			emit_timing(&document, "attributes", 0.0, &moments),
			expect([
				("Both", vec![(0.2, 3)], [on, on, off, off, off]),
				("Plain", vec![(0.0, 5)], [off; 5]),
				("Late", vec![(0.2, 5)], [off; 5]),
				("Held", vec![(0.0, 5)], [on, on, on, off, off]),
				("Stream", vec![(0.0, 5)], [off; 5]),
			])
		);
		// "immediate": the same, its EmitDelay not waited for
		assert_eq!(
			emit_timing(&document, "immediate", 0.0, &moments),
			expect([
				("Both", vec![(0.0, 3)], [on, on, off, off, off]),
				("Plain", vec![(0.0, 5)], [off; 5]),
				("Late", vec![(0.0, 5)], [off; 5]),
				("Held", vec![(0.0, 5)], [on, on, on, off, off]),
				("Stream", vec![(0.0, 5)], [off; 5]),
			])
		);
		// the cutscene library: after EmitDelay, enabled for EmitDuration or else emitted (16 without
		// an EmitCount); what streams from the file goes on
		assert_eq!(
			emit_timing(&document, "cutscene", 0.0, &moments),
			expect([
				("Both", vec![], [off, on, on, on, off]),
				("Plain", vec![(0.0, 16)], [off; 5]),
				("Late", vec![(0.2, 16)], [off; 5]),
				("Held", vec![], [on, on, on, off, off]),
				("Stream", vec![(0.0, 16)], [on; 5]),
			])
		);
		// the calibration runs' (r-object's rule before): EmitCount after EmitDelay, enabled from then
		assert_eq!(
			emit_timing(&document, "delayed", 0.0, &moments),
			expect([
				("Both", vec![(0.2, 3)], [off, on, on, on, off]),
				("Plain", vec![(0.0, 5)], [off; 5]),
				("Late", vec![(0.2, 5)], [off; 5]),
				("Held", vec![(0.0, 5)], [on, on, on, off, off]),
				("Stream", vec![(0.0, 5)], [on; 5]),
			])
		);
		// an emit later in the timeline counts from its call
		let later = emit_timing(&document, "attributes", 0.5, &[0.45, 0.55, 0.75, 0.85]);
		assert_eq!(later["Both"], (vec![(0.7, 3)], vec![false, true, true, false]));
		assert!(Playback { actions: vec![Action { target: "Hit".into(), emit: Some(Emit::Mode("sparkle".into())), ..Default::default() }], ..Default::default() }.resolve(&document).is_err());
	}

	#[test]
	fn emitters_stream_through_their_window() {
		// the particles drawn at 0.6 s: the window's Rate stream and the bursts (Lifetime 5-10 s)
		let mut document = attributed_effect();
		let births = |document: &mut Document, mode: &str| -> BTreeMap<String, usize> {
			let playback = Playback { time: 0.6, actions: vec![Action { target: "Hit".into(), emit: Some(Emit::Mode(mode.into())), ..Default::default() }], ..Default::default() };
			let resolved = playback.resolve(document).unwrap();
			let undo = resolved.apply_state(document).unwrap();
			let mut scene = crate::scene::extract::extract(document);
			resolved.apply_history(document, &mut scene);
			undo.restore(document);
			scene.particles.iter().map(|emitter| (emitter.path.rsplit('.').next().unwrap().to_string(), emitter.births.as_ref().map_or(0, |births| births.len()))).collect()
		};
		let effect_utils = births(&mut document, "attributes");
		// Both: 0.3 s of Rate 30 from the call (9, a frame either way) and its burst of 3; Held 0.4 s
		// and 5; the file's stream switched off at once: its burst alone
		assert!((11..=13).contains(&effect_utils["Both"]), "{effect_utils:?}");
		assert!((16..=18).contains(&effect_utils["Held"]), "{effect_utils:?}");
		assert_eq!((effect_utils["Plain"], effect_utils["Late"], effect_utils["Stream"]), (5, 5, 5));
		let cutscene = births(&mut document, "cutscene");
		// Both: 0.3 s of Rate 30 from its delay, no burst; the stream runs on for 0.6 s
		assert!((8..=10).contains(&cutscene["Both"]), "{cutscene:?}");
		assert!(cutscene["Stream"] >= 16 + 16, "{cutscene:?}");
	}

	#[test]
	fn emitters_out_of_the_viewers_view_stand_still() {
		// particle-offscreen: a Rate 10 stream and a burst at 0.2 s while the camera looks away, the
		// camera on them from 1 s: at 1.5 s the stream has emitted for 0.5 s and the burst aged 0.5 s
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let mut model = ModelBuilder::new("Fx");
		let anchor = model.part(&PartSpec { name: "Anchor".into(), size: Vec3::splat(0.2), ..PartSpec::default() });
		let attachment = model.child(anchor, InstanceBuilder::new("Attachment").with_name("At"));
		model.child(attachment, InstanceBuilder::new("ParticleEmitter").with_name("Stream").with_property("Rate", 10.0f32).with_property("Lifetime", NumberRange::new(5.0, 5.0)));
		model.child(attachment, InstanceBuilder::new("ParticleEmitter").with_name("Burst").with_property("Rate", 0.0f32).with_property("Lifetime", NumberRange::new(5.0, 5.0)));
		let document = model.into_document();
		let away = ViewerKey { at: 0.0, cframe: [0.0, 0.0, -30.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], fov: 30.0, aspect: 1.5 };
		let watching = ViewerKey { at: 1.0, cframe: [0.0, 0.0, -30.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0], fov: 30.0, aspect: 1.5 };
		let drawn = |viewer: Vec<ViewerKey>| -> (usize, f32) {
			let playback = Playback { time: 1.5, actions: vec![Action { at: 0.2, target: "Fx.Anchor.At.Burst".into(), emit: Some(Emit::Count(3)), ..Default::default() }], viewer, ..Default::default() };
			let resolved = playback.resolve(&document).unwrap();
			let mut scene = crate::scene::extract::extract(&document);
			resolved.apply_history(&document, &mut scene);
			let emitter = |name: &str| scene.particles.iter().find(|emitter| emitter.path.ends_with(name)).unwrap();
			let births = |name: &str| emitter(name).births.clone().unwrap_or_default();
			(births("Stream").len(), births("Burst").front().map_or(-1.0, |birth| emitter("Burst").age(birth)))
		};
		let (stream, burst) = drawn(Vec::new());
		assert!((14..=16).contains(&stream) && (burst - 1.3).abs() < 0.02, "unwatched: {stream} particles, the burst {burst} s old");
		let (stream, burst) = drawn(vec![away.clone(), watching.clone()]);
		assert!((4..=6).contains(&stream) && (burst - 0.5).abs() < 0.02, "watched from 1 s: {stream} particles, the burst {burst} s old");
		// watched all along, nothing changes
		let (stream, burst) = drawn(vec![ViewerKey { at: 0.0, ..watching }]);
		assert!((14..=16).contains(&stream) && (burst - 1.3).abs() < 0.02, "watched: {stream} particles, the burst {burst} s old");
		// a ball reaches into the view by its radius
		assert!(!away.sees(Vec3::ZERO, 1.0) && away.sees(Vec3::ZERO, 31.0));
	}

	#[test]
	fn a_long_running_stream_keeps_emitting() {
		// Rate 400 (the most) and Lifetime 1 s drawn at 20 s: 400 particles alive, though 8,000 were born
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let mut model = ModelBuilder::new("Map");
		let ground = model.part(&PartSpec { name: "Ground".into(), ..PartSpec::default() });
		model.child(ground, InstanceBuilder::new("ParticleEmitter").with_name("Mist").with_property("Rate", 400.0f32).with_property("Lifetime", NumberRange::new(1.0, 1.0)));
		let document = model.into_document();
		let playback = Playback { time: 20.0, ..Default::default() };
		let resolved = playback.resolve(&document).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		resolved.apply_history(&document, &mut scene);
		let alive = crate::render::particles::simulate(&scene.particles[0]).len();
		assert!((390..=410).contains(&alive), "{alive}");
	}

	/// A frame's bursts leave from where their emitter is at the frame's particle step, whatever `cframe`
	/// and `partSize` a recording wrote at each call: an attachment moved to four corners in one frame,
	/// emitting after each move, leaves all four bursts at the last corner, and a part's emitter spawns
	/// over the part as the frame has it (a Roblox client: fixtures/playback-timing.luau "emitmove",
	/// three corners, an attachment, a part and two LockedToPart emitters, four sessions alike).
	#[test]
	fn a_frames_bursts_leave_from_where_the_emitter_is_then() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let mut model = ModelBuilder::new("Fx");
		let plate = model.part(&PartSpec { name: "Plate".into(), size: Vec3::splat(0.2), ..PartSpec::default() });
		let corner = model.child(plate, InstanceBuilder::new("Attachment").with_name("Corner"));
		model.child(corner, InstanceBuilder::new("ParticleEmitter").with_name("Burst").with_property("Rate", 0.0f32).with_property("Lifetime", NumberRange::new(5.0, 5.0)));
		let field = model.part(&PartSpec { name: "Field".into(), size: Vec3::splat(1.0), ..PartSpec::default() });
		model.child(field, InstanceBuilder::new("ParticleEmitter").with_name("Lift").with_property("Rate", 0.0f32).with_property("Lifetime", NumberRange::new(5.0, 5.0)));
		let mut document = model.into_document();
		let corners = [Vec3::new(-6.0, 0.0, -4.0), Vec3::new(6.0, 0.0, -4.0), Vec3::new(6.0, 0.0, 4.0), Vec3::new(-6.0, 0.0, 4.0)];
		let at = |position: Vec3| -> Vec<f32> { cframe_json(Affine3A::from_translation(position)).as_array().unwrap().iter().map(|n| n.as_f64().unwrap() as f32).collect() };
		// the corner's track: still, then at the frame's last corner, then moved on at 0.3 s
		let later = Vec3::new(0.0, 3.0, 0.0);
		let motion = vec![Motion {
			target: "Fx.Plate.Corner".into(),
			keys: vec![
				MotionKey { at: 0.0, cframe: vec![0.0, 0.0, 0.0], ..Default::default() },
				MotionKey { at: 0.1, cframe: corners[3].to_array().to_vec(), ..Default::default() },
				MotionKey { at: 0.3 - 1.0 / 60.0, cframe: corners[3].to_array().to_vec(), ..Default::default() },
				MotionKey { at: 0.3, cframe: later.to_array().to_vec(), ..Default::default() },
			],
			..Default::default()
		}];
		// as a recording writes them: each burst with the place of its call
		let burst = |time: f32, corner: Vec3| Action { at: time, target: "Fx.Plate.Corner.Burst".into(), emit: Some(Emit::Count(8)), cframe: Some(at(corner)), ..Default::default() };
		let lift = |count: u32, position: Vec3, size: [f32; 3]| Action { at: 0.1, target: "Fx.Field.Lift".into(), emit: Some(Emit::Count(count)), cframe: Some(at(position)), part_size: Some(size), ..Default::default() };
		let mut actions: Vec<Action> = corners.iter().map(|&corner| burst(0.1, corner)).collect();
		// an emit at 0.3 s that the recording saw at the corner, before the move of its frame
		actions.push(burst(0.3, corners[3]));
		actions.extend([lift(3, Vec3::new(0.0, 0.2, 0.0), [12.0, 0.1, 8.0]), lift(5, Vec3::new(10.0, 0.2, 0.0), [4.0, 0.1, 4.0])]);
		let playback = Playback { time: 0.5, actions, motion, ..Default::default() };
		let resolved = playback.resolve(&document).unwrap();
		let undo = resolved.apply_state(&mut document).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		resolved.apply_history(&document, &mut scene);
		undo.restore(&mut document);
		let of = |name: &str| scene.particles.iter().find(|emitter| emitter.path.ends_with(name)).and_then(|emitter| emitter.births.clone()).unwrap_or_default();
		let (bursts, lifts) = (of("Burst"), of("Lift"));
		assert_eq!(bursts.len(), 40);
		let near = |birth: &Birth, place: Vec3| (Vec3::from(birth.cframe.translation) - place).length() < 1e-4;
		assert_eq!(bursts.iter().filter(|birth| near(birth, corners[3])).count(), 32, "the frame's four bursts at its last corner");
		assert_eq!(bursts.iter().filter(|birth| near(birth, later)).count(), 8, "the later burst where its frame has the attachment");
		// a part's emitter over the part as the frame has it (unmoved, its own size)
		assert_eq!(lifts.len(), 8);
		assert!(lifts.iter().all(|birth| birth.size == Vec3::splat(1.0) && near(birth, Vec3::ZERO)), "{lifts:?}");
		// a cframe goes with a count, and has twelve numbers
		let mode = Action { emit: Some(Emit::Mode("attributes".into())), ..burst(0.1, corners[0]) };
		assert!(Playback { actions: vec![mode], ..Default::default() }.resolve(&document).is_err());
		let short = Action { cframe: Some(vec![1.0, 2.0, 3.0]), ..burst(0.1, corners[0]) };
		assert!(Playback { actions: vec![short], ..Default::default() }.resolve(&document).is_err());
	}

	/// A moving Attachment stands where its track puts it whatever its parent: under a Model, whose
	/// pivot is not the frame its attachments are read in, and moved out under a Folder in the same
	/// moment. An attack's arm Models do both: each Attachment goes under the effect's Folder, is
	/// tracked there and emits LockedToPart bursts, which the engine draws on the track and which were
	/// drawn by the world's origin, written against the model's pivot and read against the Folder's frame.
	#[test]
	fn a_moving_attachment_stands_on_its_track_whatever_its_parent() {
		use crate::scene::build::{ModelBuilder, cframe};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{NumberRange, Vector3};
		let mut model = ModelBuilder::new("Fx");
		let root = model.dom.root_ref();
		let visuals = model.child(root, InstanceBuilder::new("Folder").with_name("Visuals"));
		let pivot = Variant::OptionalCFrame(Some(cframe(Affine3A::from_translation(Vec3::new(0.0, 0.0, 20.0)))));
		let arm = model.child(visuals, InstanceBuilder::new("Model").with_name("LHand").with_property("WorldPivotData", pivot));
		model.child(arm, InstanceBuilder::new("Part").with_name("Hand").with_property("CFrame", cframe(Affine3A::from_translation(Vec3::new(0.0, 50.0, 0.0)))).with_property("Size", Vector3::new(1.0, 1.0, 1.0)));
		let attachment = model.child(arm, InstanceBuilder::new("Attachment").with_name("Attachment"));
		let emitter = InstanceBuilder::new("ParticleEmitter").with_name("Burst").with_property("Rate", 0.0f32).with_property("Speed", NumberRange::new(0.0, 0.0)).with_property("Lifetime", NumberRange::new(5.0, 5.0)).with_property("LockedToPart", true);
		model.child(attachment, emitter);
		let mut document = model.into_document();
		document.roots.push(visuals);
		let target = Vec3::new(10.0, 2.0, -3.0);
		let at = |position: Vec3| -> Vec<f32> { cframe_json(Affine3A::from_translation(position)).as_array().unwrap().iter().map(|n| n.as_f64().unwrap() as f32).collect() };
		let drawn = |document: &mut Document, moved_out: bool| -> (Vec3, Vec<Vec3>) {
			let mut actions = vec![Action { at: 0.1, target: "Visuals.LHand.Attachment.Burst".into(), class: Some("ParticleEmitter".into()), emit: Some(Emit::Count(4)), cframe: Some(at(target)), ..Default::default() }];
			if moved_out {
				actions.insert(0, Action { at: 0.1, target: "Visuals.LHand.Attachment".into(), parent: Some("Visuals".into()), ..Default::default() });
			}
			let keys = vec![MotionKey { at: 0.05, cframe: at(target - Vec3::X), ..Default::default() }, MotionKey { at: 0.1, cframe: at(target), ..Default::default() }];
			let playback = Playback { time: 0.5, actions, motion: vec![Motion { target: "Visuals.LHand.Attachment".into(), keys, ..Default::default() }], ..Default::default() };
			let resolved = playback.resolve(document).unwrap();
			let undo = resolved.apply_state(document).unwrap();
			let mut scene = crate::scene::extract::extract(document);
			resolved.apply_history(document, &mut scene);
			let world = Vec3::from(super::super::beams::world_cframe(document, attachment).unwrap().translation);
			let burst = scene.particles.iter().find(|emitter| emitter.path.ends_with("Burst")).expect("the burst's emitter is in the scene");
			let positions = crate::render::particles::simulate(burst).iter().map(|particle| particle.position).collect();
			undo.restore(document);
			(world, positions)
		};
		for moved_out in [false, true] {
			let (world, positions) = drawn(&mut document, moved_out);
			assert!((world - target).length() < 1e-3, "moved out {moved_out}: the attachment at {world}, its track at {target}");
			assert_eq!(positions.len(), 4, "moved out {moved_out}");
			assert!(positions.iter().all(|position| (*position - target).length() < 1e-2), "moved out {moved_out}: {positions:?}");
		}
	}

	/// An instance reference set by a playback names the instance by its path, null for none: a beam
	/// parented without attachments and given them later (a recording of a script that does so: r-engine),
	/// drawn from then on, until one of them is taken away.
	#[test]
	fn references_set_by_path_play_back() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use crate::scene::extract::extract;
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{CFrame, Matrix3, Vector3};
		let mut model = ModelBuilder::new("Fx");
		let holder = model.part(&PartSpec { name: "Holder".into(), ..PartSpec::default() });
		let at = |x: f32| CFrame::new(Vector3::new(x, 0.0, 0.0), Matrix3::identity());
		model.child(holder, InstanceBuilder::new("Attachment").with_name("A").with_property("CFrame", at(-4.0)));
		model.child(holder, InstanceBuilder::new("Attachment").with_name("B").with_property("CFrame", at(4.0)));
		model.child(holder, InstanceBuilder::new("Beam").with_name("Beam"));
		let mut document = model.into_document();
		let set = |at: f32, property: &str, value: serde_json::Value| Action { at, target: "Fx.Holder.Beam".into(), set: [(property.to_string(), value)].into_iter().collect(), ..Default::default() };
		let playback = Playback {
			actions: vec![
				set(0.1, "Attachment0", serde_json::json!("Fx.Holder.A")),
				set(0.1, "Attachment1", serde_json::json!("Fx.Holder.B")),
				set(0.3, "Attachment1", serde_json::Value::Null),
			],
			..Default::default()
		};
		let beams_at = |document: &mut Document, time: f32| -> Vec<(Vec3, Vec3)> {
			let undo = state_at(&playback, document, time);
			let beams = extract(document).beams.iter().map(|beam| (Vec3::from(beam.attachment0.translation), Vec3::from(beam.attachment1.translation))).collect();
			undo.restore(document);
			beams
		};
		assert!(beams_at(&mut document, 0.05).is_empty(), "no attachments yet");
		assert_eq!(beams_at(&mut document, 0.2), [(Vec3::new(-4.0, 0.0, 0.0), Vec3::new(4.0, 0.0, 0.0))]);
		assert!(beams_at(&mut document, 0.4).is_empty(), "Attachment1 taken away");
		// put back as the file has it
		let beam = resolve(&document, "Fx.Holder.Beam").unwrap()[0];
		assert!(props::reference(document.dom.get_by_ref(beam).unwrap(), "Attachment0").is_none());
		// a reference takes a path or null, and the path names an instance
		assert!(Playback { actions: vec![set(0.1, "Attachment0", serde_json::json!(4))], ..Default::default() }.resolve(&document).is_err());
		assert!(Playback { actions: vec![set(0.1, "Attachment0", serde_json::json!("Fx.Holder.C"))], ..Default::default() }.resolve(&document).is_err());
	}

	/// With MinLength over 0 a trail's newest point follows its attachments, keeping the time it was made, until
	/// it is MinLength (over the effects' level of detail at its distance from the camera) from the point
	/// before; the next frame makes a new one, checked at once (trail-minlength, trail-lod, and
	/// `fixtures/draw-order.luau` "minlength" in a Roblox client).
	#[test]
	fn trail_points_follow_the_attachments_until_min_length_from_the_last() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{CFrame, Matrix3, Vector3};
		// a trail sliding a stud a frame along X, drawn at 0.5 s; each point's place less where the
		// attachments were at its time, in frames, and the steps between points (first and head left out)
		let read = |min_length: f32, eye: Option<[f32; 3]>| -> (Vec<f32>, Vec<f32>, TrailPoint) {
			let mut model = ModelBuilder::new("Fx");
			let arm = model.part(&PartSpec { name: "Arm".into(), ..PartSpec::default() });
			let a0 = model.child(arm, InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.5, 0.0), Matrix3::identity())));
			let a1 = model.child(arm, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", CFrame::new(Vector3::new(0.0, -0.5, 0.0), Matrix3::identity())));
			model.child(arm, InstanceBuilder::new("Trail").with_name("Ribbon").with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("Enabled", true).with_property("Lifetime", 5.0f32).with_property("MinLength", min_length));
			let mut document = model.into_document();
			let motion = vec![Motion {
				target: "Fx.Arm".into(),
				keys: vec![MotionKey { at: 0.0, cframe: vec![0.0, 0.0, 0.0], ..Default::default() }, MotionKey { at: 1.0, cframe: vec![60.0, 0.0, 0.0], easing: Some("Linear".into()), ..Default::default() }],
				..Default::default()
			}];
			let playback = Playback { time: 0.5, motion, trail_eye: eye, ..Default::default() };
			let resolved = playback.resolve(&document).unwrap();
			let undo = resolved.apply_state(&mut document).unwrap();
			let mut scene = crate::scene::extract::extract(&document);
			resolved.apply_history(&document, &mut scene);
			undo.restore(&mut document);
			let points = &scene.trails[0].points;
			let inner = &points[1..points.len() - 1];
			let lags = inner.iter().map(|point| point.position0.x - point.time * 60.0).collect();
			let steps = inner.windows(2).map(|pair| pair[1].position0.x - pair[0].position0.x).collect();
			(lags, steps, points[points.len() - 1])
		};
		let near = |values: &[f32], expected: f32| values.iter().all(|value| (value - expected).abs() < 1e-3);
		// none, or under a frame's motion: a point each frame, as old as its place
		for min_length in [0.0, 0.5] {
			let (lags, steps, _) = read(min_length, None);
			assert!(near(&lags, 0.0) && near(&steps, 1.0), "MinLength {min_length}: lags {lags:?}, steps {steps:?}");
		}
		// two frames' motion (a hair under): a point every two frames, a frame older than its place; four: three older
		let (lags, steps, _) = read(1.99, None);
		assert!(near(&lags, 1.0) && near(&steps, 2.0), "MinLength 2: lags {lags:?}, steps {steps:?}");
		let (lags, steps, head) = read(3.99, None);
		assert!(near(&lags, 3.0) && near(&steps, 4.0), "MinLength 4: lags {lags:?}, steps {steps:?}");
		// 560 studs from the camera (level of detail 0.55) MinLength 1.99 spaces them as 3.62: every four frames
		let (lags, steps, _) = read(1.99, Some([0.0, 0.0, -560.0]));
		assert!(near(&lags, 3.0) && near(&steps, 4.0), "MinLength 2 at 560 studs: lags {lags:?}, steps {steps:?}");
		// the head is where the attachments are, as old as the frame after the last point was left (28 studs
		// at 28 frames, the head 30 studs at 29 frames)
		assert!((head.position0.x - 30.0).abs() < 1e-3 && (head.time * 60.0 - 29.0).abs() < 1e-3, "head {head:?}");
	}

	#[test]
	fn a_trail_disabled_and_parked_on_the_next_frame_does_not_streak_to_park() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{CFrame, Matrix3, Vector3};
		let mut model = ModelBuilder::new("Fx");
		let arm = model.part(&PartSpec { name: "Arm".into(), ..PartSpec::default() });
		let a0 = model.child(arm, InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.5, 0.0), Matrix3::identity())));
		let a1 = model.child(arm, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", CFrame::new(Vector3::new(0.0, -0.5, 0.0), Matrix3::identity())));
		model.child(arm, InstanceBuilder::new("Trail").with_name("Ribbon").with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("Enabled", true).with_property("Lifetime", 0.5f32));
		let mut document = model.into_document();
		let frames = vec![0.0, 1.0 / 60.0, 2.0 / 60.0, 3.0 / 60.0];
		let motion = vec![Motion {
			target: "Fx.Arm".into(),
			keys: vec![
				MotionKey { at: 0.0, cframe: vec![0.0, 20.0, 0.0], ..Default::default() },
				MotionKey { at: 1.0 / 60.0, cframe: vec![2.0, 20.0, 0.0], ..Default::default() },
				MotionKey { at: 2.0 / 60.0, cframe: vec![4.0, 20.0, 0.0], ..Default::default() },
				MotionKey { at: 3.0 / 60.0, cframe: vec![0.0, -100000.0, 0.0], ..Default::default() },
			],
			..Default::default()
		}];
		let actions = vec![
			Action { at: 3.0 / 60.0, target: "Fx.Arm.Ribbon".into(), enabled: Some(false), ..Default::default() },
			Action { at: 3.0 / 60.0, target: "Fx.Arm.Ribbon".into(), clear: true, ..Default::default() },
		];
		// Between frame 2 (2/60) and the disable+park frame 3 (3/60), the trail head must stay near Y = 20
		// rather than interpolating partway down toward Y = -100000.
		let playback = Playback { time: 2.5 / 60.0, frames: Some(frames), actions, motion, ..Default::default() };
		let resolved = playback.resolve(&document).unwrap();
		let undo = resolved.apply_state(&mut document).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		resolved.apply_history(&document, &mut scene);
		undo.restore(&mut document);
		assert_eq!(scene.trails.len(), 1);
		assert!(!scene.trails[0].points.is_empty());
		for point in &scene.trails[0].points {
			assert!(point.position0.y > 15.0 && point.position1.y > 15.0, "trail stretched toward park: {point:?}");
		}
	}

	#[test]
	fn births_on_grid_frame_within_tolerance_are_not_dropped() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec { name: "Part".into(), ..PartSpec::default() });
		model.child(
			part,
			InstanceBuilder::new("ParticleEmitter")
				.with_name("Stream")
				.with_property("Enabled", true)
				.with_property("Rate", 60.0f32)
				.with_property("Lifetime", NumberRange::new(0.1, 0.1)),
		);
		model.child(
			part,
			InstanceBuilder::new("ParticleEmitter")
				.with_name("Burst")
				.with_property("Enabled", false)
				.with_property("Rate", 0.0f32)
				.with_property("Lifetime", NumberRange::new(0.1, 0.1)),
		);
		let mut document = model.into_document();
		// A 4-decimal rounded clip start (e.g. 5.5833 for 335/60) lands 33 us before the 60 Hz frame,
		// inside self.frames' 1e-4 tolerance; bursts within 1e-6 likewise admit float-rounded times.
		// Neither may be silently dropped by age >= 0.0 after being admitted.
		let tick = 423.0_f32 / 60.0; // 7.05
		let playback = Playback {
			time: tick - 3.3e-5,
			actions: vec![Action { at: tick - 3.25e-5, target: "Fx.Part.Burst".into(), emit: Some(Emit::Count(2)), ..Default::default() }],
			..Default::default()
		};
		let resolved = playback.resolve(&document).unwrap();
		let undo = resolved.apply_state(&mut document).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		resolved.apply_history(&document, &mut scene);
		undo.restore(&mut document);
		let stream = scene.particles.iter().find(|emitter| emitter.path.ends_with(".Stream")).unwrap();
		let stream_births = stream.births.as_ref().unwrap();
		assert!(stream_births.iter().any(|birth| stream.age(birth) == 0.0), "Rate birth on admitted frame was dropped: {stream_births:?}");

		let burst_playback = Playback {
			time: 0.5 - 5e-7,
			actions: vec![Action { at: 0.5, target: "Fx.Part.Burst".into(), emit: Some(Emit::Count(3)), ..Default::default() }],
			..Default::default()
		};
		let resolved = burst_playback.resolve(&document).unwrap();
		let undo = resolved.apply_state(&mut document).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		resolved.apply_history(&document, &mut scene);
		undo.restore(&mut document);
		let burst = scene.particles.iter().find(|emitter| emitter.path.ends_with(".Burst")).unwrap();
		let burst_births = burst.births.as_ref().unwrap();
		assert_eq!(burst_births.len(), 3, "Burst within 1e-6 tolerance was dropped: {burst_births:?}");
		assert!(burst_births.iter().all(|birth| burst.age(birth) == 0.0));
	}

	/// Rate emitters switched on in a frame of a 60-frames-a-second grid and frozen (TimeScale 0) 24
	/// frames later: the ages in frames of what each draws, as a Roblox client drew them on the sim's
	/// exact frame clock (fixtures/playback-timing.luau "rate", two sessions alike). A particle comes once
	/// the count is past a whole one, not on reaching it (r-object emitted Rate 60 from the first frame, Rate 30
	/// in the second, fourth...), the freezing frame still spawning. Switched on at 0.2 s and a minute
	/// and a half in, where f32 frame times are microseconds off their grid.
	#[test]
	fn rate_emitters_emit_once_their_count_passes_a_whole_particle() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let client: Vec<(f32, Vec<u32>)> = vec![
			(1.0, vec![]),
			(2.0, vec![]),
			(3.0, vec![2]),
			(4.0, vec![7]),
			(5.0, vec![10]),
			(6.0, vec![2, 12]),
			(7.0, vec![5, 14]),
			(10.0, vec![4, 10, 16]),
			(12.0, vec![2, 7, 12, 17]),
			(13.0, vec![0, 4, 9, 13, 18]),
			(15.0, vec![2, 6, 10, 14, 18]),
			(16.0, vec![0, 4, 7, 11, 15, 19]),
			(20.0, vec![1, 4, 7, 10, 13, 16, 19]),
			(30.0, (0..=20).step_by(2).collect()),
			(60.0, (0..=21).collect()),
		];
		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec { name: "Part".into(), ..PartSpec::default() });
		for (rate, _) in &client {
			model.child(
				part,
				InstanceBuilder::new("ParticleEmitter")
					.with_name(format!("R{rate}"))
					.with_property("Enabled", false)
					.with_property("Rate", *rate)
					.with_property("Lifetime", NumberRange::new(5.0, 5.0)),
			);
		}
		let mut document = model.into_document();
		for on in [12u32, 5700] {
			let frame = |index: u32| index as f32 / 60.0;
			let mut actions: Vec<Action> = client.iter().map(|(rate, _)| Action { at: frame(on), target: format!("Fx.Part.R{rate}"), enabled: Some(true), ..Default::default() }).collect();
			actions.push(Action { at: frame(on + 24), target: "Fx.Part".into(), time_scale: Some(0.0), class: Some("ParticleEmitter".into()), ..Default::default() });
			let playback = Playback { time: frame(on + 30), actions, ..Default::default() };
			let resolved = playback.resolve(&document).unwrap();
			let undo = resolved.apply_state(&mut document).unwrap();
			let mut scene = crate::scene::extract::extract(&document);
			resolved.apply_history(&document, &mut scene);
			undo.restore(&mut document);
			for (rate, ages) in &client {
				let emitter = scene.particles.iter().find(|emitter| emitter.path.ends_with(&format!(".R{rate}"))).unwrap();
				let mut drawn: Vec<u32> = emitter.births.as_ref().unwrap().iter().map(|birth| (emitter.age(birth) * 60.0).round() as u32).collect();
				drawn.sort_unstable();
				drawn.dedup();
				assert_eq!(&drawn, ages, "Rate {rate} switched on at frame {on}");
			}
		}
	}

	/// What a Roblox client runs of emitters parented out of the world and back (fixtures/playback-timing.luau
	/// "parentout", on its exact 60-frames-a-second clock, two sessions): Rate 10 emitters switched on at a
	/// frame and frozen 33 frames later draw these ages in frames. Parented out 9 frames in and back 12
	/// frames later (the emitter itself or a Model above it), one keeps only what it spawned back in, as if
	/// switched on then; three emitted while it was out leave when it is back (r-object kept emitting out of the
	/// world and spawned the burst at the call: 5 particles each, a burst 29 frames old).
	#[test]
	fn emitters_out_of_the_world_run_nothing() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec { name: "Part".into(), ..PartSpec::default() });
		let holder = model.child(model.model, InstanceBuilder::new("Model").with_name("Holder"));
		let held = model.part(&PartSpec { name: "HeldPart".into(), ..PartSpec::default() });
		model.dom.transfer_within(held, holder);
		let emitter = |name: &str, rate: f32| InstanceBuilder::new("ParticleEmitter").with_name(name).with_property("Enabled", false).with_property("Rate", rate).with_property("Lifetime", NumberRange::new(5.0, 5.0));
		for (name, rate) in [("Ref", 10.0), ("Back", 10.0), ("Out", 0.0)] {
			model.child(part, emitter(name, rate));
		}
		model.child(held, emitter("Held", 10.0));
		let mut document = model.into_document();
		let on = 120u32;
		let frame = |index: u32| (on + index) as f32 / 60.0;
		let act = |at: u32, target: &str| Action { at: frame(at), target: target.into(), ..Default::default() };
		let actions = vec![
			Action { enabled: Some(true), ..act(0, "Fx.Part.Ref") },
			Action { enabled: Some(true), ..act(0, "Fx.Part.Back") },
			Action { enabled: Some(true), ..act(0, "Fx.Holder.HeldPart.Held") },
			Action { parent: Some(String::new()), ..act(0, "Fx.Part.Out") },
			Action { emit: Some(Emit::Count(3)), ..act(3, "Fx.Part.Out") },
			Action { parent: Some("Fx.Part".into()), ..act(6, "Fx.Part.Out") },
			Action { parent: Some(String::new()), ..act(9, "Fx.Part.Back") },
			Action { parent: Some(String::new()), ..act(9, "Fx.Holder") },
			Action { parent: Some("Fx.Part".into()), ..act(21, "Fx.Part.Back") },
			Action { parent: Some("Fx".into()), ..act(21, "Fx.Holder") },
			Action { time_scale: Some(0.0), class: Some("ParticleEmitter".into()), ..act(33, "Fx") },
		];
		let playback = Playback { time: frame(40), actions, ..Default::default() };
		let resolved = playback.resolve(&document).unwrap();
		let undo = resolved.apply_state(&mut document).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		resolved.apply_history(&document, &mut scene);
		undo.restore(&mut document);
		for (name, ages) in [("Ref", vec![1u32, 7, 13, 19, 25]), ("Back", vec![4]), ("Held", vec![4]), ("Out", vec![26, 26, 26])] {
			let emitter = scene.particles.iter().find(|emitter| emitter.path.ends_with(&format!(".{name}"))).unwrap();
			let mut drawn: Vec<u32> = emitter.births.as_ref().unwrap().iter().map(|birth| (emitter.age(birth) * 60.0).round() as u32).collect();
			drawn.sort_unstable();
			assert_eq!(drawn, ages, "{name}");
		}
	}

	/// Trails, Beams and legacy effects parented out of the world and back run as emitters do (a Roblox client on its
	/// exact 60-frames-a-second clock, fixtures/playback-timing.luau "parentout2"): parts moving along -X at 10
	/// studs a second from frame 0 to 90, drawn at frame 100; the Trail parented out from frame 30 to 60 keeps only
	/// what it left from 60 (its twin all of it), the Beam scrolls from 0 again at 60, and the Fire out from 20 to 50
	/// holds only what it spawned since 50.
	#[test]
	fn trails_beams_and_legacy_effects_out_of_the_world_run_nothing() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Variant;
		let mut model = ModelBuilder::new("Fx");
		for (name, y) in [("Ref", 0.0f32), ("Out", 5.0)] {
			let part = model.part(&PartSpec { name: format!("{name}Part"), cframe: Affine3A::from_translation(Vec3::new(0.0, y, 0.0)), ..PartSpec::default() });
			let a0 = model.child(part, InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(0.0, 0.5, 0.0)))));
			let a1 = model.child(part, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(0.0, -0.5, 0.0)))));
			model.child(part, InstanceBuilder::new("Trail").with_name(format!("{name}Trail")).with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("Lifetime", 10.0f32).with_property("Enabled", true));
			model.child(part, InstanceBuilder::new("Beam").with_name(format!("{name}Beam")).with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("TextureSpeed", 0.25f32).with_property("Enabled", true));
			model.child(part, InstanceBuilder::new("Fire").with_name(format!("{name}Fire")).with_property("Enabled", true));
		}
		let mut document = model.into_document();
		let frame = |index: u32| index as f32 / 60.0;
		let act = |at: u32, target: &str, parent: &str| Action { at: frame(at), target: target.into(), parent: Some(parent.into()), ..Default::default() };
		let motion = ["Fx.RefPart", "Fx.OutPart"]
			.iter()
			.zip([0.0f32, 5.0])
			.map(|(target, y)| Motion { target: (*target).into(), keys: vec![MotionKey { at: 0.0, cframe: vec![0.0, y, 0.0], ..Default::default() }, MotionKey { at: frame(90), cframe: vec![-15.0, y, 0.0], ..Default::default() }], ..Default::default() })
			.collect();
		let actions = vec![
			act(30, "Fx.OutPart.OutTrail", ""),
			act(60, "Fx.OutPart.OutTrail", "Fx.OutPart"),
			act(30, "Fx.OutPart.OutBeam", ""),
			act(60, "Fx.OutPart.OutBeam", "Fx.OutPart"),
			act(20, "Fx.OutPart.OutFire", ""),
			act(50, "Fx.OutPart.OutFire", "Fx.OutPart"),
		];
		let playback = Playback { time: frame(100), actions, motion, ..Default::default() };
		let resolved = playback.resolve(&document).unwrap();
		let undo = resolved.apply_state(&mut document).unwrap();
		let mut scene = crate::scene::extract::extract(&document);
		resolved.apply_history(&document, &mut scene);
		undo.restore(&mut document);
		// the trails' extent along X: its twin's from 0 to -15, the one taken out from -10 (frame 60) on
		let extent = |name: &str| {
			let trail = scene.trails.iter().find(|trail| trail.path.ends_with(name)).unwrap();
			trail.points.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), point| (low.min(point.position0.x), high.max(point.position0.x)))
		};
		let (low, high) = extent("RefTrail");
		assert!((low + 15.0).abs() < 0.1 && high.abs() < 0.1, "twin: {low}..{high}");
		let (low, high) = extent("OutTrail");
		assert!((low + 15.0).abs() < 0.1 && (high + 10.0).abs() < 0.2, "taken out: {low}..{high}");
		// the beams' scroll: 0.25 · 100 / 60 and 0.25 · 40 / 60
		let offset = |name: &str| scene.beams.iter().find(|beam| beam.path.ends_with(name)).unwrap().texture_offset;
		assert!((offset("RefBeam") - 0.4167).abs() < 0.01 && (offset("OutBeam") - 0.1667).abs() < 0.01, "{} {}", offset("RefBeam"), offset("OutBeam"));
		// the Fire's oldest particle: its twin's from frame 0, the one taken out's from 50
		let oldest = |name: &str| scene.particles.iter().filter(|emitter| emitter.path.contains(name)).flat_map(|emitter| emitter.births.iter().flat_map(|births| births.iter()).map(move |birth| emitter.age(birth))).fold(0.0f32, f32::max);
		assert!(oldest("RefFire") > frame(60), "twin: {}", oldest("RefFire"));
		assert!(oldest("OutFire") <= frame(50) + 1e-3 && oldest("OutFire") > 0.0, "taken out: {}", oldest("OutFire"));
	}

	/// A beam held at TextureSpeed 0 keeps the scroll it built up (a Roblox client 0.747, the scene board's
	/// animated-textures beams, a case's script setting TextureSpeed to 0 after k RenderSteppeds: the texture stays
	/// moved by the speed times (k - 2) / 60 s at k = 10, 30 and 45, held and slowed to 0.0001 alike). Before, r-object took
	/// the speed before the change to be the one drawn, 0, and drew every held beam unscrolled. A recording of play
	/// starts a frame later, at its first frame drawn: its moment 0 is the script's build, which a client never draws.
	#[test]
	fn a_beam_keeps_its_scroll_when_its_speed_drops_to_zero() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Variant;
		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec { name: "Ends".into(), ..PartSpec::default() });
		let a0 = model.child(part, InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(-6.0, 0.0, 0.0)))));
		let a1 = model.child(part, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(6.0, 0.0, 0.0)))));
		for (name, speed) in [("Held", 1.0f32), ("Back", -1.7), ("Fast", 3.3)] {
			model.child(part, InstanceBuilder::new("Beam").with_name(name).with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("TextureSpeed", speed).with_property("Enabled", true));
		}
		let mut document = model.into_document();
		let hold = |name: &str| Action { at: 30.0 / 60.0, target: format!("Fx.Ends.{name}"), set: [("TextureSpeed".to_string(), serde_json::json!(0.0))].into(), ..Default::default() };
		for (play, steps) in [(false, 29.0f64), (true, 28.0)] {
			let playback = Playback { time: 1.5, actions: vec![hold("Held"), hold("Back"), hold("Fast")], play, ..Default::default() };
			let resolved = playback.resolve(&document).unwrap();
			let undo = resolved.apply_state(&mut document).unwrap();
			let mut scene = crate::scene::extract::extract(&document);
			resolved.apply_history(&document, &mut scene);
			undo.restore(&mut document);
			for (name, speed) in [("Held", 1.0f64), ("Back", -1.7), ("Fast", 3.3)] {
				let beam = scene.beams.iter().find(|beam| beam.path.ends_with(name)).unwrap();
				assert_eq!(beam.texture_speed, 0.0, "{name}: held");
				let want = (speed * steps / 60.0).rem_euclid(1.0) as f32;
				assert!((beam.texture_offset - want).abs() < 1e-4, "{name}, play {play}: offset {} where {want}", beam.texture_offset);
			}
		}
	}

	/// A trail goes on from attachments whose part is out of the world (a Roblox client: as its twin's in the
	/// world, still growing; `fixtures/playback-timing.luau` "parentout3")
	#[test]
	fn trails_go_on_from_attachments_out_of_the_world() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Variant;
		let mut model = ModelBuilder::new("Fx");
		let holder = model.child(model.model, InstanceBuilder::new("Model").with_name("Holder"));
		let mover = model.child(holder, InstanceBuilder::new("Part").with_name("Mover").with_property("CFrame", crate::scene::build::cframe(Affine3A::IDENTITY)).with_property("Anchored", true));
		let a0 = model.child(mover, InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(0.0, 0.5, 0.0)))));
		let a1 = model.child(mover, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(0.0, -0.5, 0.0)))));
		let still = model.part(&PartSpec { name: "Still".into(), cframe: Affine3A::from_translation(Vec3::new(4.0, 0.0, 0.0)), ..PartSpec::default() });
		model.child(still, InstanceBuilder::new("Trail").with_name("Ribbon").with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("Lifetime", 10.0f32).with_property("MinLength", 0.0f32).with_property("Enabled", true));
		let mut document = model.into_document();
		let frame = |index: u32| index as f32 / 60.0;
		let motion = vec![Motion { target: "Fx.Holder.Mover".into(), keys: vec![MotionKey { at: 0.0, cframe: vec![0.0, 0.0, 0.0], ..Default::default() }, MotionKey { at: frame(90), cframe: vec![-15.0, 0.0, 0.0], ..Default::default() }], ..Default::default() }];
		let actions = vec![
			Action { at: frame(30), target: "Fx.Holder.Mover".into(), parent: Some("".into()), ..Default::default() },
			Action { at: frame(60), target: "Fx.Holder.Mover".into(), parent: Some("Fx.Holder".into()), ..Default::default() },
		];
		// out of the world (45 frames: 7.5 studs on) and back (75 frames)
		for (at, reach) in [(45, -7.5f32), (75, -12.5)] {
			let playback = Playback { time: frame(at), actions: actions.clone(), motion: motion.clone(), ..Default::default() };
			let resolved = playback.resolve(&document).unwrap();
			let undo = resolved.apply_state(&mut document).unwrap();
			let mut scene = crate::scene::extract::extract(&document);
			resolved.apply_history(&document, &mut scene);
			undo.restore(&mut document);
			let trail = scene.trails.iter().find(|trail| trail.path.ends_with("Ribbon")).unwrap_or_else(|| panic!("frame {at}: no trail"));
			let (low, high) = trail.points.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), point| (low.min(point.position0.x), high.max(point.position0.x)));
			assert!((low - reach).abs() < 0.1 && high.abs() < 0.1 && trail.points.windows(2).all(|pair| !pair[1].starts_strip), "frame {at}: {low}..{high}");
		}
	}

	/// A ForceField shown after the start fades in, its opacity by smoothstep over 1.9 s, whether it was parented
	/// in or set Visible; an Explosion goes off each time it enters the world and is gone out of it (a Roblox
	/// client, `fixtures/playback-timing.luau` "parentout3")
	#[test]
	fn forcefields_fade_in_when_shown_and_explosions_go_off_entering_the_world() {
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Vector3;
		let mut model = crate::scene::build::ModelBuilder::new("Fx");
		for (name, x) in [("Ref", 0.0f32), ("Back", 16.0), ("Vis", 32.0)] {
			let rig = model.child(model.model, InstanceBuilder::new("Model").with_name(format!("{name}Rig")));
			model.child(rig, InstanceBuilder::new("Part").with_name("Torso").with_property("CFrame", crate::scene::build::cframe(Affine3A::from_translation(Vec3::new(x, 0.0, 0.0)))).with_property("Size", Vector3::new(2.0, 2.0, 1.0)).with_property("Anchored", true));
			model.child(rig, InstanceBuilder::new("Humanoid"));
			model.child(rig, InstanceBuilder::new("ForceField").with_name(format!("{name}Field")));
		}
		for name in ["Once", "Again"] {
			model.child(model.model, InstanceBuilder::new("Explosion").with_name(name).with_property("Position", Vector3::new(0.0, -20.0, 0.0)));
		}
		let mut document = model.into_document();
		let frame = |index: u32| index as f32 / 60.0;
		let parent = |at: u32, target: &str, to: &str| Action { at: frame(at), target: target.into(), parent: Some(to.into()), ..Default::default() };
		let visible = |at: u32, on: bool| Action { at: frame(at), target: "Fx.VisRig.VisField".into(), set: BTreeMap::from([("Visible".to_string(), serde_json::Value::Bool(on))]), ..Default::default() };
		let actions = vec![
			parent(20, "Fx.BackRig.BackField", ""),
			parent(50, "Fx.BackRig.BackField", "Fx.BackRig"),
			visible(20, false),
			visible(50, true),
			parent(0, "Fx.Once", ""),
			parent(0, "Fx.Again", ""),
			parent(120, "Fx.Once", "Fx"),
			parent(120, "Fx.Again", "Fx"),
			parent(126, "Fx.Again", ""),
			parent(140, "Fx.Again", "Fx"),
		];
		let scene_at = |document: &mut Document, at: u32| {
			let playback = Playback { time: frame(at), actions: actions.clone(), ..Default::default() };
			let resolved = playback.resolve(document).unwrap();
			let undo = resolved.apply_state(document).unwrap();
			let mut scene = crate::scene::extract::extract(document);
			resolved.apply_history(document, &mut scene);
			undo.restore(document);
			scene
		};
		// each ForceField's shown share: its systems' opacity against the one shown throughout
		let opacity = |scene: &Scene, field: &str| -> Option<f32> {
			let emitters: Vec<_> = scene.particles.iter().filter(|emitter| emitter.path.contains(&format!("{field}#"))).collect();
			(!emitters.is_empty()).then(|| emitters.iter().map(|emitter| emitter.transparency.iter().map(|key| 1.0 - key.1).fold(0.0f32, f32::max)).fold(0.0f32, f32::max))
		};
		let smoothstep = |seconds: f32| {
			let x = ((seconds + 0.055) / 1.895).clamp(0.0, 1.0);
			x * x * (3.0 - 2.0 * x)
		};
		// hidden while out and while not Visible
		let scene = scene_at(&mut document, 30);
		assert!(opacity(&scene, "RefField").is_some() && opacity(&scene, "BackField").is_none() && opacity(&scene, "VisField").is_none());
		for at in [62u32, 80, 110, 150, 200] {
			let scene = scene_at(&mut document, at);
			let whole = opacity(&scene, "RefField").unwrap();
			let shown = smoothstep(frame(at - 50));
			for field in ["BackField", "VisField"] {
				let share = opacity(&scene, field).unwrap_or(0.0) / whole;
				assert!((share - shown).abs() < 1e-3, "{field} {} frames after it was shown: {share}, the client's {shown}", at - 50);
			}
		}
		// the explosions' particles' ages: Once from frame 120, Again from 140 (gone at 130, out)
		let ages = |scene: &Scene, name: &str| -> Vec<f32> { scene.particles.iter().filter(|emitter| emitter.path.contains(&format!("{name}#"))).flat_map(|emitter| emitter.births.iter().flat_map(|births| births.iter()).map(move |birth| emitter.age(birth))).collect() };
		let scene = scene_at(&mut document, 130);
		assert!(ages(&scene, "Once").iter().any(|age| (age - frame(10)).abs() < 1e-3), "{:?}", ages(&scene, "Once"));
		assert!(ages(&scene, "Again").is_empty(), "{:?}", ages(&scene, "Again"));
		let scene = scene_at(&mut document, 150);
		let again = ages(&scene, "Again");
		assert!(!again.is_empty() && again.iter().all(|age| *age <= frame(10) + 1e-3), "{again:?}");
	}

	/// A particle is drawn while its age is under its Lifetime, an age reaching it gone; frozen, a spawning
	/// clock exactly at the Lifetime keeps it (a Roblox client on its exact 60-frames-a-second clock,
	/// fixtures/playback-timing.luau "alive" and "edges": running Rate 60 emitters of 3, 4.002, 6, 2.4, 4.5
	/// and 7.5 frames' Lifetime draw ages 0-2, 0-3, 0-5, 0-2, 0-4 and 0-7; ones emitted and frozen 3 and 6
	/// frames later draw at 2 and 5 frames old, frozen a frame later none)
	#[test]
	fn particles_draw_while_their_age_is_under_their_lifetime() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;
		// (name, Lifetime, how many ages a client draws: 0 to this less 1)
		let lives: [(&str, f32, u32); 6] = [("3", 0.05, 3), ("4", 0.0667, 4), ("6", 0.1, 6), ("2_4", 0.04, 3), ("4_5", 0.075, 5), ("7_5", 0.125, 8)];
		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec { name: "Part".into(), ..PartSpec::default() });
		for (name, life, _) in lives {
			model.child(part, InstanceBuilder::new("ParticleEmitter").with_name(format!("Run{name}")).with_property("Rate", 60.0f32).with_property("Lifetime", NumberRange::new(life, life)));
			model.child(part, InstanceBuilder::new("ParticleEmitter").with_name(format!("Burst{name}")).with_property("Rate", 0.0f32).with_property("Lifetime", NumberRange::new(life, life)));
		}
		let mut document = model.into_document();
		let frame = |index: u32| index as f32 / 60.0;
		let drawn = |document: &mut Document, playback: &Playback, name: &str| -> Vec<u32> {
			let resolved = playback.resolve(document).unwrap();
			let undo = resolved.apply_state(document).unwrap();
			let mut scene = crate::scene::extract::extract(document);
			resolved.apply_history(document, &mut scene);
			undo.restore(document);
			let emitter = scene.particles.iter().find(|emitter| emitter.path.ends_with(&format!(".{name}"))).unwrap();
			let mut ages: Vec<u32> = crate::render::particles::simulate(emitter).iter().map(|particle| (particle.age * 60.0).round() as u32).collect();
			ages.sort_unstable();
			ages
		};
		let running = Playback { time: frame(600), ..Default::default() };
		for (name, life, ages) in lives {
			assert_eq!(drawn(&mut document, &running, &format!("Run{name}")), (0..ages).collect::<Vec<u32>>(), "Rate 60, Lifetime {life}");
		}
		// whole-frame Lifetimes frozen on their last frame and on the one after
		for (name, _, frames) in [lives[0], lives[2]] {
			let target = format!("Fx.Part.Burst{name}");
			for (frozen, ages) in [(frames, vec![frames - 1]), (frames + 1, vec![])] {
				let actions = vec![
					Action { at: frame(120), target: target.clone(), emit: Some(Emit::Count(1)), ..Default::default() },
					Action { at: frame(120 + frozen), target: target.clone(), time_scale: Some(0.0), ..Default::default() },
				];
				let playback = Playback { time: frame(120 + frozen + 10), actions, ..Default::default() };
				assert_eq!(drawn(&mut document, &playback, &format!("Burst{name}")), ages, "{frames} frames' Lifetime frozen {frozen} frames after its emission");
			}
		}
	}

	#[test]
	fn events_wait_for_the_next_frame() {
		let frames = [0.0, 0.016, 0.033, 0.05];
		assert_eq!(quantize(&frames, 0.02), 0.033);
		assert_eq!(quantize(&frames, 0.016), 0.016);
		// a TimeScale set in a frame governs that frame's step, from the frame before
		assert_eq!(quantize_step(&frames, 0.02), 0.016);
		assert_eq!(frame_times(None, 0.05, 0.0).len(), 4);
		assert_eq!(frame_times(None, 0.05, 0.05)[0], -3.0 / 60.0);
	}

	#[test]
	fn a_live_view_mask_taken_on_through_new_turns_is_the_mask_made_anew() {
		let base = Timeline {
			time_scale: vec![(-0.1, 0.5), (0.3, 1.0), (1.2, 0.25), (2.5, 2.0)],
			spawn_scale: vec![(0.35, 0.75), (2.0, 1.5)],
			..Timeline::default()
		};
		let bare = Timeline::default();
		// a view's turns as a live scene scans them: the first from the start of time, then where it changed
		let view: Vec<(f32, f32)> = std::iter::once((f32::NEG_INFINITY, 1.0)).chain((1..40).map(|turn| (2.6 + turn as f32 * 0.137, (turn % 2) as f32))).collect();
		let masked_by = |base: &Timeline, view: &[(f32, f32)], start: f32| {
			Timeline { time_scale: masked(&base.time_scale, view), spawn_scale: masked(&base.spawn_scale, view), ..base.clone() }.with_curves(start)
		};
		for base in [&base, &bare] {
			for start in [0.0f32, -0.05, -1.5] {
				for split in [1, 2, 7, 39] {
					let mut timeline = masked_by(base, &view[..split], start);
					let mut at = split;
					// taken on a few turns at a time, as frames come
					for step in [1, 3, 5, 40] {
						let to = (at + step).min(view.len());
						if at == to {
							break;
						}
						assert!(timeline.masked_extends(base, &view[at..to], start));
						timeline.extend_masked(base, &view[at..to]);
						at = to;
						assert_eq!(format!("{timeline:?}"), format!("{:?}", masked_by(base, &view[..at], start)), "start {start}, split {split}, at {at}");
					}
				}
			}
		}
		// turns not after every time it holds are masked anew
		let timeline = masked_by(&base, &view[..1], 0.0);
		assert!(!timeline.masked_extends(&base, &[(2.0, 0.0)], 0.0));
		assert!(!timeline.masked_extends(&base, &[(3.0, 0.0), (3.0, 1.0)], 0.0));
		assert!(!timeline.masked_extends(&base, &[(3.0, 0.0)], -0.05));
		assert!(!timeline.masked_extends(&base, &[], 0.0));
	}

	#[test]
	fn fast_curve_channel_and_incremental_scans_match_fresh_resolution() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{CFrame, Matrix3, NumberRange, Vector3};

		// 1) ScaleCurve::at is bit-for-bit identical to Timeline::integral across prewarm, knots, and duplicates.
		let scales = vec![(-1.0, 0.5), (0.0, 1.0), (0.5, 0.25), (0.5, 2.0), (1.25, 0.0), (2.0, 1.5), (3.5, 0.75)];
		for start in [0.0f32, -0.5, -1.5] {
			let curve = ScaleCurve::from_scales(&scales, start);
			for step in -40..=260 {
				let t = step as f32 * 0.02;
				assert_eq!(curve.at(t).to_bits(), Timeline::integral(&scales, start, t).to_bits(), "start={start} t={t}");
			}
		}

		// 2) Pre-resolved keyframe and event channels match naive tween_at and fresh resolution.
		let tween = Tween {
			target: "Fx.Part".into(),
			property: "Transparency".into(),
			keys: vec![
				TweenKey { at: 1.0, value: serde_json::json!(0.8), easing: Some("Quad".into()), direction: Some("Out".into()) },
				TweenKey { at: 0.0, value: serde_json::json!(0.0), easing: None, direction: None },
				TweenKey { at: 0.4, value: serde_json::json!(0.3), easing: Some("Linear".into()), direction: None },
			],
			..Default::default()
		};
		let mut key_channel = Channel { referent: Ref::none(), property: "Transparency", alias: None, initial: Some(serde_json::json!(0.0)), events: Vec::new(), keyframes: Some(std::sync::Arc::new(tween.clone())), sorted_keyframes: Vec::new(), states: Vec::new(), done: 0, tweens: false };
		key_channel.finalize(&[]);
		for step in -2..=24 {
			let t = step as f32 * 0.05;
			assert_eq!(key_channel.at(t), tween_at(&tween, t, Some(&serde_json::json!(0.0))), "keyframe channel at t={t}");
		}

		// 3) Incremental RateScan (including disabled-span skipping), TrailScan, BeamScan, and watched_timeline
		//    stepped across sparse moments match fresh single-moment resolution on every birth, trail point, and beam offset.
		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec { name: "Mover".into(), size: Vec3::splat(2.0), ..PartSpec::default() });
		let a0 = model.child(part, InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", CFrame::new(Vector3::new(0.0, 0.5, 0.0), Matrix3::identity())));
		let a1 = model.child(part, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", CFrame::new(Vector3::new(0.0, -0.5, 0.0), Matrix3::identity())));
		model.child(part, InstanceBuilder::new("ParticleEmitter").with_name("Stream").with_property("Enabled", false).with_property("Rate", 30.0f32).with_property("Lifetime", NumberRange::new(0.8, 0.8)));
		model.child(part, InstanceBuilder::new("ParticleEmitter").with_name("Idle").with_property("Enabled", false).with_property("Rate", 40.0f32).with_property("Lifetime", NumberRange::new(1.0, 1.0)));
		model.child(part, InstanceBuilder::new("Trail").with_name("Ribbon").with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("Enabled", true).with_property("Lifetime", 0.6f32).with_property("MinLength", 0.1f32));
		model.child(part, InstanceBuilder::new("Beam").with_name("Arc").with_property("Attachment0", Variant::Ref(a0)).with_property("Attachment1", Variant::Ref(a1)).with_property("Enabled", true).with_property("TextureSpeed", 1.5f32));
		let mut doc_inc = model.into_document();
		let mut doc_fresh = doc_inc.copy();

		let keys: Vec<MotionKey> = (0..=240).map(|i| {
			let t = i as f32 / 60.0;
			MotionKey { at: t, cframe: vec![(t * 2.0).sin() * 6.0, 2.0, (t * 1.5).cos() * 4.0], ..Default::default() }
		}).collect();
		let playback = Playback {
			actions: vec![
				Action { at: 0.5, target: "Fx.Mover.Stream".into(), enabled: Some(true), ..Default::default() },
				Action { at: 1.5, target: "Fx.Mover.Stream".into(), enabled: Some(false), ..Default::default() },
				Action { at: 2.8, target: "Fx.Mover.Stream".into(), enabled: Some(true), ..Default::default() },
				Action { at: 1.0, target: "Fx.Mover.Stream".into(), time_scale: Some(0.5), ..Default::default() },
				Action { at: 2.0, target: "Fx.Mover.Stream".into(), time_scale: Some(1.0), ..Default::default() },
				Action { at: 1.2, target: "Fx.Mover.Arc".into(), enabled: Some(false), ..Default::default() },
				Action { at: 2.1, target: "Fx.Mover.Arc".into(), enabled: Some(true), ..Default::default() },
				Action { at: 2.2, target: "Fx.Mover.Arc".into(), set: [("TextureSpeed".into(), serde_json::json!(2.75))].into_iter().collect(), ..Default::default() },
				Action { at: 1.8, target: "Fx.Mover.Ribbon".into(), clear: true, ..Default::default() },
			],
			motion: vec![Motion { target: "Fx.Mover".into(), keys, ..Default::default() }],
			viewer: vec![
				ViewerKey { at: 0.0, cframe: [0.0, 4.0, 25.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], fov: 60.0, aspect: 16.0 / 9.0 },
				ViewerKey { at: 1.0, cframe: [0.0, 4.0, 25.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0], fov: 60.0, aspect: 16.0 / 9.0 },
				ViewerKey { at: 2.0, cframe: [0.0, 4.0, 25.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], fov: 60.0, aspect: 16.0 / 9.0 },
			],
			..Default::default()
		};

		let mut resolved = playback.resolve_at(&doc_inc, 0.0).unwrap();
		let mut total_substeps = 0u64;
		for &t in &[0.0f32, 0.4, 1.0, 1.65, 2.5, 3.3, 3.95] {
			assert!(resolved.at(t));
			let undo_inc = resolved.apply_state(&mut doc_inc).unwrap();
			let mut scene_inc = crate::scene::extract::extract(&doc_inc);
			let hstats = resolved.apply_history_timed(&doc_inc, &mut scene_inc);
			total_substeps += hstats.particle_substeps;
			undo_inc.restore(&mut doc_inc);

			let fresh = playback.resolve_at(&doc_fresh, t).unwrap();
			let undo_fresh = fresh.apply_state(&mut doc_fresh).unwrap();
			let mut scene_fresh = crate::scene::extract::extract(&doc_fresh);
			fresh.apply_history(&doc_fresh, &mut scene_fresh);
			undo_fresh.restore(&mut doc_fresh);

			assert_eq!(scene_inc.particles.len(), scene_fresh.particles.len(), "t={t}");
			for (a, b) in scene_inc.particles.iter().zip(&scene_fresh.particles) {
				assert_eq!(a.births, b.births, "emitter {} births mismatch at t={t}", a.path);
			}
			assert_eq!(scene_inc.beams.len(), scene_fresh.beams.len());
			for (a, b) in scene_inc.beams.iter().zip(&scene_fresh.beams) {
				assert_eq!(a.texture_offset.to_bits(), b.texture_offset.to_bits(), "beam {} offset mismatch at t={t}", a.path);
			}
			assert_eq!(scene_inc.trails.len(), scene_fresh.trails.len());
			for (a, b) in scene_inc.trails.iter().zip(&scene_fresh.trails) {
				assert_eq!(a.points.len(), b.points.len(), "trail {} point count mismatch at t={t}", a.path);
				assert_eq!(a.dropped_length.to_bits(), b.dropped_length.to_bits(), "trail dropped_length mismatch at t={t}");
				for (pa, pb) in a.points.iter().zip(&b.points) {
					assert_eq!(pa.time.to_bits(), pb.time.to_bits());
					assert_eq!(pa.starts_strip, pb.starts_strip);
					assert_eq!(pa.position0.to_array().map(f32::to_bits), pb.position0.to_array().map(f32::to_bits), "trail point0 mismatch at t={t}: {pa:?} vs {pb:?}");
					assert_eq!(pa.position1.to_array().map(f32::to_bits), pb.position1.to_array().map(f32::to_bits), "trail point1 mismatch at t={t}: {pa:?} vs {pb:?}");
				}
			}
		}
		// Idle emitter is never enabled -> 0 substeps; Stream skips [0, 0.5) and [1.5, 2.8) -> well below 2 * 240.
		assert!(total_substeps > 0 && total_substeps < 200, "disabled spans must be fast-skipped (got {total_substeps} substeps)");
	}

	#[test]
	fn pretty_and_compact_playback_json_parse_identically() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;

		let sample = serde_json::json!({
			"time": 0.6,
			"prewarm": 0.25,
			"frames": [0.0, 0.0166667, 0.0333333, 0.25, 0.5, 0.75, 1.0],
			"actions": [
				{ "at": 0.1, "target": "Fx.Part.Emitter", "enabled": true, "timeScale": 0.75 },
				{ "at": 0.25, "target": "Fx.Part.Emitter", "emit": 4 },
				{ "at": 0.4, "target": "Fx.Part", "set": { "Transparency": 0.25 } }
			],
			"motion": [
				{
					"target": "Fx.Part",
					"keys": [
						{ "at": 0.0, "cframe": [0.0, 1.0, 0.0] },
						{ "at": 1.0, "cframe": [4.0, 2.0, -3.0] }
					]
				}
			],
			"tweens": [
				{
					"at": 0.0,
					"duration": 1.0,
					"target": "Fx.Part",
					"property": "Size",
					"to": [3.0, 3.0, 3.0],
					"easing": "Quad",
					"direction": "Out"
				}
			],
			"viewer": [
				{ "at": 0.0, "cframe": [0.0, 4.0, 20.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "fov": 60.0, "aspect": 1.777778 }
			]
		});

		let dir = std::env::temp_dir().join(format!("r-object-playback-compact-pretty-{}", std::process::id()));
		let _ = std::fs::remove_dir_all(&dir);
		std::fs::create_dir_all(&dir).unwrap();
		let pretty_path = dir.join("pretty.json");
		let compact_path = dir.join("compact.json");
		let pretty_text = serde_json::to_string_pretty(&sample).unwrap();
		let compact_text = serde_json::to_string(&sample).unwrap();
		assert!(compact_text.len() < pretty_text.len(), "compact JSON must be smaller than pretty JSON");
		std::fs::write(&pretty_path, &pretty_text).unwrap();
		std::fs::write(&compact_path, &compact_text).unwrap();

		let pretty = Playback::load_file(&pretty_path).unwrap();
		let compact = Playback::load_file(&compact_path).unwrap();
		assert_eq!(serde_json::to_value(&pretty).unwrap(), serde_json::to_value(&compact).unwrap());

		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec { name: "Part".into(), size: Vec3::splat(2.0), ..PartSpec::default() });
		model.child(part, InstanceBuilder::new("ParticleEmitter").with_name("Emitter").with_property("Enabled", false).with_property("Rate", 20.0f32).with_property("Lifetime", NumberRange::new(1.0, 1.0)));
		let mut doc_pretty = model.into_document();
		let mut doc_compact = doc_pretty.copy();

		let r_pretty = pretty.resolve(&doc_pretty).unwrap();
		let u_pretty = r_pretty.apply_state(&mut doc_pretty).unwrap();
		let mut s_pretty = crate::scene::extract::extract(&doc_pretty);
		r_pretty.apply_history(&doc_pretty, &mut s_pretty);
		u_pretty.restore(&mut doc_pretty);

		let r_compact = compact.resolve(&doc_compact).unwrap();
		let u_compact = r_compact.apply_state(&mut doc_compact).unwrap();
		let mut s_compact = crate::scene::extract::extract(&doc_compact);
		r_compact.apply_history(&doc_compact, &mut s_compact);
		u_compact.restore(&mut doc_compact);

		assert_eq!(s_pretty, s_compact);
		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A texture draws from its first pack for `texture_streaming` seconds after any emitter first sends it
	/// out (Emit or a switch on with a Rate), and from its whole chain after; every emitter sharing it
	/// alike, and nothing without the setting.
	#[test]
	fn texture_streaming_marks_textures_first_sent_out_within_the_window() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::{ContentId, NumberRange};

		let mut model = ModelBuilder::new("Fx");
		let part = model.part(&PartSpec { name: "Part".into(), size: Vec3::splat(2.0), ..PartSpec::default() });
		let emitter = |name: &str, texture: &str, rate: f32| {
			InstanceBuilder::new("ParticleEmitter").with_name(name).with_property("Enabled", false).with_property("Rate", rate).with_property("Lifetime", NumberRange::new(2.0, 2.0)).with_property("Texture", ContentId::from(texture))
		};
		// the old sheet left at 0 (Old) and again at 1 from another emitter (Again); the new one at 1 (Burst);
		// a third switched on at 1 with a Rate (Stream); a fourth never sent out (Idle); one switched on
		// without a Rate sends nothing (NoRate) and leaves its texture as Idle's
		model.child(part, emitter("Old", "rbxassetid://11", 0.0));
		model.child(part, emitter("Again", "rbxassetid://11", 0.0));
		model.child(part, emitter("Burst", "rbxassetid://12", 0.0));
		model.child(part, emitter("Stream", "rbxassetid://13", 30.0));
		model.child(part, emitter("Idle", "rbxassetid://14", 0.0));
		model.child(part, emitter("NoRate", "rbxassetid://14", 0.0));
		let actions = vec![
			Action { at: 0.0, target: "Fx.Part.Old".into(), emit: Some(Emit::Count(1)), ..Default::default() },
			Action { at: 1.0, target: "Fx.Part.Again".into(), emit: Some(Emit::Count(1)), ..Default::default() },
			Action { at: 1.0, target: "Fx.Part.Burst".into(), emit: Some(Emit::Count(1)), ..Default::default() },
			Action { at: 1.0, target: "Fx.Part.Stream".into(), enabled: Some(true), ..Default::default() },
			Action { at: 0.5, target: "Fx.Part.NoRate".into(), enabled: Some(true), ..Default::default() },
		];
		let base = model.into_document();
		let streamed_at = |time: f32, window: f32| -> Vec<(String, bool)> {
			let mut document = base.copy();
			let playback = Playback { time, actions: actions.clone(), texture_streaming: window, ..Default::default() };
			let resolved = playback.resolve(&document).unwrap();
			let undo = resolved.apply_state(&mut document).unwrap();
			let mut scene = crate::scene::extract::extract(&document);
			resolved.apply_history(&document, &mut scene);
			undo.restore(&mut document);
			let mut out: Vec<(String, bool)> = scene.particles.iter().map(|emitter| (emitter.path.rsplit('.').next().unwrap().to_string(), emitter.first_pack)).collect();
			out.sort();
			out
		};
		let marked = |time: f32, window: f32| -> Vec<String> { streamed_at(time, window).into_iter().filter(|(_, first)| *first).map(|(name, _)| name).collect() };
		assert_eq!(marked(1.1, 0.3), vec!["Burst".to_string(), "Stream".to_string()], "the sheet sent out at 0 is whole for every emitter of it");
		assert_eq!(marked(0.1, 0.3), vec!["Again".to_string(), "Old".to_string()], "nothing else has left yet");
		assert!(marked(1.31, 0.3).is_empty(), "past the window every texture is whole");
		assert!(marked(1.1, 0.0).is_empty(), "no setting: whole chains");
	}

	/// `frame_times` sorts unsorted user-provided `Playback::frames` and drops non-finite values so
	/// downstream binary searches (`quantize`, `partition_point`) never see unsorted timestamps.
	#[test]
	fn frame_times_sorts_and_filters_non_finite_recorded_frames() {
		let unsorted = vec![0.5f32, f32::NAN, 0.1, f32::INFINITY, 0.0, f32::NEG_INFINITY, 0.25, 2.0];
		let grid = frame_times(Some(&unsorted), 1.0, 0.0);
		assert_eq!(grid, vec![0.0, 0.1, 0.25, 0.5]);
		assert!(grid.windows(2).all(|w| w[0] <= w[1]));

		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::NumberRange;

		let mut model = ModelBuilder::new("UnsortedFrames");
		let part = model.part(&PartSpec { name: "Part".into(), size: Vec3::splat(2.0), ..Default::default() });
		model.child(part, InstanceBuilder::new("ParticleEmitter").with_name("E").with_property("Enabled", false).with_property("Rate", 30.0f32).with_property("Lifetime", NumberRange::new(1.0, 1.0)));
		let mut doc_a = model.into_document();
		let mut doc_b = doc_a.copy();
		let action = Action { at: 0.12, target: "UnsortedFrames.Part.E".into(), enabled: Some(true), ..Default::default() };
		let pb_unsorted = Playback { time: 0.4, frames: Some(vec![0.5, f32::NAN, 0.25, 0.0, 0.1, f32::INFINITY]), actions: vec![action.clone()], ..Default::default() };
		let pb_sorted = Playback { time: 0.4, frames: Some(vec![0.0, 0.1, 0.25, 0.5]), actions: vec![action], ..Default::default() };

		let ra = pb_unsorted.resolve(&doc_a).unwrap();
		let ua = ra.apply_state(&mut doc_a).unwrap();
		let mut sa = crate::scene::extract::extract(&doc_a);
		ra.apply_history(&doc_a, &mut sa);
		ua.restore(&mut doc_a);

		let rb = pb_sorted.resolve(&doc_b).unwrap();
		let ub = rb.apply_state(&mut doc_b).unwrap();
		let mut sb = crate::scene::extract::extract(&doc_b);
		rb.apply_history(&doc_b, &mut sb);
		ub.restore(&mut doc_b);

		assert_eq!(sa, sb);
	}

	/// Moving trails near `MinLength` must render byte-identical PNGs whether the target moment is
	/// stepped densely (60 fps), sparsely (4 fps), alone, or inside a full `video::run_with` clip.
	#[test]
	fn moving_trail_renders_identical_png_bytes_dense_sparse_alone_and_in_clip() {
		use crate::render::camera::CameraSpec;
		use crate::render::{Background, Renderer, ViewRequest};
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Variant;

		let dir = std::env::temp_dir().join(format!("r-object-trail-exact-{}", std::process::id()));
		let _ = std::fs::remove_dir_all(&dir);
		std::fs::create_dir_all(&dir).unwrap();

		let mut model = ModelBuilder::new("TrailExact");
		let mover = model.part(&PartSpec { name: "Mover".into(), size: Vec3::splat(0.5), ..Default::default() });
		let a0 = model.child(mover, InstanceBuilder::new("Attachment").with_name("A0").with_property("CFrame", Variant::CFrame(cframe(Affine3A::from_translation(Vec3::new(0.0, -1.0, 0.0))))));
		let a1 = model.child(mover, InstanceBuilder::new("Attachment").with_name("A1").with_property("CFrame", Variant::CFrame(cframe(Affine3A::from_translation(Vec3::new(0.0, 1.0, 0.0))))));
		// MinLength = 0.5 with a speed of 30 studs/s -> ~0.5000 studs per 60 Hz frame, maximizing
		// sensitivity to any ULP drift from reusing an earlier moment's `pose(T1)^-1 * cframe0(T1)`.
		model.child(
			mover,
			InstanceBuilder::new("Trail")
				.with_name("Ribbon")
				.with_property("Attachment0", Variant::Ref(a0))
				.with_property("Attachment1", Variant::Ref(a1))
				.with_property("Enabled", true)
				.with_property("Lifetime", 0.6f32)
				.with_property("MinLength", 0.5f32),
		);
		let rbxm = dir.join("trail.rbxm");
		std::fs::write(&rbxm, model.to_rbxm().unwrap()).unwrap();
		let doc_base = model.into_document();

		// Motion with translation + rotation across 60 Hz steps hovering right at MinLength = 0.5.
		let mut keys = Vec::new();
		for step in 0..=60 {
			let t = step as f32 / 60.0;
			let angle = t * 2.3;
			let rot = glam::Quat::from_euler(glam::EulerRot::YXZ, angle, angle * 0.4, angle * 0.2);
			let cf = Affine3A::from_rotation_translation(rot, Vec3::new(-10.0 + 30.0 * t, (t * 4.0).sin() * 0.5, (t * 3.0).cos() * 0.5));
			let m = cf.matrix3;
			let tr = cf.translation;
			keys.push(MotionKey {
				at: t,
				cframe: vec![tr.x, tr.y, tr.z, m.x_axis.x, m.y_axis.x, m.z_axis.x, m.x_axis.y, m.y_axis.y, m.z_axis.y, m.x_axis.z, m.y_axis.z, m.z_axis.z],
				easing: None,
				direction: None,
			});
		}
		let playback = Playback {
			motion: vec![Motion { target: "TrailExact.Mover".into(), keys, ..Default::default() }],
			..Default::default()
		};

		let target_t = 0.75f32;
		let gpu = crate::render::test_gpu();
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, ..r_object_assets::AssetConfig::new(&dir) });
		let renderer = Renderer::new(gpu, assets).expect("a renderer");
		let view = ViewRequest {
			width: 96,
			height: 64,
			msaa: 1,
			bloom: false,
			background: Background::Color([0.05, 0.05, 0.08]),
			camera: CameraSpec::LookAt { eye: [4.0, 2.0, 18.0], target: [4.0, 0.0, 0.0], fov: 50.0 },
			..Default::default()
		};

		let encode_scene_png = |scene: &Scene, name: &str| -> Vec<u8> {
			let (images, _) = renderer.render(scene, std::slice::from_ref(&view)).unwrap();
			let file = dir.join(format!("{name}.png"));
			crate::output::write_png(&file, images[0].width, images[0].height, &images[0].rgba, true).unwrap();
			std::fs::read(&file).unwrap()
		};

		// 1. Alone (fresh resolve at t = 0.75)
		let mut doc_alone = doc_base.copy();
		let r_alone = playback.resolve_at(&doc_alone, target_t).unwrap();
		let u_alone = r_alone.apply_state(&mut doc_alone).unwrap();
		let mut s_alone = crate::scene::extract::extract(&doc_alone);
		r_alone.apply_history(&doc_alone, &mut s_alone);
		u_alone.restore(&mut doc_alone);
		assert!(s_alone.trails[0].points.len() >= 5, "trail should have multiple active points");
		let png_alone = encode_scene_png(&s_alone, "alone");

		// 2. Dense 60 fps sequential stepping via `at()` — must hit the TrailScan cache on every
		//    subsequent frame (1 full scan from 0 on frame 0, O(N) total grid frames scanned, not O(N^2)).
		let mut doc_dense = doc_base.copy();
		let mut r_dense = playback.resolve_at(&doc_dense, 0.0).unwrap();
		let mut s_dense = Scene::default();
		for frame in 0..=45 {
			let t = frame as f32 / 60.0;
			assert!(r_dense.at(t));
			let u = r_dense.apply_state(&mut doc_dense).unwrap();
			let mut s = crate::scene::extract::extract(&doc_dense);
			r_dense.apply_history(&doc_dense, &mut s);
			u.restore(&mut doc_dense);
			if frame == 45 {
				s_dense = s;
			}
		}
		let full_scans = r_dense.trail_full_scans.load(std::sync::atomic::Ordering::Relaxed);
		let frames_scanned = r_dense.trail_frames_scanned.load(std::sync::atomic::Ordering::Relaxed);
		assert_eq!(full_scans, 1, "moving trail at 60 fps must hit TrailScan cache on every frame after frame 0 (saw {full_scans} full rescans)");
		assert_eq!(frames_scanned, 46, "moving trail over 46 60-Hz frames must scan each grid frame once (O(N), not O(N^2)); scanned {frames_scanned}");
		assert_eq!(s_dense.trails[0].points.len(), s_alone.trails[0].points.len());
		let png_dense = encode_scene_png(&s_dense, "dense");

		// 3. Sparse 4 fps sequential stepping via `at()`
		let mut doc_sparse = doc_base.copy();
		let mut r_sparse = playback.resolve_at(&doc_sparse, 0.0).unwrap();
		let mut s_sparse = Scene::default();
		for &t in &[0.0f32, 0.25, 0.5, target_t] {
			assert!(r_sparse.at(t));
			let u = r_sparse.apply_state(&mut doc_sparse).unwrap();
			let mut s = crate::scene::extract::extract(&doc_sparse);
			r_sparse.apply_history(&doc_sparse, &mut s);
			u.restore(&mut doc_sparse);
			s_sparse = s;
		}
		let png_sparse = encode_scene_png(&s_sparse, "sparse");

		// 4. Full `video::run_with` clip at 20 fps (frame 15 is t = 0.75)
		let scenes = crate::job::SceneCache::default();
		let clip_out = dir.join("clip");
		let clip_job = crate::video::VideoJob {
			input: rbxm.display().to_string(),
			select: None,
			out: Some(clip_out.clone()),
			view: view.clone(),
			name: "front".into(),
			playback: Some(playback.clone()),
			playback_file: None,
			playback_overlay: None,
			start: 0.0,
			duration: 0.8,
			fps: 20.0,
			speed: 1.0,
			times: None,
			orbit: 0.0,
			format: crate::video::VideoFormat::Png,
			sheet: 0,
			materials_from: None,
			lighting_from: None,
			map: None,
			frame: None,
			focus: None,
			ffmpeg: None,
			camera_track: None,
			keep_default_camera: false,
			sheet_first: false,
			copies: Vec::new(),
			relative_to: None,
			nvenc: None,
		};
		crate::video::run_with(&renderer, &scenes, &clip_job, None, None).unwrap();
		let png_clip = std::fs::read(clip_out.join("frames").join("0015.png")).unwrap();

		assert_eq!(png_dense, png_alone, "dense 60 fps trail PNG must match alone byte-for-byte");
		assert_eq!(png_sparse, png_alone, "sparse 4 fps trail PNG must match alone byte-for-byte");
		assert_eq!(png_clip, png_alone, "full video clip trail PNG must match alone byte-for-byte");

		let _ = std::fs::remove_dir_all(&dir);
	}

	/// A trail's kept history lets go of the points that expired, and its frames stay the ones a moment
	/// resolved alone has: the same points and the same dropped length, bit for bit, with MinLength and
	/// without, while Lifetime shrinks, and once it grows past the one the history was cut for (the
	/// history is then made again from the first frame).
	#[test]
	fn a_trail_s_history_keeps_no_expired_points() {
		use crate::scene::build::{ModelBuilder, PartSpec, cframe};
		use rbx_dom_weak::InstanceBuilder;
		use rbx_dom_weak::types::Variant;

		for min_length in [0.0f32, 0.1] {
			let mut model = ModelBuilder::new("TrailHistory");
			let mover = model.part(&PartSpec { name: "Mover".into(), size: Vec3::splat(0.5), ..Default::default() });
			let attachment = |model: &mut ModelBuilder, name: &str, y: f32| model.child(mover, InstanceBuilder::new("Attachment").with_name(name).with_property("CFrame", Variant::CFrame(cframe(Affine3A::from_translation(Vec3::new(0.0, y, 0.0))))));
			let (a0, a1) = (attachment(&mut model, "A0", -1.0), attachment(&mut model, "A1", 1.0));
			let trail = model.child(
				mover,
				InstanceBuilder::new("Trail")
					.with_name("Ribbon")
					.with_property("Attachment0", Variant::Ref(a0))
					.with_property("Attachment1", Variant::Ref(a1))
					.with_property("Enabled", true)
					.with_property("Lifetime", 0.2f32)
					.with_property("MinLength", min_length),
			);
			let doc_base = model.into_document();
			// two seconds along a wavy line, 20 studs a second: a point a frame
			let keys = (0..=120)
				.map(|step| {
					let t = step as f32 / 60.0;
					MotionKey { at: t, cframe: vec![-20.0 + 20.0 * t, (t * 4.0).sin(), (t * 3.0).cos(), 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], easing: None, direction: None }
				})
				.collect();
			let playback = Playback { motion: vec![Motion { target: "TrailHistory.Mover".into(), keys, ..Default::default() }], ..Default::default() };
			let with_lifetime = |document: &mut Document, lifetime: f32| {
				document.dom.get_by_ref_mut(trail).unwrap().properties.insert(rbx_dom_weak::ustr("Lifetime"), Variant::Float32(lifetime));
			};
			// the trail at a moment resolved alone
			let alone = |time: f32, lifetime: f32| {
				let mut document = doc_base.copy();
				with_lifetime(&mut document, lifetime);
				let resolved = playback.resolve_at(&document, time).unwrap();
				let undo = resolved.apply_state(&mut document).unwrap();
				let mut scene = crate::scene::extract::extract(&document);
				resolved.apply_history(&document, &mut scene);
				undo.restore(&mut document);
				scene.trails.remove(0)
			};
			let mut document = doc_base.copy();
			let mut resolved = playback.resolve_at(&document, 0.0).unwrap();
			let (mut most_kept, mut most_live, mut made) = (0, 0, 0);
			for frame in 0..=120 {
				let time = frame as f32 / 60.0;
				// Lifetime shrinks, then grows past what the history was cut for
				let lifetime = match frame {
					0..=59 => 0.2,
					60..=89 => 0.1,
					_ => 0.5,
				};
				with_lifetime(&mut document, lifetime);
				assert!(resolved.at(time));
				let undo = resolved.apply_state(&mut document).unwrap();
				let mut scene = crate::scene::extract::extract(&document);
				resolved.apply_history(&document, &mut scene);
				undo.restore(&mut document);
				let (stepped, alone) = (&scene.trails[0], alone(time, lifetime));
				assert_eq!(stepped.points, alone.points, "the trail's points at {time} (Lifetime {lifetime}, MinLength {min_length})");
				assert_eq!(stepped.dropped_length.to_bits(), alone.dropped_length.to_bits(), "the trail's dropped length at {time}: {} and {} alone", stepped.dropped_length, alone.dropped_length);
				let kept = resolved.trails.lock().get(&trail).map_or(0, |scan| scan.points.len());
				assert!(kept <= stepped.points.len() + 1, "{kept} points kept at {time} for a trail of {}", stepped.points.len());
				(most_kept, most_live) = (most_kept.max(kept), most_live.max(stepped.points.len()));
				made = made.max(frame + 1);
			}
			assert!(most_live >= 20 && most_kept <= most_live + 1 && most_kept < made / 2, "MinLength {min_length}: {most_kept} points kept at most, {most_live} drawn at most, {made} frames");
			assert!(resolved.trails.lock().get(&trail).is_some_and(|scan| scan.dropped > 0.0 && scan.cut_for == 0.5), "the history was cut for the Lifetime it ended with");
			assert_eq!(resolved.trail_full_scans.load(std::sync::atomic::Ordering::Relaxed), 2, "the history is made once, and once more when Lifetime grew past the one it was cut for");
		}
	}

	/// Legacy `Fire` expands into two `ParticleEmitter` systems (flame + secondary wisps) sharing one
	/// `Ref` with distinct seeds and reach radii. Near the viewer frustum edge, per-system viewer
	/// masking keyed by `(referent, emitter.seed)` must produce identical births regardless of
	/// emitter evaluation order or parallel execution.
	#[test]
	fn legacy_fire_viewer_mask_is_deterministic_near_frustum_edge() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;
		use rayon::prelude::*;

		let mut model = ModelBuilder::new("LegacyEdge");
		let part = model.part(&PartSpec { name: "Torch".into(), size: Vec3::splat(1.0), ..Default::default() });
		model.child(
			part,
			InstanceBuilder::new("Fire")
				.with_name("Flame")
				.with_property("Enabled", true)
				.with_property("Size", 10.0f32)
				.with_property("Heat", 20.0f32),
		);
		let doc = model.into_document();
		let base_scene = crate::scene::extract::extract(&doc);
		assert!(base_scene.particles.len() >= 2, "Fire must expand into flame + secondary systems");
		let reaches: Vec<(u64, f32)> = base_scene
			.particles
			.iter()
			.map(|e| {
				let (a, b, c) = reach_terms(e);
				(e.seed, e.size.length() * 0.5 + a + b + c)
			})
			.collect();
		let r_min = reaches.iter().map(|&(_, r)| r).fold(f32::INFINITY, f32::min);
		let r_max = reaches.iter().map(|&(_, r)| r).fold(0.0f32, f32::max);
		assert!(r_max > r_min + 0.5, "Fire sub-systems must have distinct reach radii: {reaches:?}");
		// Position viewer strictly outside the smaller-reach system's frustum boundary and strictly
		// inside the larger-reach system's frustum boundary, accounting for the side plane's normal
		// factor `sqrt(1 + half_width^2)` used by `ViewerKey::sees`.
		let mid_r = (r_min + r_max) * 0.5;
		let z = 10.0f32;
		let aspect = 16.0 / 9.0;
		let half_width = (35.0f32.to_radians()).tan() * aspect;
		let cam_x = half_width * z + mid_r * (1.0 + half_width * half_width).sqrt();
		let viewer_key = ViewerKey {
			at: 0.0,
			cframe: [cam_x, 0.0, z, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
			fov: 70.0,
			aspect,
		};
		assert!(!viewer_key.sees(Vec3::ZERO, r_min), "smaller-reach Fire system (r={r_min}) must be outside frustum");
		assert!(viewer_key.sees(Vec3::ZERO, r_max), "larger-reach Fire system (r={r_max}) must overlap frustum");
		let playback = Playback {
			time: 0.8,
			viewer: vec![viewer_key],
			..Default::default()
		};

		// Forward order vs reversed emitter order on separate fresh resolutions must yield the
		// exact same births per emitter seed, AND the two systems' masks must actually differ
		// (the smaller-reach system is culled to 0 births while the larger-reach system emits).
		let eval = |reverse: bool| -> Vec<(u64, Option<super::Births>)> {
			let resolved = playback.resolve(&doc).unwrap();
			let mut scene = crate::scene::extract::extract(&doc);
			if reverse {
				scene.particles.reverse();
			}
			resolved.apply_history(&doc, &mut scene);
			let mut out: Vec<(u64, Option<super::Births>)> = scene.particles.into_iter().map(|e| (e.seed, e.births)).collect();
			out.sort_by_key(|(seed, _)| *seed);
			out
		};
		let forward = eval(false);
		let reversed = eval(true);
		assert_eq!(forward, reversed, "legacy Fire viewer mask must not depend on which sub-system evaluates first");
		let counts: Vec<usize> = forward.iter().map(|(_, b)| b.as_ref().map_or(0, |births| births.len())).collect();
		assert!(counts.contains(&0) && counts.iter().any(|&n| n > 0), "Fire sub-systems must have different frustum masks (one culled, one emitting), got birth counts {counts:?}");

		// Parallel evaluation on a shared Resolved across many runs must also match bit-for-bit.
		let resolved = playback.resolve(&doc).unwrap();
		let parallel: Vec<Vec<(u64, Option<super::Births>)>> = (0..16)
			.into_par_iter()
			.map(|i| {
				let mut scene = base_scene.clone();
				if i % 2 == 1 {
					scene.particles.reverse();
				}
				resolved.apply_history(&doc, &mut scene);
				let mut out: Vec<(u64, Option<super::Births>)> = scene.particles.into_iter().map(|e| (e.seed, e.births)).collect();
				out.sort_by_key(|(seed, _)| *seed);
				out
			})
			.collect();
		for run in &parallel {
			assert_eq!(run, &forward, "parallel legacy Fire viewer mask must match serial deterministically");
		}
	}

	/// A legacy effect's systems keep their own frame on the mount in a playback: Sparkles' stars leave
	/// across the effect's up axis (their system is turned for it), as they do without one, not along
	/// the part's X axis' circle (up and down).
	#[test]
	fn a_legacy_systems_frame_keeps_its_turn_in_a_playback() {
		use crate::scene::build::{ModelBuilder, PartSpec};
		use rbx_dom_weak::InstanceBuilder;

		let mut model = ModelBuilder::new("LegacyFrame");
		let part = model.part(&PartSpec { name: "Holder".into(), size: Vec3::splat(0.2), ..Default::default() });
		model.child(part, InstanceBuilder::new("Sparkles").with_name("Sparkles").with_property("Enabled", true));
		let doc = model.into_document();
		let playback = Playback { time: 1.0, ..Default::default() };
		let resolved = playback.resolve(&doc).unwrap();
		let mut scene = crate::scene::extract::extract(&doc);
		resolved.apply_history(&doc, &mut scene);
		let stars = scene.particles.iter().find(|emitter| emitter.path.ends_with("#stars")).expect("Sparkles' stars");
		let particles: Vec<_> = crate::render::particles::simulate(stars).into_iter().filter(|particle| particle.age > 0.15 && particle.age < 0.4).collect();
		assert!(particles.len() > 4, "{} young stars", particles.len());
		let spread = |axis: fn(Vec3) -> f32| {
			let values: Vec<f32> = particles.iter().map(|particle| axis(particle.position)).collect();
			let mean = values.iter().sum::<f32>() / values.len() as f32;
			(values.iter().map(|value| (value - mean).powi(2)).sum::<f32>() / values.len() as f32).sqrt()
		};
		let (across, up) = (spread(|p| p.x).max(spread(|p| p.z)), spread(|p| p.y));
		assert!(across > 2.0 * up, "stars spread {across} across the up axis and {up} along it");
	}

	/// Bulk reverse-order detaching and forward-order restoration in `Undo::reparent` / `Undo::restore`
	/// must preserve exact original parents and sibling order across mixed detaches and reparents.
	#[test]
	fn undo_reparent_restores_exact_child_order() {
		use crate::scene::build::ModelBuilder;
		use rbx_dom_weak::InstanceBuilder;

		let model = ModelBuilder::new("UndoOrder");
		let mut doc = model.into_document();
		let root = doc.dom.root_ref();
		let parent_a = doc.dom.insert(root, InstanceBuilder::new("Folder").with_name("A"));
		let parent_b = doc.dom.insert(root, InstanceBuilder::new("Folder").with_name("B"));
		let children_a: Vec<Ref> = (0..16).map(|i| doc.dom.insert(parent_a, InstanceBuilder::new("Part").with_name(format!("A{i}")))).collect();
		let children_b: Vec<Ref> = (0..6).map(|i| doc.dom.insert(parent_b, InstanceBuilder::new("Part").with_name(format!("B{i}")))).collect();
		let initial_root_children = doc.dom.root().children().to_vec();

		let mut undo = Undo::default();
		// Detach every even child of A in reverse order, move odd children to B, and detach some of B.
		for &child in children_a.iter().rev() {
			let name = doc.dom.get_by_ref(child).unwrap().name.clone();
			let index: usize = name[1..].parse().unwrap();
			if index % 2 == 0 {
				undo.reparent(&mut doc, child, Ref::none());
			}
		}
		for (i, &child) in children_a.iter().enumerate() {
			if i % 2 == 1 {
				undo.reparent(&mut doc, child, parent_b);
			}
		}
		for child in [children_b[4], children_b[1], children_b[0]] {
			undo.reparent(&mut doc, child, Ref::none());
		}
		// Move an already-moved child a second time to verify first-seen parent order is preserved.
		undo.reparent(&mut doc, children_a[3], parent_a);
		undo.reparent(&mut doc, children_a[3], Ref::none());

		undo.restore(&mut doc);

		assert_eq!(doc.dom.get_by_ref(parent_a).unwrap().children(), children_a.as_slice(), "parent A children order must match exactly");
		assert_eq!(doc.dom.get_by_ref(parent_b).unwrap().children(), children_b.as_slice(), "parent B children order must match exactly");
		assert_eq!(doc.dom.root().children(), initial_root_children.as_slice(), "root must have no leftover staging folder");
	}
}

#[cfg(test)]
mod nonfinite_tests {
	use super::*;
	use rbx_dom_weak::types::{Color3, UDim, UDim2, Vector2};
	use rbx_dom_weak::{InstanceBuilder, WeakDom, ustr};

	/// A ScreenGui's box with a corner, stroke, padding and scale, a child, a label, a list and a 3D part.
	fn gui() -> Document {
		let none = UDim::new(0.0, 0);
		let frame = |name: &str| {
			InstanceBuilder::new("Frame")
				.with_name(name)
				.with_property("Position", UDim2::new(UDim::new(0.0, 20), UDim::new(0.0, 20)))
				.with_property("Size", UDim2::new(UDim::new(0.0, 60), UDim::new(0.0, 40)))
				.with_property("AnchorPoint", Vector2::new(0.0, 0.0))
				.with_property("Rotation", 0.0f32)
				.with_property("BackgroundTransparency", 0.0f32)
				.with_property("BackgroundColor3", Color3::new(1.0, 0.0, 0.0))
				.with_property("Visible", true)
		};
		let item = |name: &str| {
			InstanceBuilder::new("Frame")
				.with_name(name)
				.with_property("Size", UDim2::new(UDim::new(0.0, 16), UDim::new(0.0, 30)))
				.with_property("Rotation", 0.0f32)
				.with_property("Visible", true)
		};
		let padding = InstanceBuilder::new("UIPadding")
			.with_property("PaddingLeft", none)
			.with_property("PaddingRight", none)
			.with_property("PaddingTop", none)
			.with_property("PaddingBottom", none);
		let screen = InstanceBuilder::new("ScreenGui")
			.with_name("G")
			.with_child(
				frame("Box")
					.with_child(InstanceBuilder::new("UICorner").with_property("CornerRadius", UDim::new(0.0, 4)))
					.with_child(InstanceBuilder::new("UIStroke").with_property("Thickness", 2.0f32).with_property("Enabled", true))
					.with_child(padding)
					.with_child(InstanceBuilder::new("UIScale").with_property("Scale", 1.0f32))
					.with_child(frame("Child")),
			)
			.with_child(InstanceBuilder::new("TextLabel").with_name("Label").with_property("Text", "x").with_property("TextTransparency", 0.0f32))
			.with_child(frame("List").with_child(InstanceBuilder::new("UIListLayout").with_property("Padding", none)).with_child(item("A")).with_child(item("B")));
		let mut dom = WeakDom::new(InstanceBuilder::new("DataModel"));
		let root = dom.root_ref();
		let service = dom.insert(root, InstanceBuilder::new("StarterGui"));
		dom.insert(service, screen);
		let workspace = dom.insert(root, InstanceBuilder::new("Workspace"));
		dom.insert(workspace, InstanceBuilder::new("Part").with_property("Transparency", 0.25f32));
		Document::new(dom)
	}

	/// The instance at a dotted path, each step a name or a class.
	fn found(dom: &WeakDom, path: &str) -> Ref {
		path.split('.').fold(dom.root_ref(), |at, name| {
			let children = dom.get_by_ref(at).unwrap().children();
			*children.iter().find(|&&child| dom.get_by_ref(child).is_some_and(|child| child.name == name || child.class == name)).unwrap_or_else(|| panic!("{path}"))
		})
	}

	fn held<'a>(dom: &'a WeakDom, path: &str, property: &str) -> &'a Variant {
		dom.get_by_ref(found(dom, path)).unwrap().properties.get(&ustr(property)).unwrap_or_else(|| panic!("{path}.{property}"))
	}

	/// The document after one set, its GUI's copy as r-interface takes it, and whether that copy was rewritten.
	fn played(target: &str, property: &str, value: serde_json::Value) -> (Document, WeakDom, bool) {
		let mut document = gui();
		let playback: Playback = serde_json::from_value(serde_json::json!({
			"time": 1.0,
			"actions": [{"at": 0.5, "target": target, "set": {property: value}}],
		}))
		.unwrap();
		let _undo = playback.resolve(&document).unwrap().apply_state(&mut document).unwrap();
		let screen = found(&document.dom, "StarterGui.G");
		let mut copy = WeakDom::new(InstanceBuilder::new("DataModel"));
		let clone = document.dom.clone_into_external(screen, &mut copy);
		let root = copy.root_ref();
		copy.transfer_within(clone, root);
		let rewritten = crate::scene::nonfinite::sanitize_gui(&mut copy, clone);
		// (paths into the copy start at the ScreenGui, under its own model)
		let service = copy.insert(root, InstanceBuilder::new("StarterGui"));
		copy.transfer_within(clone, service);
		(document, copy, rewritten)
	}

	const BOX: &str = "StarterGui.G.Box";

	fn hidden(copy: &WeakDom, path: &str) -> bool {
		*held(copy, path, "Visible") == Variant::Bool(false)
	}

	/// One recording per measured case: a Position, Size, AnchorPoint, Rotation or UIScale that is
	/// not finite draws nothing of the object.
	#[test]
	fn an_object_with_no_place_is_not_drawn() {
		for (target, property, value) in [
			(BOX, "Position", serde_json::json!(["nan", 20, 0, 20])),
			(BOX, "Position", serde_json::json!(["inf", 20, 0, 20])),
			(BOX, "Size", serde_json::json!(["nan", 60, 0, 40])),
			(BOX, "Size", serde_json::json!([0, 60, "-inf", 40])),
			(BOX, "AnchorPoint", serde_json::json!(["nan", 0])),
			(BOX, "Rotation", serde_json::json!("nan")),
			(BOX, "Rotation", serde_json::json!("inf")),
			("StarterGui.G.Box.UIScale", "Scale", serde_json::json!("nan")),
		] {
			let (_, copy, rewritten) = played(target, property, value.clone());
			assert!(rewritten && hidden(&copy, BOX), "{property} {value}");
		}
		let (_, copy, _) = played(BOX, "AnchorPoint", serde_json::json!(["inf", "-inf"]));
		assert_eq!(*held(&copy, BOX, "AnchorPoint"), Variant::Vector2(Vector2::new(1.0, 0.0)));
		let (_, copy, _) = played("StarterGui.G.Box.UIScale", "Scale", serde_json::json!("inf"));
		assert_eq!(*held(&copy, "StarterGui.G.Box.UIScale", "Scale"), Variant::Float32(1000.0));
	}

	#[test]
	fn a_bad_background_stroke_and_corner_draw_as_a_client_draws_them() {
		let (_, copy, _) = played(BOX, "BackgroundTransparency", serde_json::json!("nan"));
		assert_eq!(*held(&copy, BOX, "BackgroundTransparency"), Variant::Float32(1.0));
		assert!(!hidden(&copy, BOX), "what it holds still draws");
		let (_, copy, _) = played(BOX, "BackgroundTransparency", serde_json::json!("-inf"));
		assert_eq!(*held(&copy, BOX, "BackgroundTransparency"), Variant::Float32(0.0));
		let (_, copy, _) = played(BOX, "BackgroundColor3", serde_json::json!(["nan", 0.5, "inf"]));
		assert_eq!(*held(&copy, BOX, "BackgroundColor3"), Variant::Color3(Color3::new(0.0, 0.5, 0.0)));
		for (value, radius) in [("nan", 1.0), ("inf", 1.0), ("-inf", 0.0)] {
			let (_, copy, _) = played("StarterGui.G.Box.UICorner", "CornerRadius", serde_json::json!([value, 0]));
			assert_eq!(*held(&copy, "StarterGui.G.Box.UICorner", "CornerRadius"), Variant::UDim(UDim::new(radius, 0)), "{value}");
		}
		for value in ["nan", "inf", "-inf"] {
			let (_, copy, _) = played("StarterGui.G.Box.UIStroke", "Thickness", serde_json::json!(value));
			assert_eq!(*held(&copy, "StarterGui.G.Box.UIStroke", "Enabled"), Variant::Bool(false), "{value}");
		}
		let (_, copy, _) = played("StarterGui.G.Label", "TextTransparency", serde_json::json!("-inf"));
		assert_eq!(*held(&copy, "StarterGui.G.Label", "TextTransparency"), Variant::Float32(1.0));
	}

	#[test]
	fn a_nan_left_or_top_padding_pads_by_the_parents_size() {
		const PADDING: &str = "StarterGui.G.Box.UIPadding";
		for side in ["PaddingLeft", "PaddingTop"] {
			let (_, copy, _) = played(PADDING, side, serde_json::json!(["nan", 0]));
			assert_eq!(*held(&copy, PADDING, side), Variant::UDim(UDim::new(1.0, 0)), "{side}");
			assert!(!hidden(&copy, "StarterGui.G.Box.Child"));
		}
		for (side, value) in [("PaddingRight", "nan"), ("PaddingBottom", "nan"), ("PaddingLeft", "inf"), ("PaddingTop", "-inf"), ("PaddingRight", "inf")] {
			let (_, copy, _) = played(PADDING, side, serde_json::json!([value, 0]));
			assert!(hidden(&copy, "StarterGui.G.Box.Child") && !hidden(&copy, BOX), "{side} {value}");
		}
	}

	#[test]
	fn a_list_item_with_no_size_takes_the_whole_list_with_it() {
		for (target, property, value) in [
			("StarterGui.G.List.A", "Size", serde_json::json!(["nan", 16, 0, 30])),
			("StarterGui.G.List.UIListLayout", "Padding", serde_json::json!(["nan", 0])),
		] {
			let (_, copy, _) = played(target, property, value);
			let list = "StarterGui.G.List";
			assert!(hidden(&copy, "StarterGui.G.List.A") && hidden(&copy, "StarterGui.G.List.B") && !hidden(&copy, list), "{property}");
		}
		let (_, copy, _) = played("StarterGui.G.List.A", "Rotation", serde_json::json!("nan"));
		assert!(!hidden(&copy, "StarterGui.G.List.A"), "a list's item with a bad rotation still draws");
	}

	/// The 3D scene keeps the value it had, a camera's field of view is clamped as Roblox clamps it
	/// (a NaN holds the one before),
	/// text stays text, and a playback of plain numbers is as before.
	#[test]
	fn only_gui_instances_take_them_and_numbers_are_as_before() {
		let (document, _, rewritten) = played("Workspace.Part", "Transparency", serde_json::json!("nan"));
		assert_eq!(*held(&document.dom, "Workspace.Part", "Transparency"), Variant::Float32(0.25));
		assert!(!rewritten);
		let (document, _, rewritten) = played("StarterGui.G.Label", "Text", serde_json::json!("nan"));
		assert_eq!(*held(&document.dom, "StarterGui.G.Label", "Text"), Variant::String("nan".into()));
		assert!(!rewritten);
		let (document, copy, rewritten) = played(BOX, "BackgroundTransparency", serde_json::json!(0.5));
		assert_eq!(*held(&document.dom, BOX, "BackgroundTransparency"), Variant::Float32(0.5));
		assert_eq!(*held(&copy, BOX, "BackgroundTransparency"), Variant::Float32(0.5));
		assert!(!rewritten);
		let key = r#""cframe":[0,0,0,1,0,0,0,1,0,0,0,1]"#;
		let text = format!(r#"[{{"at":0,{key},"fov":"nan"}},{{"at":1,{key},"fov":"inf"}},{{"at":2,{key},"fov":"-inf"}},{{"at":3,{key},"fov":55}},{{"at":4,{key}}}]"#);
		let keys: Vec<crate::video::CameraKey> = serde_json::from_str(&text).unwrap();
		let (keys, _) = crate::video::normalize_camera_track(keys, true);
		assert_eq!(keys.iter().map(|key| key.fov).collect::<Vec<_>>(), [70.0, 120.0, 1.0, 55.0, 70.0]);
	}
}
