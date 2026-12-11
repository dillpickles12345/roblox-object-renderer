//! `r-object viewport-worker`: ViewportFrames drawn for another program, such as r-interface, on a
//! renderer kept warm between requests (docs/viewport-worker.md). One JSON request a line on stdin, one
//! JSON reply a line on stdout, one at a time; the worker exits when stdin closes.
//!
//! A request `{"viewport": <snapshot>, "out": "<file.png>"}` draws a snapshot of a ViewportFrame: its
//! instances as rbx-dom property variants with local references (WorldModels, meshes, bones and
//! SurfaceAppearances kept), its camera and its fill. `{"command": "asset", "uri": ..., "out": ...}`
//! writes an asset's bytes. A host linking this library adds commands of its own through [`Commands`].
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use rbx_dom_weak::types::{Ref, Variant};
use rbx_dom_weak::{InstanceBuilder, WeakDom};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::render::camera::CameraSpec;
use crate::render::gpu::Gpu;
use crate::render::{Background, Renderer, ViewRequest};
use crate::scene::environment::{Environment, ViewportLighting};
use crate::scene::load::Document;
use crate::scene::props;

/// The snapshot format this worker reads (a snapshot's `version`).
pub const PROTOCOL_VERSION: u32 = 1;

/// The largest picture a snapshot may ask for, per axis.
pub const MAX_SIZE: u32 = 2048;

/// One instance of a snapshot: `parent` is another instance's `id`, or 0 for the snapshot's root.
#[derive(Deserialize)]
pub struct Instance {
	pub id: u32,
	pub parent: u32,
	pub class: String,
	pub name: String,
	pub properties: HashMap<String, Variant>,
	/// Ref properties, as the `id` of the instance they point at.
	#[serde(default)]
	pub references: HashMap<String, u32>,
}

/// What a ViewportFrame shows: the ViewportFrame first, then the instances under it, then any other
/// roots the picture reads (the place's MaterialService).
#[derive(Deserialize)]
pub struct Snapshot {
	pub version: u32,
	/// The picture's size in pixels: the frame's logical size.
	pub width: u32,
	pub height: u32,
	/// The frame's CurrentCamera.
	pub camera: CameraSpec,
	pub instances: Vec<Instance>,
	/// The frame's fill: Studio draws the world into a target cleared to it, so the picture holds it
	/// ([`Background::Frame`]); without it the picture is transparent.
	#[serde(default)]
	pub background: Option<Fill>,
	/// The graphics quality level the frame is seen at (1-21), which sets its picture's anti-aliasing
	/// ([`frame_samples`]). Without it the picture keeps 4 samples, whatever `device_scale` says.
	#[serde(default)]
	pub quality: Option<u32>,
	/// The device's GUI scale (1 without it): from 2 every level draws 4 samples ([`frame_samples`]).
	#[serde(default, rename = "deviceScale")]
	pub device_scale: Option<f32>,
}

/// The largest `deviceScale` a snapshot may give.
pub const MAX_DEVICE_SCALE: f32 = 8.0;

/// The samples Roblox draws a ViewportFrame's picture with, from its graphics quality level and the
/// device's GUI scale: from scale 2, 4 at every level; below it, the level's own anti-aliasing (none at
/// levels 1-16, 2 samples at 17, 4 from 18, [`crate::quality::Quality::msaa`]). Measured 2026-12-12 in
/// rendered clients of 0.747.0.7471481 (levels 1, 5, 10, 16, 17, 18 and 21 at scale 1,
/// some of them at 1.5, 1.75 and 1.95, 1, 10, 17 and 21 at 2, 10 at 3; frames of 100 to 600 px; windows
/// of 650 to 3200 px) and in Studio 0.750.0.7502041's edit mode (levels 1, 10, 16, 17 and 21 at scale 1,
/// 10 and 21 at 1.5), alike at every point both measured (notes/render.md "ViewportFrames"). Nothing was
/// measured between 1.95 and 2, so the step is taken at 2.
pub fn frame_samples(quality: u32, device_scale: f32) -> u32 {
	if device_scale >= 2.0 { 4 } else { crate::quality::Quality::new(quality, false, true).msaa }
}

/// The view a snapshot asks for: its size, camera and fill, with the samples [`frame_samples`] gives for
/// its `quality` and `deviceScale`, or 4 without a `quality`.
pub fn view_request(snapshot: &Snapshot) -> Result<ViewRequest> {
	ensure!((1..=MAX_SIZE).contains(&snapshot.width) && (1..=MAX_SIZE).contains(&snapshot.height), "viewport dimensions must be 1..{MAX_SIZE}");
	if let Some(quality) = snapshot.quality {
		ensure!((1..=21).contains(&quality), "viewport quality must be 1..21, not {quality}");
	}
	if let Some(scale) = snapshot.device_scale {
		ensure!(scale.is_finite() && scale > 0.0 && scale <= MAX_DEVICE_SCALE, "viewport deviceScale must be above 0 and at most {MAX_DEVICE_SCALE}, not {scale}");
	}
	let background = match &snapshot.background {
		Some(fill) => Background::Frame { color: fill.color, alpha: 1.0 - fill.transparency.clamp(0.0, 1.0) },
		None => Background::Transparent,
	};
	let mut view = ViewRequest { width: snapshot.width, height: snapshot.height, camera: snapshot.camera.clone(), background, bloom: false, ..Default::default() };
	if let Some(quality) = snapshot.quality {
		view.msaa = frame_samples(quality, snapshot.device_scale.unwrap_or(1.0));
	}
	Ok(view)
}

/// A ViewportFrame's fill: BackgroundColor3 (0..1) and BackgroundTransparency.
#[derive(Deserialize)]
pub struct Fill {
	pub color: [f32; 3],
	#[serde(default)]
	pub transparency: f32,
}

/// The snapshot's instances as a document, and the ViewportFrame's ref in it.
pub fn document(snapshot: &Snapshot) -> Result<(Document, Ref)> {
	ensure!(snapshot.version == PROTOCOL_VERSION, "unsupported ViewportFrame snapshot version {} (this worker reads {PROTOCOL_VERSION})", snapshot.version);
	ensure!(!snapshot.instances.is_empty() && snapshot.instances.len() <= 100_000, "invalid ViewportFrame instance count");
	let mut dom = WeakDom::new(InstanceBuilder::new("DataModel"));
	let mut refs = HashMap::new();
	for instance in &snapshot.instances {
		ensure!(instance.id != 0, "instance id 0 is the snapshot's root");
		ensure!(!refs.contains_key(&instance.id), "duplicate instance id {}", instance.id);
		let parent = if instance.parent == 0 { dom.root_ref() } else { *refs.get(&instance.parent).with_context(|| format!("instance {} comes before its parent {}", instance.id, instance.parent))? };
		let builder = InstanceBuilder::new(instance.class.as_str())
			.with_name(&instance.name)
			.with_properties(instance.properties.iter().map(|(name, value)| (name.as_str(), value.clone())));
		refs.insert(instance.id, dom.insert(parent, builder));
	}
	for instance in &snapshot.instances {
		let target = dom.get_by_ref_mut(refs[&instance.id]).unwrap();
		for (name, id) in &instance.references {
			target.properties.insert(name.as_str().into(), Variant::Ref(refs.get(id).copied().unwrap_or(Ref::none())));
		}
	}
	let frame = refs[&snapshot.instances[0].id];
	ensure!(dom.get_by_ref(frame).unwrap().class == "ViewportFrame", "a snapshot's first instance must be its ViewportFrame");
	Ok((Document::new(dom), frame))
}

/// Draws a `{"viewport": <snapshot>, "out": <file>}` request into `out` (a PNG, straight alpha) and
/// returns the reply.
pub fn render(renderer: &Renderer, request: &Value) -> Result<Value> {
	let snapshot = Snapshot::deserialize(&request["viewport"]).context("reading the ViewportFrame snapshot")?;
	let view = view_request(&snapshot)?;
	let path = PathBuf::from(request["out"].as_str().context("missing output path")?);
	let (document, frame) = document(&snapshot)?;
	let frame = document.dom.get_by_ref(frame).unwrap();
	let mut scene = crate::scene::extract::extract_roots(&document, frame.children());
	scene.in_viewport_frame(ViewportLighting {
		ambient: props::color(frame, "Ambient", glam::Vec3::ONE),
		light_color: props::color(frame, "LightColor", glam::Vec3::ONE),
		light_direction: props::vec3(frame, "LightDirection", glam::Vec3::new(-1.0, -1.0, -1.0)),
		sky: Environment::from_lighting(&document.dom, frame).sky,
	});
	// the meshes and textures not on disk yet, many at a time (as `r-object render` does); the render then reads the disk
	renderer.assets.warm(&crate::render::downloads(&scene), &crate::render::transcode_packs);
	let (images, stats) = renderer.render(&scene, std::slice::from_ref(&view))?;
	ensure!(stats.missing.is_empty(), "ViewportFrame assets unavailable: {}", stats.missing.join("; "));
	let image = &images[0];
	crate::output::write_png(&path, image.width, image.height, &image.rgba, true)?;
	Ok(json!({ "file": path, "warnings": scene.warnings, "background": snapshot.background.is_some() }))
}

/// What a program that links r-object adds to its worker: commands of its own, and memory it gives back
/// when no request has come for a while.
pub trait Commands {
	/// The reply to `request`, or `None` when it is not one of these commands.
	fn handle(&mut self, _request: &Value) -> Option<Result<Value>> {
		None
	}
	/// Called once each time the worker goes quiet.
	fn release_idle(&mut self) {}
	/// The reply to a line that is not JSON, in this host's own form; `None` keeps the worker's `{"error": ...}`.
	fn unparsed(&mut self, _error: &anyhow::Error) -> Option<Value> {
		None
	}
}

/// r-object's own worker: viewports and assets only.
impl Commands for () {}

/// A worker's state between requests: the renderer starts with the first viewport.
pub struct Worker<'a> {
	assets: r_object_assets::Assets,
	renderer: Option<Renderer>,
	commands: &'a mut dyn Commands,
}

impl<'a> Worker<'a> {
	pub fn new(assets: r_object_assets::Assets, commands: &'a mut dyn Commands) -> Self {
		Self { assets, renderer: None, commands }
	}

	/// The reply to one request line; a failure is `{"error": ...}`, a line that is not JSON the host's reply to it
	/// ([`Commands::unparsed`]) when it has one.
	pub fn answer(&mut self, line: &str) -> Value {
		let request: Value = match serde_json::from_str(line).context("a request is one JSON object a line") {
			Ok(request) => request,
			Err(error) => return self.commands.unparsed(&error).unwrap_or_else(|| json!({ "error": format!("{error:#}") })),
		};
		self.try_answer(&request).unwrap_or_else(|error| json!({ "error": format!("{error:#}") }))
	}

	fn try_answer(&mut self, request: &Value) -> Result<Value> {
		if let Some(reply) = self.commands.handle(request) {
			return reply;
		}
		match request.get("command") {
			// an asset's bytes by content id, through r-object's caches and downloads
			Some(Value::String(command)) if command == "asset" => {
				let uri = request["uri"].as_str().context("missing asset uri")?;
				let path = PathBuf::from(request["out"].as_str().context("missing output path")?);
				let fetched = self.assets.fetch(uri).with_context(|| format!("fetching {uri}"))?;
				crate::output::write_atomic(&path, &fetched.bytes)?;
				Ok(json!({ "file": path, "kind": fetched.kind() }))
			}
			Some(command) => bail!("this worker has no {command} command (docs/viewport-worker.md)"),
			None => {
				if self.renderer.is_none() {
					// small blocks: its pictures are a few hundred pixels, and the blocks stay committed while it waits
					let gpu = Gpu::with_memory_hints(wgpu::MemoryHints::MemoryUsage)?;
					self.renderer = Some(Renderer::new(Arc::new(gpu), self.assets.clone())?);
				}
				render(self.renderer.as_ref().unwrap(), request)
			}
		}
	}

	/// Gives back what the worker keeps for the next requests: the renderer's leftovers, downloads held
	/// in memory, the host's and the allocator's free memory. The GPU device and the textures stay warm.
	pub fn release_idle(&mut self) {
		if let Some(renderer) = &self.renderer {
			renderer.release_idle();
		}
		self.commands.release_idle();
		self.assets.release_memory();
		crate::release_free_memory();
	}
}

/// After this long without a request the worker gives back what it keeps for the next ones
/// ([`Worker::release_idle`]). Idle, a worker that had drawn a storybook's viewports held 942 MB.
pub const QUIET_RELEASE: Duration = Duration::from_secs(30);

/// Answers requests from stdin on stdout until stdin closes.
pub fn serve(assets: r_object_assets::Assets, commands: &mut dyn Commands) -> Result<()> {
	// implicit Vulkan layers (overlays, recorders, profilers) hook presenting, which this worker never does
	if ["VK_LOADER_LAYERS_DISABLE", "VK_LOADER_LAYERS_ENABLE", "VK_INSTANCE_LAYERS"].iter().all(|name| std::env::var_os(name).is_none()) {
		// SAFETY: before the GPU is opened or this worker's threads start; the thread pools are idle
		unsafe { std::env::set_var("VK_LOADER_LAYERS_DISABLE", "~implicit~") };
	}
	let mut worker = Worker::new(assets, commands);
	let mut output = std::io::stdout().lock();
	// requests arrive on a thread of their own, so a quiet stretch is seen; it ends when stdin closes
	let (sender, requests) = mpsc::channel();
	std::thread::spawn(move || {
		for line in std::io::stdin().lock().lines() {
			if sender.send(line).is_err() {
				break;
			}
		}
	});
	let mut released = true;
	loop {
		let line = match requests.recv_timeout(QUIET_RELEASE) {
			Ok(line) => line?,
			Err(mpsc::RecvTimeoutError::Timeout) => {
				if !released {
					released = true;
					worker.release_idle();
				}
				continue;
			}
			Err(mpsc::RecvTimeoutError::Disconnected) => break,
		};
		if line.trim().is_empty() {
			continue;
		}
		released = false;
		let answer = worker.answer(&line);
		writeln!(output, "{answer}")?;
		output.flush()?;
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;

	fn variant(value: Variant) -> Value {
		serde_json::to_value(value).unwrap()
	}

	/// A ViewportFrame holding one white block straight ahead of its camera, on a blue fill.
	fn snapshot(size: u32) -> Value {
		use rbx_dom_weak::types::{CFrame, Color3, Matrix3, Vector3};
		json!({
			"version": PROTOCOL_VERSION,
			"width": size,
			"height": size,
			"camera": { "mode": "lookAt", "eye": [0.0, 0.0, -10.0], "target": [0.0, 0.0, 0.0], "fov": 40.0 },
			"background": { "color": [0.0, 0.0, 1.0], "transparency": 0.0 },
			"instances": [
				{ "id": 1, "parent": 0, "class": "ViewportFrame", "name": "Frame", "properties": {
					"Ambient": variant(Variant::Color3(Color3::new(1.0, 1.0, 1.0))),
					"LightColor": variant(Variant::Color3(Color3::new(0.0, 0.0, 0.0))),
				} },
				{ "id": 2, "parent": 1, "class": "Part", "name": "Block", "properties": {
					"Size": variant(Variant::Vector3(Vector3::new(4.0, 4.0, 1.0))),
					"CFrame": variant(Variant::CFrame(CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::identity()))),
					"Color": variant(Variant::Color3(Color3::new(1.0, 1.0, 1.0))),
					// SmoothPlastic: no material texture, so nothing to download
					"Material": variant(Variant::Enum(rbx_dom_weak::types::Enum::from_u32(272))),
				}, "references": { "Parent0": 9 } },
			],
		})
	}

	fn parsed(value: Value) -> Snapshot {
		Snapshot::deserialize(&value).unwrap()
	}

	#[test]
	fn a_snapshot_becomes_a_document_under_its_frame() {
		let (document, frame) = document(&parsed(snapshot(64))).unwrap();
		let frame = document.dom.get_by_ref(frame).unwrap();
		assert_eq!(frame.class, "ViewportFrame");
		let block = document.dom.get_by_ref(frame.children()[0]).unwrap();
		assert_eq!((block.class.as_str(), block.name.as_str()), ("Part", "Block"));
		// a reference to an instance the snapshot does not hold is nil
		assert_eq!(block.properties.get(&"Parent0".into()), Some(&Variant::Ref(Ref::none())));
	}

	#[test]
	fn a_snapshot_is_refused_when_its_shape_is_wrong() {
		let mut wrong_version = snapshot(64);
		wrong_version["version"] = json!(PROTOCOL_VERSION + 1);
		assert!(document(&parsed(wrong_version)).err().unwrap().to_string().contains("version"));
		let mut not_a_frame = snapshot(64);
		not_a_frame["instances"][0]["class"] = json!("Frame");
		assert!(document(&parsed(not_a_frame)).is_err());
		let mut duplicate = snapshot(64);
		duplicate["instances"][1]["id"] = json!(1);
		assert!(document(&parsed(duplicate)).err().unwrap().to_string().contains("duplicate"));
		let mut orphan = snapshot(64);
		orphan["instances"][1]["parent"] = json!(7);
		assert!(document(&parsed(orphan)).is_err());
	}

	#[test]
	fn unknown_commands_and_bad_lines_are_errors_not_exits() {
		let state = std::env::temp_dir().join(format!("r-object-viewport-worker-commands-{}", std::process::id()));
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, ..r_object_assets::AssetConfig::new(&state) });
		let mut host = ();
		let mut worker = Worker::new(assets, &mut host);
		assert!(worker.answer("not json")["error"].is_string());
		let reply = worker.answer(r#"{"command":"catalog","av":"x"}"#);
		assert!(reply["error"].as_str().unwrap().contains("no \"catalog\" command"), "{reply}");
		let reply = worker.answer(&json!({ "viewport": snapshot(4096), "out": state.join("x.png") }).to_string());
		assert!(reply["error"].as_str().unwrap().contains("dimensions"), "{reply}");
		let _ = std::fs::remove_dir_all(&state);
	}

	/// A host's commands come first; the rest are r-object's.
	#[test]
	fn a_hosts_commands_are_answered_before_r_object_s() {
		struct Echo;
		impl Commands for Echo {
			fn handle(&mut self, request: &Value) -> Option<Result<Value>> {
				(request["command"] == "echo").then(|| Ok(json!({ "echo": request["text"] })))
			}
		}
		let state = std::env::temp_dir().join(format!("r-object-viewport-worker-host-{}", std::process::id()));
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, ..r_object_assets::AssetConfig::new(&state) });
		let mut echo = Echo;
		let mut worker = Worker::new(assets, &mut echo);
		assert_eq!(worker.answer(r#"{"command":"echo","text":"hi"}"#), json!({ "echo": "hi" }));
		assert!(worker.answer(r#"{"command":"other"}"#)["error"].is_string());
		let _ = std::fs::remove_dir_all(&state);
	}

	/// Roblox's samples by level and device scale, as measured ([`frame_samples`]).
	#[test]
	fn a_frames_samples_follow_its_level_and_device_scale() {
		for scale in [1.0, 1.5, 1.95] {
			assert_eq!([1, 5, 10, 16, 17, 18, 21].map(|level| frame_samples(level, scale)), [1, 1, 1, 1, 2, 4, 4], "scale {scale}");
		}
		for scale in [2.0, 3.0] {
			assert_eq!([1, 10, 16, 17, 18, 21].map(|level| frame_samples(level, scale)), [4; 6], "scale {scale}");
		}
	}

	/// `quality` sets the samples, at scale 1 without a `deviceScale`; without `quality` the request is the one it
	/// always was, with or without a `deviceScale`; values out of range or of the wrong type are refused.
	#[test]
	fn a_snapshots_quality_and_device_scale_set_its_samples() {
		let with = |fields: Value| {
			let mut value = snapshot(64);
			value.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
			value
		};
		let samples = |fields: Value| view_request(&parsed(with(fields))).unwrap().msaa;
		assert_eq!([json!({ "quality": 10 }), json!({ "quality": 17 }), json!({ "quality": 18 })].map(samples), [1, 2, 4]);
		assert_eq!([json!({ "quality": 10, "deviceScale": 1.5 }), json!({ "quality": 10, "deviceScale": 2 })].map(samples), [1, 4]);
		let before = format!("{:?}", ViewRequest { width: 64, height: 64, camera: parsed(snapshot(64)).camera, background: Background::Frame { color: [0.0, 0.0, 1.0], alpha: 1.0 }, bloom: false, ..Default::default() });
		for fields in [json!({}), json!({ "deviceScale": 1 }), json!({ "deviceScale": 3 })] {
			assert_eq!(format!("{:?}", view_request(&parsed(with(fields.clone()))).unwrap()), before, "{fields}");
		}
		for fields in [json!({ "quality": 0 }), json!({ "quality": 22 }), json!({ "deviceScale": 0 }), json!({ "deviceScale": -1 }), json!({ "quality": 10, "deviceScale": 9 })] {
			let error = view_request(&parsed(with(fields.clone()))).expect_err("refused").to_string();
			assert!(error.contains(if fields["quality"] == 0 || fields["quality"] == 22 { "quality" } else { "deviceScale" }), "{fields}: {error}");
		}
		for fields in [json!({ "quality": "10" }), json!({ "quality": 10.5 }), json!({ "quality": -1 }), json!({ "deviceScale": "2" }), json!({ "deviceScale": [2] })] {
			assert!(Snapshot::deserialize(&with(fields.clone())).is_err(), "{fields}");
		}
	}

	/// A turned block's edge at BackgroundTransparency 0, 0.5 and 1, through the worker. With 1 sample every pixel is
	/// either the fill or the block, so a see-through fill leaves no outline; with 2 or 4 the edge mixes the fill's
	/// colour in at full strength. A picture without `quality`, and one at scale 2, is the 4-sample one byte for byte.
	#[test]
	fn a_frames_edge_mixes_its_fill_in_only_with_samples() {
		let state = std::env::temp_dir().join(format!("r-object-viewport-worker-samples-{}", std::process::id()));
		let no_install = state.join("no-roblox-install");
		std::fs::create_dir_all(&no_install).unwrap();
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, studio_content: Some(no_install), ..r_object_assets::AssetConfig::new(&state) });
		let mut host = ();
		let mut worker = Worker::new(assets, &mut host);
		let out = state.join("frame.png");
		let mut draw = |transparency: f32, fields: Value| -> Vec<[u8; 4]> {
			use rbx_dom_weak::types::{CFrame, Matrix3, Vector3};
			let (sin, cos) = 25f32.to_radians().sin_cos();
			let mut value = snapshot(64);
			value["background"]["transparency"] = json!(transparency);
			value["instances"][1]["properties"]["CFrame"] = variant(Variant::CFrame(CFrame::new(Vector3::new(0.0, 0.0, 0.0), Matrix3::new(Vector3::new(cos, -sin, 0.0), Vector3::new(sin, cos, 0.0), Vector3::new(0.0, 0.0, 1.0)))));
			value.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
			let reply = worker.answer(&json!({ "viewport": value, "out": out }).to_string());
			assert!(reply["error"].is_null(), "{reply}");
			let mut reader = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(&out).unwrap())).read_info().unwrap();
			let mut rgba = vec![0; reader.output_buffer_size().unwrap()];
			reader.next_frame(&mut rgba).unwrap();
			rgba.as_chunks::<4>().0.to_vec()
		};
		// the block is white and the fill blue, so red is the block's share of a pixel
		let mixed = |picture: &[[u8; 4]]| {
			let block = picture.iter().map(|pixel| pixel[0]).max().unwrap();
			picture.iter().filter(|pixel| pixel[0] > 8 && pixel[0] < block - 8).count()
		};
		for transparency in [0.0, 0.5, 1.0] {
			let four = draw(transparency, json!({}));
			let one = draw(transparency, json!({ "quality": 10 }));
			let two = draw(transparency, json!({ "quality": 17 }));
			assert!(mixed(&four) > 20 && mixed(&two) > 10, "transparency {transparency}: {} and {} mixed pixels", mixed(&four), mixed(&two));
			assert_eq!(mixed(&one), 0, "transparency {transparency}");
			let clear = ((1.0 - transparency) * 255.0f32).round() as i32;
			assert!(one.iter().all(|pixel| pixel[3] == 255 || (pixel[3] as i32 - clear).abs() <= 1), "transparency {transparency}");
			for same in [json!({ "deviceScale": 1 }), json!({ "quality": 21 }), json!({ "quality": 10, "deviceScale": 2 })] {
				assert!(draw(transparency, same.clone()) == four, "transparency {transparency}: {same}");
			}
		}
		let _ = std::fs::remove_dir_all(&state);
	}

	/// A line that is not JSON gets the host's reply when it shapes one; the worker's own form otherwise.
	#[test]
	fn a_host_shapes_the_reply_to_a_line_that_is_not_json() {
		struct Shaped;
		impl Commands for Shaped {
			fn unparsed(&mut self, error: &anyhow::Error) -> Option<Value> {
				Some(json!({ "id": null, "ok": false, "error": { "code": "bad_request", "message": format!("{error:#}") } }))
			}
		}
		let state = std::env::temp_dir().join(format!("r-object-viewport-worker-unparsed-{}", std::process::id()));
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, ..r_object_assets::AssetConfig::new(&state) });
		let mut shaped = Shaped;
		let reply = Worker::new(assets.clone(), &mut shaped).answer("{not json");
		assert_eq!((&reply["id"], &reply["ok"], &reply["error"]["code"]), (&Value::Null, &json!(false), &json!("bad_request")), "{reply}");
		let mut host = ();
		assert!(Worker::new(assets, &mut host).answer("{not json")["error"].is_string());
		let _ = std::fs::remove_dir_all(&state);
	}

	/// The picture is the world over the frame's fill, at the snapshot's size, with nothing but the
	/// snapshot to draw from: offline, and no Roblox install to read built-in textures from.
	#[test]
	fn a_viewport_request_draws_the_world_over_its_fill() {
		let state = std::env::temp_dir().join(format!("r-object-viewport-worker-render-{}", std::process::id()));
		let no_install = state.join("no-roblox-install");
		std::fs::create_dir_all(&no_install).unwrap();
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, studio_content: Some(no_install), ..r_object_assets::AssetConfig::new(&state) });
		let mut host = ();
		let mut worker = Worker::new(assets, &mut host);
		let out = state.join("frame.png");
		let reply = worker.answer(&json!({ "viewport": snapshot(64), "out": out }).to_string());
		assert_eq!(reply["background"], json!(true), "{reply}");
		let decoder = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(&out).unwrap()));
		let mut reader = decoder.read_info().unwrap();
		let mut rgba = vec![0; reader.output_buffer_size().unwrap()];
		let info = reader.next_frame(&mut rgba).unwrap();
		assert_eq!((info.width, info.height), (64, 64));
		let pixel = |x: usize, y: usize| &rgba[(y * 64 + x) * 4..(y * 64 + x) * 4 + 4];
		assert_eq!(pixel(1, 1), [0, 0, 255, 255], "the fill at a corner");
		let middle = pixel(32, 32);
		assert!(middle[0] > 200 && middle[1] > 200 && middle[3] == 255, "the white block in the middle: {middle:?}");
		worker.release_idle();
		let _ = std::fs::remove_dir_all(&state);
	}
}
