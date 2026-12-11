//! The capture Studio's canary: before a run captures anything (the first time it sets the capture
//! quality, [`super::CaptureStudio::set_capture_quality`]), the capture Studio draws a small fixed scene
//! built from Studio's own parts (SmoothPlastic blocks and a ball, a Neon bar, a PointLight with shadows,
//! a BillboardGui sized in pixels) under r-object's default lighting, from a fixed camera, and the capture is
//! compared with the golden kept for that Studio version (`<state dir>/canary/<version>/`). A Studio that
//! draws it otherwise than the golden fails the run, naming what likely changed: the edit quality, the
//! DPI / GUI scale, the place's technology (read back against the golden's), else the causes nothing reads
//! back (a quality Studio reports but does not draw, a debug view left on, a GPU or driver change); a
//! camera Studio turned fails the capture itself. `--allow-canary-drift` warns and goes on. The first run
//! on a Studio version records its golden and says so (and how far it is from the last version's).
//!
//! The canary scene hides what the capture place holds (its Workspace's children, Lighting's children
//! and properties, the Terrain's clouds, the camera) and puts it back after, an error too.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use serde::Serialize;

use super::compare::PixelMetrics;
use super::provenance::StudioSettings;

/// What the canary check found ([`check`]).
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CanaryOutcome {
	/// `recorded` (no golden for this Studio version and scene yet: this capture is it), `passed`, or
	/// `drifted` (beyond the tolerance, allowed by `--allow-canary-drift`)
	pub status: String,
	pub golden: PathBuf,
	/// The capture against the golden (None when recorded)
	#[serde(skip_serializing_if = "Option::is_none")]
	pub pixels: Option<PixelMetrics>,
	/// What the check said
	pub message: String,
}

static ALLOW_DRIFT: AtomicBool = AtomicBool::new(false);

/// `--allow-canary-drift`: a canary beyond the tolerance warns instead of failing the run.
pub fn allow_drift(allow: bool) {
	ALLOW_DRIFT.store(allow, Ordering::Relaxed);
}

/// The canary passes when this share of its pixels is within 2 / 255 of the golden ([`PixelMetrics`])...
pub const EXACT_MIN: f64 = 99.0;
/// ... and this share within 8 / 255.
pub const WITHIN8_MIN: f64 = 99.8;

/// Whether a canary capture against its golden is within the tolerance.
pub fn within_tolerance(pixels: &PixelMetrics) -> bool {
	pixels.exact_percent >= EXACT_MIN && pixels.within8_percent >= WITHIN8_MIN
}

/// The Lighting properties [`super::compare::lighting_script`] sets: the canary keeps the place's values and
/// puts them back.
pub const LIGHTING_PROPERTIES: [&str; 17] = [
	"LightingStyle",
	"PrioritizeLightingQuality",
	"Ambient",
	"OutdoorAmbient",
	"Brightness",
	"ClockTime",
	"GeographicLatitude",
	"ColorShift_Top",
	"ColorShift_Bottom",
	"EnvironmentDiffuseScale",
	"EnvironmentSpecularScale",
	"ExposureCompensation",
	"ShadowSoftness",
	"GlobalShadows",
	"FogColor",
	"FogStart",
	"FogEnd",
];

/// A Luau function, `restoreCanary`, that puts back what [`setup_script`] hid and removes the canary scene;
/// it does nothing when nothing is hidden (a setup calls it first, after a run that died in between).
const RESTORE_FUNCTION: &str = r#"local function restoreCanary()
	local saved = _G.RObjectCanary
	if not saved then return "nothing hidden" end
	_G.RObjectCanary = nil
	local folder = workspace:FindFirstChild("RObjectCanary")
	if folder then folder:Destroy() end
	local L = game:GetService("Lighting")
	for _, child in L:GetChildren() do child:Destroy() end
	for name, value in saved.lighting do pcall(function() L[name] = value end) end
	for _, entry in saved.parents do pcall(function() entry[1].Parent = entry[2] end) end
	local camera = workspace.CurrentCamera
	camera.CameraType = saved.cameraType
	camera.FieldOfView = saved.fov
	camera.CFrame = saved.cframe
	camera.Focus = saved.focus
	return "restored " .. #saved.parents
end"#;

/// Luau that puts back what [`setup_script`] hid ([`RESTORE_FUNCTION`]).
pub fn restore_script() -> String {
	format!("{RESTORE_FUNCTION}\nreturn restoreCanary()")
}

/// Luau that hides the capture place's content (kept in `_G.RObjectCanary` for [`restore_script`]) and builds the
/// canary scene under r-object's default lighting: Studio's own parts only, no assets.
pub fn setup_script() -> String {
	let names: Vec<String> = LIGHTING_PROPERTIES.iter().map(|name| format!("{name:?}")).collect();
	let lighting = super::compare::lighting_script(&crate::scene::Environment::default());
	format!(
		r#"{RESTORE_FUNCTION}
restoreCanary()
local L = game:GetService("Lighting")
local saved = {{lighting = {{}}, parents = {{}}}}
for _, name in {{{names}}} do
	local ok, value = pcall(function() return L[name] end)
	if ok then saved.lighting[name] = value end
end
for _, child in L:GetChildren() do table.insert(saved.parents, {{child, L}}) end
for _, child in workspace.Terrain:GetChildren() do table.insert(saved.parents, {{child, workspace.Terrain}}) end
for _, child in workspace:GetChildren() do
	if child ~= workspace.CurrentCamera and child ~= workspace.Terrain then table.insert(saved.parents, {{child, workspace}}) end
end
local camera = workspace.CurrentCamera
saved.cameraType, saved.fov, saved.cframe, saved.focus = camera.CameraType, camera.FieldOfView, camera.CFrame, camera.Focus
_G.RObjectCanary = saved
for _, entry in saved.parents do pcall(function() entry[1].Parent = nil end) end
{lighting}
local folder = Instance.new("Folder")
folder.Name = "RObjectCanary"
local function part(name, size, position, color, material)
	local p = Instance.new("Part")
	p.Name = name
	p.Anchored = true
	p.Size = size
	p.CFrame = CFrame.new(position)
	p.Color = color
	p.Material = material
	p.TopSurface = Enum.SurfaceType.Smooth
	p.BottomSurface = Enum.SurfaceType.Smooth
	p.Parent = folder
	return p
end
local smooth = Enum.Material.SmoothPlastic
part("Floor", Vector3.new(24, 1, 24), Vector3.new(0, -0.5, 0), Color3.fromRGB(150, 150, 150), smooth)
local block = part("Block", Vector3.new(4, 4, 4), Vector3.new(-5, 2, 1), Color3.fromRGB(200, 60, 50), smooth)
local ball = part("Ball", Vector3.new(4, 4, 4), Vector3.new(0, 2, -4), Color3.fromRGB(60, 170, 80), smooth)
ball.Shape = Enum.PartType.Ball
part("Neon", Vector3.new(2, 6, 2), Vector3.new(5, 3, 1), Color3.fromRGB(40, 120, 255), Enum.Material.Neon)
local lamp = part("Lamp", Vector3.new(1, 1, 1), Vector3.new(1, 5, 4), Color3.new(1, 1, 1), smooth)
lamp.Transparency = 1
lamp.CastShadow = false
local light = Instance.new("PointLight")
light.Color = Color3.fromRGB(255, 180, 90)
light.Range = 14
light.Brightness = 3
light.Shadows = true
light.Parent = lamp
local gui = Instance.new("BillboardGui")
gui.Size = UDim2.fromOffset(120, 40)
gui.StudsOffset = Vector3.new(0, 3.5, 0)
gui.AlwaysOnTop = true
gui.LightInfluence = 0
local frame = Instance.new("Frame")
frame.Size = UDim2.fromScale(1, 1)
frame.BackgroundColor3 = Color3.fromRGB(255, 255, 255)
frame.BorderSizePixel = 0
frame.Parent = gui
local inner = Instance.new("Frame")
inner.Position = UDim2.fromOffset(8, 8)
inner.Size = UDim2.new(1, -16, 1, -16)
inner.BackgroundColor3 = Color3.fromRGB(20, 20, 20)
inner.BorderSizePixel = 0
inner.Parent = frame
gui.Parent = block
folder.Parent = workspace
game:GetService("Selection"):Set({{}})
return #folder:GetDescendants()"#,
		names = names.join(", ")
	)
}

/// The canary's camera: above the floor's corner, looking down at the scene.
pub fn camera(width: u32, height: u32) -> crate::render::camera::Camera {
	crate::render::camera::CameraSpec::LookAt { eye: [16.0, 11.0, 20.0], target: [0.0, 2.0, 0.0], fov: 50.0 }.place(None, width, height)
}

/// Hash of the canary scene and camera: a changed scene needs new goldens.
pub fn scene_key(width: u32, height: u32) -> u64 {
	let camera = camera(width, height);
	let text = format!("{}|{:?}|{}", setup_script(), camera.cframe_components(), camera.fov);
	text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| (hash ^ byte as u64).wrapping_mul(0x100_0000_01b3))
}

/// Where the golden of a Studio version is kept: `<state>/canary/<version>/<scene>-q<quality>-<width>x<height>.png`,
/// its record (the settings it was taken under) beside it as `.json`.
pub fn golden_path(state: &Path, version: &str, quality: u32, width: u32, height: u32) -> PathBuf {
	let mut version: String = version.trim().chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' }).collect();
	if !version.chars().any(|c| c.is_ascii_alphanumeric()) {
		version = "unknown".into();
	}
	state.join("canary").join(version).join(format!("{:016x}-q{quality:02}-{width}x{height}.png", scene_key(width, height)))
}

/// The golden of the same scene, quality and size under another Studio version, the newest: its version
/// and path.
pub fn previous_golden(golden: &Path) -> Option<(String, PathBuf)> {
	let name = golden.file_name()?;
	let version_dir = golden.parent()?;
	let root = version_dir.parent()?;
	let mut found: Vec<(std::time::SystemTime, String, PathBuf)> = std::fs::read_dir(root)
		.ok()?
		.flatten()
		.filter(|entry| entry.path() != version_dir)
		.map(|entry| (entry.file_name().to_string_lossy().to_string(), entry.path().join(name)))
		.filter(|(_, path)| path.is_file())
		.map(|(version, path)| (std::fs::metadata(&path).and_then(|meta| meta.modified()).unwrap_or(std::time::UNIX_EPOCH), version, path))
		.collect();
	found.sort();
	found.pop().map(|(_, version, path)| (version, path))
}

/// What the golden's record keeps: the settings it was taken under.
#[derive(Clone, Debug, Default, Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GoldenRecord {
	pub date: String,
	pub studio: StudioSettings,
	pub camera: Option<super::provenance::CameraReadback>,
	pub r_object: super::provenance::RObjectBuild,
}

/// None when the canary capture is within the tolerance of its golden; else what is likely wrong: the
/// settings Studio reads back otherwise than when the golden was taken (`now` against `golden`), else
/// the causes nothing reads back. `quality`: the edit quality r-object set.
pub fn assess(pixels: &PixelMetrics, now: &StudioSettings, golden: &StudioSettings, quality: u32) -> Option<String> {
	if within_tolerance(pixels) {
		return None;
	}
	let mut causes = Vec::new();
	if now.edit_quality != golden.edit_quality {
		causes.push(format!("EditQualityLevel reads {} (the golden's {}): the capture quality is not {quality}", now.edit_quality, golden.edit_quality));
	}
	if now.dpi != golden.dpi {
		causes.push(format!("the window's DPI is {} (GUI scale {}), the golden's {} ({}): DPI / GUI scale changed", now.dpi, now.gui_scale(), golden.dpi, golden.gui_scale()));
	}
	if now.technology != golden.technology {
		causes.push(format!("Lighting.Technology is {}, the golden's {}: the capture place was written with another (r-object studio open --technology)", now.technology, golden.technology));
	}
	if now.mesh_detail != golden.mesh_detail {
		causes.push(format!("MeshPartDetailLevel is {}, the golden's {}", now.mesh_detail, golden.mesh_detail));
	}
	if now.studio_version != golden.studio_version {
		causes.push(format!("Studio version changed: {} (the golden's {})", now.studio_version, golden.studio_version));
	}
	if causes.is_empty() {
		causes.push(format!(
			"Studio reads back the settings it had when the golden was taken (quality {}, DPI {}, {}), so likely: Studio draws below the quality it reports (window minimized, covered or on another GPU), a debug view left on (bounding boxes, grid, wireframe), the camera turned, or a GPU / driver change",
			now.edit_quality, now.dpi, now.technology
		));
	}
	Some(format!(
		"{:.2} % of pixels within 2 / 255 and {:.2} % within 8 / 255 of the golden (needs {EXACT_MIN} / {WITHIN8_MIN}); {}",
		pixels.exact_percent,
		pixels.within8_percent,
		causes.join("; ")
	))
}

/// Runs the canary on the capture Studio at the edit quality r-object just set ([`super::CaptureStudio::set_capture_quality`]),
/// against the golden of its Studio version: records it when there is none, fails beyond the tolerance
/// unless [`allow_drift`].
#[cfg(windows)]
pub fn check(studio: &mut super::CaptureStudio, quality: u32) -> anyhow::Result<CanaryOutcome> {
	use anyhow::{Context, bail};

	use crate::output;

	let (width, height) = super::compare::CaptureSession::size_window(studio)?;
	let settings = studio.settings()?;
	let camera = camera(width, height);
	let started = std::time::Instant::now();
	let built = studio.luau(&setup_script()).context("building the canary scene in the capture Studio");
	let taken = built.and_then(|_| super::compare::settle_capture(studio, &camera, width, height));
	// the place's content back, an error too
	let restored = studio.luau(&restore_script()).context("putting the capture place back after the canary");
	let (rgba, attempts, readback) = taken.context("the canary capture")?;
	restored?;
	let golden = golden_path(&output::state_dir(), &settings.studio_version, quality, width, height);
	let record_path = golden.with_extension("json");
	let seconds = started.elapsed().as_secs_f32();
	let record = GoldenRecord { date: super::provenance::now(), studio: settings.clone(), camera: Some(readback), r_object: super::provenance::r_object_build() };
	let golden_image = output::decode_png(&golden).ok().filter(|(w, h, _)| (*w, *h) == (width, height));
	let Some((_, _, expected)) = golden_image else {
		output::write_png(&golden, width, height, &rgba, true)?;
		output::write_atomic(&record_path, serde_json::to_string_pretty(&record)?.as_bytes())?;
		let mut message = format!("no golden for Studio {} yet: recorded {} ({attempts} captures, {seconds:.1} s)", settings.studio_version, golden.display());
		if let Some((version, path)) = previous_golden(&golden)
			&& let Ok((w, h, previous)) = output::decode_png(&path)
			&& (w, h) == (width, height)
		{
			let pixels = super::compare::metrics(&rgba, &previous);
			message.push_str(&format!(
				"; Studio version changed from {version}: {:.2} % of pixels within 2 / 255 of its golden{}",
				pixels.exact_percent,
				if within_tolerance(&pixels) { "" } else { " (Studio draws the canary otherwise now: earlier captures do not stand for this version)" }
			));
		}
		eprintln!("r-object: canary: {message}");
		return Ok(CanaryOutcome { status: "recorded".into(), golden, pixels: None, message });
	};
	let pixels = super::compare::metrics(&rgba, &expected);
	let golden_settings = std::fs::read_to_string(&record_path).ok().and_then(|text| serde_json::from_str::<GoldenRecord>(&text).ok()).map(|record| record.studio).unwrap_or_default();
	match assess(&pixels, &settings, &golden_settings, quality) {
		None => {
			let message = format!("passed: {:.2} % of pixels within 2 / 255 of the golden, {:.2} % within 8 ({attempts} captures, {seconds:.1} s)", pixels.exact_percent, pixels.within8_percent);
			eprintln!("r-object: canary {message}");
			Ok(CanaryOutcome { status: "passed".into(), golden, pixels: Some(pixels), message })
		}
		Some(problem) => {
			// the drifted capture beside the golden, to look at
			let drifted = golden.with_extension("drift.png");
			output::write_png(&drifted, width, height, &rgba, true)?;
			let message = format!("the capture Studio draws the canary scene otherwise than its golden: {problem} (golden {}, this capture {})", golden.display(), drifted.display());
			if !ALLOW_DRIFT.load(Ordering::Relaxed) {
				bail!("{message}. Fix the capture Studio, pass --allow-canary-drift to capture anyway, or delete the golden to record a new one");
			}
			eprintln!("r-object: warning: canary: {message}; going on (--allow-canary-drift)");
			Ok(CanaryOutcome { status: "drifted".into(), golden, pixels: Some(pixels), message })
		}
	}
}

#[cfg(test)]
mod tests;
