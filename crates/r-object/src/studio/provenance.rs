//! Where a Studio capture came from: the capture Studio's settings that change its image (read back,
//! not assumed), the camera it captured from, the r-object build that took it and when. `r-object compare`'s
//! report.json carries it (`provenance`, and `capture` per view), every cached capture keeps it in a
//! sidecar beside its PNG (`<key>.capture.json`), and the capture cache keys on the settings
//! ([`StudioSettings::key_text`]), so a capture taken under other settings is never reused.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

/// The capture Studio's settings that change what it draws, as it reads them back.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StudioSettings {
	/// `version()`, e.g. 0.750.0.7500824
	pub studio_version: String,
	/// `settings().Rendering.EditQualityLevel`'s name (Level21; Automatic draws lower)
	pub edit_quality: String,
	/// `settings().Rendering.MeshPartDetailLevel`'s name
	pub mesh_detail: String,
	/// The capture place's `Lighting.Technology`: scripts can neither read nor set it, so it comes from
	/// the place file the capture Studio opened (`r-object studio open --technology`); "?" when that is unknown
	pub technology: String,
	/// The capture Studio window's DPI (96 per 100 % scaling): the scale Studio draws GUIs at is DPI / 96
	pub dpi: u32,
}

/// Luau that reads back what [`StudioSettings`] holds but the DPI (a window's, [`StudioSettings::parse`]).
pub const SETTINGS_READBACK: &str = r#"local r = settings().Rendering
local technology = "?"
pcall(function() technology = game:GetService("Lighting").Technology.Name end)
return table.concat({version(), r.EditQualityLevel.Name, r.MeshPartDetailLevel.Name, technology}, "\t")"#;

/// The settings part of a capture identity when `R_OBJECT_CAPTURE_OFFLINE` names only a Studio version and
/// material generation: edit quality 21, Studio's default mesh detail, the capture place's default
/// technology, 150 % scaling ([`super::capture::CAPTURE_VIEWPORT`]).
pub const STANDARD_SETTINGS: &str = "Level21|Level00|Unified|144";

impl StudioSettings {
	/// [`SETTINGS_READBACK`]'s result and the window's DPI.
	pub fn parse(read: &str, dpi: u32) -> Result<Self> {
		let fields: Vec<&str> = read.trim().split('\t').map(str::trim).collect();
		let [version, quality, detail, technology] = fields.as_slice() else {
			bail!("the capture Studio's settings read back as {read:?}");
		};
		if version.is_empty() || quality.is_empty() {
			bail!("the capture Studio's settings read back as {read:?}");
		}
		Ok(Self { studio_version: version.to_string(), edit_quality: quality.to_string(), mesh_detail: detail.to_string(), technology: technology.to_string(), dpi })
	}

	/// The scale Studio draws GUIs at (DPI / 96).
	pub fn gui_scale(&self) -> f32 {
		self.dpi as f32 / 96.0
	}

	/// The settings as the capture cache keys on them: edit quality, mesh detail, technology, DPI.
	pub fn key_text(&self) -> String {
		format!("{}|{}|{}|{}", self.edit_quality, self.mesh_detail, self.technology, self.dpi)
	}

	/// Each setting that differs from `other`'s, by name, with both values (`other`'s second).
	pub fn differences(&self, other: &StudioSettings) -> Vec<String> {
		let pairs = [
			("Studio version", &self.studio_version, &other.studio_version),
			("EditQualityLevel", &self.edit_quality, &other.edit_quality),
			("MeshPartDetailLevel", &self.mesh_detail, &other.mesh_detail),
			("Lighting.Technology", &self.technology, &other.technology),
		];
		let mut out: Vec<String> = pairs.iter().filter(|(_, a, b)| a != b).map(|(name, a, b)| format!("{name} {a} (was {b})")).collect();
		if self.dpi != other.dpi {
			out.push(format!("DPI {} (GUI scale {}, was {} / {})", self.dpi, self.gui_scale(), other.dpi, other.gui_scale()));
		}
		out
	}
}

/// What identifies the Studio side of a capture: Studio version, the capture place's material
/// generation, then [`StudioSettings::key_text`] (`R_OBJECT_CAPTURE_OFFLINE` takes it as written in a
/// report's `provenance.identity`).
pub fn identity(settings: &StudioSettings, materials: &str) -> String {
	format!("{}|{}|{}", settings.studio_version, materials.trim(), settings.key_text())
}

/// An identity as `R_OBJECT_CAPTURE_OFFLINE` gives it: one with only a version and a material generation
/// (as before captures keyed on settings) stands for the [`STANDARD_SETTINGS`].
pub fn offline_identity(given: &str) -> String {
	if given.split('|').count() <= 2 { format!("{given}|{STANDARD_SETTINGS}") } else { given.to_string() }
}

/// The capture Studio's camera as [`super::compare::CAMERA_READBACK`] returns it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CameraReadback {
	/// CFrame components (x y z R00 R01 R02 R10 R11 R12 R20 R21 R22)
	pub cframe: [f32; 12],
	pub fov: f32,
	pub camera_type: String,
}

impl CameraReadback {
	pub fn parse(read: &str) -> Result<Self> {
		let words: Vec<&str> = read.split_whitespace().collect();
		let [components @ .., fov, camera_type] = words.as_slice() else {
			bail!("the capture Studio's camera read back as {read:?}");
		};
		if components.len() != 12 {
			bail!("the capture Studio's camera read back as {read:?}");
		}
		let mut cframe = [0f32; 12];
		for (value, word) in cframe.iter_mut().zip(components) {
			*value = word.parse().with_context(|| format!("the capture Studio's camera read back as {read:?}"))?;
		}
		let fov = fov.parse().with_context(|| format!("the capture Studio's camera read back as {read:?}"))?;
		Ok(Self { cframe, fov, camera_type: camera_type.to_string() })
	}
}

/// The r-object build that made a capture or a report.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RObjectBuild {
	/// `git describe --always --abbrev=12` of the checkout it was built from (build.rs; `R_OBJECT_COMMIT` at
	/// build time when set), "unknown" without either
	pub commit: String,
	/// Whether the checkout had uncommitted changes when the build script last ran
	pub dirty: bool,
	/// BLAKE3 of the running executable (empty when it cannot be read)
	pub binary: String,
}

/// The commit text build.rs leaves (`<describe>[-dirty]`) as a commit and a dirty flag.
pub fn split_commit(text: &str) -> (String, bool) {
	let text = text.trim();
	match text.strip_suffix("-dirty") {
		Some(commit) => (commit.to_string(), true),
		None => (if text.is_empty() { "unknown".to_string() } else { text.to_string() }, false),
	}
}

/// This build ([`RObjectBuild`]); the executable is hashed once per process.
pub fn r_object_build() -> RObjectBuild {
	static BINARY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
	let binary = BINARY.get_or_init(|| std::env::current_exe().and_then(std::fs::read).map(|bytes| blake3::hash(&bytes).to_hex().to_string()).unwrap_or_default());
	let (commit, dirty) = split_commit(env!("R_OBJECT_COMMIT"));
	RObjectBuild { commit, dirty, binary: binary.clone() }
}

/// A time as RFC 3339 UTC to the second (`2026-12-11T09:30:00Z`).
pub fn utc_date(time: std::time::SystemTime) -> String {
	let seconds = time.duration_since(std::time::UNIX_EPOCH).map(|duration| duration.as_secs()).unwrap_or(0) as i64;
	let (days, rest) = (seconds.div_euclid(86_400), seconds.rem_euclid(86_400));
	// days since 1970-01-01 to a civil date (H. Hinnant's days_from_civil, inverted)
	let z = days + 719_468;
	let era = z.div_euclid(146_097);
	let day_of_era = z.rem_euclid(146_097);
	let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
	let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
	let mp = (5 * day_of_year + 2) / 153;
	let day = day_of_year - (153 * mp + 2) / 5 + 1;
	let month = if mp < 10 { mp + 3 } else { mp - 9 };
	let year = year_of_era + era * 400 + (month <= 2) as i64;
	format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rest / 3600, rest / 60 % 60, rest % 60)
}

/// Now, as [`utc_date`].
pub fn now() -> String {
	utc_date(std::time::SystemTime::now())
}

/// What a cached capture's sidecar holds (`<key>.capture.json` beside `<key>.png`): how it was taken.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureRecord {
	pub date: String,
	pub studio: StudioSettings,
	/// The capture place's material generation (its `RObjectMaterials` attribute)
	pub materials: String,
	pub viewport: [u32; 2],
	/// The camera Studio had after the capture, read back (None where it was not read)
	pub camera: Option<CameraReadback>,
	/// Captures taken until two agreed
	pub attempts: u32,
	pub r_object: RObjectBuild,
}

/// The sidecar beside a cached capture `<key>.png` (a timeline capture's `<key>.json` is its frame times).
pub fn sidecar_path(capture: &std::path::Path) -> std::path::PathBuf {
	capture.with_extension("capture.json")
}

/// A view's capture in a report: fresh or from the cache, the cached file and how it was taken (its
/// sidecar; None for a cached capture without one).
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewCapture {
	pub fresh: bool,
	pub file: std::path::PathBuf,
	pub taken: Option<CaptureRecord>,
}

/// A report's `provenance` block: the run's capture Studio, the r-object build and when.
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Provenance {
	pub date: String,
	/// The capture Studio's settings, read back when the run started (None offline)
	pub studio: Option<StudioSettings>,
	/// The Studio side's identity, as `R_OBJECT_CAPTURE_OFFLINE` takes it to replay this run's captures
	pub identity: String,
	pub viewport: [u32; 2],
	/// The GPU r-object's side drew on
	pub gpu: String,
	pub r_object: RObjectBuild,
	/// The capture Studio's canary check this run (None offline)
	pub canary: Option<super::canary::CanaryOutcome>,
	/// Views captured now and views from the capture cache
	pub fresh: u32,
	pub cached: u32,
}

#[cfg(test)]
mod tests;
