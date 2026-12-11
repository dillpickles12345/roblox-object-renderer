//! Tests of capture provenance: settings read back, identities, the camera read back, the build, dates.

use super::*;

fn settings(quality: &str, dpi: u32) -> StudioSettings {
	StudioSettings::parse(&format!("0.750.0.7500824\t{quality}\tLevel00\tUnified"), dpi).unwrap()
}

/// What Studio reads back becomes the settings, with the window's DPI; anything else is an error, not
/// settings made up.
#[test]
fn the_settings_are_what_studio_reads_back() {
	let read = settings("Level21", 144);
	assert_eq!(read, StudioSettings { studio_version: "0.750.0.7500824".into(), edit_quality: "Level21".into(), mesh_detail: "Level00".into(), technology: "Unified".into(), dpi: 144 });
	assert_eq!(read.gui_scale(), 1.5);
	assert_eq!(read.key_text(), "Level21|Level00|Unified|144");
	assert!(StudioSettings::parse("0.750\tLevel21", 144).is_err());
	assert!(StudioSettings::parse("", 144).is_err());
	for what in ["version()", "EditQualityLevel", "MeshPartDetailLevel", "Technology"] {
		assert!(SETTINGS_READBACK.contains(what), "{what}");
	}
}

/// Settings that change the image change the capture identity (and so every capture key): the edit
/// quality, the mesh detail, the technology and the DPI, besides the version and materials.
#[test]
fn the_identity_holds_every_setting_that_changes_the_image() {
	let base = settings("Level21", 144);
	let identity_of = |settings: &StudioSettings| identity(settings, "2022");
	assert_eq!(identity_of(&base), format!("0.750.0.7500824|2022|{STANDARD_SETTINGS}"));
	let changed = [
		StudioSettings { edit_quality: "Automatic".into(), ..base.clone() },
		StudioSettings { mesh_detail: "DistanceBased".into(), ..base.clone() },
		StudioSettings { technology: "Future".into(), ..base.clone() },
		StudioSettings { dpi: 96, ..base.clone() },
		StudioSettings { studio_version: "0.751.0.7510001".into(), ..base.clone() },
	];
	for other in &changed {
		assert_ne!(identity_of(other), identity_of(&base), "{other:?}");
		assert_eq!(other.differences(&base).len(), 1, "{other:?}");
	}
	assert_ne!(identity(&base, "pre2022"), identity_of(&base));
	assert!(base.differences(&base).is_empty());
	assert!(changed[3].differences(&base)[0].contains("DPI 96"));
}

/// `R_OBJECT_CAPTURE_OFFLINE` as written before settings were keyed (a version and materials) stands for the
/// standard settings; a full identity stays as given.
#[test]
fn an_offline_identity_without_settings_means_the_standard_ones() {
	assert_eq!(offline_identity("0.750.0.7500824|2022"), format!("0.750.0.7500824|2022|{STANDARD_SETTINGS}"));
	let full = "0.750.0.7500824|2022|Level05|DistanceBased|Unified|96";
	assert_eq!(offline_identity(full), full);
}

/// Captures under other settings never stand in for each other: the cache key follows the identity.
#[cfg(windows)]
#[test]
fn a_capture_under_other_settings_is_not_reused() {
	use crate::render::camera::CameraSpec;
	let camera = CameraSpec::LookAt { eye: [0.0, 5.0, 10.0], target: [0.0, 0.0, 0.0], fov: 70.0 }.place(None, 1644, 1116);
	let path = |identity: &str| {
		let mut session = crate::studio::compare::CaptureSession::offline(b"model", identity);
		session.set_environment(&crate::scene::Environment::default()).unwrap();
		session.cache_path(&camera)
	};
	let standard = path(&format!("0.750.0.7500824|2022|{STANDARD_SETTINGS}"));
	assert_eq!(path("0.750.0.7500824|2022"), standard);
	for other in ["0.750.0.7500824|2022|Automatic|Level00|Unified|144", "0.750.0.7500824|2022|Level21|Level00|Future|144", "0.750.0.7500824|2022|Level21|Level00|Unified|96", "0.750.0.7500824|2022|Level21|DistanceBased|Unified|144"] {
		assert_ne!(path(other), standard, "{other}");
	}
	assert_eq!(sidecar_path(&standard).file_name().unwrap().to_string_lossy(), standard.file_stem().unwrap().to_string_lossy() + ".capture.json");
}

#[test]
fn the_camera_read_back_parses() {
	let read = CameraReadback::parse("1 2 3 1 0 0 0 1 0 0 0 1 70 Fixed").unwrap();
	assert_eq!(read.cframe, [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
	assert_eq!((read.fov, read.camera_type.as_str()), (70.0, "Fixed"));
	assert!(CameraReadback::parse("1 2 3 70 Fixed").is_err());
	assert!(CameraReadback::parse("1 2 3 1 0 0 0 1 0 0 0 x 70 Fixed").is_err());
}

/// build.rs leaves `<describe>[-dirty]`; the build carries the commit, whether it was dirty and the
/// executable's hash.
#[test]
fn the_build_says_its_commit_and_whether_it_was_dirty() {
	assert_eq!(split_commit("0fa6aaf12345-dirty"), ("0fa6aaf12345".to_string(), true));
	assert_eq!(split_commit("0fa6aaf12345\n"), ("0fa6aaf12345".to_string(), false));
	assert_eq!(split_commit(""), ("unknown".to_string(), false));
	let build = r_object_build();
	assert!(!build.commit.is_empty());
	assert_eq!(build.binary.len(), 64, "the test binary's BLAKE3: {}", build.binary);
}

#[test]
fn dates_are_utc_rfc3339() {
	let at = |seconds: u64| utc_date(std::time::UNIX_EPOCH + std::time::Duration::from_secs(seconds));
	assert_eq!(at(0), "1970-01-01T00:00:00Z");
	assert_eq!(at(951_782_400), "2000-02-29T00:00:00Z");
	assert_eq!(at(1_796_981_405), "2026-12-11T09:30:05Z");
	assert_eq!(now().len(), 20);
}

/// A sidecar reads back as it was written.
#[test]
fn a_capture_record_round_trips() {
	let record = CaptureRecord {
		date: "2026-12-11T09:30:05Z".into(),
		studio: settings("Level21", 144),
		materials: "2022".into(),
		viewport: [1644, 1116],
		camera: Some(CameraReadback { cframe: [0.0; 12], fov: 70.0, camera_type: "Fixed".into() }),
		attempts: 2,
		r_object: RObjectBuild { commit: "abc".into(), dirty: true, binary: "00".into() },
	};
	let text = serde_json::to_string(&record).unwrap();
	assert!(text.contains("\"editQuality\":\"Level21\"") && text.contains("\"cameraType\":\"Fixed\""), "{text}");
	assert_eq!(serde_json::from_str::<CaptureRecord>(&text).unwrap(), record);
}
