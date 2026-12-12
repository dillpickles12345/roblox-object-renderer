//! Tests of the capture Studio's edit quality (`quality_on`, `capture_quality`, `check_quality`).

use super::*;

/// `r-object compare` without levels of detail captures at edit quality 21, not at whatever the capture
/// Studio was left at (its default, Automatic, draws no neon glow), and keeps the value before for
/// [`GAME_LOD_OFF`].
#[test]
fn compare_captures_at_quality_21() {
	let (code, quality) = capture_quality(None);
	assert_eq!(quality, 21);
	assert!(code.lines().any(|line| line.trim() == "r.EditQualityLevel = 21"), "{code}");
	assert!(code.contains("_G.RObjectQuality = _G.RObjectQuality or r.EditQualityLevel"), "{code}");
	assert!(GAME_LOD_OFF.contains("r.EditQualityLevel = _G.RObjectQuality"));
	let lod = crate::lod::Lod { quality: 4, ..Default::default() };
	assert_eq!(capture_quality(Some(lod)), (game_lod_on(4), 4));
}

/// The quality Studio reads back must be the one set: a Studio that ignores it fails the comparison.
#[test]
fn the_capture_quality_is_read_back() {
	assert!(check_quality("Enum.QualityLevel.Level21", 21).is_ok());
	assert!(check_quality("Enum.MeshPartDetailLevel.DistanceBased Enum.QualityLevel.Level04\n", 4).is_ok());
	assert!(check_quality("Enum.QualityLevel.Automatic", 21).is_err());
	assert!(check_quality("Enum.QualityLevel.Level02", 21).is_err());
	assert!(check_quality("Enum.QualityLevel.Level2", 2).is_err());
}
