//! Tests of the capture Studio's canary: its scene, where goldens live, and what a drift is blamed on.

use super::*;

fn settings() -> StudioSettings {
	StudioSettings { studio_version: "0.750.0.7500824".into(), edit_quality: "Level21".into(), mesh_detail: "Level00".into(), technology: "Unified".into(), dpi: 144 }
}

fn pixels(exact: f64, within8: f64) -> PixelMetrics {
	PixelMetrics { exact_percent: exact, within8_percent: within8, ..Default::default() }
}

/// The canary scene has what each likely cause changes (a Neon part for the quality's glow, a light with
/// shadows, a GUI sized in pixels for the DPI) and nothing from Roblox's content.
#[test]
fn the_canary_scene_is_studios_own_parts() {
	let script = setup_script();
	for what in ["Enum.Material.Neon", "PointLight", "light.Shadows = true", "BillboardGui", "UDim2.fromOffset(120, 40)", "folder.Parent = workspace"] {
		assert!(script.contains(what), "{what}");
	}
	for content in ["rbxassetid", "http", "InsertService", "LoadAsset"] {
		assert!(!script.contains(content), "{content}");
	}
}

/// The canary hides what the capture place holds and puts all of it back: every Lighting property the
/// canary's lighting sets is kept, and the restore puts back properties, children and the camera.
#[test]
fn the_canary_puts_the_place_back() {
	let lighting = crate::studio::compare::lighting_script(&crate::scene::Environment::default());
	for line in lighting.lines() {
		if let Some(rest) = line.strip_prefix("L.") {
			let name = rest.split([' ', '=']).next().unwrap();
			assert!(LIGHTING_PROPERTIES.contains(&name), "the canary sets Lighting.{name} without keeping it");
		}
	}
	let script = setup_script();
	assert!(script.starts_with(RESTORE_FUNCTION) && script.contains("\nrestoreCanary()\n"), "a run that died with the canary up is put back first");
	let hide = script.find("entry[1].Parent = nil").unwrap();
	let keep = script.find("_G.RObjectCanary = saved").unwrap();
	assert!(keep < hide, "kept before hidden");
	let restore = restore_script();
	for what in ["L[name] = value", "entry[1].Parent = entry[2]", "camera.CFrame = saved.cframe", "camera.Focus = saved.focus", "FindFirstChild(\"RObjectCanary\")", "return restoreCanary()"] {
		assert!(restore.contains(what), "{what}");
	}
}

/// Goldens are kept per Studio version (and scene, quality, size): another version records its own.
#[test]
fn goldens_are_kept_per_studio_version() {
	let state = Path::new("state");
	let golden = golden_path(state, "0.750.0.7500824", 21, 1644, 1116);
	assert!(golden.starts_with(state.join("canary").join("0.750.0.7500824")), "{}", golden.display());
	assert!(golden.to_string_lossy().ends_with("-q21-1644x1116.png"), "{}", golden.display());
	assert_ne!(golden_path(state, "0.751.0.7510001", 21, 1644, 1116).parent(), golden.parent());
	assert_ne!(golden_path(state, "0.750.0.7500824", 5, 1644, 1116), golden);
	assert_eq!(golden_path(state, "0.750.0.7500824\n", 21, 1644, 1116), golden);
	for odd in ["a/../b", "..", ""] {
		assert_eq!(golden_path(state, odd, 21, 1644, 1116).parent().unwrap().parent().unwrap(), state.join("canary"), "{odd:?}");
	}
	assert_eq!(scene_key(1644, 1116), scene_key(1644, 1116));
}

/// On a new Studio version the last version's golden is found, to say how far the new one is from it.
#[test]
fn a_new_studio_version_finds_the_last_ones_golden() {
	let state = std::env::temp_dir().join(format!("r-object-canary-{}", std::process::id()));
	let old = golden_path(&state, "0.749.0.7490001", 21, 4, 4);
	std::fs::create_dir_all(old.parent().unwrap()).unwrap();
	std::fs::write(&old, b"png").unwrap();
	let new = golden_path(&state, "0.750.0.7500824", 21, 4, 4);
	assert_eq!(previous_golden(&new), Some(("0.749.0.7490001".to_string(), old.clone())));
	assert_eq!(previous_golden(&old), None);
	std::fs::remove_dir_all(&state).unwrap();
}

#[test]
fn the_tolerance() {
	assert!(within_tolerance(&pixels(100.0, 100.0)));
	assert!(within_tolerance(&pixels(EXACT_MIN, WITHIN8_MIN)));
	assert!(!within_tolerance(&pixels(EXACT_MIN - 0.01, 100.0)));
	assert!(!within_tolerance(&pixels(100.0, WITHIN8_MIN - 0.01)));
}

/// A drift names what Studio reads back otherwise than when the golden was taken; with nothing read
/// back changed, the causes nothing reads back.
#[test]
fn a_drift_names_what_is_likely_wrong() {
	let golden = settings();
	assert_eq!(assess(&pixels(99.9, 100.0), &golden, &golden, 21), None);
	let drift = pixels(80.0, 90.0);
	let quality = assess(&drift, &StudioSettings { edit_quality: "Automatic".into(), ..golden.clone() }, &golden, 21).unwrap();
	assert!(quality.contains("EditQualityLevel reads Automatic") && quality.contains("not 21"), "{quality}");
	let dpi = assess(&drift, &StudioSettings { dpi: 96, ..golden.clone() }, &golden, 21).unwrap();
	assert!(dpi.contains("DPI / GUI scale changed"), "{dpi}");
	let technology = assess(&drift, &StudioSettings { technology: "Future".into(), ..golden.clone() }, &golden, 21).unwrap();
	assert!(technology.contains("Lighting.Technology is Future"), "{technology}");
	let version = assess(&drift, &StudioSettings { studio_version: "0.751".into(), ..golden.clone() }, &golden, 21).unwrap();
	assert!(version.contains("Studio version changed"), "{version}");
	let unknown = assess(&drift, &golden, &golden, 21).unwrap();
	assert!(unknown.starts_with("80.00 % of pixels within 2 / 255"), "{unknown}");
	for cause in ["below the quality it reports", "debug view", "camera turned", "GPU / driver"] {
		assert!(unknown.contains(cause), "{cause}: {unknown}");
	}
}
