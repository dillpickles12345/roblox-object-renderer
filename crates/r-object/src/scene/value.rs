//! Property values for the scene API (`r-object scene`, docs/scene.md): JSON in rbx-dom's tagged form (`{"Vector3":
//! [0, 1, 0]}`, what `Variant` reads and writes) or a shorthand (`[0, 1, 0]`, `"#ff0000"`, `"Neon"`), checked against the
//! reflection database and stored under the name and type a file stores: `BasePart.Color` as a `Color3uint8`,
//! `MaterialService.Use2022Materials` as `Use2022MaterialsXml`, `MeshId` in `MeshContent`. A scene built through the
//! API then holds what the same scene saved and read back holds, and draws the same.
//!
//! A few names are derived rather than stored: `Position`, `Orientation` and `Rotation` set a part's CFrame,
//! `BrickColor` its Color, `Name` and `Parent` the instance itself ([`Write`]).

use glam::{Affine3A, EulerRot, Mat3, Vec3};
use rbx_dom_weak::types::{BrickColor, CFrame, Color3, Color3uint8, Content, ContentId, Enum, Matrix3, Ref, UDim, UDim2, Variant, VariantType, Vector2, Vector3};
use rbx_dom_weak::{Instance, Ustr, ustr};
use rbx_reflection::{ClassDescriptor, DataType, PropertyDescriptor, PropertyKind, PropertySerialization, Scriptability};
use serde_json::{Value, json};

use super::props;

/// Why a value was refused: one of the protocol's error codes (docs/scene.md), what was expected and, for a
/// misspelt name, the nearest one.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ValueError {
	pub code: &'static str,
	pub message: String,
	pub expected: Option<String>,
	pub hint: Option<String>,
}

impl ValueError {
	fn new(code: &'static str, message: impl Into<String>) -> Self {
		Self { code, message: message.into(), expected: None, hint: None }
	}

	fn expecting(mut self, expected: impl Into<String>) -> Self {
		self.expected = Some(expected.into());
		self
	}
}

impl std::fmt::Display for ValueError {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.write_str(&self.message)
	}
}

/// What setting one name does to an instance.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Write {
	/// Its name.
	Name(String),
	/// Puts it under another parent (`Ref::none()`: out of the world).
	Parent(Ref),
	/// Stored properties set, and names cleared (a content ID read under its Content name, an alias)
	Props { set: Vec<(Ustr, Variant)>, clear: Vec<Ustr> },
}

/// The names the API reads and writes on top of the stored ones, per class they apply to.
const DERIVED: [(&str, &str); 5] = [("Position", "BasePart"), ("Orientation", "BasePart"), ("Rotation", "BasePart"), ("Parent", "Instance"), ("Name", "Instance")];

/// Whether `class` is in the reflection database.
pub(crate) fn class_exists(class: &str) -> bool {
	props::database().classes.contains_key(class)
}

/// `unknown_class`, with the nearest class name as its hint.
pub(crate) fn unknown_class(class: &str) -> ValueError {
	let mut error = ValueError::new("unknown_class", format!("there is no class {class:?}"));
	error.hint = nearest(class, props::database().classes.keys().copied());
	error
}

fn class_of(class: &str) -> Result<&'static ClassDescriptor<'static>, ValueError> {
	props::database().classes.get(class).ok_or_else(|| unknown_class(class))
}

/// `name`'s descriptor on `class` or a superclass.
fn find(class: &ClassDescriptor<'static>, name: &str) -> Option<&'static PropertyDescriptor<'static>> {
	let database = props::database();
	database.superclasses_iter(database.classes.get(class.name)?).find_map(|class| class.properties.get(name))
}

/// Every property name of `class` and its superclasses, with the derived ones.
fn names(class: &ClassDescriptor<'static>) -> Vec<&'static str> {
	let database = props::database();
	let Some(class) = database.classes.get(class.name) else {
		return Vec::new();
	};
	let mut names: Vec<&'static str> = database.superclasses_iter(class).flat_map(|class| class.properties.keys().copied()).collect();
	names.extend(DERIVED.iter().filter(|(_, owner)| props::class_is_a(class.name, owner)).map(|(name, _)| *name));
	names
}

/// `unknown_property`, with the nearest name of the class as its hint.
fn unknown_property(class: &ClassDescriptor<'static>, name: &str) -> ValueError {
	let mut error = ValueError::new("unknown_property", format!("{} has no property {name:?}", class.name));
	error.hint = nearest(name, names(class).into_iter());
	error
}

/// The name among `candidates` nearest `wanted`: the same but for case, else within a third of its length in edits.
pub(crate) fn nearest<'a>(wanted: &str, candidates: impl Iterator<Item = &'a str>) -> Option<String> {
	let lower = wanted.to_ascii_lowercase();
	let mut best: Option<(usize, &str)> = None;
	for candidate in candidates {
		let distance = if candidate.to_ascii_lowercase() == lower { 0 } else { edits(&lower, &candidate.to_ascii_lowercase()) };
		if best.is_none_or(|(kept, name)| distance < kept || (distance == kept && candidate < name)) {
			best = Some((distance, candidate));
		}
	}
	best.filter(|(distance, _)| *distance <= (wanted.len() / 3).max(2)).map(|(_, name)| name.to_string())
}

/// The edits between two names: Levenshtein distance, a swap of neighbouring letters counted as one.
fn edits(a: &str, b: &str) -> usize {
	// optimal string alignment: a swap of two neighbouring letters ("Prat") is one edit
	let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
	let mut table = vec![vec![0usize; b.len() + 1]; a.len() + 1];
	for (i, row) in table.iter_mut().enumerate() {
		row[0] = i;
	}
	for (j, cell) in table[0].iter_mut().enumerate() {
		*cell = j;
	}
	for i in 1..=a.len() {
		for j in 1..=b.len() {
			let cost = usize::from(a[i - 1] != b[j - 1]);
			let mut best = (table[i - 1][j] + 1).min(table[i][j - 1] + 1).min(table[i - 1][j - 1] + cost);
			if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
				best = best.min(table[i - 2][j - 2] + 1);
			}
			table[i][j] = best;
		}
	}
	table[a.len()][b.len()]
}

/// Where a name's value is kept in a file: the stored name and its type.
#[derive(Clone, Copy, Debug)]
struct Stored {
	name: &'static str,
	ty: VariantType,
	enumeration: Option<&'static str>,
}

fn stored_of(property: &'static PropertyDescriptor<'static>) -> Stored {
	let enumeration = match &property.data_type {
		DataType::Enum(name) => Some(*name),
		_ => None,
	};
	Stored { name: property.name, ty: property.data_type.ty(), enumeration }
}

/// How a name given to `set` is stored: under its own name, its canonical one (an alias a file uses, `size`), the
/// name it serializes as when a file reads that back under it (`Use2022MaterialsXml`), or the one it migrates to
/// (`BrickColor` to `Color`, `MeshId` to `MeshContent`), with the migration.
enum Route {
	Direct(Stored),
	Migrate(Stored, &'static rbx_reflection::PropertyMigration<'static>, Stored),
	NotStored,
}

fn route(class: &ClassDescriptor<'static>, property: &'static PropertyDescriptor<'static>) -> Route {
	match &property.kind {
		// a name files use for a canonical property: rbx_binary reads it back under the canonical name, as its own type
		PropertyKind::Alias { alias_for } => match find(class, alias_for) {
			Some(canonical) => Route::Direct(Stored { name: canonical.name, ..stored_of(property) }),
			None => Route::Direct(stored_of(property)),
		},
		PropertyKind::Canonical { serialization } => match serialization {
			PropertySerialization::Serializes => Route::Direct(stored_of(property)),
			PropertySerialization::SerializesAs(written) => match find(class, written) {
				// read back under the canonical name, as the written type (Color as a Color3uint8)
				Some(alias @ PropertyDescriptor { kind: PropertyKind::Alias { .. }, .. }) => Route::Direct(Stored { name: property.name, ..stored_of(alias) }),
				// written under a canonical name of its own, which a file reads back (Use2022MaterialsXml)
				Some(other) => Route::Direct(stored_of(other)),
				None => Route::Direct(stored_of(property)),
			},
			PropertySerialization::Migrate(migration) => {
				let target = migration.new_property_names().first().and_then(|name| find(class, name));
				match target.map(|target| route(class, target)) {
					Some(Route::Direct(to)) => Route::Migrate(stored_of(property), migration, to),
					_ => Route::NotStored,
				}
			}
			PropertySerialization::DoesNotSerialize => Route::NotStored,
			_ => Route::NotStored,
		},
		_ => Route::NotStored,
	}
}

/// What setting `name` to `json` on `instance` writes. `refs` resolves the protocol's ref strings.
pub(crate) fn convert(instance: &Instance, name: &str, json: &Value, refs: &dyn Fn(&str) -> Option<Ref>) -> Result<Write, ValueError> {
	let class = class_of(instance.class.as_str())?;
	match name {
		"Name" => {
			return match json {
				Value::String(text) => Ok(Write::Name(text.clone())),
				Value::Object(map) if map.len() == 1 && map.get("String").is_some_and(Value::is_string) => Ok(Write::Name(map["String"].as_str().unwrap_or_default().to_string())),
				_ => Err(ValueError::new("bad_value", format!("Name takes text, not {json}")).expecting("String")),
			};
		}
		"Parent" => return parse(json, VariantType::Ref, None, refs).map(|value| Write::Parent(if let Variant::Ref(parent) = value { parent } else { Ref::none() })),
		"ClassName" => return Err(ValueError::new("read_only", "ClassName is fixed when an instance is created")),
		_ => {}
	}
	if props::class_is_a(class.name, "BasePart") && matches!(name, "Position" | "Orientation" | "Rotation") {
		let given = parse(json, VariantType::Vector3, None, refs)?;
		let Variant::Vector3(vector) = given else { unreachable!("parsed as a Vector3") };
		let vector = Vec3::new(vector.x, vector.y, vector.z);
		let current = props::cframe(instance, "CFrame").unwrap_or(Affine3A::IDENTITY);
		let moved = match name {
			"Position" => Affine3A::from_mat3_translation(current.matrix3.into(), vector),
			"Orientation" => Affine3A::from_mat3_translation(orientation(vector), current.translation.into()),
			_ => Affine3A::from_mat3_translation(rotation(vector), current.translation.into()),
		};
		return Ok(Write::Props { set: vec![(ustr("CFrame"), Variant::CFrame(super::build::cframe(moved)))], clear: Vec::new() });
	}
	let property = find(class, name).ok_or_else(|| unknown_property(class, name))?;
	let (value, stored) = match route(class, property) {
		Route::Direct(stored) => (parse(json, stored.ty, stored.enumeration, refs).map_err(|error| named(error, name))?, stored),
		Route::Migrate(given, migration, to) => {
			let value = parse(json, given.ty, given.enumeration, refs).map_err(|error| named(error, name))?;
			let migrated = migration.perform(&value).map_err(|error| ValueError::new("bad_value", format!("{name}: {error}")))?;
			(migrated, to)
		}
		Route::NotStored => {
			let mut error = ValueError::new("read_only", format!("{}.{name} is not stored in files, so the scene cannot hold it", class.name));
			if matches!(property.scriptability, Scriptability::Read | Scriptability::None) {
				error.message = format!("{}.{name} is read-only", class.name);
			}
			return Err(error);
		}
	};
	let value = limited(stored.name, coerce(value, stored.ty).map_err(|error| named(error, name))?);
	let mut clear = Vec::new();
	if property.name != stored.name {
		clear.push(ustr(property.name));
	}
	Ok(Write::Props { set: vec![(ustr(stored.name), value)], clear })
}

/// `value` as an instance holds it under `name`: a field of view (a Camera's FieldOfView, a ViewportFrame's
/// CameraFieldOfView) is kept in Roblox's 1-120 degrees, as a playback's write of it is.
pub(crate) fn limited(name: &str, value: Variant) -> Variant {
	match value {
		Variant::Float32(fov) if super::nonfinite::is_field_of_view(name) => Variant::Float32(super::nonfinite::instance_field_of_view(fov)),
		other => other,
	}
}

/// A value error naming the property it was for.
fn named(mut error: ValueError, name: &str) -> ValueError {
	error.message = format!("{name}: {}", error.message);
	error
}

/// Roblox's `CFrame.fromOrientation(x, y, z)` (degrees): about Y, then X, then Z.
pub(crate) fn orientation(degrees: Vec3) -> Mat3 {
	Mat3::from_euler(EulerRot::YXZ, degrees.y.to_radians(), degrees.x.to_radians(), degrees.z.to_radians())
}

/// Roblox's `CFrame.fromEulerAnglesXYZ(x, y, z)` (degrees), what a part's Rotation is.
pub(crate) fn rotation(degrees: Vec3) -> Mat3 {
	Mat3::from_euler(EulerRot::XYZ, degrees.x.to_radians(), degrees.y.to_radians(), degrees.z.to_radians())
}

/// A rotation's Orientation, in degrees ([`orientation`]'s inverse).
pub(crate) fn orientation_of(matrix: Mat3) -> Vec3 {
	let (y, x, z) = matrix.to_euler(EulerRot::YXZ);
	Vec3::new(x.to_degrees(), y.to_degrees(), z.to_degrees())
}

/// The name a type has in the tagged form and in messages, with its shorthand.
fn expected(ty: VariantType, enumeration: Option<&str>) -> String {
	match ty {
		VariantType::Vector3 => "Vector3 ([x, y, z] or {\"Vector3\": [x, y, z]})".into(),
		VariantType::Vector2 => "Vector2 ([x, y])".into(),
		VariantType::Color3 | VariantType::Color3uint8 => "Color3 ([r, g, b] from 0 to 1, \"#rrggbb\" or {\"Color3\": [r, g, b]})".into(),
		VariantType::CFrame | VariantType::OptionalCFrame => "CFrame ([x, y, z], 12 numbers x y z R00 .. R22, {\"lookAt\": {\"eye\": [x, y, z], \"target\": [x, y, z]}} or {\"CFrame\": {\"position\": [..], \"orientation\": [[..], [..], [..]]}})".into(),
		VariantType::Enum => match enumeration {
			Some(name) => format!("Enum.{name} (an item's name, \"Enum.{name}.Item\" or its number)"),
			None => "an enum item's number".into(),
		},
		VariantType::BrickColor => "BrickColor (its name, \"Bright blue\", or number)".into(),
		VariantType::UDim2 => "UDim2 ([xScale, xOffset, yScale, yOffset])".into(),
		VariantType::UDim => "UDim ([scale, offset])".into(),
		VariantType::Ref => "an instance (its ref string, or null)".into(),
		VariantType::Content | VariantType::ContentId => "content (a URI: rbxassetid://, rbxasset://, file://; \"\" for none)".into(),
		VariantType::Bool => "Bool (true or false)".into(),
		VariantType::String => "String".into(),
		VariantType::Float32 | VariantType::Float64 | VariantType::Int32 | VariantType::Int64 => "a number".into(),
		other => format!("{other:?} in its tagged form ({{\"{other:?}\": ...}})"),
	}
}

fn numbers(json: &Value) -> Option<Vec<f32>> {
	json.as_array()?.iter().map(|item| item.as_f64().map(|number| number as f32)).collect()
}

fn hex_color(text: &str) -> Option<Color3> {
	let digits = text.strip_prefix('#')?;
	if digits.len() != 6 {
		return None;
	}
	let channel = |at: usize| u8::from_str_radix(&digits[at..at + 2], 16).ok().map(|value| value as f32 / 255.0);
	Some(Color3::new(channel(0)?, channel(2)?, channel(4)?))
}

/// An enum item by its number, its name or `Enum.<Enum>.<Item>`.
fn enum_item(json: &Value, enumeration: Option<&str>) -> Result<Enum, ValueError> {
	let descriptor = enumeration.and_then(|name| props::database().enums.get(name));
	let refuse = || ValueError::new("bad_value", format!("{json} is not an item of {}", enumeration.map_or("this enum".to_string(), |name| format!("Enum.{name}")))).expecting(expected(VariantType::Enum, enumeration));
	match json {
		Value::Number(number) => {
			let value = number.as_u64().and_then(|value| u32::try_from(value).ok()).ok_or_else(refuse)?;
			if descriptor.is_some_and(|descriptor| !descriptor.items.values().any(|&item| item == value)) {
				return Err(refuse());
			}
			Ok(Enum::from_u32(value))
		}
		Value::String(text) => {
			let item = match text.strip_prefix("Enum.") {
				Some(path) => {
					let (owner, item) = path.split_once('.').ok_or_else(refuse)?;
					if enumeration.is_some_and(|name| name != owner) {
						return Err(refuse());
					}
					item
				}
				None => text.as_str(),
			};
			let descriptor = descriptor.ok_or_else(refuse)?;
			match descriptor.items.get(item) {
				Some(&value) => Ok(Enum::from_u32(value)),
				None => {
					let mut error = refuse();
					error.hint = nearest(item, descriptor.items.keys().copied());
					Err(error)
				}
			}
		}
		_ => Err(refuse()),
	}
}

/// A sample value of a type that [`super::playback::variant`] reads sequences and ranges by.
fn sample(ty: VariantType) -> Option<Variant> {
	use rbx_dom_weak::types::{ColorSequence, ColorSequenceKeypoint, NumberRange, NumberSequence, NumberSequenceKeypoint, Rect};
	Some(match ty {
		VariantType::NumberSequence => NumberSequence { keypoints: vec![NumberSequenceKeypoint::new(0.0, 0.0, 0.0), NumberSequenceKeypoint::new(1.0, 0.0, 0.0)] }.into(),
		VariantType::ColorSequence => ColorSequence { keypoints: vec![ColorSequenceKeypoint::new(0.0, Color3::new(1.0, 1.0, 1.0)), ColorSequenceKeypoint::new(1.0, Color3::new(1.0, 1.0, 1.0))] }.into(),
		VariantType::NumberRange => NumberRange::new(0.0, 0.0).into(),
		VariantType::Rect => Rect::new(Vector2::new(0.0, 0.0), Vector2::new(0.0, 0.0)).into(),
		_ => return None,
	})
}

/// `json` as a value of type `ty` (the tagged form, or the shorthand for the type).
pub(crate) fn parse(json: &Value, ty: VariantType, enumeration: Option<&str>, refs: &dyn Fn(&str) -> Option<Ref>) -> Result<Variant, ValueError> {
	let refuse = || ValueError::new("bad_value", format!("{json} is not {}", expected(ty, enumeration))).expecting(expected(ty, enumeration));
	// an enum item as `get` returns it, with its name: the number and the name must name one item
	if let Value::Object(map) = json
		&& ty == VariantType::Enum
		&& map.len() == 2
		&& map.contains_key("Enum")
		&& let Some(name) = map.get("name")
	{
		let item = enum_item(&map["Enum"], enumeration)?;
		if enum_item(name, enumeration)? != item {
			return Err(ValueError::new("bad_value", format!("{json}: the number and the name are two items")).expecting(expected(ty, enumeration)));
		}
		return Ok(Variant::Enum(item));
	}
	// CFrame.lookAt(eye, target), as a Roblox client places it
	if let Value::Object(map) = json
		&& matches!(ty, VariantType::CFrame | VariantType::OptionalCFrame)
		&& map.len() == 1
		&& let Some(look) = map.get("lookAt")
	{
		let cframe = look_at(look).ok_or_else(refuse)?;
		return Ok(if ty == VariantType::OptionalCFrame { Variant::OptionalCFrame(Some(cframe)) } else { Variant::CFrame(cframe) });
	}
	// the tagged form: one key naming the type
	if let Value::Object(map) = json
		&& map.len() == 1
	{
		let (tag, inner) = map.iter().next().expect("one key");
		if tag == "Ref" {
			return match inner {
				Value::Null => Ok(Variant::Ref(Ref::none())),
				Value::String(name) => refs(name).map(Variant::Ref).ok_or_else(|| ValueError::new("unknown_ref", format!("no instance {name:?}"))),
				_ => Err(refuse()),
			};
		}
		if tag == "Enum" && ty == VariantType::Enum {
			return enum_item(inner, enumeration).map(Variant::Enum);
		}
		let value: Variant = serde_json::from_value(json.clone()).map_err(|error| ValueError::new("bad_value", format!("{json}: {error}")).expecting(expected(ty, enumeration)))?;
		return coerce(value, ty);
	}
	let value = match (ty, json) {
		(VariantType::Bool, Value::Bool(flag)) => Variant::Bool(*flag),
		(VariantType::Float32, Value::Number(number)) => Variant::Float32(number.as_f64().unwrap_or_default() as f32),
		(VariantType::Float64, Value::Number(number)) => Variant::Float64(number.as_f64().unwrap_or_default()),
		(VariantType::Int32, Value::Number(number)) => Variant::Int32(number.as_f64().unwrap_or_default().round() as i32),
		(VariantType::Int64, Value::Number(number)) => Variant::Int64(number.as_f64().unwrap_or_default().round() as i64),
		(VariantType::String, Value::String(text)) => Variant::String(text.clone()),
		(VariantType::Vector3, _) => match numbers(json).as_deref() {
			Some(&[x, y, z]) => Vector3::new(x, y, z).into(),
			_ => return Err(refuse()),
		},
		(VariantType::Vector2, _) => match numbers(json).as_deref() {
			Some(&[x, y]) => Vector2::new(x, y).into(),
			_ => return Err(refuse()),
		},
		(VariantType::Color3 | VariantType::Color3uint8, _) => {
			let color = match json {
				Value::String(text) => hex_color(text).ok_or_else(refuse)?,
				_ => match numbers(json).as_deref() {
					Some(&[r, g, b]) => Color3::new(r, g, b),
					_ => return Err(refuse()),
				},
			};
			coerce(color.into(), ty)?
		}
		(VariantType::CFrame | VariantType::OptionalCFrame, _) => {
			let cframe = match numbers(json).as_deref() {
				Some(&[x, y, z]) => CFrame::new(Vector3::new(x, y, z), Matrix3::identity()),
				Some(&[x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22]) => CFrame::new(Vector3::new(x, y, z), Matrix3::new(Vector3::new(r00, r01, r02), Vector3::new(r10, r11, r12), Vector3::new(r20, r21, r22))),
				_ => return Err(refuse()),
			};
			if ty == VariantType::OptionalCFrame { Variant::OptionalCFrame(Some(cframe)) } else { Variant::CFrame(cframe) }
		}
		(VariantType::Enum, _) => Variant::Enum(enum_item(json, enumeration)?),
		(VariantType::BrickColor, Value::String(name)) => BrickColor::from_name(name).ok_or_else(refuse)?.into(),
		(VariantType::BrickColor, Value::Number(number)) => number.as_u64().and_then(|number| u16::try_from(number).ok()).and_then(BrickColor::from_number).ok_or_else(refuse)?.into(),
		(VariantType::UDim2, _) => match (numbers(json).as_deref(), json.as_array().map(|items| items.iter().map(numbers).collect::<Option<Vec<_>>>())) {
			(Some(&[xs, xo, ys, yo]), _) => UDim2::new(UDim::new(xs, xo.round() as i32), UDim::new(ys, yo.round() as i32)).into(),
			(_, Some(Some(pairs))) if pairs.len() == 2 && pairs.iter().all(|pair| pair.len() == 2) => UDim2::new(UDim::new(pairs[0][0], pairs[0][1].round() as i32), UDim::new(pairs[1][0], pairs[1][1].round() as i32)).into(),
			_ => return Err(refuse()),
		},
		(VariantType::UDim, _) => match numbers(json).as_deref() {
			Some(&[scale, offset]) => UDim::new(scale, offset.round() as i32).into(),
			_ => return Err(refuse()),
		},
		(VariantType::Ref, Value::Null) => Variant::Ref(Ref::none()),
		(VariantType::Ref, Value::String(name)) => Variant::Ref(refs(name).ok_or_else(|| ValueError::new("unknown_ref", format!("no instance {name:?}")))?),
		(VariantType::Content, Value::String(text)) => if text.trim().is_empty() { Content::none() } else { Content::from_uri(text.as_str()) }.into(),
		(VariantType::ContentId, Value::String(text)) => ContentId::from(text.as_str()).into(),
		(ty, json) => match sample(ty) {
			Some(sample) => super::playback::variant(json, Some(&sample)).map_err(|error| ValueError::new("bad_value", error.to_string()).expecting(expected(ty, enumeration)))?,
			None => return Err(refuse()),
		},
	};
	Ok(value)
}

/// `{"eye": [x, y, z], "target": [x, y, z]}` as the CFrame `CFrame.lookAt(eye, target)` makes, the camera a render's
/// `lookAt` places; None for anything else.
fn look_at(json: &Value) -> Option<CFrame> {
	let map = json.as_object()?;
	if map.keys().any(|key| key != "eye" && key != "target") {
		return None;
	}
	let point = |key: &str| match numbers(map.get(key)?).as_deref() {
		Some(&[x, y, z]) if x.is_finite() && y.is_finite() && z.is_finite() => Some([x, y, z]),
		_ => None,
	};
	let camera = crate::render::camera::CameraSpec::LookAt { eye: point("eye")?, target: point("target")?, fov: 70.0 }.place(None, 1, 1);
	let c = camera.cframe_components();
	Some(CFrame::new(Vector3::new(c[0], c[1], c[2]), Matrix3::new(Vector3::new(c[3], c[4], c[5]), Vector3::new(c[6], c[7], c[8]), Vector3::new(c[9], c[10], c[11]))))
}

/// `value` as type `ty` where one converts to the other losslessly or as a file would (a Color3 to the Color3uint8
/// a part stores, rounded), else `bad_value`.
fn coerce(value: Variant, ty: VariantType) -> Result<Variant, ValueError> {
	if value.ty() == ty {
		return Ok(value);
	}
	let shown = format!("{:?}", value.ty());
	Ok(match (value, ty) {
		(Variant::Color3(color), VariantType::Color3uint8) => Variant::Color3uint8(Color3uint8::from(color)),
		(Variant::Color3uint8(color), VariantType::Color3) => Variant::Color3(Color3::from(color)),
		(Variant::BrickColor(brick), VariantType::Color3uint8) => Variant::Color3uint8(brick.to_color3uint8()),
		(Variant::BrickColor(brick), VariantType::Color3) => Variant::Color3(Color3::from(brick.to_color3uint8())),
		(Variant::Float64(number), VariantType::Float32) => Variant::Float32(number as f32),
		(Variant::Float32(number), VariantType::Float64) => Variant::Float64(number as f64),
		(Variant::Int32(number), VariantType::Float32) => Variant::Float32(number as f32),
		(Variant::Int32(number), VariantType::Float64) => Variant::Float64(number as f64),
		(Variant::Int64(number), VariantType::Int32) => Variant::Int32(number as i32),
		(Variant::Int32(number), VariantType::Int64) => Variant::Int64(number as i64),
		(Variant::CFrame(cframe), VariantType::OptionalCFrame) => Variant::OptionalCFrame(Some(cframe)),
		(Variant::ContentId(id), VariantType::Content) => if id.as_str().trim().is_empty() { Content::none() } else { Content::from_uri(id.as_str()) }.into(),
		(Variant::EnumItem(item), VariantType::Enum) => Variant::Enum(Enum::from_u32(item.value)),
		_ => return Err(ValueError::new("bad_value", format!("a {shown} is not {}", expected(ty, None))).expecting(expected(ty, None))),
	})
}

/// A value as `get` returns it: the tagged form, a Ref as the protocol's ref string (`refs`), a Color3uint8 as the
/// Color3 it is.
pub(crate) fn to_json(value: &Variant, refs: &mut dyn FnMut(Ref) -> Option<String>) -> Value {
	match value {
		Variant::Ref(referent) => json!({ "Ref": if referent.is_none() { None } else { refs(*referent) } }),
		Variant::Color3uint8(color) => {
			let color = Color3::from(*color);
			json!({ "Color3": [color.r, color.g, color.b] })
		}
		Variant::Attributes(attributes) => {
			let map: serde_json::Map<String, Value> = attributes.iter().map(|(name, value)| (name.clone(), to_json(value, refs))).collect();
			json!({ "Attributes": map })
		}
		other => serde_json::to_value(other).unwrap_or_else(|error| json!({ "unreadable": error.to_string() })),
	}
}

/// The items of `Enum.<enumeration>` by name, in the order of their numbers.
fn enum_items(enumeration: &str) -> Vec<&'static str> {
	let Some(descriptor) = props::database().enums.get(enumeration) else {
		return Vec::new();
	};
	let mut items: Vec<(&'static str, u32)> = descriptor.items.iter().map(|(name, value)| (*name, *value)).collect();
	items.sort_by_key(|&(name, value)| (value, name));
	items.into_iter().map(|(name, _)| name).collect()
}

/// The name of item `value` of `Enum.<enumeration>` (the first by name when two share the number).
fn enum_item_name(enumeration: &str, value: u32) -> Option<&'static str> {
	props::database().enums.get(enumeration)?.items.iter().filter(|(_, item)| **item == value).map(|(name, _)| *name).min()
}

/// [`to_json`] of the value `class` stores under `stored`: an enum item with its name too (`{"Enum": 0, "name":
/// "Ball"}`), which `set` takes back.
pub(crate) fn property_json(class: &str, stored: &str, value: &Variant, refs: &mut dyn FnMut(Ref) -> Option<String>) -> Value {
	let mut json = to_json(value, refs);
	if let Variant::Enum(item) = value
		&& let Some(descriptor) = class_of(class).ok().and_then(|class| find(class, stored))
		&& let DataType::Enum(enumeration) = &descriptor.data_type
		&& let Some(name) = enum_item_name(enumeration, item.to_u32())
	{
		json["name"] = json!(name);
	}
	json
}

/// The stored name `get` reads for `name` on `class` (`Size` for `size`, `Use2022MaterialsXml` for `Use2022Materials`,
/// `MeshContent` for `MeshId`), or None for a derived or unknown name.
pub(crate) fn stored_name(class: &str, name: &str) -> Result<Option<&'static str>, ValueError> {
	let class = class_of(class)?;
	if DERIVED.iter().any(|(derived, owner)| *derived == name && props::class_is_a(class.name, owner)) || (name == "BrickColor" && props::class_is_a(class.name, "BasePart")) {
		return Ok(None);
	}
	let property = find(class, name).ok_or_else(|| unknown_property(class, name))?;
	Ok(match route(class, property) {
		Route::Direct(stored) => Some(stored.name),
		Route::Migrate(_, _, to) => Some(to.name),
		Route::NotStored => None,
	})
}

/// What `get` says of a derived name on `instance` (Position, Orientation, Rotation, BrickColor, Name, Parent), or
/// None when `name` is not one there.
pub(crate) fn derived(instance: &Instance, name: &str, refs: &mut dyn FnMut(Ref) -> Option<String>) -> Option<Value> {
	let part = props::is_a(instance, "BasePart");
	let cframe = || props::cframe(instance, "CFrame").unwrap_or(Affine3A::IDENTITY);
	Some(match name {
		"Name" => json!({ "String": instance.name }),
		"ClassName" => json!({ "String": instance.class.as_str() }),
		"Parent" => to_json(&Variant::Ref(instance.parent()), refs),
		"Position" if part => json!({ "Vector3": Vec3::from(cframe().translation).to_array() }),
		"Orientation" if part => json!({ "Vector3": orientation_of(cframe().matrix3.into()).to_array() }),
		"Rotation" if part => {
			let (x, y, z) = Mat3::from(cframe().matrix3).to_euler(EulerRot::XYZ);
			json!({ "Vector3": [x.to_degrees(), y.to_degrees(), z.to_degrees()] })
		}
		"BrickColor" if part => {
			let color = match props::get(instance, "Color") {
				Some(Variant::Color3uint8(color)) => *color,
				Some(Variant::Color3(color)) => Color3uint8::from(*color),
				_ => Color3uint8::new(163, 162, 165),
			};
			json!({ "BrickColor": nearest_brick(color) as u32 })
		}
		_ => return None,
	})
}

/// The palette's BrickColor nearest a colour, by its number.
fn nearest_brick(color: Color3uint8) -> u16 {
	let distance = |brick: &BrickColor| {
		let rgb = brick.to_color3uint8();
		[(rgb.r, color.r), (rgb.g, color.g), (rgb.b, color.b)].iter().map(|&(a, b)| (a as i32 - b as i32).pow(2)).sum::<i32>()
	};
	(1..=1032u16).filter_map(|number| BrickColor::from_number(number).map(|brick| (number, brick))).min_by_key(|(_, brick)| distance(brick)).map_or(194, |(number, _)| number)
}

/// A class's default for a stored name (the reflection database's), as `get` reports one the instance lacks.
pub(crate) fn default(class: &str, name: &str) -> Option<&'static Variant> {
	let database = props::database();
	database.classes.get(class).and_then(|descriptor| database.find_default_property(descriptor, name))
}

/// An attribute's value: `true`, a number (a double, as Roblox keeps them), text, `[x, y, z]` (a Vector3) or a tagged
/// value; None (null) removes it.
pub(crate) fn attribute(json: &Value) -> Result<Option<Variant>, ValueError> {
	Ok(Some(match json {
		Value::Null => return Ok(None),
		Value::Bool(flag) => Variant::Bool(*flag),
		Value::Number(number) => Variant::Float64(number.as_f64().unwrap_or_default()),
		Value::String(text) => Variant::String(text.clone()),
		Value::Array(_) => match numbers(json).as_deref() {
			Some(&[x, y, z]) => Vector3::new(x, y, z).into(),
			_ => return Err(ValueError::new("bad_value", format!("attribute {json}: an array is a Vector3, [x, y, z]"))),
		},
		Value::Object(_) => serde_json::from_value(json.clone()).map_err(|error| ValueError::new("bad_value", format!("attribute {json}: {error}")))?,
	}))
}

/// Every property of `class` the API gets and sets by its own name (no alias, nothing unstored), the class's own first
/// and each class's by name: its descriptor, the class it comes from and the name it is stored under.
fn listed(class: &'static ClassDescriptor<'static>) -> Vec<(&'static PropertyDescriptor<'static>, &'static str, &'static str)> {
	let database = props::database();
	let mut properties = Vec::new();
	let mut seen = std::collections::HashSet::new();
	for owner in database.superclasses_iter(class) {
		let mut own: Vec<_> = owner.properties.values().collect();
		own.sort_by_key(|property| property.name);
		for property in own {
			if matches!(property.kind, PropertyKind::Alias { .. }) || !seen.insert(property.name) {
				continue;
			}
			match route(class, property) {
				Route::Direct(stored) | Route::Migrate(_, _, stored) => properties.push((property, owner.name, stored.name)),
				Route::NotStored => {}
			}
		}
	}
	properties
}

/// The names [`listed`] gives `class`: what `get` with `"all"` reads besides the derived ones.
pub(crate) fn listed_names(class: &str) -> Result<Vec<&'static str>, ValueError> {
	Ok(listed(class_of(class)?).into_iter().map(|(property, _, _)| property.name).collect())
}

/// Properties a brief `describe` leaves out although scripts read them: neither drawn nor commonly scripted (editing
/// locks, physics and audio switches, VR).
const NOT_BRIEF: [&str; 8] = ["Locked", "RootPriority", "AudioCanCollide", "EnableFluidForces", "PivotOffset", "HeadLocked", "HeadScale", "VRTiltAndRollEnabled"];

/// Whether a brief `describe` keeps `property` (of `owner`): what is drawn or commonly scripted. It leaves out what
/// scripts cannot read, what is deprecated or hidden (`brickColor`, `FormFactor`, `Velocity`, the surface inputs and
/// their params), Instance's own bookkeeping (`Archivable`, `Tags`, `Attributes`, `Capabilities`; Name and Parent are
/// derived names) and [`NOT_BRIEF`].
fn brief(property: &PropertyDescriptor<'static>, owner: &str) -> bool {
	use rbx_reflection::PropertyTag;
	!matches!(property.scriptability, Scriptability::None | Scriptability::Write)
		&& ![PropertyTag::Deprecated, PropertyTag::Hidden, PropertyTag::NotScriptable].iter().any(|tag| property.tags.contains(tag))
		&& owner != "Instance"
		&& !NOT_BRIEF.contains(&property.name)
		&& !["SurfaceInput", "ParamA", "ParamB"].iter().any(|suffix| property.name.ends_with(suffix))
}

/// `describe`: a class's properties as the API sets and gets them (docs/scene.md); `brief`, only those [`brief`] keeps.
pub(crate) fn describe(class: &str, brief_only: bool) -> Result<Value, ValueError> {
	let descriptor = class_of(class)?;
	let mut properties = Vec::new();
	let mut omitted = 0;
	for (property, owner, stored) in listed(descriptor) {
		if brief_only && !brief(property, owner) {
			omitted += 1;
			continue;
		}
		let (ty, enumeration) = match &property.data_type {
			DataType::Enum(name) => ("Enum".to_string(), Some(*name)),
			other => (format!("{:?}", other.ty()), None),
		};
		// read and write: what a Roblox script may do with it; the API gets and sets every listed property
		let read = !matches!(property.scriptability, Scriptability::None | Scriptability::Write);
		let write = !matches!(property.scriptability, Scriptability::None | Scriptability::Read);
		let mut entry = json!({ "name": property.name, "type": ty, "from": owner, "read": read, "write": write });
		if let Some(name) = enumeration {
			entry["enum"] = json!(name);
			entry["items"] = json!(enum_items(name));
		}
		if stored != property.name {
			entry["stored"] = json!(stored);
		}
		if let Some(value) = default(class, stored) {
			entry["default"] = property_json(class, stored, value, &mut |_| None);
		}
		properties.push(entry);
	}
	let derived: Vec<&str> = DERIVED.iter().filter(|(_, owner)| props::class_is_a(class, owner)).map(|(name, _)| *name).chain(props::class_is_a(class, "BasePart").then_some("BrickColor")).collect();
	let mut reply = json!({ "class": descriptor.name, "superclass": descriptor.superclass, "props": properties, "derived": derived });
	if brief_only {
		reply["omitted"] = json!(omitted);
	}
	Ok(reply)
}

#[cfg(test)]
mod tests {
	use super::*;
	use rbx_dom_weak::InstanceBuilder;

	fn part() -> Instance {
		let mut dom = rbx_dom_weak::WeakDom::new(InstanceBuilder::new("Part"));
		let root = dom.root_ref();
		dom.root_mut().properties.insert(ustr("CFrame"), Variant::CFrame(CFrame::new(Vector3::new(1.0, 2.0, 3.0), Matrix3::identity())));
		// (an Instance is only made inside a dom: take it out of one)
		let (_, mut instances) = dom.into_raw();
		instances.remove(&root).unwrap()
	}

	fn instance(class: &str) -> Instance {
		let dom = rbx_dom_weak::WeakDom::new(InstanceBuilder::new(class));
		let root = dom.root_ref();
		let (_, mut instances) = dom.into_raw();
		instances.remove(&root).unwrap()
	}

	fn no_refs(_: &str) -> Option<Ref> {
		None
	}

	/// The one stored property `set` writes.
	fn set(instance: &Instance, name: &str, json: Value) -> (String, Variant, Vec<String>) {
		match convert(instance, name, &json, &no_refs).unwrap_or_else(|error| panic!("{name} = {json}: {error:?}")) {
			Write::Props { set, clear } => {
				assert_eq!(set.len(), 1);
				(set[0].0.to_string(), set[0].1.clone(), clear.iter().map(|name| name.to_string()).collect())
			}
			other => panic!("{other:?}"),
		}
	}

	fn error(instance: &Instance, name: &str, json: Value) -> ValueError {
		convert(instance, name, &json, &no_refs).expect_err("refused")
	}

	#[test]
	fn vectors_take_the_tagged_form_and_the_shorthand() {
		let part = part();
		for json in [json!({"Vector3": [4, 1, 2]}), json!([4, 1, 2])] {
			assert_eq!(set(&part, "Size", json), ("Size".into(), Variant::Vector3(Vector3::new(4.0, 1.0, 2.0)), vec![]));
		}
		// a file's own name for it is stored under the canonical one, as rbx_binary reads it back
		assert_eq!(set(&part, "size", json!([1, 1, 1])).0, "Size");
		assert_eq!(error(&part, "Size", json!([1, 2])).code, "bad_value");
		assert_eq!(error(&part, "Size", json!("big")).expected.as_deref(), Some(expected(VariantType::Vector3, None).as_str()));
	}

	#[test]
	fn a_parts_color_is_stored_as_a_file_stores_it() {
		let part = part();
		let red = Variant::Color3uint8(Color3uint8::new(255, 0, 0));
		for json in [json!({"Color3": [1, 0, 0]}), json!([1, 0, 0]), json!("#ff0000"), json!({"Color3uint8": [255, 0, 0]})] {
			assert_eq!(set(&part, "Color", json), ("Color".into(), red.clone(), vec![]));
		}
		// rounded as a file rounds it
		assert_eq!(set(&part, "Color", json!([0.5, 0.25, 0.0])).1, Variant::Color3uint8(Color3uint8::from(Color3::new(0.5, 0.25, 0.0))));
		// a BrickColor becomes the Color it names, by name or number
		let blue = BrickColor::from_name("Bright blue").unwrap().to_color3uint8();
		assert_eq!(set(&part, "BrickColor", json!("Bright blue")), ("Color".into(), Variant::Color3uint8(blue), vec!["BrickColor".into()]));
		assert_eq!(set(&part, "BrickColor", json!(23)).1, Variant::Color3uint8(blue));
		assert_eq!(set(&part, "BrickColor", json!({"BrickColor": 23})).1, Variant::Color3uint8(blue));
		assert_eq!(error(&part, "BrickColor", json!("Not a colour")).code, "bad_value");
		// a Light's Color is a Color3 in files
		let light = instance("PointLight");
		assert_eq!(set(&light, "Color", json!([1, 0.5, 0])).1, Variant::Color3(Color3::new(1.0, 0.5, 0.0)));
		// get gives the Color3 back
		assert_eq!(to_json(&red, &mut |_| None), json!({"Color3": [1.0, 0.0, 0.0]}));
	}

	#[test]
	fn material_service_switch_is_stored_under_the_name_files_use() {
		let service = instance("MaterialService");
		assert_eq!(set(&service, "Use2022Materials", json!(false)), ("Use2022MaterialsXml".into(), Variant::Bool(false), vec!["Use2022Materials".into()]));
		assert_eq!(set(&service, "Use2022MaterialsXml", json!(true)), ("Use2022MaterialsXml".into(), Variant::Bool(true), vec![]));
		assert_eq!(stored_name("MaterialService", "Use2022Materials").unwrap(), Some("Use2022MaterialsXml"));
	}

	#[test]
	fn content_ids_are_kept_in_their_content_property() {
		let mesh = instance("MeshPart");
		let (name, value, clear) = set(&mesh, "MeshId", json!("rbxassetid://123"));
		assert_eq!((name.as_str(), value, clear), ("MeshContent", Variant::Content(Content::from_uri("rbxassetid://123")), vec!["MeshId".to_string()]));
		assert_eq!(set(&mesh, "MeshContent", json!("")).1, Variant::Content(Content::none()));
		let decal = instance("Decal");
		assert_eq!(set(&decal, "Texture", json!("rbxasset://textures/x.png")).0, "TextureContent");
	}

	#[test]
	fn enums_take_a_number_a_name_or_a_path() {
		let part = part();
		let ball = Variant::Enum(Enum::from_u32(0));
		for json in [json!(0), json!("Ball"), json!("Enum.PartType.Ball"), json!({"Enum": 0}), json!({"Enum": "Ball"})] {
			assert_eq!(set(&part, "Shape", json.clone()), ("Shape".into(), ball.clone(), vec![]), "{json}");
		}
		assert_eq!(set(&part, "Material", json!("Neon")).1, Variant::Enum(Enum::from_u32(288)));
		let wrong = error(&part, "Material", json!("Neonn"));
		assert_eq!((wrong.code, wrong.hint.as_deref()), ("bad_value", Some("Neon")));
		assert_eq!(error(&part, "Shape", json!("Enum.Material.Neon")).code, "bad_value");
		assert_eq!(error(&part, "Shape", json!(99)).code, "bad_value");
		// what get returns, the item's name with its number, reads back; a number and a name of two items do not
		let shown = property_json("Part", "Shape", &ball, &mut |_| None);
		assert_eq!(shown, json!({"Enum": 0, "name": "Ball"}));
		assert_eq!(set(&part, "Shape", shown).1, ball);
		assert_eq!(error(&part, "Shape", json!({"Enum": 0, "name": "Block"})).code, "bad_value");
		assert_eq!(property_json("Part", "Material", &Variant::Enum(Enum::from_u32(288)), &mut |_| None), json!({"Enum": 288, "name": "Neon"}));
	}

	/// `{"lookAt": {"eye", "target"}}` sets any CFrame as `CFrame.lookAt` does, which is how a render's lookAt camera
	/// is placed.
	#[test]
	fn a_cframe_takes_a_look_at() {
		let camera = instance("Camera");
		let (name, value, _) = set(&camera, "CFrame", json!({"lookAt": {"eye": [8, 6, 10], "target": [0, 1, 0]}}));
		assert_eq!(name, "CFrame");
		let Variant::CFrame(cframe) = value else { panic!("{value:?}") };
		let placed = crate::render::camera::CameraSpec::LookAt { eye: [8.0, 6.0, 10.0], target: [0.0, 1.0, 0.0], fov: 70.0 }.place(None, 4, 3);
		let o = cframe.orientation;
		assert_eq!([cframe.position.x, cframe.position.y, cframe.position.z, o.x.x, o.x.y, o.x.z, o.y.x, o.y.y, o.y.z, o.z.x, o.z.y, o.z.z], placed.cframe_components());
		// it looks down its -Z at the target
		let look = -Vec3::new(o.x.z, o.y.z, o.z.z);
		assert!(look.abs_diff_eq((Vec3::new(0.0, 1.0, 0.0) - Vec3::new(8.0, 6.0, 10.0)).normalize(), 1e-6));
		assert!(matches!(set(&part(), "PivotOffset", json!({"lookAt": {"eye": [0, 0, 0], "target": [0, 0, -1]}})).1, Variant::CFrame(_)));
		for wrong in [json!({"lookAt": {"eye": [0, 0, 0]}}), json!({"lookAt": {"eye": [0, 0, 0], "target": [1, 0, 0], "up": [0, 1, 0]}}), json!({"lookAt": [0, 0, 0]})] {
			assert_eq!(error(&camera, "CFrame", wrong.clone()).code, "bad_value", "{wrong}");
		}
		assert_eq!(error(&camera, "FieldOfView", json!({"lookAt": {"eye": [0, 0, 0], "target": [1, 0, 0]}})).code, "bad_value");
	}

	/// A field of view set on an instance is kept in Roblox's 1-120 degrees, as `r-object render`'s playback writes it.
	#[test]
	fn a_field_of_view_is_kept_in_robloxs_range() {
		for (class, property) in [("Camera", "FieldOfView"), ("ViewportFrame", "CameraFieldOfView")] {
			let instance = instance(class);
			for (given, held) in [(json!(150), 120.0), (json!(0.5), 1.0), (json!(70), 70.0), (json!({"Float32": 130}), 120.0)] {
				assert_eq!(set(&instance, property, given.clone()), (property.to_string(), Variant::Float32(held), vec![]), "{class}.{property} = {given}");
			}
		}
		// other numbers are not limited
		assert_eq!(set(&part(), "Transparency", json!(150)).1, Variant::Float32(150.0));
	}

	#[test]
	fn cframes_take_a_position_twelve_numbers_or_the_tagged_form() {
		let part = part();
		let (_, value, _) = set(&part, "CFrame", json!([1, 2, 3]));
		assert_eq!(value, Variant::CFrame(CFrame::new(Vector3::new(1.0, 2.0, 3.0), Matrix3::identity())));
		// x y z R00 R01 R02 R10 .. R22: a quarter turn about Y has R02 = 1 and R20 = -1
		let (_, value, _) = set(&part, "CFrame", json!([1, 2, 3, 0, 0, 1, 0, 1, 0, -1, 0, 0]));
		let Variant::CFrame(turned) = value.clone() else { panic!() };
		assert_eq!((turned.orientation.x, turned.orientation.z), (Vector3::new(0.0, 0.0, 1.0), Vector3::new(-1.0, 0.0, 0.0)));
		// the tagged form, rows of the rotation in "orientation": what get returns, read back the same
		let tagged = to_json(&value, &mut |_| None);
		assert_eq!(tagged, json!({"CFrame": {"position": [1.0, 2.0, 3.0], "orientation": [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]}}));
		assert_eq!(set(&part, "CFrame", tagged).1, value);
	}

	#[test]
	fn udim2_and_sequences_take_their_shorthand() {
		let frame = instance("Frame");
		let size = Variant::UDim2(UDim2::new(UDim::new(0.5, 10), UDim::new(1.0, -4)));
		assert_eq!(set(&frame, "Size", json!([0.5, 10, 1, -4])).1, size);
		assert_eq!(set(&frame, "Size", json!([[0.5, 10], [1, -4]])).1, size);
		assert_eq!(to_json(&size, &mut |_| None), json!({"UDim2": [[0.5, 10], [1.0, -4]]}));
		let emitter = instance("ParticleEmitter");
		let (_, value, _) = set(&emitter, "Transparency", json!([[0, 0, 0], [1, 1, 0]]));
		assert!(matches!(value, Variant::NumberSequence(ref sequence) if sequence.keypoints.len() == 2));
		assert!(matches!(set(&emitter, "Lifetime", json!([1, 2])).1, Variant::NumberRange(_)));
	}

	#[test]
	fn refs_resolve_through_the_table() {
		let model = instance("Model");
		let target = Ref::new();
		let refs = |name: &str| (name == "i1").then_some(target);
		for json in [json!("i1"), json!({"Ref": "i1"})] {
			assert_eq!(convert(&model, "PrimaryPart", &json, &refs).unwrap(), Write::Props { set: vec![(ustr("PrimaryPart"), Variant::Ref(target))], clear: vec![] });
		}
		assert_eq!(convert(&model, "PrimaryPart", &json!(null), &refs).unwrap(), Write::Props { set: vec![(ustr("PrimaryPart"), Variant::Ref(Ref::none()))], clear: vec![] });
		assert_eq!(convert(&model, "PrimaryPart", &json!("i2"), &refs).unwrap_err().code, "unknown_ref");
		assert_eq!(convert(&model, "Parent", &json!("i1"), &refs).unwrap(), Write::Parent(target));
		assert_eq!(convert(&model, "Name", &json!("Car"), &refs).unwrap(), Write::Name("Car".into()));
		let mut names = |referent: Ref| (referent == target).then(|| "i1".to_string());
		assert_eq!(to_json(&Variant::Ref(target), &mut names), json!({"Ref": "i1"}));
		assert_eq!(to_json(&Variant::Ref(Ref::none()), &mut names), json!({"Ref": null}));
	}

	/// Orientation (Y, then X, then Z) and Rotation (X, then Y, then Z) against matrices worked by hand.
	#[test]
	fn orientation_and_rotation_set_the_cframe() {
		let part = part();
		let close = |a: Mat3, b: Mat3| a.abs_diff_eq(b, 1e-6);
		// a quarter turn about Y alone: x goes to -z
		let quarter_y = Mat3::from_cols(Vec3::new(0.0, 0.0, -1.0), Vec3::Y, Vec3::new(1.0, 0.0, 0.0));
		assert!(close(orientation(Vec3::new(0.0, 90.0, 0.0)), quarter_y));
		// 90 about X then the Y turn applied outside it (Y * X): the part's up (+y) goes to +z, then to +x
		let both = orientation(Vec3::new(90.0, 90.0, 0.0));
		assert!((both * Vec3::Y).abs_diff_eq(Vec3::X, 1e-6), "{both}");
		// Rotation's order is X * Y: +y about Y stays, then 90 about X takes it to +z
		let rotated = rotation(Vec3::new(90.0, 90.0, 0.0));
		assert!((rotated * Vec3::Y).abs_diff_eq(Vec3::Z, 1e-6), "{rotated}");
		for degrees in [Vec3::new(10.0, 20.0, 30.0), Vec3::new(-45.0, 170.0, 5.0)] {
			assert!(orientation_of(orientation(degrees)).abs_diff_eq(degrees, 1e-3));
		}
		// Position keeps the rotation, Orientation the position
		let Write::Props { set, .. } = convert(&part, "Position", &json!([5, 6, 7]), &no_refs).unwrap() else { panic!() };
		assert_eq!(set[0], (ustr("CFrame"), Variant::CFrame(CFrame::new(Vector3::new(5.0, 6.0, 7.0), Matrix3::identity()))));
		let Write::Props { set, .. } = convert(&part, "Orientation", &json!([0, 90, 0]), &no_refs).unwrap() else { panic!() };
		let Variant::CFrame(turned) = &set[0].1 else { panic!() };
		assert_eq!(turned.position, Vector3::new(1.0, 2.0, 3.0));
		assert!(close(props::to_affine(turned).matrix3.into(), quarter_y));
		assert_eq!(derived(&part, "Position", &mut |_| None), Some(json!({"Vector3": [1.0, 2.0, 3.0]})));
	}

	#[test]
	fn unknown_names_get_a_hint() {
		let part = part();
		let colour = error(&part, "Colour", json!([1, 0, 0]));
		assert_eq!((colour.code, colour.hint.as_deref()), ("unknown_property", Some("Color")));
		assert_eq!(error(&part, "transparency", json!(1)).hint.as_deref(), Some("Transparency"));
		let prat = unknown_class("Prat");
		assert_eq!((prat.code, prat.hint.as_deref()), ("unknown_class", Some("Part")));
		// computed, never stored
		assert_eq!(error(&part, "Mass", json!(1)).code, "read_only");
		assert_eq!(error(&part, "ClassName", json!("Model")).code, "read_only");
		assert_eq!(error(&part, "Anchored", json!(1)).code, "bad_value");
	}

	#[test]
	fn attributes_take_plain_json() {
		assert_eq!(attribute(&json!(true)).unwrap(), Some(Variant::Bool(true)));
		assert_eq!(attribute(&json!(2)).unwrap(), Some(Variant::Float64(2.0)));
		assert_eq!(attribute(&json!({"Color3": [1, 0, 0]})).unwrap(), Some(Variant::Color3(Color3::new(1.0, 0.0, 0.0))));
		assert_eq!(attribute(&json!(null)).unwrap(), None);
	}

	#[test]
	fn describe_lists_what_set_takes() {
		let described = describe("Part", false).unwrap();
		assert_eq!(described["superclass"], json!("FormFactorPart"));
		let props = described["props"].as_array().unwrap();
		let material = props.iter().find(|entry| entry["name"] == "Material").unwrap();
		assert_eq!((material["type"].as_str(), material["enum"].as_str(), &material["default"]), (Some("Enum"), Some("Material"), &json!({"Enum": 256, "name": "Plastic"})));
		// an enum's items by name, in the order of their numbers
		let shape = props.iter().find(|entry| entry["name"] == "Shape").unwrap();
		assert_eq!(shape["items"][0], json!("Ball"));
		assert!(material["items"].as_array().unwrap().contains(&json!("Neon")));
		let color = props.iter().find(|entry| entry["name"] == "Color").unwrap();
		assert_eq!(color["default"], json!({"Color3": [163.0 / 255.0f32, 162.0 / 255.0f32, 165.0 / 255.0f32]}));
		assert_eq!((&color["read"], &color["write"]), (&json!(true), &json!(true)));
		// stored, so the API gets and sets it, but no script can
		let capabilities = props.iter().find(|entry| entry["name"] == "Capabilities").unwrap();
		assert_eq!((&capabilities["read"], &capabilities["write"]), (&json!(false), &json!(false)));
		assert!(props.iter().all(|entry| entry["name"] != "Color3uint8" && entry["name"] != "Position"));
		assert!(described["derived"].as_array().unwrap().contains(&json!("Position")));
		assert!(described.get("omitted").is_none());
		assert_eq!(describe("Prat", false).unwrap_err().code, "unknown_class");
	}

	/// A brief describe keeps what is drawn or commonly scripted, and says how many it left out.
	#[test]
	fn a_brief_describe_keeps_what_is_drawn_or_scripted() {
		let full = describe("Part", false).unwrap();
		let brief = describe("Part", true).unwrap();
		let names = |described: &Value| described["props"].as_array().unwrap().iter().map(|entry| entry["name"].as_str().unwrap().to_string()).collect::<Vec<_>>();
		let kept = names(&brief);
		for name in ["Shape", "Size", "CFrame", "Color", "Material", "MaterialVariant", "Transparency", "Reflectance", "CastShadow", "Anchored", "CanCollide", "TopSurface"] {
			assert!(kept.iter().any(|kept| kept == name), "{name} kept: {kept:?}");
		}
		for name in ["Capabilities", "HistoryId", "SourceAssetId", "UniqueId", "Archivable", "Tags", "Attributes", "TopSurfaceInput", "TopParamA", "brickColor", "FormFactor", "Velocity", "Locked", "PivotOffset"] {
			assert!(!kept.iter().any(|kept| kept == name), "{name} left out: {kept:?}");
		}
		assert_eq!(brief["omitted"].as_u64().unwrap() as usize, names(&full).len() - kept.len());
		assert!(kept.len() * 2 < names(&full).len(), "{} of {}", kept.len(), names(&full).len());
		assert_eq!(brief["derived"], full["derived"]);
		let camera = names(&describe("Camera", true).unwrap());
		assert!(camera.contains(&"CFrame".to_string()) && camera.contains(&"FieldOfView".to_string()) && !camera.contains(&"HeadScale".to_string()), "{camera:?}");
	}
}
