//! glTF 2.0 for `r-object scene` (docs/scene.md "glTF"): a scene's parts written as a binary glTF (`.glb`) that three.js and
//! other engines read, and `.gltf` / `.glb` files read back as MeshParts.
//!
//! Units and axes: Roblox and glTF are both right-handed with +Y up, so positions are copied axis for axis and only
//! scaled, by `scale` metres a stud. The default, [`METRES_PER_STUD`], is Roblox's own: its physics units page gives
//! 1 stud as 28 cm. (A Roblox model faces -Z, a glTF asset +Z: what faces the camera in Studio faces away in a glTF
//! viewer's default view, as the axes say.)
//!
//! Export ([`export`]): each drawn part a node (its CFrame as translation and rotation) and a mesh of one primitive,
//! its shape in its own space at its size (the block, ball, cylinder, wedge and corner wedge Roblox draws, a MeshPart's
//! or a SpecialMesh's file mesh, a union), with positions, normals and texture coordinates. Materials carry the part's
//! Color and Transparency (alpha, BLEND when not opaque), Neon as an emissive colour, DoubleSided, and the Roblox
//! material's name in `extras.robloxMaterial`; Roblox's material textures are not written (they are Roblox's), nor any
//! image that is not a local file: a MeshPart's TextureID and a block's Decals and Textures that are local PNG or JPEG
//! files are embedded.
//!
//! Import ([`import`]): the default scene's nodes, each triangle primitive one part, its vertices in the world (the
//! node's transform applied) about the middle of their box, in the node's rotation; base colour, alpha (BLEND),
//! an emissive colour as Neon, doubleSided, and an embedded or local base colour PNG / JPEG. Draco and meshopt
//! compression are refused (the geometry is unreadable without them); skins, morph targets and animations are left out,
//! said in the warnings.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use glam::{Affine3A, Mat3, Mat4, Quat, Vec3};
use serde_json::{Map, Value, json};

use super::extract::mesh_type;
use super::{Geometry, OPAQUE_TRANSPARENCY, Part, Scene};
use crate::render::geometry::{self, CpuMesh};

/// Metres a stud: Roblox's units page (create.roblox.com/docs/physics/units) gives a stud as 28 cm.
pub const METRES_PER_STUD: f32 = 0.28;

/// `Enum.Material.Neon`.
const NEON: u32 = 288;

const GLB_MAGIC: u32 = 0x4654_6C67;
const JSON_CHUNK: u32 = 0x4E4F_534A;
const BIN_CHUNK: u32 = 0x004E_4942;

/// Extensions a file may require that [`import`] reads.
const READ_EXTENSIONS: [&str; 2] = ["KHR_mesh_quantization", "KHR_materials_emissive_strength"];

/// What [`export`] wrote.
pub struct Exported {
	pub bytes: Vec<u8>,
	/// One a part
	pub nodes: usize,
	/// Parts left out or drawn without something, and why
	pub warnings: Vec<String>,
}

/// A shape in its part's space, studs: triangles (counter-clockwise from the front) with normals and uvs.
struct Shape {
	positions: Vec<Vec3>,
	normals: Vec<Vec3>,
	uvs: Vec<[f32; 2]>,
	indices: Vec<u32>,
}

impl Shape {
	/// `mesh`'s highest level of detail placed by `local` (scale, offset), only the vertices it uses.
	fn of(mesh: &CpuMesh, local: Affine3A) -> Shape {
		let range = mesh.lods.first().cloned().unwrap_or(0..mesh.indices.len() as u32);
		let used = &mesh.indices[range.start as usize..range.end as usize];
		let linear = Mat3::from(local.matrix3);
		let determinant = linear.determinant();
		let normal_matrix = if determinant.abs() > 1e-12 { linear.inverse().transpose() } else { linear };
		let mut remap = vec![u32::MAX; mesh.vertices.len()];
		let mut shape = Shape { positions: Vec::new(), normals: Vec::new(), uvs: Vec::new(), indices: Vec::with_capacity(used.len()) };
		for triangle in used.chunks_exact(3) {
			// a mirroring scale turns the triangles over: wound back so they face out
			let corners = if determinant < 0.0 { [triangle[0], triangle[2], triangle[1]] } else { [triangle[0], triangle[1], triangle[2]] };
			for index in corners {
				let Some(vertex) = mesh.vertices.get(index as usize) else { continue };
				if remap[index as usize] == u32::MAX {
					remap[index as usize] = shape.positions.len() as u32;
					shape.positions.push(local.transform_point3(Vec3::from(vertex.position)));
					shape.normals.push((normal_matrix * Vec3::from(vertex.normal)).normalize_or(Vec3::Y));
					shape.uvs.push(vertex.uv);
				}
				shape.indices.push(remap[index as usize]);
			}
		}
		shape
	}
}

/// The mesh a file holds, as the renderer converts it (normals mended, 1.x uvs flipped).
fn file_mesh(bytes: &[u8]) -> Result<CpuMesh> {
	Ok(geometry::from_mesh(&r_object_mesh::decode_mesh(bytes)?))
}

/// What a part draws, in its own space ([`crate::render::Renderer`]'s part_mesh, its shapes at the same sizes); None
/// for what has no shape of its own here (the collisions-only view's).
fn shape_of(part: &Part, fetch: &dyn Fn(&str) -> Result<Vec<u8>>) -> Result<Option<Shape>> {
	let size = part.size;
	let scaled = Affine3A::from_scale;
	let (mesh, local) = match &part.geometry {
		Geometry::Block | Geometry::Truss { .. } => (geometry::block(), scaled(size)),
		Geometry::Ball => (geometry::sphere(6), scaled(Vec3::splat(size.min_element()))),
		Geometry::Cylinder => {
			let diameter = size.y.min(size.z);
			(geometry::cylinder(6), scaled(Vec3::new(size.x, diameter, diameter)))
		}
		Geometry::Wedge => (geometry::wedge(), scaled(size)),
		Geometry::CornerWedge => (geometry::corner_wedge(), scaled(size)),
		Geometry::MeshPart { mesh, initial_size, .. } => {
			let reference = Vec3::select(initial_size.cmpgt(Vec3::splat(crate::render::MESH_FLAT_EXTENT)), *initial_size, Vec3::ONE);
			(file_mesh(&fetch(mesh)?).with_context(|| format!("decoding {mesh}"))?, scaled(size / reference))
		}
		Geometry::Special { mesh_type: kind, mesh, scale, offset } => {
			// built-in shapes at abs(Scale), a file mesh at its signed Scale, as the renderer draws them
			let (abs, at) = (scale.abs(), Affine3A::from_translation(*offset));
			match *kind {
				mesh_type::FILE_MESH => {
					let uri = mesh.as_deref().context("a FileMesh without a MeshId")?;
					(file_mesh(&fetch(uri)?).with_context(|| format!("decoding {uri}"))?, at * scaled(*scale))
				}
				mesh_type::SPHERE => (geometry::sphere(6), at * scaled(size * abs)),
				mesh_type::CYLINDER => {
					let box_size = size * abs;
					let diameter = box_size.y.min(box_size.z);
					(geometry::cylinder(6), at * scaled(Vec3::new(box_size.x, diameter, diameter)))
				}
				mesh_type::WEDGE => (geometry::wedge(), at * scaled(size * abs)),
				// the renderer's stand-in for the head mesh (Roblox's own, not written): an upright cylinder
				mesh_type::HEAD => {
					let horizontal = (size.x * abs.x).min(size.z * abs.z);
					(geometry::cylinder(6), at * scaled(Vec3::new(horizontal * 0.958, size.y * abs.y * 0.962, horizontal * 0.958)) * Affine3A::from_rotation_z(std::f32::consts::FRAC_PI_2))
				}
				_ => (geometry::block(), at * scaled(size * abs)),
			}
		}
		Geometry::Union { asset, mesh_data, initial_size, .. } => {
			let decoded = match (mesh_data, asset) {
				(Some(data), _) => r_object_mesh::decode_union(data)?,
				(None, Some(uri)) => r_object_mesh::decode_union(&fetch(uri)?).with_context(|| format!("decoding {uri}"))?,
				(None, None) => bail!("a union without mesh data"),
			};
			let mesh = geometry::from_mesh(&decoded);
			let (min, max) = mesh.bounds;
			let reference = if initial_size.min_element() > 1e-6 { *initial_size } else { (max - min).max(Vec3::splat(1e-6)) };
			(mesh, scaled(size / reference) * Affine3A::from_translation(-(min + max) * 0.5))
		}
		Geometry::Collision { .. } => return Ok(None),
	};
	Ok(Some(Shape::of(&mesh, local)))
}

/// sRGB 0..1 to linear.
fn linear(color: Vec3) -> Vec3 {
	let channel = |c: f32| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
	Vec3::new(channel(color.x), channel(color.y), channel(color.z))
}

/// Linear 0..1 to sRGB.
fn srgb(color: Vec3) -> Vec3 {
	let channel = |c: f32| {
		let c = c.clamp(0.0, 1.0);
		if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
	};
	Vec3::new(channel(color.x), channel(color.y), channel(color.z))
}

/// `Enum.Material`'s name of a value.
fn material_name(value: u32) -> Option<String> {
	let materials = super::props::database().enums.get("Material")?;
	materials.items.iter().find(|(_, item)| **item == value).map(|(name, _)| name.to_string())
}

/// A local file a content string names; None for anything fetched (Roblox's content, which is not written).
fn local_file(uri: &str) -> Option<PathBuf> {
	match r_object_assets::ContentId::parse(uri) {
		Ok(r_object_assets::ContentId::File(path)) => Some(path),
		_ => None,
	}
}

/// The glTF mime type of an image's bytes: PNG and JPEG are the ones glTF takes.
fn mime(bytes: &[u8]) -> Option<&'static str> {
	if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
		Some("image/png")
	} else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
		Some("image/jpeg")
	} else {
		None
	}
}

/// The document and binary buffer of an export, built up part by part.
#[derive(Default)]
struct Builder {
	bin: Vec<u8>,
	views: Vec<Value>,
	accessors: Vec<Value>,
	images: Vec<Value>,
	textures: Vec<Value>,
	materials: Vec<Value>,
	meshes: Vec<Value>,
	nodes: Vec<Value>,
	/// Each material's JSON to its index: parts alike share one
	material_of: HashMap<String, usize>,
	/// Each local image file to its texture (None: it could not be written)
	texture_of: HashMap<PathBuf, Option<usize>>,
	warnings: Vec<String>,
}

impl Builder {
	/// A buffer view of `bytes`, 4-byte aligned.
	fn view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
		while !self.bin.len().is_multiple_of(4) {
			self.bin.push(0);
		}
		let mut view = json!({ "buffer": 0, "byteOffset": self.bin.len(), "byteLength": bytes.len() });
		if let Some(target) = target {
			view["target"] = json!(target);
		}
		self.bin.extend_from_slice(bytes);
		self.views.push(view);
		self.views.len() - 1
	}

	/// A float accessor of `width`-wide elements (`kind`: VEC2, VEC3), with its bounds when `bounded`.
	fn floats(&mut self, values: &[f32], width: usize, kind: &str, bounded: bool) -> usize {
		let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
		let view = self.view(&bytes, Some(34962));
		let count = values.len() / width;
		let mut accessor = json!({ "bufferView": view, "componentType": 5126, "count": count, "type": kind });
		if bounded && count > 0 {
			let (mut min, mut max) = (vec![f32::INFINITY; width], vec![f32::NEG_INFINITY; width]);
			for element in values.chunks_exact(width) {
				for (axis, value) in element.iter().enumerate() {
					min[axis] = min[axis].min(*value);
					max[axis] = max[axis].max(*value);
				}
			}
			accessor["min"] = json!(min);
			accessor["max"] = json!(max);
		}
		self.accessors.push(accessor);
		self.accessors.len() - 1
	}

	/// An index accessor: 16-bit indices when they fit, else 32-bit.
	fn indices(&mut self, indices: &[u32]) -> usize {
		let wide = indices.iter().any(|&index| index > u16::MAX as u32);
		let bytes: Vec<u8> = if wide { indices.iter().flat_map(|index| index.to_le_bytes()).collect() } else { indices.iter().flat_map(|&index| (index as u16).to_le_bytes()).collect() };
		let view = self.view(&bytes, Some(34963));
		self.accessors.push(json!({ "bufferView": view, "componentType": if wide { 5125 } else { 5123 }, "count": indices.len(), "type": "SCALAR" }));
		self.accessors.len() - 1
	}

	/// A primitive of `shape`'s triangles with `material`.
	fn primitive(&mut self, shape: &Shape, material: usize, scale: f32) -> Value {
		let positions: Vec<f32> = shape.positions.iter().flat_map(|position| (*position * scale).to_array()).collect();
		let normals: Vec<f32> = shape.normals.iter().flat_map(|normal| normal.to_array()).collect();
		let uvs: Vec<f32> = shape.uvs.iter().flatten().copied().collect();
		let position = self.floats(&positions, 3, "VEC3", true);
		let normal = self.floats(&normals, 3, "VEC3", false);
		let uv = self.floats(&uvs, 2, "VEC2", false);
		let indices = self.indices(&shape.indices);
		json!({ "attributes": { "POSITION": position, "NORMAL": normal, "TEXCOORD_0": uv }, "indices": indices, "material": material })
	}

	/// The texture of a local PNG or JPEG file, embedded once; None (and a warning) for anything else.
	fn texture(&mut self, uri: &str, part: &str) -> Option<usize> {
		let Some(path) = local_file(uri) else {
			self.warnings.push(format!("{part}: {uri} is not a local file, so it is not written (only local images are)"));
			return None;
		};
		if let Some(texture) = self.texture_of.get(&path) {
			return *texture;
		}
		let texture = match std::fs::read(&path) {
			Ok(bytes) => match mime(&bytes) {
				Some(mime) => {
					let view = self.view(&bytes, None);
					self.images.push(json!({ "bufferView": view, "mimeType": mime }));
					self.textures.push(json!({ "source": self.images.len() - 1 }));
					Some(self.textures.len() - 1)
				}
				None => {
					self.warnings.push(format!("{part}: {} is not a PNG or JPEG, the images glTF holds; left out", path.display()));
					None
				}
			},
			Err(error) => {
				self.warnings.push(format!("{part}: reading {}: {error}; left out", path.display()));
				None
			}
		};
		self.texture_of.insert(path, texture);
		texture
	}

	/// A material, shared with any alike.
	fn material(&mut self, material: Value) -> usize {
		let key = material.to_string();
		if let Some(&index) = self.material_of.get(&key) {
			return index;
		}
		self.materials.push(material);
		self.material_of.insert(key, self.materials.len() - 1);
		self.materials.len() - 1
	}

	/// A part's material: its colour and transparency, Neon's glow, its texture.
	fn part_material(&mut self, part: &Part) -> usize {
		let color = linear(part.color);
		let alpha = (1.0 - part.transparency).clamp(0.0, 1.0);
		let mut pbr = json!({ "baseColorFactor": [color.x, color.y, color.z, alpha], "metallicFactor": 0.0, "roughnessFactor": 0.5 });
		if let Some(texture) = part.texture.as_deref().filter(|uri| !uri.trim().is_empty())
			&& let Some(texture) = self.texture(texture, &part.path)
		{
			pbr["baseColorTexture"] = json!({ "index": texture });
			// a textured MeshPart shows its texture, not its Color
			pbr["baseColorFactor"] = json!([1.0, 1.0, 1.0, alpha]);
		}
		let mut material = Map::new();
		if let Some(name) = material_name(part.material) {
			material.insert("name".into(), json!(name));
			material.insert("extras".into(), json!({ "robloxMaterial": name }));
		}
		material.insert("pbrMetallicRoughness".into(), pbr);
		if part.material == NEON {
			material.insert("emissiveFactor".into(), json!(color.to_array()));
		}
		if part.transparency > OPAQUE_TRANSPARENCY {
			material.insert("alphaMode".into(), json!("BLEND"));
		}
		if part.double_sided {
			material.insert("doubleSided".into(), json!(true));
		}
		self.material(Value::Object(material))
	}

	/// A block's Decals and Textures that are local images: a quad a hair over their face each.
	fn decals(&mut self, part: &Part, scale: f32) -> Vec<Value> {
		let mut primitives = Vec::new();
		for decal in &part.decals {
			if !matches!(part.geometry, Geometry::Block) {
				self.warnings.push(format!("{}: a decal on a {} is not written (only a block's are)", part.path, part.class));
				break;
			}
			if decal.transparency >= 1.0 {
				continue;
			}
			let Some(texture) = self.texture(&decal.texture, &part.path) else { continue };
			let [normal, right, down] = geometry::FACE_BASIS[(decal.face as usize).min(5)].map(Vec3::from);
			// on Top and Bottom an image's top is turned half round (geometry::FACE_BASIS)
			let (right, down) = if matches!(decal.face, 1 | 4) { (-right, -down) } else { (right, down) };
			let (width, height) = ((right * part.size).length(), (down * part.size).length());
			let middle = normal * ((normal * part.size).length() * 0.5 + 0.002);
			let corners = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)];
			let uv = |u: f32, v: f32| match decal.tiling {
				Some(tiling) => [(u * width - tiling.offset_studs_u) / tiling.studs_per_tile_u.max(1e-3), (v * height - tiling.offset_studs_v) / tiling.studs_per_tile_v.max(1e-3)],
				None => [u * decal.uv_scale[0] + decal.uv_offset[0], v * decal.uv_scale[1] + decal.uv_offset[1]],
			};
			let shape = Shape {
				positions: corners.iter().map(|&(u, v)| middle + right * (u - 0.5) * width + down * (v - 0.5) * height).collect(),
				normals: vec![normal; 4],
				uvs: corners.iter().map(|&(u, v)| uv(u, v)).collect(),
				// top-left, bottom-left, bottom-right, top-right: counter-clockwise seen from outside
				indices: vec![0, 1, 2, 0, 2, 3],
			};
			let color = linear(decal.color);
			let material = self.material(json!({
				"name": if decal.tiling.is_some() { "Texture" } else { "Decal" },
				"pbrMetallicRoughness": { "baseColorFactor": [color.x, color.y, color.z, (1.0 - decal.transparency).clamp(0.0, 1.0)], "baseColorTexture": { "index": texture }, "metallicFactor": 0.0, "roughnessFactor": 0.5 },
				"alphaMode": "BLEND",
			}));
			primitives.push(self.primitive(&shape, material, scale));
		}
		primitives
	}

	/// The `.glb`: a 12-byte header, the JSON chunk (padded with spaces) and the binary chunk (padded with zeros).
	fn finish(mut self, scale: f32) -> Result<Exported> {
		while !self.bin.len().is_multiple_of(4) {
			self.bin.push(0);
		}
		let mut document = json!({
			"asset": { "version": "2.0", "generator": concat!("r-object scene ", env!("CARGO_PKG_VERSION")), "extras": { "metresPerStud": scale } },
			"scene": 0,
			"scenes": [{ "nodes": (0..self.nodes.len()).collect::<Vec<_>>() }],
			"nodes": self.nodes,
		});
		for (key, list) in [("meshes", self.meshes), ("materials", self.materials), ("textures", self.textures), ("images", self.images), ("accessors", self.accessors), ("bufferViews", self.views)] {
			if !list.is_empty() {
				document[key] = Value::Array(list);
			}
		}
		if !self.bin.is_empty() {
			document["buffers"] = json!([{ "byteLength": self.bin.len() }]);
		}
		let mut text = serde_json::to_vec(&document)?;
		while !text.len().is_multiple_of(4) {
			text.push(b' ');
		}
		let nodes = document["nodes"].as_array().map_or(0, Vec::len);
		let total = 12 + 8 + text.len() + if self.bin.is_empty() { 0 } else { 8 + self.bin.len() };
		let total = u32::try_from(total).map_err(|_| anyhow!("the scene is over 4 GB as a .glb"))?;
		let mut bytes = Vec::with_capacity(total as usize);
		for word in [GLB_MAGIC, 2, total, text.len() as u32, JSON_CHUNK] {
			bytes.extend_from_slice(&word.to_le_bytes());
		}
		bytes.extend_from_slice(&text);
		if !self.bin.is_empty() {
			bytes.extend_from_slice(&(self.bin.len() as u32).to_le_bytes());
			bytes.extend_from_slice(&BIN_CHUNK.to_le_bytes());
			bytes.extend_from_slice(&self.bin);
		}
		Ok(Exported { bytes, nodes, warnings: self.warnings })
	}
}

/// `scene`'s drawn parts that `keep` keeps as a binary glTF, `scale` metres a stud (module docs). `fetch` reads a
/// mesh's bytes (a MeshPart's, a SpecialMesh's, a union's asset); a part whose mesh cannot be read is left out, said
/// in the warnings.
pub fn export(scene: &Scene, keep: &dyn Fn(&Part) -> bool, fetch: &dyn Fn(&str) -> Result<Vec<u8>>, scale: f32) -> Result<Exported> {
	ensure!(scale.is_finite() && scale > 0.0, "scale is metres a stud, more than 0");
	let mut builder = Builder::default();
	for part in scene.parts.iter().filter(|part| keep(part)) {
		if part.shadow_only || part.transparency >= 1.0 {
			continue;
		}
		let shape = match shape_of(part, fetch) {
			Ok(Some(shape)) => shape,
			Ok(None) => continue,
			Err(error) => {
				builder.warnings.push(format!("{}: {error:#}; left out", part.path));
				continue;
			}
		};
		if shape.indices.is_empty() {
			continue;
		}
		let material = builder.part_material(part);
		let mut primitives = vec![builder.primitive(&shape, material, scale)];
		primitives.extend(builder.decals(part, scale));
		builder.meshes.push(json!({ "name": part.path, "primitives": primitives }));
		let rotation = Quat::from_mat3a(&part.cframe.matrix3).normalize();
		let translation = Vec3::from(part.cframe.translation) * scale;
		builder.nodes.push(json!({ "name": part.path, "mesh": builder.meshes.len() - 1, "translation": translation.to_array(), "rotation": rotation.to_array() }));
	}
	builder.finish(scale)
}

/// A part read from a glTF file: a `version 2.00` mesh about its box's middle, and how it stands and looks.
pub struct ImportedPart {
	pub name: String,
	/// The FileMesh bytes ([`r_object_mesh::encode_v2`]), studs
	pub mesh: Vec<u8>,
	/// Rotation and position, studs
	pub cframe: Affine3A,
	/// The mesh's box (at least 0.001 a side): the part's Size and InitialSize
	pub size: Vec3,
	/// sRGB 0..1
	pub color: Vec3,
	pub transparency: f32,
	/// `Enum.Material`'s name: the file's `extras.robloxMaterial`, else Neon for a glowing material, else None
	pub material: Option<String>,
	pub double_sided: bool,
	/// The base colour image's bytes and its file extension (png, jpg)
	pub texture: Option<(Vec<u8>, &'static str)>,
}

pub struct Imported {
	/// The file's scene's name, if it has one
	pub name: Option<String>,
	pub parts: Vec<ImportedPart>,
	pub warnings: Vec<String>,
}

/// Percent-decodes a relative URI's path.
fn unescape(uri: &str) -> String {
	let bytes = uri.as_bytes();
	let mut out = Vec::with_capacity(bytes.len());
	let mut index = 0;
	while index < bytes.len() {
		if bytes[index] == b'%'
			&& let Some(value) = uri.get(index + 1..index + 3).and_then(|hex| u8::from_str_radix(hex, 16).ok())
		{
			out.push(value);
			index += 3;
		} else {
			out.push(bytes[index]);
			index += 1;
		}
	}
	String::from_utf8_lossy(&out).into_owned()
}

/// What a `uri` of a buffer or image holds: a `data:` URI's bytes, or a file beside the `.gltf`.
fn read_uri(uri: &str, folder: Option<&Path>) -> Result<Vec<u8>> {
	if let Some(rest) = uri.strip_prefix("data:") {
		let (_, data) = rest.split_once(";base64,").context("a data: URI that is not base64")?;
		return crate::scene_server::base64_decode(data).context("a data: URI that is not base64");
	}
	ensure!(!uri.contains("://"), "{uri}: only files beside the glTF and data: URIs are read");
	let folder = folder.context("a .gltf whose buffers are files, given as bytes: load it by its path")?;
	let path = folder.join(unescape(uri));
	std::fs::read(&path).with_context(|| format!("reading {}", path.display()))
}

/// A glTF document and its buffers.
struct Document {
	json: Value,
	buffers: Vec<Vec<u8>>,
}

impl Document {
	fn read(bytes: &[u8], folder: Option<&Path>) -> Result<Document> {
		let (text, bin) = if bytes.starts_with(b"glTF") {
			ensure!(bytes.len() >= 20, "a .glb shorter than its header");
			let word = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
			ensure!(word(4) == 2, "a .glb of version {}: only glTF 2.0 is read", word(4));
			let total = (word(8) as usize).min(bytes.len());
			let (mut text, mut bin, mut at) = (None, None, 12);
			while at + 8 <= total {
				let (length, kind) = (word(at) as usize, word(at + 4));
				let data = bytes.get(at + 8..at + 8 + length).context("a .glb chunk reaches past the file's end")?;
				match kind {
					JSON_CHUNK if text.is_none() => text = Some(data),
					BIN_CHUNK if bin.is_none() => bin = Some(data.to_vec()),
					_ => {}
				}
				at += 8 + length.next_multiple_of(4);
			}
			(text.context("a .glb without its JSON chunk")?, bin)
		} else {
			(bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes), None)
		};
		let json: Value = serde_json::from_slice(text).context("the glTF's JSON")?;
		let version = json["asset"]["version"].as_str().unwrap_or("");
		ensure!(version.starts_with("2."), "glTF version {version:?}: only 2.0 is read");
		for extension in json["extensionsRequired"].as_array().into_iter().flatten().filter_map(Value::as_str) {
			match extension {
				"KHR_draco_mesh_compression" => bail!("the file's meshes are Draco-compressed (KHR_draco_mesh_compression), which is not read: write it without Draco (three.js GLTFExporter does; `gltf-transform copy` or Blender can undo it)"),
				"EXT_meshopt_compression" => bail!("the file's buffers are meshopt-compressed (EXT_meshopt_compression), which is not read: write it without meshopt"),
				known if READ_EXTENSIONS.contains(&known) => {}
				other => bail!("the file requires the extension {other}, which is not read"),
			}
		}
		let mut buffers = Vec::new();
		for (index, buffer) in json["buffers"].as_array().into_iter().flatten().enumerate() {
			let data = match (buffer["uri"].as_str(), index) {
				(Some(uri), _) => read_uri(uri, folder).with_context(|| format!("buffer {index}"))?,
				(None, 0) => bin.clone().context("buffer 0 has no uri and the file no binary chunk")?,
				(None, _) => bail!("buffer {index} has no uri"),
			};
			let length = buffer["byteLength"].as_u64().unwrap_or(0) as usize;
			ensure!(data.len() >= length, "buffer {index} holds {} bytes, not the {length} it says", data.len());
			buffers.push(data);
		}
		Ok(Document { json, buffers })
	}

	fn get(&self, list: &str, index: &Value) -> Result<&Value> {
		let at = index.as_u64().with_context(|| format!("a {list} index that is not a number: {index}"))?;
		self.json[list].get(at as usize).with_context(|| format!("{list} {at} does not exist"))
	}

	/// A buffer view's bytes and its stride (0 when it names none).
	fn view(&self, index: &Value) -> Result<(&[u8], usize)> {
		let view = self.get("bufferViews", index)?;
		ensure!(view["extensions"].get("EXT_meshopt_compression").is_none(), "buffer view {index} is meshopt-compressed, which is not read");
		let buffer = self.buffers.get(view["buffer"].as_u64().unwrap_or(u64::MAX) as usize).with_context(|| format!("buffer view {index} names no buffer"))?;
		let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
		let length = view["byteLength"].as_u64().unwrap_or(0) as usize;
		let bytes = buffer.get(offset..offset.saturating_add(length)).with_context(|| format!("buffer view {index} reaches past its buffer"))?;
		Ok((bytes, view["byteStride"].as_u64().unwrap_or(0) as usize))
	}

	/// An accessor's elements as floats (normalized integers to 0..1 or -1..1), `width` a piece.
	fn floats(&self, index: &Value) -> Result<(Vec<f32>, usize)> {
		let accessor = self.get("accessors", index)?;
		ensure!(accessor.get("sparse").is_none(), "accessor {index} is sparse, which is not read");
		let width = match accessor["type"].as_str().unwrap_or("") {
			"SCALAR" => 1,
			"VEC2" => 2,
			"VEC3" => 3,
			"VEC4" => 4,
			other => bail!("accessor {index} is a {other}, not a scalar or vector"),
		};
		let count = accessor["count"].as_u64().unwrap_or(0) as usize;
		let kind = accessor["componentType"].as_u64().unwrap_or(0);
		let normalized = accessor["normalized"].as_bool().unwrap_or(false);
		let size = match kind {
			5120 | 5121 => 1,
			5122 | 5123 => 2,
			5125 | 5126 => 4,
			other => bail!("accessor {index} has component type {other}"),
		};
		let Some(view) = accessor.get("bufferView") else {
			return Ok((vec![0.0; count * width], width));
		};
		let (bytes, stride) = self.view(view)?;
		let stride = if stride == 0 { size * width } else { stride };
		let start = accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
		ensure!(count == 0 || start + (count - 1) * stride + size * width <= bytes.len(), "accessor {index} reaches past its buffer view");
		let mut out = Vec::with_capacity(count * width);
		for element in 0..count {
			for component in 0..width {
				let at = start + element * stride + component * size;
				let raw = &bytes[at..at + size];
				out.push(match (kind, normalized) {
					(5126, _) => f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
					(5120, true) => (raw[0] as i8 as f32 / 127.0).max(-1.0),
					(5120, false) => raw[0] as i8 as f32,
					(5121, true) => raw[0] as f32 / 255.0,
					(5121, false) => raw[0] as f32,
					(5122, true) => (i16::from_le_bytes([raw[0], raw[1]]) as f32 / 32767.0).max(-1.0),
					(5122, false) => i16::from_le_bytes([raw[0], raw[1]]) as f32,
					(5123, true) => u16::from_le_bytes([raw[0], raw[1]]) as f32 / 65535.0,
					(5123, false) => u16::from_le_bytes([raw[0], raw[1]]) as f32,
					_ => u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as f32,
				});
			}
		}
		Ok((out, width))
	}

	/// An index accessor's values.
	fn indices(&self, index: &Value) -> Result<Vec<u32>> {
		let accessor = self.get("accessors", index)?;
		ensure!(accessor.get("sparse").is_none(), "accessor {index} is sparse, which is not read");
		let count = accessor["count"].as_u64().unwrap_or(0) as usize;
		let size = match accessor["componentType"].as_u64().unwrap_or(0) {
			5121 => 1,
			5123 => 2,
			5125 => 4,
			other => bail!("index accessor {index} has component type {other}"),
		};
		let (bytes, stride) = self.view(accessor.get("bufferView").with_context(|| format!("index accessor {index} has no buffer view"))?)?;
		let stride = if stride == 0 { size } else { stride };
		let start = accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
		ensure!(count == 0 || start + (count - 1) * stride + size <= bytes.len(), "accessor {index} reaches past its buffer view");
		Ok((0..count)
			.map(|element| {
				let raw = &bytes[start + element * stride..start + element * stride + size];
				match size {
					1 => raw[0] as u32,
					2 => u16::from_le_bytes([raw[0], raw[1]]) as u32,
					_ => u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
				}
			})
			.collect())
	}

	/// An image's bytes and extension: embedded (a buffer view), a data: URI or a file beside the `.gltf`.
	fn image(&self, index: &Value, folder: Option<&Path>) -> Result<(Vec<u8>, &'static str)> {
		let image = self.get("images", index)?;
		let bytes = match (image.get("bufferView"), image["uri"].as_str()) {
			(Some(view), _) => self.view(view)?.0.to_vec(),
			(None, Some(uri)) => read_uri(uri, folder)?,
			(None, None) => bail!("image {index} has neither a buffer view nor a uri"),
		};
		let extension = match mime(&bytes) {
			Some("image/png") => "png",
			Some(_) => "jpg",
			None => bail!("image {index} is not a PNG or JPEG"),
		};
		Ok((bytes, extension))
	}

	/// A node's own transform: its matrix, or its translation, rotation and scale.
	fn local(node: &Value) -> Mat4 {
		let numbers = |key: &str, count: usize| -> Option<Vec<f32>> { node[key].as_array().filter(|list| list.len() == count).map(|list| list.iter().map(|value| value.as_f64().unwrap_or(0.0) as f32).collect()) };
		if let Some(matrix) = numbers("matrix", 16) {
			return Mat4::from_cols_slice(&matrix);
		}
		let translation = numbers("translation", 3).map_or(Vec3::ZERO, |t| Vec3::from_slice(&t));
		let rotation = numbers("rotation", 4).map_or(Quat::IDENTITY, |r| Quat::from_slice(&r).normalize());
		let scale = numbers("scale", 3).map_or(Vec3::ONE, |s| Vec3::from_slice(&s));
		Mat4::from_scale_rotation_translation(scale, rotation, translation)
	}
}

/// Triangles of a primitive's `mode`: lists as they are, strips and fans unrolled; None for points and lines.
fn triangles(mode: u64, indices: Vec<u32>) -> Option<Vec<u32>> {
	match mode {
		4 => Some(indices),
		5 => Some((2..indices.len()).flat_map(|at| if at % 2 == 0 { [indices[at - 2], indices[at - 1], indices[at]] } else { [indices[at - 1], indices[at - 2], indices[at]] }).collect()),
		6 => Some((2..indices.len()).flat_map(|at| [indices[0], indices[at - 1], indices[at]]).collect()),
		_ => None,
	}
}

/// Area-weighted vertex normals of triangles.
fn smooth_normals(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
	let mut sums = vec![Vec3::ZERO; positions.len()];
	for triangle in indices.chunks_exact(3) {
		let [a, b, c] = [triangle[0] as usize, triangle[1] as usize, triangle[2] as usize];
		let normal = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
		for index in [a, b, c] {
			sums[index] += normal;
		}
	}
	sums.into_iter().map(|sum| sum.normalize_or(Vec3::Y)).collect()
}

/// A `.gltf` or `.glb`'s triangle primitives as parts, `scale` metres a stud (module docs); `folder` holds the files
/// a `.gltf`'s URIs name.
pub fn import(bytes: &[u8], folder: Option<&Path>, scale: f32) -> Result<Imported> {
	ensure!(scale.is_finite() && scale > 0.0, "scale is metres a stud, more than 0");
	let document = Document::read(bytes, folder)?;
	let json = &document.json;
	let mut warnings = Vec::new();
	let count = |key: &str| json[key].as_array().map_or(0, Vec::len);
	if count("skins") > 0 {
		warnings.push(format!("{} skin(s) left out: skinned meshes are read in their bind pose, without bones", count("skins")));
	}
	if count("animations") > 0 {
		warnings.push(format!("{} animation(s) left out: only geometry and materials are read", count("animations")));
	}
	let nodes = json["nodes"].as_array().map(Vec::as_slice).unwrap_or(&[]);
	let scene = json["scenes"].get(json["scene"].as_u64().unwrap_or(0) as usize);
	let roots: Vec<usize> = match scene {
		Some(scene) => scene["nodes"].as_array().into_iter().flatten().filter_map(Value::as_u64).map(|index| index as usize).collect(),
		None => {
			let children: std::collections::HashSet<u64> = nodes.iter().flat_map(|node| node["children"].as_array().into_iter().flatten().filter_map(Value::as_u64)).collect();
			(0..nodes.len()).filter(|index| !children.contains(&(*index as u64))).collect()
		}
	};
	let mut parts = Vec::new();
	let mut morphs = false;
	let mut stack: Vec<(usize, Mat4, usize)> = roots.into_iter().rev().map(|index| (index, Mat4::IDENTITY, 0)).collect();
	while let Some((index, parent, depth)) = stack.pop() {
		let node = nodes.get(index).with_context(|| format!("node {index} does not exist"))?;
		ensure!(depth < 256, "nodes nest over 256 deep (a cycle?)");
		let world = parent * Document::local(node);
		for child in node["children"].as_array().into_iter().flatten().rev().filter_map(Value::as_u64) {
			stack.push((child as usize, world, depth + 1));
		}
		let Some(mesh_index) = node.get("mesh") else { continue };
		let mesh = document.get("meshes", mesh_index)?;
		let name = node["name"].as_str().or(mesh["name"].as_str()).map_or_else(|| format!("Mesh{}", parts.len() + 1), str::to_string);
		for (number, primitive) in mesh["primitives"].as_array().into_iter().flatten().enumerate() {
			let label = format!("{name} (mesh {mesh_index}, primitive {number})");
			if primitive["extensions"].get("KHR_draco_mesh_compression").is_some() && primitive["attributes"]["POSITION"].as_u64().and_then(|at| json["accessors"].get(at as usize)).is_none_or(|accessor| accessor.get("bufferView").is_none()) {
				bail!("{label} is Draco-compressed (KHR_draco_mesh_compression), which is not read: write the file without Draco");
			}
			morphs |= primitive.get("targets").is_some();
			match part_of(&document, primitive, world, scale, folder, &label, &mut warnings) {
				Ok(Some(mut part)) => {
					part.name = name.clone();
					parts.push(part);
				}
				Ok(None) => warnings.push(format!("{label}: points or lines, not triangles; left out")),
				Err(error) => warnings.push(format!("{label}: {error:#}; left out")),
			}
		}
	}
	if morphs {
		warnings.push("morph targets left out: meshes are read in their base shape".into());
	}
	let name = scene.and_then(|scene| scene["name"].as_str()).map(str::to_string);
	Ok(Imported { name, parts, warnings })
}

/// One triangle primitive as a part (None for points and lines).
fn part_of(document: &Document, primitive: &Value, world: Mat4, scale: f32, folder: Option<&Path>, label: &str, warnings: &mut Vec<String>) -> Result<Option<ImportedPart>> {
	let attributes = &primitive["attributes"];
	let (positions, width) = document.floats(attributes.get("POSITION").context("no POSITION")?)?;
	ensure!(width == 3, "POSITION is not a VEC3");
	let count = positions.len() / 3;
	let indices = match primitive.get("indices") {
		Some(index) => document.indices(index)?,
		None => (0..count as u32).collect(),
	};
	let Some(mut indices) = triangles(primitive["mode"].as_u64().unwrap_or(4), indices) else { return Ok(None) };
	ensure!(indices.iter().all(|&index| (index as usize) < count), "an index past the last vertex");
	indices.truncate(indices.len() / 3 * 3);
	// the node's rotation is the part's; its scale and shear are baked into the vertices (studs, about the box's middle)
	let (_, rotation, _) = world.to_scale_rotation_translation();
	let rotation = if rotation.is_finite() { rotation.normalize() } else { Quat::IDENTITY };
	let linear = Mat3::from_mat4(world);
	let normal_matrix = if linear.determinant().abs() > 1e-20 { linear.inverse().transpose() } else { linear };
	let unturn = Mat3::from_quat(rotation.inverse());
	let local: Vec<Vec3> = positions.chunks_exact(3).map(|p| unturn * (world.transform_point3(Vec3::from_slice(p)) / scale)).collect();
	ensure!(local.iter().all(|point| point.is_finite()), "a position that is not a number");
	if linear.determinant() < 0.0 {
		for triangle in indices.chunks_exact_mut(3) {
			triangle.swap(1, 2);
		}
	}
	let (min, max) = local.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(min, max), point| (min.min(*point), max.max(*point)));
	let middle = if count > 0 { (min + max) * 0.5 } else { Vec3::ZERO };
	let size = if count > 0 { (max - min).max(Vec3::splat(0.001)) } else { Vec3::splat(0.001) };
	let normals: Vec<Vec3> = match attributes.get("NORMAL") {
		Some(index) => document.floats(index)?.0.chunks_exact(3).map(|n| (unturn * (normal_matrix * Vec3::from_slice(n))).normalize_or_zero()).collect(),
		None => smooth_normals(&local, &indices),
	};
	ensure!(normals.len() == count, "NORMAL has {} elements, POSITION {count}", normals.len());
	let uvs: Vec<[f32; 2]> = match attributes.get("TEXCOORD_0") {
		Some(index) => document.floats(index)?.0.chunks_exact(2).map(|uv| [uv[0], uv[1]]).collect(),
		None => Vec::new(),
	};
	ensure!(uvs.is_empty() || uvs.len() == count, "TEXCOORD_0 has {} elements, POSITION {count}", uvs.len());
	let colors: Vec<[u8; 4]> = match attributes.get("COLOR_0") {
		Some(index) => {
			let (values, width) = document.floats(index)?;
			values.chunks_exact(width).map(|c| [c[0], c[1], c[2], if width == 4 { c[3] } else { 1.0 }].map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)).collect()
		}
		None => Vec::new(),
	};
	ensure!(colors.is_empty() || colors.len() == count, "COLOR_0 has {} elements, POSITION {count}", colors.len());
	let face_count = indices.len() as u32;
	let mesh = r_object_mesh::Mesh {
		format: r_object_mesh::MeshFormat::V2,
		positions: local.iter().map(|point| (*point - middle).to_array()).collect(),
		normals: normals.iter().map(|normal| normal.to_array()).collect(),
		uvs,
		colors,
		indices,
		lods: std::iter::once(0..face_count).collect(),
		..Default::default()
	};
	let bytes = r_object_mesh::encode_v2(&mesh)?;
	// the material: base colour and alpha, a glow as Neon, the base colour image
	let material = match primitive.get("material") {
		Some(index) => document.get("materials", index)?.clone(),
		None => json!({}),
	};
	let pbr = &material["pbrMetallicRoughness"];
	let factor: Vec<f32> = pbr["baseColorFactor"].as_array().map_or(vec![1.0; 4], |list| list.iter().map(|value| value.as_f64().unwrap_or(1.0) as f32).collect());
	let base = Vec3::new(factor.first().copied().unwrap_or(1.0), factor.get(1).copied().unwrap_or(1.0), factor.get(2).copied().unwrap_or(1.0));
	let alpha = factor.get(3).copied().unwrap_or(1.0);
	let transparency = if material["alphaMode"].as_str() == Some("BLEND") { (1.0 - alpha).clamp(0.0, 1.0) } else { 0.0 };
	let strength = material["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"].as_f64().unwrap_or(1.0) as f32;
	let emissive = material["emissiveFactor"].as_array().map_or(Vec3::ZERO, |list| Vec3::from_slice(&list.iter().map(|value| value.as_f64().unwrap_or(0.0) as f32).chain([0.0; 3]).take(3).collect::<Vec<_>>())) * strength;
	let named = material["extras"]["robloxMaterial"].as_str().filter(|name| super::props::database().enums.get("Material").is_some_and(|items| items.items.contains_key(*name))).map(str::to_string);
	let glows = emissive.max_element() > 0.05;
	let material_name = named.or_else(|| glows.then(|| "Neon".to_string()));
	let color = if material_name.as_deref() == Some("Neon") && glows { srgb(emissive / emissive.max_element().max(1.0)) } else { srgb(base) };
	let texture = match pbr["baseColorTexture"].get("index").map(|index| document.get("textures", index).and_then(|texture| texture.get("source").map(|source| document.image(source, folder)).transpose())) {
		Some(Ok(image)) => image,
		Some(Err(error)) => {
			warnings.push(format!("{label}: its base colour image: {error:#}; drawn without it"));
			None
		}
		None => None,
	};
	Ok(Some(ImportedPart {
		name: String::new(),
		mesh: bytes,
		cframe: Affine3A::from_rotation_translation(rotation, Mat3::from_quat(rotation) * middle),
		size,
		color,
		transparency,
		material: material_name,
		double_sided: material["doubleSided"].as_bool().unwrap_or(false),
		texture,
	}))
}

/// A `.glb`'s JSON and its binary chunk, read as [`import`] reads them: for tests.
#[cfg(test)]
pub(crate) fn parse_glb(bytes: &[u8]) -> Result<(Value, Vec<u8>)> {
	let document = Document::read(bytes, None)?;
	Ok((document.json, document.buffers.into_iter().next().unwrap_or_default()))
}

#[cfg(test)]
mod tests {
	use super::*;

	fn data_uri(bytes: &[u8]) -> String {
		format!("data:application/octet-stream;base64,{}", crate::scene_server::base64_encode(bytes))
	}

	/// A `.gltf` of one triangle under a scaled, turned and moved node, its buffer a data: URI.
	fn triangle(node: Value, extra: Value) -> Vec<u8> {
		let positions: Vec<u8> = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].iter().flatten().flat_map(|value| value.to_le_bytes()).collect();
		let mut document = json!({
			"asset": { "version": "2.0" },
			"scene": 0,
			"scenes": [{ "name": "Tri", "nodes": [0] }],
			"nodes": [node],
			"meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "material": 0 }] }],
			"materials": [{ "pbrMetallicRoughness": { "baseColorFactor": [1.0, 0.0, 0.0, 0.5] }, "alphaMode": "BLEND", "emissiveFactor": [0.0, 0.0, 0.0] }],
			"accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] }],
			"bufferViews": [{ "buffer": 0, "byteLength": positions.len() }],
			"buffers": [{ "byteLength": positions.len(), "uri": data_uri(&positions) }],
		});
		if let Value::Object(extra) = extra {
			for (key, value) in extra {
				document[key] = value;
			}
		}
		serde_json::to_vec(&document).unwrap()
	}

	/// A node's scale goes into the mesh, its rotation and translation into the part's CFrame, metres to studs;
	/// an unlit triangle's normals are made; base colour and BLEND alpha come as Color and Transparency.
	#[test]
	fn a_gltf_triangle_reads_as_a_part() {
		let turn = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
		let file = triangle(json!({ "name": "Tri", "mesh": 0, "translation": [2.8, 0.0, 0.0], "rotation": turn.to_array(), "scale": [2.0, 2.0, 2.0] }), json!({}));
		let imported = import(&file, None, METRES_PER_STUD).unwrap();
		assert_eq!(imported.name.as_deref(), Some("Tri"));
		assert!(imported.warnings.is_empty(), "{:?}", imported.warnings);
		let part = &imported.parts[0];
		assert_eq!(part.name, "Tri");
		// 2 m across at 0.28 m a stud
		let side = 2.0 / METRES_PER_STUD;
		assert!((part.size - Vec3::new(side, side, 0.001)).abs().max_element() < 1e-4, "{}", part.size);
		let mesh = r_object_mesh::decode_mesh(&part.mesh).unwrap();
		assert_eq!(mesh.lod0().len(), 3);
		// the first corner, put back in the world: the node's translation
		let corner = part.cframe.transform_point3(Vec3::from(mesh.positions[0]));
		assert!((corner - Vec3::new(10.0, 0.0, 0.0)).abs().max_element() < 1e-4, "{corner}");
		assert!((Quat::from_mat3a(&part.cframe.matrix3).dot(turn).abs() - 1.0).abs() < 1e-5);
		// made normals face the triangle's front (+Z before the turn)
		assert!((Vec3::from(mesh.normals[0]) - Vec3::Z).length() < 1e-5);
		assert!((part.color - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5 && (part.transparency - 0.5).abs() < 1e-6);
		assert_eq!(part.material, None);
	}

	/// Draco and meshopt compression are refused, naming the extension; skins and animations are left out with a warning;
	/// a glow reads as Neon.
	#[test]
	fn what_is_not_read_is_said() {
		let node = json!({ "mesh": 0 });
		let draco = triangle(node.clone(), json!({ "extensionsRequired": ["KHR_draco_mesh_compression"], "extensionsUsed": ["KHR_draco_mesh_compression"] }));
		assert!(format!("{:#}", import(&draco, None, 1.0).err().unwrap()).contains("Draco"));
		let meshopt = triangle(node.clone(), json!({ "extensionsRequired": ["EXT_meshopt_compression"] }));
		assert!(format!("{:#}", import(&meshopt, None, 1.0).err().unwrap()).contains("meshopt"));
		let skinned = triangle(node.clone(), json!({ "skins": [{ "joints": [0] }], "animations": [{ "channels": [], "samplers": [] }], "materials": [{ "emissiveFactor": [0.0, 1.0, 0.0] }] }));
		let imported = import(&skinned, None, 1.0).unwrap();
		assert_eq!(imported.warnings.len(), 2, "{:?}", imported.warnings);
		assert!(imported.warnings[0].contains("skin") && imported.warnings[1].contains("animation"));
		assert_eq!(imported.parts[0].material.as_deref(), Some("Neon"));
		assert!((imported.parts[0].color - Vec3::Y).length() < 1e-5);
		assert!(import(b"{\"asset\": {\"version\": \"1.0\"}}", None, 1.0).is_err());
		assert!(import(&triangle(node, json!({})), None, 0.0).is_err());
	}

	/// Strips and fans unroll into triangle lists, each triangle wound as the strip winds it.
	#[test]
	fn strips_and_fans_unroll() {
		assert_eq!(triangles(5, vec![0, 1, 2, 3]).unwrap(), vec![0, 1, 2, 2, 1, 3]);
		assert_eq!(triangles(6, vec![0, 1, 2, 3]).unwrap(), vec![0, 1, 2, 0, 2, 3]);
		assert!(triangles(1, vec![0, 1]).is_none());
	}
}
