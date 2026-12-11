//! Writing a [`Mesh`] as a `version 2.00` FileMesh: the simplest layout every reader of Roblox meshes takes (`r-object scene`
//! writes the meshes of an imported glTF so). Layout (`notes/mesh.md`): the version line and a newline, a 12-byte header
//! (`u16` header size, `u8` vertex size, `u8` face size, `u32` vertex count, `u32` face count), 40-byte vertices
//! (position, normal, uv, tangent bytes, RGBA colour) and faces of three `u32` indices.

use crate::Mesh;

/// The bytes of a `version 2.00` FileMesh holding `mesh`'s vertices and its highest-detail triangles ([`Mesh::lod0`]).
/// UVs are written as given (2.00 stores them from the image's top-left), tangents as the file's four bytes
/// (`b = 127 t + 127`; zero bytes, which readers take for no tangents, where the mesh has none), colours white where it
/// has none. Indices past the last vertex are refused.
pub fn encode_v2(mesh: &Mesh) -> Result<Vec<u8>, crate::MeshError> {
	let count = mesh.vertex_count();
	let indices = mesh.lod0();
	crate::check_indices(indices, count)?;
	let vertex_count = u32::try_from(count).map_err(|_| crate::MeshError::Invalid(format!("{count} vertices are too many")))?;
	let face_count = crate::face_count_u32(indices.len() / 3)?;
	let mut out = Vec::with_capacity(25 + count * 40 + indices.len() * 4);
	out.extend_from_slice(b"version 2.00\n");
	out.extend_from_slice(&12u16.to_le_bytes());
	out.push(40);
	out.push(12);
	out.extend_from_slice(&vertex_count.to_le_bytes());
	out.extend_from_slice(&face_count.to_le_bytes());
	for index in 0..count {
		let floats = mesh.positions[index].into_iter().chain(mesh.normals.get(index).copied().unwrap_or([0.0; 3])).chain(mesh.uvs.get(index).copied().unwrap_or([0.0; 2]));
		for value in floats {
			out.extend_from_slice(&value.to_le_bytes());
		}
		match mesh.tangents.get(index) {
			Some(tangent) => out.extend(tangent.map(|value| (value.clamp(-1.0, 1.0) * 127.0 + 127.0).round() as u8)),
			None => out.extend([0u8; 4]),
		}
		out.extend(mesh.colors.get(index).copied().unwrap_or([255; 4]));
	}
	for triangle in indices.chunks_exact(3) {
		for index in triangle {
			out.extend_from_slice(&index.to_le_bytes());
		}
	}
	Ok(out)
}

#[cfg(test)]
mod tests {
	use super::*;

	/// A mesh written as 2.00 reads back as it was: positions, normals, uvs, tangents, colours and triangles.
	#[test]
	fn a_written_mesh_reads_back() {
		let mesh = Mesh {
			positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, -0.5]],
			normals: vec![[0.0, 0.0, 1.0]; 3],
			uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.25, 0.75]],
			tangents: vec![[1.0, 0.0, 0.0, 1.0]; 3],
			colors: vec![[255, 0, 0, 255], [0, 255, 0, 128], [0, 0, 255, 0]],
			indices: vec![0, 1, 2],
			lods: std::iter::once(0..3).collect(),
			..Mesh::default()
		};
		let bytes = encode_v2(&mesh).unwrap();
		assert_eq!(bytes.len(), 13 + 12 + 3 * 40 + 12);
		let read = crate::decode_mesh(&bytes).unwrap();
		assert_eq!(read.format, crate::MeshFormat::V2);
		assert_eq!(read.positions, mesh.positions);
		assert_eq!(read.normals, mesh.normals);
		assert_eq!(read.uvs, mesh.uvs);
		assert_eq!(read.tangents, mesh.tangents);
		assert_eq!(read.colors, mesh.colors);
		assert_eq!(read.lod0(), &[0, 1, 2]);
		assert!(crate::validate::tangents_usable(&read));
		// without tangents or colours: zero tangent bytes (not usable), white
		let plain = Mesh { tangents: Vec::new(), colors: Vec::new(), ..mesh.clone() };
		let read = crate::decode_mesh(&encode_v2(&plain).unwrap()).unwrap();
		assert!(!crate::validate::tangents_usable(&read));
		assert_eq!(read.colors, vec![[255; 4]; 3]);
		let broken = Mesh { indices: vec![0, 1, 3], lods: std::iter::once(0..3).collect(), ..mesh };
		assert!(encode_v2(&broken).is_err());
	}
}
