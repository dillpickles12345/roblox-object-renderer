//! A scene edited in code and drawn again and again (`r-object scene`, docs/scene.md): a document changed instance by
//! instance, and the scene it draws kept from frame to frame ([`super::extract::kept::KeptWalk`]), each frame
//! stepping only what the edits since the last one reach.
//!
//! What an edit stores is what a file stores ([`super::value`]), so the document saved and read back draws the same
//! scene. A destroyed instance is moved under a parked Folder at the root, outside what is drawn or saved, as a live
//! scene's despawned parts are: the kept walk takes it out as a reparent. An instance whose Parent is set to nil goes
//! under a Folder of its own beside it, so it stays when the destroyed ones are let go of, and can be put back.
//!
//! Relative local content (`file://textures/brick.png`) is drawn from the working directory, as `r-object render` draws a
//! file's: the stored value names the absolute path. A save writes the value as it was given, so no local path ends up
//! in the file.
//!
//! `R_OBJECT_SCENE_KEPT=0` extracts every frame's scene anew ([`super::extract::extract`]); `R_OBJECT_SCENE_CHECK=1` keeps the
//! walk and compares its scene with a fresh extraction each frame, saying on stderr where they differ.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use rbx_dom_weak::types::{Ref, Variant};
use rbx_dom_weak::{InstanceBuilder, Ustr, WeakDom, ustr};

use super::Scene;
use super::extract::kept::KeptWalk;
use super::load::Document;
use super::playback::Changes;
use super::props;

/// What a new scene is: a place (a Workspace, its Camera, Lighting and MaterialService at the root, as Studio makes
/// one) or a model (only what is made in it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
	Place,
	Model,
}

/// The file formats a scene saves to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
	Rbxm,
	Rbxmx,
	Rbxl,
	Rbxlx,
}

impl Format {
	pub fn from_name(name: &str) -> Option<Self> {
		Some(match name.to_ascii_lowercase().trim_start_matches('.') {
			"rbxm" => Format::Rbxm,
			"rbxmx" => Format::Rbxmx,
			"rbxl" => Format::Rbxl,
			"rbxlx" => Format::Rbxlx,
			_ => return None,
		})
	}

	/// The format a file's extension names.
	pub fn of_path(path: &Path) -> Option<Self> {
		Self::from_name(path.extension()?.to_str()?)
	}

	pub fn is_xml(self) -> bool {
		matches!(self, Format::Rbxmx | Format::Rbxlx)
	}
}

/// After this many destroyed instances the parked ones are let go of and the walk made anew.
const PARKED_LIMIT: usize = 10_000;

/// The name of the Folder destroyed instances are parked under.
const PARKED: &str = "~parked";

/// The name of the Folder instances whose Parent is nil wait under.
const NIL: &str = "~nil";

/// How a frame's scene is made: the kept walk, a fresh extraction, or both compared (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
	Kept,
	Fresh,
	Checked,
}

fn mode() -> Mode {
	let on = |name: &str, value: &str| std::env::var(name).is_ok_and(|set| set.trim() == value);
	if on("R_OBJECT_SCENE_KEPT", "0") {
		Mode::Fresh
	} else if on("R_OBJECT_SCENE_CHECK", "1") {
		Mode::Checked
	} else {
		Mode::Kept
	}
}

/// A document edited in code and the scene it draws (module docs).
pub struct Editor {
	document: Document,
	kind: Kind,
	walk: Option<KeptWalk>,
	/// The scene of a fresh extraction ([`Mode::Fresh`])
	fresh: Option<Scene>,
	pending: Changes,
	/// The walk must be made anew (a change it does not follow: a load, an instance put in or out of the Lighting)
	anew: bool,
	/// Destroyed instances
	parked: Ref,
	parked_count: usize,
	/// Instances whose Parent is nil
	nil: Ref,
	/// The values as given of the properties whose stored value had a relative local path resolved (module docs)
	given: HashMap<Ref, HashMap<Ustr, Variant>>,
	generation: u64,
	/// The generation the scene was last brought to
	framed: Option<u64>,
	mode: Mode,
	/// What the last frame did: slots stepped again, and whether the walk was made anew
	pub stepped: usize,
	pub remade: bool,
	/// Where `R_OBJECT_SCENE_CHECK` found the kept scene different, since the last [`Editor::take_warnings`]
	warnings: Vec<String>,
}

impl Editor {
	/// A new scene. A place gets a Workspace holding a Camera (its CurrentCamera), and unless `lighting` is false a
	/// Lighting with r-object's default environment ([`Document::give_lighting`]), and a MaterialService drawing the 2022
	/// materials, or the older set with `legacy`. A model gets nothing: its scene is drawn in r-object's default
	/// environment.
	pub fn new(kind: Kind, lighting: bool, legacy: bool) -> Self {
		let mut dom = WeakDom::new(InstanceBuilder::new("DataModel"));
		let root = dom.root_ref();
		if kind == Kind::Place {
			let workspace = dom.insert(root, InstanceBuilder::new("Workspace"));
			let camera = dom.insert(workspace, InstanceBuilder::new("Camera").with_property("FieldOfView", 70.0f32));
			dom.get_by_ref_mut(workspace).expect("made above").properties.insert(ustr("CurrentCamera"), Variant::Ref(camera));
			dom.insert(root, InstanceBuilder::new("MaterialService").with_property("Use2022MaterialsXml", !legacy));
		}
		let mut document = Document::new(dom);
		if kind == Kind::Place && lighting {
			document.give_lighting(None);
		}
		Self::with(document, kind)
	}

	/// A scene of a file's document, as it was read: a place when it holds a Workspace.
	pub fn from_document(document: Document) -> Self {
		let kind = if document.is_place { Kind::Place } else { Kind::Model };
		Self::with(document, kind)
	}

	fn with(mut document: Document, kind: Kind) -> Self {
		document.play = false;
		// relative local content read from the working directory, as `r-object render` reads a file's
		let folder = document.relative_to.take().or_else(|| std::env::current_dir().ok());
		let root = document.dom.root_ref();
		let parked = document.dom.insert(root, InstanceBuilder::new("Folder").with_name(PARKED));
		let nil = document.dom.insert(root, InstanceBuilder::new("Folder").with_name(NIL));
		let mut editor = Self {
			document,
			kind,
			walk: None,
			fresh: None,
			pending: Changes::default(),
			anew: true,
			parked,
			parked_count: 0,
			nil,
			given: HashMap::new(),
			generation: 0,
			framed: None,
			mode: mode(),
			stepped: 0,
			remade: false,
			warnings: Vec::new(),
		};
		if let Some(folder) = folder {
			editor.read_relative_to(&folder, None);
		}
		editor.refresh();
		editor
	}

	/// Reads the relative local content of `under`'s instances and their descendants (`None`: the whole document) from
	/// `folder`, keeping each value as it was given (module docs).
	fn read_relative_to(&mut self, folder: &Path, under: Option<&[Ref]>) {
		let folder: PathBuf = std::path::absolute(folder).unwrap_or_else(|_| folder.to_path_buf());
		let dom = &mut self.document.dom;
		let referents: Vec<Ref> = match under {
			None => dom.descendants().map(|instance| instance.referent()).collect(),
			Some(tops) => tops.iter().flat_map(|&top| dom.descendants_of(top).map(|instance| instance.referent()).collect::<Vec<_>>()).collect(),
		};
		for referent in referents {
			let Some(instance) = dom.get_by_ref_mut(referent) else {
				continue;
			};
			for (name, value) in instance.properties.iter_mut() {
				if let Some(resolved) = super::load::local_variant(value, &folder) {
					let given = std::mem::replace(value, resolved);
					self.given.entry(referent).or_default().insert(*name, given);
				}
			}
		}
		self.document.relative_to = Some(folder);
	}

	/// The value of `referent`'s `name` as it was given, where the stored one had a relative local path resolved.
	pub fn given(&self, referent: Ref, name: Ustr) -> Option<&Variant> {
		self.given.get(&referent)?.get(&name)
	}

	/// The walk is made anew at the next frame (after a failure left what it keeps in doubt).
	pub fn rebuild(&mut self) {
		self.walk = None;
		self.fresh = None;
		self.pending = Changes::default();
		self.framed = None;
		self.anew = true;
	}

	/// Whether `referent` is one of the Folders that hold destroyed instances and those whose Parent is nil.
	pub fn is_holder(&self, referent: Ref) -> bool {
		referent == self.parked || referent == self.nil
	}

	/// The Folder destroyed instances are under.
	pub fn graveyard(&self) -> Ref {
		self.parked
	}

	pub fn kind(&self) -> Kind {
		self.kind
	}

	/// The document, the parked and nil Folders among its root's children ([`Editor::is_parked`]).
	pub fn document(&self) -> &Document {
		&self.document
	}

	/// Counts every edit: a scene drawn at one generation is drawn again only after another edit.
	pub fn generation(&self) -> u64 {
		self.generation
	}

	/// Whether `referent` is destroyed (parked) or out of the world (its Parent, or an ancestor's, is nil).
	pub fn is_parked(&self, referent: Ref) -> bool {
		let dom = &self.document.dom;
		let mut current = referent;
		loop {
			if self.is_holder(current) {
				return true;
			}
			if current == dom.root_ref() {
				return false;
			}
			match dom.get_by_ref(current) {
				Some(instance) => current = instance.parent(),
				None => return true,
			}
		}
	}

	/// The instance of class `class` among the root's children (a place's services).
	pub fn service(&self, class: &str) -> Option<Ref> {
		let dom = &self.document.dom;
		dom.root().children().iter().copied().find(|&child| dom.get_by_ref(child).is_some_and(|instance| instance.class == class))
	}

	/// Whether `referent` was destroyed: it is gone, or under the parked Folder.
	pub fn is_destroyed(&self, referent: Ref) -> bool {
		let dom = &self.document.dom;
		let mut current = referent;
		loop {
			if current == self.parked {
				return true;
			}
			if current == dom.root_ref() {
				return false;
			}
			match dom.get_by_ref(current) {
				Some(instance) => current = instance.parent(),
				None => return true,
			}
		}
	}

	/// The Workspace's CurrentCamera, when it is a Camera that was not destroyed.
	pub fn current_camera(&self) -> Option<Ref> {
		let workspace = self.document.dom.get_by_ref(self.service("Workspace")?)?;
		match workspace.properties.get(&ustr("CurrentCamera")) {
			Some(Variant::Ref(camera)) if camera.is_some() && self.document.dom.get_by_ref(*camera).is_some_and(|camera| camera.class == "Camera") && !self.is_destroyed(*camera) => Some(*camera),
			_ => None,
		}
	}

	/// The document's roots, Lighting and MaterialService as [`Document::new`] finds them, after the tree changed.
	fn refresh(&mut self) {
		let dom = &self.document.dom;
		let root = dom.root();
		let (mut workspace, mut lighting, mut material_service) = (None, None, None);
		for &child in root.children() {
			match dom.get_by_ref(child).map(|instance| instance.class.as_str()) {
				Some("Workspace") if workspace.is_none() => workspace = Some(child),
				Some("Lighting") if lighting.is_none() => lighting = Some(child),
				Some("MaterialService") if material_service.is_none() => material_service = Some(child),
				_ => {}
			}
		}
		let roots = match workspace {
			Some(workspace) => dom.get_by_ref(workspace).map(|workspace| workspace.children().iter().copied().filter(|&child| dom.get_by_ref(child).is_some_and(|instance| !matches!(instance.class.as_str(), "Terrain" | "Camera"))).collect()).unwrap_or_default(),
			None => root.children().iter().copied().filter(|&child| !self.is_holder(child)).collect(),
		};
		self.document.is_place = workspace.is_some();
		self.document.roots = roots;
		self.document.lighting = lighting;
		self.document.material_service = material_service;
	}

	/// Whether the walk meets `referent`: it is a root or under one.
	fn walked(&self, referent: Ref) -> bool {
		let dom = &self.document.dom;
		let mut current = referent;
		while let Some(instance) = dom.get_by_ref(current) {
			if self.document.roots.contains(&current) {
				return true;
			}
			if current == dom.root_ref() {
				return false;
			}
			current = instance.parent();
		}
		false
	}

	/// Whether the scene reads `referent` outside the walk: it is or is under the Lighting, the MaterialService or the
	/// Workspace's Terrain (the Clouds), or is one of the root's children (a service).
	fn environment(&self, referent: Ref) -> bool {
		let dom = &self.document.dom;
		if self.is_holder(referent) {
			return false;
		}
		// a service (a model's top-level instances are its roots, which the walk meets)
		if dom.get_by_ref(referent).is_some_and(|instance| instance.parent() == dom.root_ref()) && !self.document.roots.contains(&referent) {
			return true;
		}
		let mut current = referent;
		while let Some(instance) = dom.get_by_ref(current) {
			if current == dom.root_ref() || self.is_holder(current) {
				return false;
			}
			if matches!(instance.class.as_str(), "Lighting" | "MaterialService" | "Terrain") {
				return true;
			}
			current = instance.parent();
		}
		false
	}

	/// A tree change to `referent`, whose parent was `old` (`None`: it is new): what the walk is told.
	fn moved(&mut self, referent: Ref, old: Option<Ref>, was_walked: bool, was_environment: bool) {
		self.refresh();
		self.generation += 1;
		if was_environment || self.environment(referent) {
			self.anew = true;
			return;
		}
		let now_walked = self.walked(referent);
		match old {
			None if now_walked => self.pending.came.push(referent),
			Some(old) if was_walked || now_walked => self.pending.parents.push((referent, old)),
			_ => {}
		}
	}

	fn instance(&self, referent: Ref) -> Result<&rbx_dom_weak::Instance> {
		self.document.dom.get_by_ref(referent).context("no such instance")
	}

	/// A new instance of `class` under `parent`, named as its class (as Roblox names one).
	pub fn create(&mut self, class: &str, parent: Ref) -> Result<Ref> {
		ensure!(super::value::class_exists(class), "there is no class {class:?}");
		self.instance(parent).context("no parent instance")?;
		let referent = self.document.dom.insert(parent, InstanceBuilder::new(class));
		self.moved(referent, None, false, false);
		Ok(referent)
	}

	/// Sets a stored property ([`super::value::convert`] gives the name and the value as a file stores them), `clear`
	/// the names it replaces.
	pub fn set(&mut self, referent: Ref, name: Ustr, value: Variant) -> Result<()> {
		self.set_many(referent, vec![(name, value)], &[])
	}

	pub(crate) fn set_many(&mut self, referent: Ref, values: Vec<(Ustr, Variant)>, clear: &[Ustr]) -> Result<()> {
		ensure!(self.document.dom.get_by_ref(referent).is_some(), "no such instance");
		let folder = self.document.relative_to.as_deref();
		let given = self.given.entry(referent).or_default();
		for name in clear {
			given.remove(name);
		}
		// a relative local path drawn from the working directory, kept as given for a save (module docs)
		let values: Vec<(Ustr, Variant)> = values
			.into_iter()
			.map(|(name, value)| match folder.and_then(|folder| super::load::local_variant(&value, folder)) {
				Some(resolved) => {
					given.insert(name, value);
					(name, resolved)
				}
				None => {
					given.remove(&name);
					(name, value)
				}
			})
			.collect();
		if given.is_empty() {
			self.given.remove(&referent);
		}
		let instance = self.document.dom.get_by_ref_mut(referent).expect("checked above");
		for name in clear {
			instance.properties.remove(name);
		}
		for (name, value) in values {
			instance.properties.insert(name, value);
			self.pending.props.push((referent, name));
		}
		self.generation += 1;
		Ok(())
	}

	/// Renames an instance.
	pub fn rename(&mut self, referent: Ref, name: &str) -> Result<()> {
		let instance = self.document.dom.get_by_ref_mut(referent).context("no such instance")?;
		instance.name = name.to_string();
		self.pending.props.push((referent, ustr("Name")));
		self.generation += 1;
		if referent != self.document.dom.root_ref() && self.environment(referent) {
			self.anew = true;
		}
		Ok(())
	}

	/// Sets an attribute (`None` removes it).
	pub fn set_attribute(&mut self, referent: Ref, name: &str, value: Option<Variant>) -> Result<()> {
		let instance = self.document.dom.get_by_ref_mut(referent).context("no such instance")?;
		let key = ustr("Attributes");
		let mut attributes = match instance.properties.remove(&key) {
			Some(Variant::Attributes(attributes)) => attributes,
			_ => Default::default(),
		};
		match value {
			Some(value) => {
				attributes.insert(name.to_string(), value);
			}
			None => {
				attributes.remove(name);
			}
		}
		instance.properties.insert(key, Variant::Attributes(attributes));
		self.pending.props.push((referent, key));
		self.generation += 1;
		Ok(())
	}

	/// Puts `referent` under `parent` (last among its children); `Ref::none()` takes it out of the world, as Roblox's
	/// `Parent = nil` does, until it is put back. An instance cannot go under itself or its descendants.
	pub fn set_parent(&mut self, referent: Ref, parent: Ref) -> Result<()> {
		let parent = if parent.is_none() { self.nil } else { parent };
		ensure!(referent != self.document.dom.root_ref() && !self.is_holder(referent), "the root cannot be moved");
		let old = self.instance(referent)?.parent();
		self.instance(parent).context("no parent instance")?;
		let mut current = parent;
		while let Some(instance) = self.document.dom.get_by_ref(current) {
			ensure!(current != referent, "an instance cannot go under itself or its descendants");
			if current == self.document.dom.root_ref() {
				break;
			}
			current = instance.parent();
		}
		if old == parent {
			return Ok(());
		}
		let (was_walked, was_environment) = (self.walked(referent), self.environment(referent));
		self.document.dom.transfer_within(referent, parent);
		self.moved(referent, Some(old), was_walked, was_environment);
		Ok(())
	}

	/// Destroys an instance: it and its descendants leave the world for good (parked). Returns them all.
	pub fn destroy(&mut self, referent: Ref) -> Result<Vec<Ref>> {
		ensure!(referent != self.document.dom.root_ref() && !self.is_holder(referent), "the root cannot be destroyed");
		self.instance(referent)?;
		let gone: Vec<Ref> = self.document.dom.descendants_of(referent).map(|instance| instance.referent()).collect();
		self.set_parent(referent, self.parked)?;
		self.parked_count += gone.len();
		if self.parked_count > PARKED_LIMIT {
			self.document.dom.destroy(self.parked);
			let root = self.document.dom.root_ref();
			self.parked = self.document.dom.insert(root, InstanceBuilder::new("Folder").with_name(PARKED));
			self.parked_count = 0;
			let dom = &self.document.dom;
			self.given.retain(|referent, _| dom.get_by_ref(*referent).is_some());
			self.refresh();
			self.anew = true;
		}
		Ok(gone)
	}

	/// A copy of `referent` and its descendants under `parent`; each original's copy by its ref (references inside the
	/// copy point at the copies, as Roblox's Clone does).
	pub fn clone_into(&mut self, referent: Ref, parent: Ref) -> Result<HashMap<Ref, Ref>> {
		self.instance(referent)?;
		self.instance(parent).context("no parent instance")?;
		let copy = self.document.dom.clone_within(referent);
		self.document.dom.transfer_within(copy, parent);
		let mut map = HashMap::new();
		let mut pairs = vec![(referent, copy)];
		while let Some((original, made)) = pairs.pop() {
			map.insert(original, made);
			let originals = self.document.dom.get_by_ref(original).map(|instance| instance.children().to_vec()).unwrap_or_default();
			let mades = self.document.dom.get_by_ref(made).map(|instance| instance.children().to_vec()).unwrap_or_default();
			pairs.extend(originals.into_iter().zip(mades));
		}
		for (original, made) in &map {
			if let Some(given) = self.given.get(original).cloned() {
				self.given.insert(*made, given);
			}
		}
		self.moved(copy, None, false, false);
		Ok(map)
	}

	/// Puts a file's document in: under `parent` its top-level instances (a place's Workspace children), or with
	/// `replace` in place of the whole scene. Returns the instances put in. The walk is made anew.
	/// Its relative local content is read from the folder the scene's is ([`Editor::given`]).
	pub fn load(&mut self, mut fragment: Document, parent: Ref, replace: bool) -> Result<Vec<Ref>> {
		if replace {
			fragment.relative_to = self.document.relative_to.clone();
			let tops = fragment.roots.clone();
			let generation = self.generation;
			*self = Self::from_document(fragment);
			self.generation = generation + 1;
			return Ok(tops);
		}
		self.instance(parent).context("no parent instance")?;
		let tops = if fragment.is_place { fragment.roots.clone() } else { fragment.dom.root().children().to_vec() };
		for &top in &tops {
			fragment.dom.transfer(top, &mut self.document.dom, parent);
		}
		if let Some(folder) = self.document.relative_to.clone() {
			self.read_relative_to(&folder, Some(&tops));
		}
		self.document.notes.append(&mut fragment.notes);
		self.refresh();
		self.generation += 1;
		self.anew = true;
		Ok(tops)
	}

	/// The scene at the document's state: the kept walk brought up to the edits since the last frame (module docs).
	/// Not cloned: a clone drops the walk's record of what changed, which a live view's GPU scene goes by.
	pub fn frame(&mut self) -> &Scene {
		self.stepped = 0;
		self.remade = false;
		if self.mode == Mode::Fresh {
			if self.fresh.is_none() || self.framed != Some(self.generation) {
				self.fresh = Some(super::extract::extract(&self.document));
				self.framed = Some(self.generation);
				self.remade = true;
			}
			return self.fresh.as_ref().expect("made above");
		}
		if self.anew || self.walk.is_none() {
			self.walk = Some(KeptWalk::new(&self.document, false));
			self.pending = Changes::default();
			self.anew = false;
			self.remade = true;
			self.stepped = self.walk.as_ref().map_or(0, |walk| walk.stepped);
		} else if self.framed != Some(self.generation) {
			let changes = std::mem::take(&mut self.pending);
			let walk = self.walk.as_mut().expect("made above");
			walk.update(&self.document, &changes);
			self.stepped = walk.stepped;
		}
		if self.mode == Mode::Checked && self.framed != Some(self.generation) {
			let fresh = super::live::compared(&super::extract::extract(&self.document));
			let kept = super::live::compared(self.walk.as_ref().expect("made above").scene());
			if fresh != kept {
				let at = fresh.bytes().zip(kept.bytes()).position(|(a, b)| a != b).unwrap_or(fresh.len().min(kept.len()));
				let start = at.saturating_sub(80);
				let warning = format!("scene check: the kept scene differs from a fresh extraction at generation {}: fresh ...{}... kept ...{}...", self.generation, &fresh.get(start..(at + 120).min(fresh.len())).unwrap_or(""), &kept.get(start..(at + 120).min(kept.len())).unwrap_or(""));
				eprintln!("r-object scene: {warning}");
				self.warnings.push(warning);
			}
		}
		self.framed = Some(self.generation);
		self.walk.as_ref().expect("made above").scene()
	}

	/// What the checks found since the last call.
	pub fn take_warnings(&mut self) -> Vec<String> {
		std::mem::take(&mut self.warnings)
	}

	/// The instances a save of the whole scene writes: the root's children, the parked and nil Folders left out.
	pub fn top_level(&self) -> Vec<Ref> {
		self.document.dom.root().children().iter().copied().filter(|&child| !self.is_holder(child)).collect()
	}

	/// Writes `refs` (none: the whole scene, [`Editor::top_level`]) as a file of `format`.
	pub fn save(&self, refs: &[Ref], format: Format, writer: &mut dyn std::io::Write) -> Result<()> {
		let refs = if refs.is_empty() { self.top_level() } else { refs.to_vec() };
		for &referent in &refs {
			ensure!(self.document.dom.get_by_ref(referent).is_some() && !self.is_parked(referent), "cannot save an instance that was destroyed");
			ensure!(referent != self.document.dom.root_ref(), "save the whole scene by naming no instance");
		}
		// relative local content written as it was given, not as the absolute path it is drawn from (module docs)
		let restored;
		let dom = if self.given.is_empty() {
			&self.document.dom
		} else {
			let mut copy = self.document.copy();
			for (referent, values) in &self.given {
				if let Some(instance) = copy.dom.get_by_ref_mut(*referent) {
					for (name, value) in values {
						instance.properties.insert(*name, value.clone());
					}
				}
			}
			restored = copy;
			&restored.dom
		};
		let mut bytes = Vec::new();
		if format.is_xml() {
			rbx_xml::to_writer(&mut bytes, dom, &refs, rbx_xml::EncodeOptions::new().reflection_database(props::database())).map_err(|error| anyhow::anyhow!("writing XML: {error}"))?;
		} else {
			rbx_binary::Serializer::new().reflection_database(props::database()).serialize(&mut bytes, dom, &refs).map_err(|error| anyhow::anyhow!("writing the binary format: {error}"))?;
		}
		writer.write_all(&bytes)?;
		Ok(())
	}

	/// [`Editor::save`] into a file, replaced whole.
	pub fn save_file(&self, refs: &[Ref], format: Format, path: &Path) -> Result<u64> {
		let mut bytes = Vec::new();
		self.save(refs, format, &mut bytes)?;
		crate::output::write_atomic(path, &bytes)?;
		Ok(bytes.len() as u64)
	}
}

/// Reads a model or place file's bytes into a document for [`Editor::load`].
pub fn read(bytes: &[u8]) -> Result<Document> {
	if bytes.is_empty() {
		bail!("no bytes to read");
	}
	super::load::read_bytes(bytes)
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::scene::value::{Write, convert};
	use rbx_dom_weak::types::{CFrame, Color3, Matrix3, Vector3};
	use serde_json::{Value, json};

	/// Sets `name` as the API does: converted, then stored.
	fn set(editor: &mut Editor, referent: Ref, name: &str, value: Value) {
		let instance = editor.document().dom.get_by_ref(referent).unwrap();
		match convert(instance, name, &value, &|_| None).unwrap() {
			Write::Props { set, clear } => editor.set_many(referent, set, &clear).unwrap(),
			Write::Name(text) => editor.rename(referent, &text).unwrap(),
			Write::Parent(parent) => editor.set_parent(referent, parent).unwrap(),
		}
	}

	fn compared(scene: &Scene) -> String {
		crate::scene::live::compared(scene)
	}

	/// [`compared`] across documents: a file read back gives every instance a new referent, so they are left out.
	fn across(scene: &Scene) -> String {
		let text = compared(scene);
		let mut out = String::with_capacity(text.len());
		let mut rest = text.as_str();
		while let Some(at) = rest.find("Ref(Some(") {
			out.push_str(&rest[..at]);
			out.push_str("Ref(_");
			rest = rest[at + "Ref(Some(".len()..].trim_start_matches(|c: char| c.is_ascii_digit());
			rest = rest.strip_prefix(')').unwrap_or(rest);
		}
		out.push_str(rest);
		out
	}

	/// The kept scene against a fresh extraction of the document, and against the document saved and read back.
	fn check(editor: &mut Editor, step: &str) {
		let fresh = compared(&crate::scene::extract::extract(editor.document()));
		let kept = compared(editor.frame());
		assert!(kept == fresh, "{step}: the kept scene differs from a fresh extraction\nkept:  {kept}\nfresh: {fresh}");
	}

	fn round_trip(editor: &Editor, format: Format) -> Document {
		let mut bytes = Vec::new();
		editor.save(&[], format, &mut bytes).unwrap();
		crate::scene::load::read_bytes(&bytes).unwrap()
	}

	/// A small pseudo-random sequence (xorshift), the same every run.
	struct Rng(u64);
	impl Rng {
		fn next(&mut self) -> u64 {
			self.0 ^= self.0 << 13;
			self.0 ^= self.0 >> 7;
			self.0 ^= self.0 << 17;
			self.0
		}
		fn below(&mut self, n: usize) -> usize {
			(self.next() % n.max(1) as u64) as usize
		}
		fn float(&mut self, low: f32, high: f32) -> f32 {
			low + (self.next() % 10_000) as f32 / 10_000.0 * (high - low)
		}
	}

	/// A place with a bit of everything the walk reads: parts, a ball, a Model with a PrimaryPart, an Attachment with a
	/// PointLight, a Decal, a Highlight, and a Sky and Atmosphere in the Lighting.
	fn varied_place() -> (Editor, Vec<Ref>) {
		let mut editor = Editor::new(Kind::Place, true, false);
		let workspace = editor.service("Workspace").unwrap();
		let lighting = editor.service("Lighting").unwrap();
		let mut parts = Vec::new();
		for index in 0..6 {
			let part = editor.create("Part", workspace).unwrap();
			set(&mut editor, part, "Name", json!(format!("P{index}")));
			set(&mut editor, part, "Position", json!([index as f32 * 3.0, 1, 0]));
			set(&mut editor, part, "Color", json!([0.2 * index as f32, 0.5, 1]));
			parts.push(part);
		}
		set(&mut editor, parts[1], "Shape", json!("Ball"));
		let model = editor.create("Model", workspace).unwrap();
		let inside = editor.create("Part", model).unwrap();
		set(&mut editor, inside, "Size", json!([2, 2, 2]));
		let primary = editor.document().dom.get_by_ref(inside).unwrap().referent();
		editor.set(model, ustr("PrimaryPart"), Variant::Ref(primary)).unwrap();
		parts.push(inside);
		let attachment = editor.create("Attachment", parts[2]).unwrap();
		let light = editor.create("PointLight", attachment).unwrap();
		set(&mut editor, light, "Brightness", json!(3));
		let decal = editor.create("Decal", parts[3]).unwrap();
		set(&mut editor, decal, "Texture", json!("rbxasset://textures/face.png"));
		let highlight = editor.create("Highlight", workspace).unwrap();
		set(&mut editor, highlight, "Adornee", json!(null));
		editor.create("Sky", lighting).unwrap();
		let atmosphere = editor.create("Atmosphere", lighting).unwrap();
		set(&mut editor, atmosphere, "Density", json!(0.4));
		(editor, parts)
	}

	#[test]
	fn a_new_place_holds_what_studio_makes() {
		let mut editor = Editor::new(Kind::Place, true, false);
		for service in ["Workspace", "Lighting", "MaterialService"] {
			assert!(editor.service(service).is_some(), "{service}");
		}
		let camera = editor.current_camera().expect("a CurrentCamera");
		assert_eq!(editor.document().dom.get_by_ref(camera).unwrap().class, "Camera");
		assert!(editor.frame().materials.use_2022);
		let mut legacy = Editor::new(Kind::Place, true, true);
		assert!(!legacy.frame().materials.use_2022);
		// the parked Folder is never saved
		let document = round_trip(&editor, Format::Rbxl);
		assert!(document.is_place && document.lighting.is_some() && document.material_service.is_some());
		assert!(document.dom.root().children().iter().all(|&child| document.dom.get_by_ref(child).unwrap().name != PARKED));
		let model = Editor::new(Kind::Model, true, false);
		assert!(model.top_level().is_empty());
	}

	/// Every edit, followed by the walk, gives the scene a fresh extraction of the document gives; and the document
	/// saved and read back gives that scene too.
	#[test]
	fn kept_scene_equals_a_fresh_extraction_after_random_edits() {
		let (mut editor, mut parts) = varied_place();
		check(&mut editor, "built");
		let workspace = editor.service("Workspace").unwrap();
		let lighting = editor.service("Lighting").unwrap();
		let folder = editor.create("Folder", workspace).unwrap();
		let mut rng = Rng(0x5eed_1234_abcd_0042);
		let mut destroyed = 0;
		for step in 0..240 {
			let pick = parts[rng.below(parts.len())];
			match rng.below(12) {
				0..=3 => set(&mut editor, pick, "Position", json!([rng.float(-20.0, 20.0), rng.float(0.0, 10.0), rng.float(-20.0, 20.0)])),
				4 => set(&mut editor, pick, "Color", json!([rng.float(0.0, 1.0), rng.float(0.0, 1.0), rng.float(0.0, 1.0)])),
				5 => set(&mut editor, pick, "Transparency", json!(rng.float(0.0, 1.0))),
				6 => {
					let parent = if rng.below(2) == 0 { folder } else { workspace };
					editor.set_parent(pick, parent).unwrap();
				}
				7 => set(&mut editor, pick, "Name", json!(format!("N{step}"))),
				8 => {
					let made = editor.create("Part", if rng.below(2) == 0 { folder } else { workspace }).unwrap();
					set(&mut editor, made, "Position", json!([rng.float(-9.0, 9.0), 4, 0]));
					parts.push(made);
				}
				9 if parts.len() > 4 => {
					let index = rng.below(parts.len());
					let gone = parts.swap_remove(index);
					destroyed += editor.destroy(gone).unwrap().len();
				}
				10 => {
					let copies = editor.clone_into(pick, workspace).unwrap();
					parts.push(copies[&pick]);
				}
				11 => {
					let atmosphere = editor.document().dom.get_by_ref(lighting).unwrap().children().iter().copied().find(|&child| editor.document().dom.get_by_ref(child).unwrap().class == "Atmosphere");
					match atmosphere {
						Some(atmosphere) if rng.below(2) == 0 => set(&mut editor, atmosphere, "Density", json!(rng.float(0.0, 1.0))),
						_ => set(&mut editor, lighting, "ClockTime", json!(rng.float(0.0, 24.0))),
					}
				}
				_ => set(&mut editor, pick, "Material", json!(["Plastic", "Neon", "Metal", "Glass"][rng.below(4)])),
			}
			// several edits between frames now and then: they fold into one update
			if rng.below(3) > 0 {
				check(&mut editor, &format!("step {step}"));
			}
		}
		assert!(destroyed > 0);
		check(&mut editor, "end");
		for format in [Format::Rbxl, Format::Rbxlx] {
			let read = round_trip(&editor, format);
			assert_eq!(across(&crate::scene::extract::extract(&read)), across(editor.frame()), "{format:?}: the scene saved and read back differs");
		}
	}

	/// One property of one part changed: the walk steps that part's slot alone.
	#[test]
	fn a_single_edit_steps_only_its_slot() {
		let mut editor = Editor::new(Kind::Place, true, false);
		let workspace = editor.service("Workspace").unwrap();
		let parts: Vec<Ref> = (0..200).map(|index| {
			let part = editor.create("Part", workspace).unwrap();
			editor.set(part, ustr("CFrame"), Variant::CFrame(CFrame::new(Vector3::new(index as f32 * 2.0, 0.0, 0.0), Matrix3::identity()))).unwrap();
			part
		}).collect();
		assert_eq!(editor.frame().parts.len(), 200);
		set(&mut editor, parts[17], "Position", json!([1, 2, 3]));
		editor.frame();
		assert!(!editor.remade && editor.stepped <= 1, "stepped {}", editor.stepped);
		set(&mut editor, parts[18], "Color", json!([1, 0, 0]));
		editor.frame();
		assert!(!editor.remade && editor.stepped <= 1, "stepped {}", editor.stepped);
		// nothing changed: nothing stepped
		editor.frame();
		assert_eq!(editor.stepped, 0);
	}

	#[test]
	fn a_model_scene_saves_its_roots() {
		let mut editor = Editor::new(Kind::Model, false, false);
		let root = editor.document().dom.root_ref();
		let part = editor.create("Part", root).unwrap();
		set(&mut editor, part, "Color", json!([0, 0, 1]));
		check(&mut editor, "model");
		assert_eq!(editor.frame().parts.len(), 1);
		let read = round_trip(&editor, Format::Rbxm);
		assert!(!read.is_place);
		assert_eq!(across(&crate::scene::extract::extract(&read)), across(editor.frame()));
		editor.destroy(part).unwrap();
		check(&mut editor, "destroyed");
		assert!(editor.frame().parts.is_empty());
	}

	#[test]
	fn reparenting_refuses_cycles_and_nil_takes_out_of_the_world() {
		let mut editor = Editor::new(Kind::Place, true, false);
		let workspace = editor.service("Workspace").unwrap();
		let model = editor.create("Model", workspace).unwrap();
		let part = editor.create("Part", model).unwrap();
		assert!(editor.set_parent(model, part).is_err());
		assert!(editor.set_parent(model, model).is_err());
		editor.set_parent(model, Ref::none()).unwrap();
		check(&mut editor, "out");
		assert!(editor.frame().parts.is_empty() && editor.is_parked(part));
		editor.set_parent(model, workspace).unwrap();
		check(&mut editor, "back");
		assert_eq!(editor.frame().parts.len(), 1);
	}

	/// An instance whose Parent is nil is not destroyed: it outlasts the parked instances being let go of, and goes back.
	#[test]
	fn an_instance_out_of_the_world_outlasts_the_destroyed_ones() {
		let mut editor = Editor::new(Kind::Place, true, false);
		let workspace = editor.service("Workspace").unwrap();
		let part = editor.create("Part", workspace).unwrap();
		editor.set_parent(part, Ref::none()).unwrap();
		check(&mut editor, "out");
		let folder = editor.create("Folder", workspace).unwrap();
		for _ in 0..PARKED_LIMIT {
			editor.document.dom.insert(folder, InstanceBuilder::new("Folder"));
		}
		assert!(editor.destroy(folder).unwrap().len() > PARKED_LIMIT);
		assert!(editor.document().dom.get_by_ref(folder).is_none(), "the parked instances were let go of");
		assert!(editor.document().dom.get_by_ref(part).is_some() && editor.is_parked(part) && !editor.is_destroyed(part));
		editor.set_parent(part, workspace).unwrap();
		check(&mut editor, "back");
		assert_eq!(editor.frame().parts.len(), 1);
		// a destroyed CurrentCamera is no camera
		let camera = editor.current_camera().unwrap();
		editor.destroy(camera).unwrap();
		assert!(editor.current_camera().is_none());
	}

	/// Relative local content is drawn from the working directory, and saved as it was given: no local path in the file,
	/// set, loaded, cloned or read back.
	#[test]
	fn relative_content_is_saved_as_given() {
		let here = std::env::current_dir().unwrap().display().to_string();
		let mut editor = Editor::new(Kind::Place, true, false);
		let workspace = editor.service("Workspace").unwrap();
		let part = editor.create("Part", workspace).unwrap();
		let decal = editor.create("Decal", part).unwrap();
		set(&mut editor, decal, "Texture", json!("file://textures/brick.png"));
		let stored = format!("{:?}", editor.document().dom.get_by_ref(decal).unwrap().properties).replace("\\\\", "\\");
		assert!(stored.contains(&here), "drawn from the working directory: {stored}");
		let saved = |editor: &Editor| {
			let mut bytes = Vec::new();
			editor.save(&[], Format::Rbxlx, &mut bytes).unwrap();
			bytes
		};
		let text = String::from_utf8(saved(&editor)).unwrap();
		assert!(text.contains("file://textures/brick.png") && !text.contains(&here), "{text}");
		editor.clone_into(part, workspace).unwrap();
		let text = String::from_utf8(saved(&editor)).unwrap();
		assert_eq!(text.matches("file://textures/brick.png").count(), 2, "{text}");
		assert!(!text.contains(&here));
		// loaded, added and in place of the scene
		let bytes = saved(&editor);
		let mut other = Editor::new(Kind::Place, true, false);
		let target = other.service("Workspace").unwrap();
		other.load(read(&bytes).unwrap(), target, false).unwrap();
		let text = String::from_utf8(saved(&other)).unwrap();
		assert_eq!(text.matches("file://textures/brick.png").count(), 2, "{text}");
		assert!(!text.contains(&here));
		other.load(read(&bytes).unwrap(), Ref::none(), true).unwrap();
		let text = String::from_utf8(saved(&other)).unwrap();
		assert!(text.contains("file://textures/brick.png") && !text.contains(&here), "{text}");
		// set to plain content: nothing kept
		set(&mut editor, decal, "Texture", json!("rbxassetid://1"));
		assert!(editor.given(decal, ustr("TextureContent")).is_none() && editor.given(decal, ustr("Texture")).is_none());
	}

	#[test]
	fn every_format_round_trips_to_an_equal_document() {
		let (mut editor, _) = varied_place();
		let scene = across(editor.frame());
		for format in [Format::Rbxm, Format::Rbxmx, Format::Rbxl, Format::Rbxlx] {
			let first = round_trip(&editor, format);
			let again = Editor::from_document(first);
			let mut second = Vec::new();
			again.save(&[], format, &mut second).unwrap();
			let mut first_bytes = Vec::new();
			Editor::from_document(round_trip(&editor, format)).save(&[], format, &mut first_bytes).unwrap();
			// the referents a file holds are made anew each read: compare the documents read back, not the bytes
			let a = crate::scene::load::read_bytes(&second).unwrap();
			let b = crate::scene::load::read_bytes(&first_bytes).unwrap();
			assert_eq!(across(&crate::scene::extract::extract(&a)), across(&crate::scene::extract::extract(&b)), "{format:?}");
			assert_eq!(across(&crate::scene::extract::extract(&a)), scene, "{format:?}: saved and read back");
			assert_eq!(a.dom.descendants().count(), b.dom.descendants().count());
		}
	}

	#[test]
	fn loading_adds_a_files_instances_or_replaces_the_scene() {
		let (mut source, _) = varied_place();
		let mut bytes = Vec::new();
		let workspace = source.service("Workspace").unwrap();
		let first = source.document().dom.get_by_ref(workspace).unwrap().children().iter().copied().find(|&child| source.document().dom.get_by_ref(child).unwrap().class == "Part").unwrap();
		source.save(&[first], Format::Rbxm, &mut bytes).unwrap();
		let mut editor = Editor::new(Kind::Place, true, false);
		let target = editor.service("Workspace").unwrap();
		let added = editor.load(read(&bytes).unwrap(), target, false).unwrap();
		assert_eq!(added.len(), 1);
		check(&mut editor, "added");
		assert_eq!(editor.frame().parts.len(), 1);
		let mut place = Vec::new();
		source.save(&[], Format::Rbxl, &mut place).unwrap();
		editor.load(read(&place).unwrap(), Ref::none(), true).unwrap();
		check(&mut editor, "replaced");
		assert_eq!(across(editor.frame()), across(source.frame()));
	}

	#[test]
	fn the_lighting_can_change_and_gain_a_sky() {
		let mut editor = Editor::new(Kind::Place, true, false);
		let lighting = editor.service("Lighting").unwrap();
		let workspace = editor.service("Workspace").unwrap();
		editor.create("Part", workspace).unwrap();
		check(&mut editor, "plain");
		set(&mut editor, lighting, "Ambient", json!([0.5, 0.2, 0.1]));
		check(&mut editor, "ambient");
		let sky = editor.create("Sky", lighting).unwrap();
		check(&mut editor, "sky");
		set(&mut editor, sky, "StarCount", json!(10));
		check(&mut editor, "stars");
		editor.destroy(sky).unwrap();
		check(&mut editor, "no sky");
		let service = editor.service("MaterialService").unwrap();
		set(&mut editor, service, "Use2022Materials", json!(false));
		check(&mut editor, "legacy materials");
		assert!(!editor.frame().materials.use_2022);
		let _ = Color3::new(0.0, 0.0, 0.0);
	}
}
