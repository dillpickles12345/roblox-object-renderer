//! KeyframeSequences played onto a rig's joints, as `r-object scene`'s `animate` op plays them (docs/scene.md "animate").
//!
//! A [`Sequence`] holds each joint's keys: every Pose under its Keyframes, by the Pose's name, at the Keyframe's Time.
//! Between two keys a joint's offset (Motor6D.Transform, Bone.Transform) goes from the one to the other with the first
//! key's easing, its position lerped and its rotation slerped (CFrame:Lerp). A [`Rig`] places a model's parts from its
//! root part along its joints: a Motor6D's Part1 at `Part0.CFrame * C0 * Transform * C1:Inverse()` (and its Part0 from
//! its Part1 the other way), a Weld's at `C0 * C1:Inverse()`, a WeldConstraint's where it was against the other part
//! when the rig was first animated. A Bone's world CFrame is its parent's times `CFrame * Transform`: files do not hold
//! Transform and r-object draws Bones from their CFrame ([`super::bones`]), so a Bone's CFrame is written as its rest CFrame
//! times Transform.
//!
//! A Pose's EasingStyle and EasingDirection ease the way to the next key, as Studio 0.750 plays them (a two-part rig, a
//! two-key sequence, the joint sampled at set TimePositions, against `TweenService:GetValue`): `Cubic` takes the
//! direction the other way round from TweenService (`In` eases as `Enum.EasingDirection.Out`), `CubicV2` the same way;
//! `Bounce` In and Out are TweenService's, its InOut both halves Bounce In; `Elastic` is Penner's elastic (period 0.3,
//! 0.45 for InOut), not TweenService's; `Constant` In is the next key at once, Out holds the key until the next, InOut
//! changes halfway. Pose.Weight (deprecated) is not read. A joint is matched by its Part1's name (a Bone by its own).

use std::collections::{HashMap, HashSet, VecDeque};

use anyhow::{Context, Result, bail};
use glam::Affine3A;
use rbx_dom_weak::WeakDom;
use rbx_dom_weak::types::{Ref, Variant};

use super::playback::{between, ease};
use super::props;

/// `Enum.PoseEasingStyle`: how a key eases to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Style {
	Linear,
	Constant,
	Elastic,
	Cubic,
	Bounce,
	CubicV2,
}

#[derive(Clone, Copy, Debug)]
struct Key {
	time: f32,
	cframe: Affine3A,
	style: Style,
	/// `Enum.PoseEasingDirection`'s name: In, Out or InOut
	direction: &'static str,
}

/// A KeyframeSequence read for playing: each joint's keys in time order.
#[derive(Clone, Debug)]
pub struct Sequence {
	/// The last Keyframe's Time
	pub length: f32,
	/// KeyframeSequence.Loop
	pub looped: bool,
	/// KeyframeSequence.Priority's number (`Enum.AnimationPriority`: Idle 0 .. Action4 5, Core 1000)
	pub priority: u32,
	joints: HashMap<String, Vec<Key>>,
}

impl Sequence {
	/// The KeyframeSequence `referent` of `dom`: its Keyframes' Poses, at any depth under each Keyframe.
	pub fn read(dom: &WeakDom, referent: Ref) -> Result<Self> {
		let sequence = dom.get_by_ref(referent).context("no such instance")?;
		if sequence.class != "KeyframeSequence" {
			bail!("{} is a {}, not a KeyframeSequence", sequence.name, sequence.class);
		}
		let looped = props::bool(sequence, "Loop", true);
		let priority = match props::get(sequence, "Priority") {
			Some(Variant::Enum(item)) => item.to_u32(),
			_ => 2,
		};
		let mut joints: HashMap<String, Vec<Key>> = HashMap::new();
		let mut length = 0.0f32;
		for &child in sequence.children() {
			let Some(keyframe) = dom.get_by_ref(child).filter(|instance| instance.class == "Keyframe") else {
				continue;
			};
			let time = props::f32(keyframe, "Time", 0.0);
			if !time.is_finite() {
				continue;
			}
			length = length.max(time);
			let mut stack: Vec<Ref> = keyframe.children().to_vec();
			while let Some(at) = stack.pop() {
				let Some(pose) = dom.get_by_ref(at) else {
					continue;
				};
				if pose.class != "Pose" {
					continue;
				}
				stack.extend(pose.children().iter().copied());
				let style = match props::get(pose, "EasingStyle") {
					Some(Variant::Enum(item)) => match props::enum_name("PoseEasingStyle", item.to_u32()) {
						Some("Constant") => Style::Constant,
						Some("Elastic") => Style::Elastic,
						Some("Cubic") => Style::Cubic,
						Some("Bounce") => Style::Bounce,
						Some("CubicV2") => Style::CubicV2,
						_ => Style::Linear,
					},
					_ => Style::Linear,
				};
				let direction = match props::get(pose, "EasingDirection") {
					Some(Variant::Enum(item)) => match props::enum_name("PoseEasingDirection", item.to_u32()) {
						Some("Out") => "Out",
						Some("InOut") => "InOut",
						_ => "In",
					},
					_ => "In",
				};
				let cframe = props::cframe(pose, "CFrame").unwrap_or(Affine3A::IDENTITY);
				joints.entry(pose.name.clone()).or_default().push(Key { time, cframe, style, direction });
			}
		}
		if joints.is_empty() {
			bail!("{} has no Keyframe holding a Pose", sequence.name);
		}
		for keys in joints.values_mut() {
			keys.sort_by(|a, b| a.time.total_cmp(&b.time));
		}
		Ok(Self { length, looped, priority, joints })
	}

	/// The joints it keys, by name.
	pub fn joints(&self) -> impl Iterator<Item = &str> {
		self.joints.keys().map(String::as_str)
	}

	/// A joint's offset `time` seconds into the sequence: held at the first key before it and the last after it.
	pub fn pose(&self, joint: &str, time: f32) -> Option<Affine3A> {
		let keys = self.joints.get(joint)?;
		let after = keys.partition_point(|key| key.time <= time);
		if after == 0 {
			return keys.first().map(|key| key.cframe);
		}
		let from = keys[after - 1];
		let Some(to) = keys.get(after) else {
			return Some(from.cframe);
		};
		let span = to.time - from.time;
		if span <= 1e-6 {
			return Some(to.cframe);
		}
		Some(between(&from.cframe, &to.cframe, eased((time - from.time) / span, from.style, from.direction)))
	}
}

/// A 0..1 fraction of the way between two keys, eased as the first key says (module docs); a key's own time is the
/// key whatever its easing.
fn eased(alpha: f32, style: Style, direction: &'static str) -> f32 {
	if alpha <= 0.0 {
		return 0.0;
	}
	if alpha >= 1.0 {
		return 1.0;
	}
	let flipped = match direction {
		"In" => "Out",
		"Out" => "In",
		other => other,
	};
	match style {
		Style::Linear => alpha,
		Style::Constant => match direction {
			"In" => 1.0,
			"Out" => 0.0,
			_ if alpha < 0.5 => 0.0,
			_ => 1.0,
		},
		Style::CubicV2 => ease(alpha, Some("Cubic"), Some(direction)),
		Style::Cubic => ease(alpha, Some("Cubic"), Some(flipped)),
		Style::Elastic => match direction {
			"In" => elastic_in(alpha, 0.3),
			"Out" => 1.0 - elastic_in(1.0 - alpha, 0.3),
			_ if alpha < 0.5 => elastic_in(2.0 * alpha, 0.45) * 0.5,
			_ => 1.0 - elastic_in(2.0 - 2.0 * alpha, 0.45) * 0.5,
		},
		Style::Bounce => match direction {
			"InOut" if alpha < 0.5 => ease(2.0 * alpha, Some("Bounce"), Some("In")) * 0.5,
			"InOut" => 0.5 + ease(2.0 * alpha - 1.0, Some("Bounce"), Some("In")) * 0.5,
			_ => ease(alpha, Some("Bounce"), Some(direction)),
		},
	}
}

/// Penner's elastic ease-in of a 0..1 fraction with its period (amplitude 1), as a Pose's `Elastic` eases.
fn elastic_in(t: f32, period: f32) -> f32 {
	-(2f32.powf(10.0 * (t - 1.0))) * ((t - 1.0 - period / 4.0) * std::f32::consts::TAU / period).sin()
}

/// A joint between two parts of a rig.
#[derive(Clone, Debug)]
struct Joint {
	part0: Ref,
	part1: Ref,
	/// `C0 * Transform * C1:Inverse()` takes Part0's frame to Part1's: a Motor6D's Transform by its Part1's name
	c0: Affine3A,
	c1: Affine3A,
	motor: Option<String>,
}

/// A model's parts and joints, as an animation places them ([`Rig::place`]).
#[derive(Clone, Debug)]
pub struct Rig {
	/// The part that stays where it is: the HumanoidRootPart, else the PrimaryPart, else a part no joint places
	pub root: Ref,
	joints: Vec<Joint>,
	/// Each Bone under the model, its parent part or Bone and its rest CFrame
	pub bones: Vec<(Ref, String, Affine3A)>,
}

impl Rig {
	/// The rig of `model` in `dom`: its Motor6Ds, Welds and WeldConstraints between two of its parts (a
	/// WeldConstraint's offset as the parts stand now, as Roblox fixes it when it is made), and its Bones as they stand
	/// (their rest).
	pub fn of(dom: &WeakDom, model: Ref) -> Result<Self> {
		let top = dom.get_by_ref(model).context("no such instance")?;
		let mut parts: HashSet<Ref> = HashSet::new();
		let mut joints = Vec::new();
		let mut bones = Vec::new();
		let mut stack: Vec<Ref> = top.children().iter().rev().copied().collect();
		let mut order: Vec<Ref> = Vec::new();
		while let Some(at) = stack.pop() {
			let Some(instance) = dom.get_by_ref(at) else {
				continue;
			};
			order.push(at);
			stack.extend(instance.children().iter().rev().copied());
		}
		for &at in &order {
			let instance = dom.get_by_ref(at).expect("walked above");
			if props::is_a(instance, "BasePart") {
				parts.insert(at);
			}
		}
		let cframe = |referent: Ref| dom.get_by_ref(referent).and_then(|part| props::cframe(part, "CFrame")).unwrap_or(Affine3A::IDENTITY);
		for &at in &order {
			let instance = dom.get_by_ref(at).expect("walked above");
			let (part0, part1) = (props::reference(instance, "Part0").unwrap_or(Ref::none()), props::reference(instance, "Part1").unwrap_or(Ref::none()));
			let joined = parts.contains(&part0) && parts.contains(&part1) && part0 != part1;
			if props::is_a(instance, "JointInstance") && joined {
				if !props::bool(instance, "Enabled", true) {
					continue;
				}
				let c0 = props::cframe(instance, "C0").unwrap_or(Affine3A::IDENTITY);
				let c1 = props::cframe(instance, "C1").unwrap_or(Affine3A::IDENTITY);
				let motor = props::is_a(instance, "Motor6D").then(|| dom.get_by_ref(part1).map(|part| part.name.clone()).unwrap_or_default());
				joints.push(Joint { part0, part1, c0, c1, motor });
			} else if instance.class == "WeldConstraint" && joined && props::bool(instance, "Enabled", true) {
				joints.push(Joint { part0, part1, c0: cframe(part0).inverse() * cframe(part1), c1: Affine3A::IDENTITY, motor: None });
			} else if instance.class == "Bone" {
				bones.push((at, instance.name.clone(), props::cframe(instance, "CFrame").unwrap_or(Affine3A::IDENTITY)));
			}
		}
		let named = |name: &str| top.children().iter().copied().find(|&child| parts.contains(&child) && dom.get_by_ref(child).is_some_and(|part| part.name == name));
		let primary = props::reference(top, "PrimaryPart").filter(|part| parts.contains(part));
		let placed: HashSet<Ref> = joints.iter().filter(|joint| joint.motor.is_some()).map(|joint| joint.part1).collect();
		let root = named("HumanoidRootPart")
			.or(primary)
			.or_else(|| joints.iter().map(|joint| joint.part0).find(|part| !placed.contains(part)))
			.or_else(|| order.iter().copied().find(|part| parts.contains(part)))
			.context("the model has no part")?;
		Ok(Self { root, joints, bones })
	}

	/// Where each part the root reaches along the joints goes when each Motor6D's Transform is `transforms` of its
	/// Part1's name (identity for one it does not name), the root staying at `root`. The root itself is not listed.
	pub fn place(&self, root: Affine3A, transforms: &HashMap<String, Affine3A>) -> Vec<(Ref, Affine3A)> {
		let mut placed: HashMap<Ref, Affine3A> = HashMap::from([(self.root, root)]);
		let mut order = Vec::new();
		let mut queue = VecDeque::from([self.root]);
		while let Some(part) = queue.pop_front() {
			let here = placed[&part];
			for joint in &self.joints {
				let transform = joint.motor.as_ref().and_then(|name| transforms.get(name)).copied().unwrap_or(Affine3A::IDENTITY);
				let offset = joint.c0 * transform * joint.c1.inverse();
				let (other, at) = if joint.part0 == part {
					(joint.part1, here * offset)
				} else if joint.part1 == part {
					(joint.part0, here * offset.inverse())
				} else {
					continue;
				};
				if let std::collections::hash_map::Entry::Vacant(entry) = placed.entry(other) {
					entry.insert(at);
					order.push((other, at));
					queue.push_back(other);
				}
			}
		}
		order
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use glam::{Quat, Vec3};
	use rbx_dom_weak::InstanceBuilder;

	fn cframe(transform: Affine3A) -> Variant {
		Variant::CFrame(crate::scene::build::cframe(transform))
	}

	/// A KeyframeSequence of two Keyframes, each with a Pose "Arm" under a Pose "Root".
	fn sequence(style: &str, direction: &str, end: Affine3A) -> (WeakDom, Ref) {
		let mut dom = WeakDom::new(InstanceBuilder::new("Folder"));
		let enum_of = |name: &str, item: &str| Variant::Enum(rbx_dom_weak::types::Enum::from_u32(props::database().enums[name].items[item]));
		let sequence = dom.insert(dom.root_ref(), InstanceBuilder::new("KeyframeSequence").with_property("Loop", false));
		for (time, pose) in [(0.0f32, Affine3A::IDENTITY), (1.0, end)] {
			let keyframe = dom.insert(sequence, InstanceBuilder::new("Keyframe").with_property("Time", time));
			let root = dom.insert(keyframe, InstanceBuilder::new("Pose").with_name("Root"));
			dom.insert(root, InstanceBuilder::new("Pose").with_name("Arm").with_property("CFrame", cframe(pose)).with_property("EasingStyle", enum_of("PoseEasingStyle", style)).with_property("EasingDirection", enum_of("PoseEasingDirection", direction)));
		}
		(dom, sequence)
	}

	/// Between two keys a joint goes as the first key eases it: Linear halfway at 0.5; Constant Out held; Cubic In as
	/// TweenService's Cubic Out, CubicV2 In as its Cubic In.
	#[test]
	fn a_joint_goes_between_keys_as_the_first_eases_it() {
		let end = Affine3A::from_rotation_translation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2), Vec3::new(0.0, 2.0, 0.0));
		let (dom, referent) = sequence("Linear", "In", end);
		let read = Sequence::read(&dom, referent).unwrap();
		assert_eq!((read.length, read.looped), (1.0, false));
		let half = read.pose("Arm", 0.5).unwrap();
		assert!(half.abs_diff_eq(between(&Affine3A::IDENTITY, &end, 0.5), 1e-6));
		assert!((Vec3::from(half.translation) - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-6);
		assert!(read.pose("Arm", 2.0).unwrap().abs_diff_eq(end, 1e-6));
		assert!(read.pose("Root", 0.5).unwrap().abs_diff_eq(Affine3A::IDENTITY, 1e-6));
		assert!(read.pose("Leg", 0.5).is_none());
		let at = |style: &str, direction: &str, time: f32| {
			let (dom, referent) = sequence(style, direction, end);
			Vec3::from(Sequence::read(&dom, referent).unwrap().pose("Arm", time).unwrap().translation).y / 2.0
		};
		assert_eq!(at("Constant", "Out", 0.9), 0.0);
		assert!((at("Cubic", "In", 0.25) - ease(0.25, Some("Cubic"), Some("Out"))).abs() < 1e-5);
		assert!((at("CubicV2", "In", 0.25) - 0.25f32.powi(3)).abs() < 1e-5);
	}

	/// Each Pose easing as Studio 0.750 played it: a two-part rig (a Motor6D), a two-key sequence moving the joint 10
	/// studs with the first key's style and direction, the track held (speed 0) at each TimePosition and
	/// Motor6D.Transform read three frames later; the fraction of the way. A turn takes the same fractions (Studio,
	/// Constant and Elastic turning 60 degrees too).
	#[test]
	fn pose_easing_is_as_studio_plays_it() {
		const TIMES: [f32; 7] = [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9];
		const MEASURED: [(&str, &str, [f32; 7]); 18] = [
			("Linear", "In", [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]),
			("Linear", "Out", [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]),
			("Linear", "InOut", [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]),
			("Constant", "In", [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
			("Constant", "Out", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
			("Constant", "InOut", [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
			("Cubic", "In", [0.27100, 0.57812, 0.78400, 0.87500, 0.93600, 0.98438, 0.99900]),
			("Cubic", "Out", [0.00100, 0.01562, 0.06400, 0.12500, 0.21600, 0.42188, 0.72900]),
			("Cubic", "InOut", [0.00400, 0.06250, 0.25600, 0.50000, 0.74400, 0.93750, 0.99600]),
			("CubicV2", "In", [0.00100, 0.01562, 0.06400, 0.12500, 0.21600, 0.42188, 0.72900]),
			("CubicV2", "Out", [0.27100, 0.57812, 0.78400, 0.87500, 0.93600, 0.98438, 0.99900]),
			("CubicV2", "InOut", [0.00400, 0.06250, 0.25600, 0.50000, 0.74400, 0.93750, 0.99600]),
			("Elastic", "In", [0.00195, -0.00552, 0.01562, -0.01562, -0.03125, 0.08839, -0.25000]),
			("Elastic", "Out", [1.25000, 0.91161, 1.03125, 1.01562, 0.98438, 1.00552, 0.99805]),
			("Elastic", "InOut", [0.00034, 0.01197, -0.11746, 0.50000, 1.11746, 0.98803, 0.99966]),
			("Bounce", "In", [0.01188, 0.02734, 0.22750, 0.23438, 0.09000, 0.52734, 0.92437]),
			("Bounce", "Out", [0.07563, 0.47266, 0.91000, 0.76562, 0.77250, 0.97266, 0.98812]),
			("Bounce", "InOut", [0.03000, 0.11719, 0.34875, 0.50000, 0.53000, 0.61719, 0.84875]),
		];
		let end = Affine3A::from_rotation_translation(Quat::from_rotation_z(60f32.to_radians()), Vec3::new(10.0, 0.0, 0.0));
		for (style, direction, measured) in MEASURED {
			let (dom, referent) = sequence(style, direction, end);
			let read = Sequence::read(&dom, referent).unwrap();
			for (time, want) in TIMES.into_iter().zip(measured) {
				let pose = read.pose("Arm", time).unwrap();
				let (x, turned) = (pose.translation.x / 10.0, Quat::from_mat3a(&pose.matrix3).to_euler(glam::EulerRot::XYZ).2.to_degrees() / 60.0);
				assert!((x - want).abs() < 1e-4, "{style} {direction} at {time}: {x}, Studio {want}");
				assert!((turned - want).abs() < 1e-3, "{style} {direction} at {time}: turned {turned}, Studio {want}");
			}
			// a key's own time is the key
			assert!(read.pose("Arm", 0.0).unwrap().abs_diff_eq(Affine3A::IDENTITY, 1e-6), "{style} {direction} at 0");
		}
	}

	/// A rig places Part1 of a Motor6D at Part0 * C0 * Transform * C1:Inverse(), and what is welded to it along.
	#[test]
	fn a_rig_places_its_parts_along_its_joints() {
		let mut dom = WeakDom::new(InstanceBuilder::new("Model"));
		let model = dom.root_ref();
		let root = dom.insert(model, InstanceBuilder::new("Part").with_name("Root").with_property("CFrame", cframe(Affine3A::from_translation(Vec3::new(0.0, 5.0, 0.0)))));
		let arm = dom.insert(model, InstanceBuilder::new("Part").with_name("Arm"));
		let hand = dom.insert(model, InstanceBuilder::new("Part").with_name("Hand"));
		let (c0, c1) = (Affine3A::from_translation(Vec3::new(1.0, 0.0, 0.0)), Affine3A::from_translation(Vec3::new(0.0, 1.0, 0.0)));
		dom.insert(root, InstanceBuilder::new("Motor6D").with_property("Part0", Variant::Ref(root)).with_property("Part1", Variant::Ref(arm)).with_property("C0", cframe(c0)).with_property("C1", cframe(c1)));
		dom.insert(arm, InstanceBuilder::new("Weld").with_property("Part0", Variant::Ref(hand)).with_property("Part1", Variant::Ref(arm)).with_property("C0", cframe(Affine3A::from_translation(Vec3::new(0.0, 2.0, 0.0)))));
		let rig = Rig::of(&dom, model).unwrap();
		assert_eq!(rig.root, root);
		let turn = Affine3A::from_quat(Quat::from_rotation_x(0.5));
		let placed: HashMap<Ref, Affine3A> = rig.place(Affine3A::from_translation(Vec3::new(0.0, 5.0, 0.0)), &HashMap::from([("Arm".to_string(), turn)])).into_iter().collect();
		let arm_at = Affine3A::from_translation(Vec3::new(0.0, 5.0, 0.0)) * c0 * turn * c1.inverse();
		assert!(placed[&arm].abs_diff_eq(arm_at, 1e-6));
		// the Weld's Part0 is placed from its Part1: Part1 = Part0 * C0, so Part0 = Part1 * C0:Inverse()
		assert!(placed[&hand].abs_diff_eq(arm_at * Affine3A::from_translation(Vec3::new(0.0, -2.0, 0.0)), 1e-6));
		assert!(!placed.contains_key(&root));
	}
}
