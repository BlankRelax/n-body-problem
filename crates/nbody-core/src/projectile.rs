//! Projectile mode: inject an interloper on a hyperbolic approach and
//! classify what the system does to it.
//!
//! # Setting up the approach
//!
//! An object arriving from infinity is characterised by its excess speed
//! `v_∞` and impact parameter `b` (the offset of its undeflected straight
//! path from the system's centre of mass). Relative to the barycentre and
//! total mass of the system the incoming leg is a two-body hyperbola with
//!
//! ```text
//! a = μ / v_∞²,   e = sqrt(1 + b²/a²),   p = b²/a,   q = sqrt(a² + b²) − a
//! ```
//!
//! [`hyperbolic_approach_state`] evaluates that hyperbola at a chosen start
//! distance, so the projectile begins exactly on the trajectory it would
//! have followed from infinity instead of being launched with an ad-hoc
//! velocity. The start distance defaults to ten times the system's extent,
//! where the system's field is a monopole to better than a percent, but
//! never less than a hundred times the largest body's radius or three times
//! the predicted periapsis and the impact parameter
//! ([`default_start_distance`]).
//!
//! # Classifying the outcome
//!
//! Energy conservation forbids capture by a *single* point mass: a body
//! arriving from infinity leaves again with the same `v_∞`. Capture needs a
//! third body to absorb energy (a close pass behind a planet is the classic
//! mechanism), and the same exchange can kick a planet out instead. The
//! [`ProjectileTracker`] therefore watches the projectile's specific energy
//! relative to the rest of the system,
//!
//! ```text
//! ε = ½ |v − v_cm|² − (M + m)/M · Σ_j G m_j / |r − r_j|
//! ```
//!
//! where `m` is the projectile's mass and `M = Σ_j m_j` the rest. The factor
//! `(M + m)/M` makes ε the energy of the relative motion per unit reduced
//! mass: for a single other body it is exactly `½ v_rel² − G(M + m)/r`, the
//! quantity that is conserved along the approach hyperbola and that fixes
//! the orbital elements the tracker reports (`μ = G(M + m)`). It reports
//!
//! * **Ejected** once ε > 0, the projectile is receding and has gone back
//!   past its start distance (with the outgoing `v_∞` and deflection angle);
//! * **Captured** once ε < 0, it is past periapsis and clear of three Hill
//!   radii of every secondary: energy is exchanged only in encounters, so
//!   it will come back. A hit-and-run bounce is not a capture: it leaves
//!   the projectile bound to the body it struck on an orbit whose periapsis
//!   lies inside that body, so the verdict is withheld (phase *rebounding*)
//!   and the fall-back is followed to the re-impact, which normally merges
//!   the pair; a rebound that leaves it unbound from that body is judged by
//!   the ordinary rules. A run that goes on past the verdict (the GUI, the
//!   shell) still has the projectile followed: its orbits are counted, its
//!   elements kept current, and a later encounter can eject it or merge it;
//! * **Merged** when a collision absorbed it into another body;
//! * which original members, if any, were themselves unbound by the visit.

use crate::body::{Body, BodyId, BodyKind};
use crate::collision::{CollisionEvent, CollisionOutcome};
use crate::orbit::{self, OrbitalElements};
use crate::simulation::{Simulation, SimulationConfig};
use crate::structure::{SphericalStructure, StructureError};
use crate::system::NBodySystem;
use crate::vector::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ProjectileError {
    #[error("excess speed must be positive and finite (got {0})")]
    NonPositiveSpeed(f64),
    #[error("impact parameter must be non-negative and finite (got {0})")]
    NegativeImpactParameter(f64),
    #[error("start distance {start:.4e} m is inside the periapsis {periapsis:.4e} m of the approach hyperbola")]
    StartInsidePeriapsis { start: f64, periapsis: f64 },
    #[error("start distance must be positive and finite (got {0})")]
    NonPositiveStartDistance(f64),
    #[error("gravitational parameter must be non-negative and finite (got {0})")]
    NegativeMu(f64),
    #[error("the target system has no bodies")]
    EmptySystem,
    #[error("approach direction must be a non-zero finite vector")]
    BadDirection,
    #[error("offset direction must be a finite vector (got {0})")]
    BadOffsetDirection(Vec3),
    #[error("a launch needs a finite position and velocity (got {position} and {velocity})")]
    NonFiniteState { position: Vec3, velocity: Vec3 },
    #[error(transparent)]
    Structure(#[from] StructureError),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProjectileSpec {
    pub name: String,
    pub structure: SphericalStructure,
    /// Hyperbolic excess speed, m/s.
    pub v_infinity: f64,
    /// Impact parameter, m.
    pub impact_parameter: f64,
    /// Direction of the velocity at infinity (need not be normalised).
    pub direction: Vec3,
    /// Direction of the impact-parameter offset; defaults to `z × direction`
    /// (in-plane for a system orbiting in the x-y plane).
    pub offset_direction: Option<Vec3>,
    /// Distance from the barycentre at which the projectile is created.
    pub start_distance: Option<f64>,
}

impl ProjectileSpec {
    pub fn new(name: impl Into<String>, structure: SphericalStructure, v_infinity: f64, impact_parameter: f64) -> Self {
        ProjectileSpec {
            name: name.into(),
            structure,
            v_infinity,
            impact_parameter,
            direction: Vec3::X,
            offset_direction: None,
            start_distance: None,
        }
    }

    pub fn with_direction(mut self, d: Vec3) -> Self {
        self.direction = d;
        self
    }

    pub fn with_offset_direction(mut self, d: Vec3) -> Self {
        self.offset_direction = Some(d);
        self
    }

    pub fn with_start_distance(mut self, d: f64) -> Self {
        self.start_distance = Some(d);
        self
    }
}

/// The world-frame images of the perifocal axes of an approach hyperbola:
/// periapsis on +x, motion anticlockwise about +z, the incoming asymptote
/// running along `dir` and displaced towards `off`. In the perifocal frame
/// the asymptote's direction is `(1, sqrt(e² − 1)) / e`, and `sqrt(e² − 1)`
/// is `b/a`, given as `ba`: the subtraction loses it once `e` is within
/// rounding of one.
struct Axes([Vec3; 3]);

impl Axes {
    fn new(e: f64, ba: f64, dir: Vec3, off: Vec3) -> Axes {
        let v_inf_pf = Vec3::new(1.0 / e, ba / e, 0.0);
        // The offset of the asymptote from the focus, r_⊥ = v̂ × h / |v| with h along +z.
        let b_pf = Vec3::new(v_inf_pf.y, -v_inf_pf.x, 0.0);
        let n_pf = v_inf_pf.cross(b_pf);
        let n_world = dir.cross(off);
        let rotate = |u: Vec3| dir * u.dot(v_inf_pf) + off * u.dot(b_pf) + n_world * u.dot(n_pf);
        Axes([rotate(Vec3::X), rotate(Vec3::Y), rotate(Vec3::Z)])
    }

    fn rotate(&self, u: Vec3) -> Vec3 {
        self.0[0] * u.x + self.0[1] * u.y + self.0[2] * u.z
    }
}

fn approach_directions(direction: Vec3, offset: Option<Vec3>) -> Result<(Vec3, Vec3), ProjectileError> {
    // `try_normalized` is `None` for a vector with an infinite or NaN
    // component as for the zero vector. An offset like that fell back to
    // the default offset without a word; it is refused by name.
    let dir = direction.try_normalized().ok_or(ProjectileError::BadDirection)?;
    if let Some(o) = offset.filter(|o| !o.is_finite()) {
        return Err(ProjectileError::BadOffsetDirection(o));
    }
    let off = offset.unwrap_or_else(|| Vec3::Z.cross(dir)).reject_from_unit(dir).try_normalized().unwrap_or_else(|| dir.any_orthonormal());
    Ok((dir, off))
}

/// Position and velocity (relative to the attracting centre) of a body on
/// the incoming branch of the hyperbola defined by `v_inf` and `b`, at
/// distance `d`. `direction` is the velocity direction at infinity and
/// `offset` the direction in which the undeflected path is displaced.
pub fn hyperbolic_approach_state(
    mu: f64,
    v_inf: f64,
    b: f64,
    d: f64,
    direction: Vec3,
    offset: Option<Vec3>,
) -> Result<(Vec3, Vec3), ProjectileError> {
    Ok(approach_geometry(mu, v_inf, b, d, direction, offset)?.state())
}

/// Everything about an incoming hyperbola that is fixed analytically: the
/// start state, where and when periapsis is reached, and the deflection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ApproachGeometry {
    pub position: Vec3,
    pub velocity: Vec3,
    /// Distance from the focus the hyperbola was evaluated at: `|position|`, as given.
    pub start_distance: f64,
    /// Periapsis point relative to the focus.
    pub periapsis: Vec3,
    pub periapsis_distance: f64,
    /// Flight time from the start state to periapsis.
    pub time_to_periapsis: f64,
    /// Two-body deflection angle, rad.
    pub deflection: f64,
    /// Infinite when nothing pulls (`mu = 0`): the path is then a straight line.
    pub eccentricity: f64,
}

impl ApproachGeometry {
    pub fn state(&self) -> (Vec3, Vec3) {
        (self.position, self.velocity)
    }
}

/// The approach hyperbola of excess speed `v_inf` and impact parameter `b`
/// about a focus of gravitational parameter `mu`, evaluated at distance
/// `d` on its incoming branch.
///
/// Every quantity is written so that it stays exact as `b → 0`, where the
/// hyperbola closes up on a straight fall into the focus and the usual
/// forms lose it: `e − 1` is taken as `(b/a)² / (1 + e)` rather than as a
/// subtraction, the velocity from the two integrals of the motion (the
/// angular momentum `b v∞` fixes the transverse speed `b v∞ / d`, the
/// energy `½ v∞²` the speed) rather than from `sqrt(μ/p)`, which is
/// infinite at `b = 0`, `e sin ν` as the root of `(e − 1 + p/d)(e + 1 −
/// p/d)`, and the hyperbolic anomaly from `cosh H − 1 = (d − q)/(a e)`.
/// Evaluated through `e − 1` and `1 + e cos ν` as differences of nearly
/// equal numbers, a projectile aimed within 1e-6 au of the Sun's centre at
/// 1 au/yr (`b` of 2.5e-8 `a`, `a = μ/v∞²`) started with a quarter of its
/// energy and a third of its angular momentum wrong, bound where it should
/// have been unbound from 4e-7 au down, and its flight time to periapsis
/// read as half the true one, or as zero, so the run it was given was the
/// 100-unit floor, not three flight times. A head-on shot (`b = 0`) is the same formulas'
/// limit, with the exact time of a radial fall, where it was integrated by
/// Simpson's rule to a few parts in a million. With `mu = 0` nothing pulls
/// and the path is a straight line past the focus at distance `b`.
///
/// The speed, the impact parameter and the start distance must be finite
/// as well as of the right sign (NaN fails each test, as it fails every
/// comparison): `--v-inf inf` (or `1e400`, which reads as infinity) put
/// the projectile at NaN with "periapsis NaN after NaN", `--distance inf`
/// at `(-inf, NaN, NaN)`, and `--b inf` was refused as a start inside a
/// periapsis of infinity, none of them saying what was wrong. So must
/// `mu`, which may be zero but not negative: gravity that repels has no
/// approach hyperbola, and taken as given it made `a`, the periapsis and
/// the flight time negative ("periapsis -0.028 au after -3.84 year" for
/// the comet of a scenario with `g < 0`).
pub fn approach_geometry(
    mu: f64,
    v_inf: f64,
    b: f64,
    d: f64,
    direction: Vec3,
    offset: Option<Vec3>,
) -> Result<ApproachGeometry, ProjectileError> {
    if !(v_inf > 0.0 && v_inf.is_finite()) {
        return Err(ProjectileError::NonPositiveSpeed(v_inf));
    }
    if !(b >= 0.0 && b.is_finite()) {
        return Err(ProjectileError::NegativeImpactParameter(b));
    }
    if !(d > 0.0 && d.is_finite()) {
        return Err(ProjectileError::NonPositiveStartDistance(d));
    }
    let (dir, off) = approach_directions(direction, offset)?;
    if !(mu >= 0.0 && mu.is_finite()) {
        return Err(ProjectileError::NegativeMu(mu));
    }
    if mu == 0.0 {
        // The limit e → ∞ (a → 0) of the hyperbola below: a straight line
        // along `dir`, displaced by `b` towards `off`, at `v∞` throughout.
        if d < b {
            return Err(ProjectileError::StartInsidePeriapsis { start: d, periapsis: b });
        }
        let along = (d * d - b * b).sqrt();
        return Ok(ApproachGeometry {
            position: off * b - dir * along,
            velocity: dir * v_inf,
            start_distance: d,
            periapsis: off * b,
            periapsis_distance: b,
            time_to_periapsis: along / v_inf,
            deflection: 0.0,
            eccentricity: f64::INFINITY,
        });
    }
    // a = μ/v∞² is the magnitude of the semi-major axis; e = sqrt(1 + (b/a)²),
    // p = b²/a and q = a(e − 1). For b ≪ a the subtraction e − 1 loses the
    // difference, and for b ≫ a squaring b/a could overflow: each is taken
    // the way that keeps it.
    let a = mu / (v_inf * v_inf);
    let ba = b / a;
    let e = ba.hypot(1.0);
    let em1 = if ba < 1.0 { ba * ba / (1.0 + e) } else { e - 1.0 };
    let p = b * ba;
    let q = a * em1;
    if d < q {
        return Err(ProjectileError::StartInsidePeriapsis { start: d, periapsis: q });
    }
    let axes = Axes::new(e, ba, dir, off);
    // The state at distance d on the incoming branch (ν < 0). The conic
    // equation gives e cos ν = p/d − 1, and e sin ν follows from
    // e² − (p/d − 1)² = (e − 1 + p/d)(e + 1 − p/d); the speed comes from the
    // energy and the transverse component from the angular momentum.
    let pd = p / d;
    let cos_nu = ((pd - 1.0) / e).clamp(-1.0, 1.0);
    let sin_nu = -((em1 + pd) * (e + 1.0 - pd)).max(0.0).sqrt() / e;
    let v_t = b * v_inf / d;
    let v_r = -(v_inf * v_inf + 2.0 * mu / d - v_t * v_t).max(0.0).sqrt();
    let r_pf = Vec3::new(d * cos_nu, d * sin_nu, 0.0);
    let v_pf = Vec3::new(v_r * cos_nu - v_t * sin_nu, v_r * sin_nu + v_t * cos_nu, 0.0);
    // The hyperbolic anomaly from r = a(e cosh H − 1), as cosh H − 1 =
    // (d − q)/(a e), with sinh H = −sqrt((cosh H − 1)(cosh H + 1)) on the
    // incoming branch; Kepler's equation M = e sinh H − H then gives the
    // time to periapsis as −M sqrt(a³/μ) = −M a/v∞.
    let cosh_m1 = (d - q) / (a * e);
    let sinh_h = -(cosh_m1 * (cosh_m1 + 2.0)).sqrt();
    let big_h = sinh_h.asinh();
    let time_to_periapsis = -(e * sinh_h - big_h) * a / v_inf;
    Ok(ApproachGeometry {
        position: axes.rotate(r_pf),
        velocity: axes.rotate(v_pf),
        start_distance: d,
        periapsis: axes.rotate(Vec3::new(q, 0.0, 0.0)),
        periapsis_distance: q,
        time_to_periapsis,
        deflection: orbit::hyperbolic_deflection(mu, v_inf, b),
        eccentricity: e,
    })
}

/// Default start distance: well outside the system, and outside periapsis.
pub fn default_start_distance(system: &NBodySystem, mu: f64, v_inf: f64, b: f64) -> f64 {
    let extent = system.extent();
    let radius = system.bodies().iter().map(|b| b.radius()).fold(0.0, f64::max);
    let q = orbit::hyperbolic_periapsis(mu, v_inf, b);
    (10.0 * extent).max(100.0 * radius).max(3.0 * q).max(3.0 * b)
}

/// How long a run should give `spec`, fired at `system`, to reach a verdict
/// when neither the scenario nor the caller says: `floor`, or three times
/// the flight time from the start distance to periapsis when that is
/// longer. An ejection is declared only once the projectile has receded
/// past its start distance again, two flight times in, a capture once it
/// is past periapsis and clear of every secondary's Hill sphere, so a run
/// of the floor alone can end with the projectile still on its way in: the
/// Solar System preset puts the start ten times Neptune's distance out,
/// 300 au, and a rogue planet at 1 au/yr was given up on after 100 years
/// with 186 au still to go, every cell of a sweep at the preset a `?`.
/// The time is the two-body one of [`approach_of`]; a spec the geometry
/// refuses (which [`inject`] refuses too) gets the floor.
pub fn default_max_time(system: &NBodySystem, spec: &ProjectileSpec, floor: f64) -> f64 {
    match approach_of(system, spec) {
        Ok(geo) if geo.time_to_periapsis.is_finite() => floor.max(3.0 * geo.time_to_periapsis),
        _ => floor,
    }
}

/// The two-body approach `spec` makes at `system`: the hyperbola about the
/// system's barycentre and total mass, evaluated at the start distance the
/// spec gives or the default ([`default_start_distance`]), with where and
/// when it reaches periapsis and the deflection. [`inject`] starts the
/// projectile on its state, and what the reports and the GUI's panel
/// predict for a launch is read off it.
pub fn approach_of(system: &NBodySystem, spec: &ProjectileSpec) -> Result<ApproachGeometry, ProjectileError> {
    let mu = system.g * (system.total_mass() + spec.structure.mass());
    let d = spec.start_distance.unwrap_or_else(|| default_start_distance(system, mu, spec.v_infinity, spec.impact_parameter));
    approach_geometry(mu, spec.v_infinity, spec.impact_parameter, d, spec.direction, spec.offset_direction)
}

/// Create the projectile body on its incoming hyperbola
/// ([`approach_of`]) and a tracker for it. A name already in use gets a
/// numeric suffix ([`NBodySystem::unique_name`]): a second projectile
/// launched under the same name must not leave two bodies of one name,
/// which a saved scenario would refuse to reload.
pub fn inject(system: &mut NBodySystem, spec: &ProjectileSpec) -> Result<(BodyId, ProjectileTracker), ProjectileError> {
    if system.is_empty() {
        return Err(ProjectileError::EmptySystem);
    }
    let geo = approach_of(system, spec)?;
    let (r, v) = geo.state();
    let com = system.center_of_mass();
    let vcom = system.com_velocity();
    let original_ids = system.ids();
    let body = Body::new(system.unique_name(&spec.name), spec.structure.clone(), com + r, vcom + v).with_kind(BodyKind::Projectile);
    let id = system.add(body);
    let mut tracker = ProjectileTracker::new(system, id, original_ids, geo.start_distance, spec.v_infinity, spec.direction.normalized());
    tracker.update(system, &[]);
    Ok((id, tracker))
}

/// Create a projectile at an explicit position and velocity (a launch from
/// inside the system rather than an arrival from infinity) and a tracker for
/// it. The tracker's "incoming" excess speed is the one implied by the launch
/// energy (zero when the launch is already bound), and an escape is declared
/// once the projectile has receded beyond the larger of its launch distance
/// and three times the system's extent. A name already in use gets a
/// numeric suffix. A position or velocity with an infinite or NaN
/// component is refused: a speed typed as `inf` in the GUI's panel put a
/// body of infinite velocity into the system, NaN everywhere a step later.
pub fn inject_at(
    system: &mut NBodySystem,
    name: impl Into<String>,
    structure: SphericalStructure,
    position: Vec3,
    velocity: Vec3,
) -> Result<(BodyId, ProjectileTracker), ProjectileError> {
    if system.is_empty() {
        return Err(ProjectileError::EmptySystem);
    }
    if !(position.is_finite() && velocity.is_finite()) {
        return Err(ProjectileError::NonFiniteState { position, velocity });
    }
    let extent = system.extent();
    let original_ids = system.ids();
    let body = Body::new(system.unique_name(&name.into()), structure, position, velocity).with_kind(BodyKind::Projectile);
    let id = system.add(body);
    let idx = system.index_of(id).expect("just added");
    let (eps, r, v, _) = specific_energy_relative(system, idx).ok_or(ProjectileError::EmptySystem)?;
    let v_inf = if eps > 0.0 { (2.0 * eps).sqrt() } else { 0.0 };
    let dir = v.try_normalized().unwrap_or(Vec3::X);
    let start_distance = r.norm().max(3.0 * extent);
    let mut tracker = ProjectileTracker::new(system, id, original_ids, start_distance, v_inf, dir);
    tracker.launched = true;
    // A launch that is not moving inward has, in effect, already had its periapsis.
    if r.dot(v) >= 0.0 {
        tracker.periapsis_passages = 1;
    }
    tracker.update(system, &[]);
    Ok((id, tracker))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Before the first periapsis passage.
    Approaching,
    /// Past periapsis, unbound and moving outward, but not yet past the start distance.
    Receding,
    /// Past periapsis, unbound, but falling back in (multi-body interplay).
    Interacting,
    /// Within a few Hill radii of a secondary body; verdicts are suspended.
    Encounter,
    /// Bounced off a body and still on an orbit that falls back onto it.
    Rebounding,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    InFlight { phase: Phase },
    Captured { orbits: u32, elements: OrbitalElements },
    Ejected { v_infinity_out: f64, deflection: f64, specific_energy_change: f64 },
    Merged { into: String, time: f64 },
    Undetermined,
}

impl Outcome {
    /// The experiment has its verdict (captured, ejected or merged), so a
    /// run after one can stop: [`Simulation::run_projectile`] does, and so
    /// does every cell of a [`sweep`]. Only a merger or an ejection ends
    /// the tracking, though; a captured projectile is still followed (see
    /// [`ProjectileTracker::update`]).
    pub fn is_terminal(&self) -> bool {
        matches!(self, Outcome::Captured { .. } | Outcome::Ejected { .. } | Outcome::Merged { .. })
    }

    pub fn class(&self) -> OutcomeClass {
        match self {
            Outcome::Captured { .. } => OutcomeClass::Captured,
            Outcome::Ejected { .. } => OutcomeClass::Ejected,
            Outcome::Merged { .. } => OutcomeClass::Merged,
            Outcome::InFlight { .. } | Outcome::Undetermined => OutcomeClass::Undetermined,
        }
    }

    pub fn label(&self) -> String {
        match self {
            Outcome::InFlight { phase } => format!(
                "in flight ({})",
                match phase {
                    Phase::Approaching => "approaching",
                    Phase::Receding => "receding",
                    Phase::Interacting => "interacting",
                    Phase::Encounter => "close encounter",
                    Phase::Rebounding => "falling back after a bounce",
                }
            ),
            Outcome::Captured { orbits, elements } => format!(
                "CAPTURED: bound orbit a={:.4e} m, e={:.3}, period={:.4e} s ({} full orbits so far)",
                elements.elements.a,
                elements.elements.e,
                elements.period.unwrap_or(f64::NAN),
                orbits
            ),
            Outcome::Ejected { v_infinity_out, deflection, specific_energy_change } => format!(
                "EJECTED: leaves with v_inf={:.4e} m/s, deflected by {:.2}°, Δε={:+.4e} J/kg",
                v_infinity_out,
                deflection.to_degrees(),
                specific_energy_change
            ),
            Outcome::Merged { into, time } => format!("MERGED into {into} at t={time:.4e} s"),
            Outcome::Undetermined => "undetermined".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeClass {
    Captured,
    Ejected,
    Merged,
    Undetermined,
}

impl OutcomeClass {
    pub fn symbol(self) -> char {
        match self {
            OutcomeClass::Captured => 'C',
            OutcomeClass::Ejected => '.',
            OutcomeClass::Merged => '#',
            OutcomeClass::Undetermined => '?',
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            OutcomeClass::Captured => "captured",
            OutcomeClass::Ejected => "ejected",
            OutcomeClass::Merged => "merged",
            OutcomeClass::Undetermined => "undetermined",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectileTracker {
    pub id: BodyId,
    pub name: String,
    pub original_ids: Vec<BodyId>,
    pub start_distance: f64,
    pub start_time: f64,
    pub incoming_v_infinity: f64,
    pub incoming_direction: Vec3,
    /// ε at injection or launch (½ v∞² for an arrival from infinity): what
    /// the Δε of an ejection is measured from.
    pub initial_specific_energy: f64,
    pub specific_energy: f64,
    pub distance: f64,
    pub closest_approach: f64,
    pub closest_approach_time: f64,
    /// Nearest any surface ever got (name, surface-to-surface gap in m):
    /// zero for a body the projectile struck (merged with or bounced off),
    /// negative if it passed through one with collisions off.
    pub closest_body: Option<(String, f64)>,
    pub periapsis_passages: u32,
    pub apoapsis_passages: u32,
    pub outcome: Outcome,
    /// Original bodies absorbed by the projectile.
    pub absorbed: Vec<String>,
    /// The secondary whose Hill sphere the projectile is currently inside.
    pub encounter_with: Option<String>,
    /// `true` for a projectile launched from an explicit position inside the
    /// system ([`inject_at`]) rather than arriving from infinity.
    #[serde(default)]
    pub launched: bool,
    /// Bounces (hit-and-run contacts) the projectile has survived.
    #[serde(default)]
    pub bounces: u32,
    /// The body the projectile last bounced off, by id and name.
    #[serde(default)]
    rebound_from: Option<(BodyId, String)>,
    initially_bound: Vec<(BodyId, bool)>,
    last_radial_sign: i8,
}

/// Specific energy of body `idx` relative to all the other bodies, with its
/// position and velocity relative to their barycentre and their total mass.
///
/// The potential is scaled by `(m_rest + m)/m_rest`, so that for a single
/// other body the result is the two-body relative energy
/// `½ v_rel² − G(M + m)/r` (per unit reduced mass), consistent with the
/// `μ = G(M + m)` the reported orbital elements use. Without the factor a
/// massive interloper's ε would exceed the true relative energy by `G m/r`
/// and could read as unbound while its elements were elliptic.
fn specific_energy_relative(system: &NBodySystem, idx: usize) -> Option<(f64, Vec3, Vec3, f64)> {
    let bodies = system.bodies();
    let me = &bodies[idx];
    let mut m_rest = 0.0;
    let mut com = Vec3::ZERO;
    let mut vcom = Vec3::ZERO;
    let mut potential = 0.0;
    for (j, b) in bodies.iter().enumerate() {
        if j == idx {
            continue;
        }
        m_rest += b.mass();
        com += b.position * b.mass();
        vcom += b.velocity * b.mass();
        let d = me.position.distance(b.position);
        if d > 0.0 {
            potential -= system.g * b.mass() / d;
        }
    }
    if m_rest <= 0.0 {
        return None;
    }
    com /= m_rest;
    vcom /= m_rest;
    let r = me.position - com;
    let v = me.velocity - vcom;
    let scale = (m_rest + me.mass()) / m_rest;
    Some((0.5 * v.norm_sq() + scale * potential, r, v, m_rest))
}

/// The specific energy of [`specific_energy_relative`] for every body at
/// once, into `out` (NaN for a body with no other mass to be relative to).
/// One pass over the pairs gathers every body's potential, the totals give
/// each its rest-of-system barycentre, so the whole system costs what three
/// bodies cost one at a time; `displaced` reads this for every original
/// body a report asks about, and the GUI's projectile panel asks every
/// frame.
fn specific_energies_relative(system: &NBodySystem, out: &mut Vec<f64>) {
    let bodies = system.bodies();
    let (mut m_total, mut p_total) = (0.0, Vec3::ZERO);
    for b in bodies {
        m_total += b.mass();
        p_total += b.momentum();
    }
    // First the potential sums Σ_k≠j m_k / d_jk, each pair visited once.
    out.clear();
    out.resize(bodies.len(), 0.0);
    for (i, a) in bodies.iter().enumerate() {
        for (j, b) in bodies.iter().enumerate().skip(i + 1) {
            let d = a.position.distance(b.position);
            if d > 0.0 {
                out[i] += b.mass() / d;
                out[j] += a.mass() / d;
            }
        }
    }
    for (b, e) in bodies.iter().zip(out.iter_mut()) {
        let m_rest = m_total - b.mass();
        *e = if m_rest > 0.0 {
            let v = b.velocity - (p_total - b.momentum()) / m_rest;
            let scale = (m_rest + b.mass()) / m_rest;
            0.5 * v.norm_sq() - scale * system.g * *e
        } else {
            f64::NAN
        };
    }
}

impl ProjectileTracker {
    fn new(system: &NBodySystem, id: BodyId, original_ids: Vec<BodyId>, start_distance: f64, v_inf: f64, direction: Vec3) -> Self {
        let mut energies = Vec::new();
        specific_energies_relative(system, &mut energies);
        let initially_bound = original_ids
            .iter()
            .map(|&oid| {
                let idx = system.index_of(oid).expect("original id present");
                (oid, energies[idx] < 0.0)
            })
            .collect();
        let name = system.get(id).map(|b| b.name.clone()).unwrap_or_default();
        // The projectile is in the system already: its energy now is the
        // one every later change is measured from, whether it starts on
        // its hyperbola (where it is ½ v∞²) or inside a planet's Hill
        // sphere, where `update` gives no verdict until it is clear.
        let (energy, distance) = system
            .index_of(id)
            .and_then(|idx| specific_energy_relative(system, idx))
            .map_or((0.5 * v_inf * v_inf, start_distance), |(eps, r, ..)| (eps, r.norm()));
        ProjectileTracker {
            id,
            name,
            original_ids,
            start_distance,
            start_time: system.time,
            incoming_v_infinity: v_inf,
            incoming_direction: direction,
            initial_specific_energy: energy,
            specific_energy: energy,
            distance,
            closest_approach: f64::INFINITY,
            closest_approach_time: system.time,
            closest_body: None,
            periapsis_passages: 0,
            apoapsis_passages: 0,
            outcome: Outcome::InFlight { phase: Phase::Approaching },
            absorbed: Vec::new(),
            encounter_with: None,
            launched: false,
            bounces: 0,
            rebound_from: None,
            initially_bound,
            last_radial_sign: 0,
        }
    }

    /// Refresh the tracker from the current system state and any collision
    /// events that happened during the last step.
    ///
    /// A merger or an escape ends the flight and the tracker with it; a
    /// capture does not. [`Simulation::run_projectile`] stops at the capture
    /// verdict, but the GUI and the shell run on, and a captured projectile
    /// is still flying: its orbits are counted, its elements and closest
    /// approaches kept current, the verdict is suspended again while it
    /// passes a secondary, and a later encounter or impact can eject it or
    /// merge it.
    pub fn update(&mut self, system: &NBodySystem, events: &[CollisionEvent]) -> &Outcome {
        if matches!(self.outcome, Outcome::Merged { .. } | Outcome::Ejected { .. }) {
            return &self.outcome;
        }
        for e in events {
            // The gaps below are measured after the step's collisions were
            // resolved, when a bounced pair has been pushed clear and a
            // merged one is a single body: a contact is the zero gap they
            // would not see.
            if e.a == self.id || e.b == self.id {
                let other = if e.a == self.id { &e.b_name } else { &e.a_name };
                if self.closest_body.as_ref().is_none_or(|(_, g)| *g > 0.0) {
                    self.closest_body = Some((other.clone(), 0.0));
                }
            }
            match &e.outcome {
                CollisionOutcome::Merged { survivor, removed } => {
                    if *removed == self.id {
                        let into = if e.a == *survivor { e.a_name.clone() } else { e.b_name.clone() };
                        self.outcome = Outcome::Merged { into, time: e.time };
                        return &self.outcome;
                    }
                    if *survivor == self.id {
                        let other = if e.a == *removed { e.a_name.clone() } else { e.b_name.clone() };
                        self.absorbed.push(other);
                    }
                }
                CollisionOutcome::Bounced { .. } if e.a == self.id || e.b == self.id => {
                    self.bounces += 1;
                    self.rebound_from = Some(if e.a == self.id { (e.b, e.b_name.clone()) } else { (e.a, e.a_name.clone()) });
                }
                CollisionOutcome::Bounced { .. } => {}
            }
        }
        let Some(idx) = system.index_of(self.id) else {
            self.outcome = Outcome::Undetermined;
            return &self.outcome;
        };
        let Some((eps, r, v, m_rest)) = specific_energy_relative(system, idx) else {
            self.outcome = Outcome::Undetermined;
            return &self.outcome;
        };
        self.specific_energy = eps;
        let dist = r.norm();
        self.distance = dist;
        if dist < self.closest_approach {
            self.closest_approach = dist;
            self.closest_approach_time = system.time;
        }
        // The names below are cloned only when they change: this runs every
        // step, and while the projectile closes in on a body or stays inside
        // its Hill sphere a fresh copy each step would be an allocation each.
        let me = &system.bodies()[idx];
        for (j, b) in system.bodies().iter().enumerate() {
            if j == idx {
                continue;
            }
            let gap = me.position.distance(b.position) - me.radius() - b.radius();
            if self.closest_body.as_ref().is_none_or(|(_, g)| gap < *g) {
                match &mut self.closest_body {
                    Some((name, g)) if *name == b.name => *g = gap,
                    _ => self.closest_body = Some((b.name.clone(), gap)),
                }
            }
        }

        // Inside a few Hill radii of a secondary the projectile's energy
        // relative to the system is dominated by that body's local well and
        // its barycentric radial motion is meaningless, so verdicts and
        // periapsis/apoapsis counting are suspended until it is clear again.
        let mut encounter = None;
        if let Some(primary) = system
            .bodies()
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != idx)
            .max_by(|a, b| a.1.mass().partial_cmp(&b.1.mass()).unwrap_or(std::cmp::Ordering::Equal))
        {
            let (pj, p) = primary;
            for (j, b) in system.bodies().iter().enumerate() {
                if j == idx || j == pj || b.mass() <= 0.0 {
                    continue;
                }
                // Within three Hill radii, d < 3 a (m / 3M)^(1/3), taken
                // cubed as d³ M < 9 a³ m to spare a cube root per body.
                let a_j = b.position.distance(p.position);
                let d = me.position.distance(b.position);
                if d * d * d * p.mass() < 9.0 * a_j * a_j * a_j * b.mass() {
                    encounter = Some(b.name.as_str());
                    break;
                }
            }
        }
        if self.encounter_with.as_deref() != encounter {
            self.encounter_with = encounter.map(str::to_string);
        }
        if self.encounter_with.is_some() {
            self.outcome = Outcome::InFlight { phase: Phase::Encounter };
            return &self.outcome;
        }

        let radial = r.dot(v);
        let sign: i8 = if radial > 0.0 {
            1
        } else if radial < 0.0 {
            -1
        } else {
            0
        };
        if sign != 0 {
            if self.last_radial_sign < 0 && sign > 0 {
                self.periapsis_passages += 1;
            } else if self.last_radial_sign > 0 && sign < 0 {
                self.apoapsis_passages += 1;
            }
            self.last_radial_sign = sign;
        }

        // Energy is exchanged only during encounters, so once the projectile
        // is past periapsis, clear of every secondary, and has ε < 0, it is
        // bound: it will come back. The exception is a bounce, which turns
        // the radial motion outward like a periapsis passage but leaves the
        // projectile on an orbit that re-impacts the body it struck; that
        // fall-back is followed rather than called a capture. Ejection is
        // declared conservatively, once it has receded beyond its start
        // distance with ε > 0.
        self.outcome = if eps > 0.0 && radial > 0.0 && dist >= self.start_distance && self.periapsis_passages >= 1 {
            let v_out = (2.0 * eps).sqrt();
            let cos = v.normalized().dot(self.incoming_direction).clamp(-1.0, 1.0);
            Outcome::Ejected { v_infinity_out: v_out, deflection: cos.acos(), specific_energy_change: eps - self.initial_specific_energy }
        } else if eps < 0.0 && self.periapsis_passages >= 1 {
            if self.falls_back_onto_rebound_partner(system, idx) {
                Outcome::InFlight { phase: Phase::Rebounding }
            } else {
                let mu = system.g * (m_rest + me.mass());
                Outcome::Captured { orbits: self.apoapsis_passages, elements: orbit::elements_from_state(mu, r, v) }
            }
        } else {
            let phase = if self.periapsis_passages == 0 {
                Phase::Approaching
            } else if radial > 0.0 {
                Phase::Receding
            } else {
                Phase::Interacting
            };
            Outcome::InFlight { phase }
        };
        &self.outcome
    }

    /// After a bounce the projectile is bound to the body it struck on an
    /// orbit whose periapsis lies inside that body (it left the surface with
    /// an outward radial velocity, so the contact point is not the
    /// periapsis), and unless the rest of the system lifts that periapsis
    /// it falls back and hits again. `true` while that is still the case,
    /// judged from the osculating two-body orbit about that body.
    fn falls_back_onto_rebound_partner(&self, system: &NBodySystem, idx: usize) -> bool {
        let Some(other) = self.rebound_from.as_ref().and_then(|(id, _)| system.get(*id)) else {
            return false;
        };
        let me = &system.bodies()[idx];
        let mu = system.g * (me.mass() + other.mass());
        let el = orbit::elements_from_state(mu, me.position - other.position, me.velocity - other.velocity);
        el.is_bound() && el.periapsis < me.radius() + other.radius()
    }

    /// The body the projectile last bounced off, if it has bounced at all.
    pub fn bounced_off(&self) -> Option<&str> {
        self.rebound_from.as_ref().map(|(_, name)| name.as_str())
    }

    /// Names of the original bodies that were bound to the rest of the
    /// system when the projectile was injected and are unbound now, in the
    /// order they had then.
    ///
    /// Computed on request rather than kept up to date by [`update`](Self::update):
    /// it costs a pass over every pair (`specific_energies_relative`, one
    /// visit per pair for every original body together), nothing in the
    /// verdict depends on it, and it is read in reports and by the GUI's
    /// projectile panel, once a frame.
    pub fn displaced(&self, system: &NBodySystem) -> Vec<String> {
        let mut energies = Vec::new();
        specific_energies_relative(system, &mut energies);
        let mut out = Vec::new();
        for &(oid, was_bound) in &self.initially_bound {
            if !was_bound {
                continue;
            }
            if let Some(j) = system.index_of(oid) {
                if energies[j] > 0.0 {
                    out.push(system.bodies()[j].name.clone());
                }
            }
        }
        out
    }

    /// Osculating elements of the projectile about the rest of the system.
    pub fn current_elements(&self, system: &NBodySystem) -> Option<OrbitalElements> {
        let idx = system.index_of(self.id)?;
        let (_, r, v, m_rest) = specific_energy_relative(system, idx)?;
        let mu = system.g * (m_rest + system.bodies()[idx].mass());
        Some(orbit::elements_from_state(mu, r, v))
    }

    /// A multi-line report; `system` is needed for the [`displaced`](Self::displaced) list.
    pub fn summary(&self, system: &NBodySystem) -> String {
        let mut s = format!("{}: {}", self.name, self.outcome.label());
        s.push_str(&format!(
            "\n  closest approach to barycentre {:.4e} m at t={:.4e} s; periapsis passages {}, apoapsis passages {}",
            self.closest_approach, self.closest_approach_time, self.periapsis_passages, self.apoapsis_passages
        ));
        if let Some((name, gap)) = &self.closest_body {
            s.push_str(&format!("\n  closest surface gap: {gap:.4e} m to {name}"));
        }
        if let Some(name) = self.bounced_off() {
            s.push_str(&format!("\n  bounced off {name} ({} time{})", self.bounces, if self.bounces == 1 { "" } else { "s" }));
        }
        s.push_str(&format!("\n  specific energy now {:+.4e} J/kg (started {:+.4e})", self.specific_energy, self.initial_specific_energy));
        if !self.absorbed.is_empty() {
            s.push_str(&format!("\n  absorbed: {}", self.absorbed.join(", ")));
        }
        let displaced = self.displaced(system);
        if !displaced.is_empty() {
            s.push_str(&format!("\n  unbound by the encounter: {}", displaced.join(", ")));
        }
        s
    }
}

/// Outcome map over a grid of impact parameters and excess speeds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepResult {
    pub impact_parameters: Vec<f64>,
    pub v_infinities: Vec<f64>,
    /// `grid[iv][ib]`.
    pub grid: Vec<Vec<OutcomeClass>>,
}

impl SweepResult {
    /// Fraction of the swept impact-parameter range (weighted by `2πb db`,
    /// i.e. by cross-section) that ends in each class, per speed.
    ///
    /// Each sample stands for the annulus between the midpoints to its
    /// neighbours; the first and last reach half a spacing beyond the ends of
    /// the range (never below `b = 0`), so a sweep that starts far from
    /// `b = 0` does not credit its first sample with the whole inner disc.
    pub fn cross_section_fractions(&self) -> Vec<[f64; 4]> {
        let bs = &self.impact_parameters;
        let n = bs.len();
        let mut weights: Vec<f64> = (0..n)
            .map(|i| {
                if n < 2 {
                    return 1.0;
                }
                // Neighbours, mirrored at the ends of the range.
                let b = bs[i];
                let prev = if i > 0 { bs[i - 1] } else { 2.0 * b - bs[1] };
                let next = if i + 1 < n { bs[i + 1] } else { 2.0 * b - bs[n - 2] };
                let lo = (0.5 * (b + prev)).max(0.0);
                let hi = (0.5 * (b + next)).max(0.0);
                // Either order of b works.
                (hi * hi - lo * lo).abs()
            })
            .collect();
        if weights.iter().sum::<f64>() == 0.0 {
            // Every sample at the same b: no annuli to weigh, count them equally.
            weights = vec![1.0; n];
        }
        self.grid
            .iter()
            .map(|row| {
                let mut w = [0.0; 4];
                let mut total = 0.0;
                for (class, db) in row.iter().zip(&weights) {
                    let k = match class {
                        OutcomeClass::Captured => 0,
                        OutcomeClass::Ejected => 1,
                        OutcomeClass::Merged => 2,
                        OutcomeClass::Undetermined => 3,
                    };
                    w[k] += db;
                    total += db;
                }
                if total > 0.0 {
                    for x in &mut w {
                        *x /= total;
                    }
                }
                w
            })
            .collect()
    }

    pub fn ascii(&self) -> String {
        let mut s = String::new();
        s.push_str("rows: v_inf (m/s), columns: impact parameter (m); C=captured .=ejected #=merged ?=undetermined\n");
        for (iv, row) in self.grid.iter().enumerate() {
            s.push_str(&format!("{:>12.4e} | ", self.v_infinities[iv]));
            for c in row {
                s.push(c.symbol());
            }
            s.push('\n');
        }
        s.push_str(&format!(
            "{:>12} | b from {:.4e} to {:.4e}\n",
            "",
            self.impact_parameters.first().copied().unwrap_or(0.0),
            self.impact_parameters.last().copied().unwrap_or(0.0)
        ));
        s
    }
}

/// Run one projectile experiment per `(v_inf, b)` pair on a copy of `base`.
///
/// The experiments are independent, so with the crate's `parallel`
/// feature (the CLI, and a workspace build of the desktop GUI) they run on
/// rayon's thread pool, every core taking the next one as it finishes the
/// last; without it (the web build) they run one after another. Each is the
/// same computation either way, so the grid is the same. `progress` is
/// called once per finished experiment with the count so far and the total,
/// one call at a time and the count rising by one each call, from whichever
/// thread finished it.
pub fn sweep(
    base: &NBodySystem,
    config: &SimulationConfig,
    template: &ProjectileSpec,
    impact_parameters: &[f64],
    v_infinities: &[f64],
    max_time: f64,
    progress: Option<&mut (dyn FnMut(usize, usize) + Send)>,
) -> SweepResult {
    let nb = impact_parameters.len();
    let total = nb * v_infinities.len();
    // Cell k is row k / nb (its v_inf) and column k % nb (its b).
    let cell = |k: usize| {
        let mut sim = Simulation::new(base.clone(), config.clone());
        let mut spec = template.clone();
        spec.v_infinity = v_infinities[k / nb];
        spec.impact_parameter = impact_parameters[k % nb];
        match sim.inject_projectile(&spec) {
            Ok(_) => sim.run_projectile(max_time).class(),
            Err(_) => OutcomeClass::Undetermined,
        }
    };
    let classes = run_cells(total, cell, progress);
    let grid = (0..v_infinities.len()).map(|iv| classes[iv * nb..(iv + 1) * nb].to_vec()).collect();
    SweepResult { impact_parameters: impact_parameters.to_vec(), v_infinities: v_infinities.to_vec(), grid }
}

/// `cell(0)`, ..., `cell(total − 1)` in order, one after another.
#[cfg(not(feature = "parallel"))]
fn run_cells(
    total: usize,
    cell: impl Fn(usize) -> OutcomeClass,
    mut progress: Option<&mut (dyn FnMut(usize, usize) + Send)>,
) -> Vec<OutcomeClass> {
    (0..total)
        .map(|k| {
            let class = cell(k);
            if let Some(p) = progress.as_deref_mut() {
                p(k + 1, total);
            }
            class
        })
        .collect()
}

/// `cell(0)`, ..., `cell(total − 1)` in order, computed on the thread pool.
/// The count of finished cells and the call to `progress` share one lock,
/// so the calls come one at a time with the count rising by one each.
#[cfg(feature = "parallel")]
fn run_cells(
    total: usize,
    cell: impl Fn(usize) -> OutcomeClass + Sync,
    progress: Option<&mut (dyn FnMut(usize, usize) + Send)>,
) -> Vec<OutcomeClass> {
    use rayon::prelude::*;
    let progress = std::sync::Mutex::new((0, progress));
    (0..total)
        .into_par_iter()
        .map(|k| {
            let class = cell(k);
            // A callback that panicked has already lost its sweep; the count is still sound.
            let mut guard = progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let (done, p) = &mut *guard;
            *done += 1;
            if let Some(p) = p.as_deref_mut() {
                p(*done, total);
            }
            class
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::CollisionMode;
    use crate::force::ForceMethod;
    use crate::integrator::IntegratorKind;
    use crate::material::Material;
    use crate::simulation::TimestepPolicy;
    use approx::assert_relative_eq;

    #[test]
    fn approach_state_has_correct_energy_and_angular_momentum() {
        let (mu, v_inf, b, d) = (1.0, 0.7, 2.5, 40.0);
        let dir = Vec3::new(1.0, 0.3, -0.2);
        let (r, v) = hyperbolic_approach_state(mu, v_inf, b, d, dir, None).unwrap();
        assert_relative_eq!(r.norm(), d, max_relative = 1e-12);
        let energy = 0.5 * v.norm_sq() - mu / r.norm();
        assert_relative_eq!(energy, 0.5 * v_inf * v_inf, max_relative = 1e-12);
        assert_relative_eq!(r.cross(v).norm(), b * v_inf, max_relative = 1e-12);
        // Still approaching, and roughly along the requested direction.
        assert!(r.dot(v) < 0.0);
        assert!(v.normalized().dot(dir.normalized()) > 0.95);
        // Angular momentum perpendicular to both the direction and the offset.
        let off = Vec3::Z.cross(dir.normalized()).normalized();
        let h = r.cross(v).normalized();
        assert!(h.dot(dir.normalized()).abs() < 1e-12);
        assert!(h.dot(off).abs() < 1e-12);
        // The undeflected path is displaced towards +offset.
        let perp = r.reject_from_unit(dir.normalized());
        assert!(perp.dot(off) > 0.0);
    }

    #[test]
    fn approach_geometry_predicts_periapsis_time_and_point() {
        // Integrate the two-body problem and compare with the analytic prediction.
        let (mu, v_inf, b, d) = (1.0, 0.8, 1.7, 30.0);
        let geo = approach_geometry(mu, v_inf, b, d, Vec3::new(0.2, 1.0, 0.0), None).unwrap();
        assert_relative_eq!(geo.periapsis_distance, orbit::hyperbolic_periapsis(mu, v_inf, b), max_relative = 1e-12);
        assert_relative_eq!(geo.periapsis.norm(), geo.periapsis_distance, max_relative = 1e-12);
        let mut s = crate::integrator::State::new(vec![geo.position], vec![geo.velocity]);
        let mut integ = crate::integrator::IntegratorKind::Pefrl.build();
        let dt = 1e-4;
        let (mut t, mut best, mut best_t, mut best_r) = (0.0, f64::INFINITY, 0.0, Vec3::ZERO);
        let mut accel = |p: &[Vec3], out: &mut Vec<Vec3>| {
            out.clear();
            out.push(-p[0] * (mu / p[0].norm().powi(3)));
        };
        while t < 2.0 * geo.time_to_periapsis {
            integ.step(&mut s, dt, &mut accel);
            t += dt;
            let r = s.pos[0].norm();
            if r < best {
                best = r;
                best_t = t;
                best_r = s.pos[0];
            }
        }
        assert_relative_eq!(best_t, geo.time_to_periapsis, max_relative = 1e-3);
        assert!((best_r - geo.periapsis).norm() < 1e-3 * geo.periapsis_distance);
        // Radial case: pure infall time.
        let radial = approach_geometry(mu, v_inf, 0.0, d, Vec3::X, None).unwrap();
        assert!(radial.time_to_periapsis > 0.0 && radial.time_to_periapsis < d / v_inf);
    }

    /// The time of a radial fall from rest at infinity plus `v_inf`, by
    /// quadrature: `∫₀ᵈ dr / sqrt(v∞² + 2μ/r)` with `r = u²`, which takes
    /// the root singularity out of the integrand.
    fn radial_fall_time(mu: f64, v_inf: f64, d: f64) -> f64 {
        let n = 20_000;
        let u_max = d.sqrt();
        let f = |u: f64| 2.0 * u * u / (v_inf * v_inf * u * u + 2.0 * mu).sqrt();
        let h = u_max / n as f64;
        let mut t = f(0.0) + f(u_max);
        for k in 1..n {
            t += f(k as f64 * h) * if k % 2 == 1 { 4.0 } else { 2.0 };
        }
        t * h / 3.0
    }

    #[test]
    fn radial_approach_state() {
        let (r, v) = hyperbolic_approach_state(1.0, 1.0, 0.0, 10.0, Vec3::X, None).unwrap();
        assert_eq!(r, Vec3::new(-10.0, 0.0, 0.0));
        assert_relative_eq!(v.x, (1.0f64 + 0.2).sqrt(), max_relative = 1e-12);
        // The fall time in closed form, against the integral, and the
        // deflection of a head-on shot is a full reversal.
        let geo = approach_geometry(1.0, 1.0, 0.0, 10.0, Vec3::X, None).unwrap();
        assert_relative_eq!(geo.time_to_periapsis, radial_fall_time(1.0, 1.0, 10.0), max_relative = 1e-9);
        assert_eq!((geo.periapsis, geo.periapsis_distance, geo.deflection, geo.eccentricity), (Vec3::ZERO, 0.0, std::f64::consts::PI, 1.0));
    }

    /// The hyperbola stays exact as the impact parameter shrinks towards a
    /// head-on shot. Evaluated through `e − 1` and `1 + e cos ν`, the
    /// differences of nearly equal numbers, a rogue planet aimed at the Sun
    /// within 1e-6 au at 1 au/yr (`b` of 2.5e-8 `a`, `a = μ/v∞²`) started
    /// with its energy 23% and its angular momentum 31% off, bound from
    /// 4e-7 au down, and its flight time to periapsis read as half the
    /// true 225 years, or as zero from there down: the time a run was
    /// given was then the 100-year floor, which ends with the projectile
    /// still on its way in. Every impact parameter down to zero must give
    /// the requested energy and angular momentum to rounding, a start at
    /// the distance asked, and a time within a part in 10⁹ of the radial
    /// fall's once the periapsis is deep inside the Sun; and the periapsis
    /// `sqrt(a² + b²) − a`, which rounded to zero below b = 1e-8 a, is
    /// `b²/(sqrt(a² + b²) + a)`.
    #[test]
    fn a_nearly_head_on_approach_keeps_its_energy_angular_momentum_and_time() {
        use crate::units::{AU, G_SI, M_SUN, YEAR};
        let (mu, v_inf, d) = (G_SI * M_SUN, AU / YEAR, 300.0 * AU);
        let a = mu / (v_inf * v_inf);
        let radial = approach_geometry(mu, v_inf, 0.0, d, Vec3::X, None).unwrap().time_to_periapsis;
        assert_relative_eq!(radial, radial_fall_time(mu, v_inf, d), max_relative = 1e-9);
        assert!((radial / YEAR - 225.0).abs() < 0.1, "{} yr", radial / YEAR);
        let dir = Vec3::new(0.3, 1.0, 0.1);
        for b_au in [60.0, 5.0, 0.3, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-14] {
            let b = b_au * AU;
            let geo = approach_geometry(mu, v_inf, b, d, dir, None).unwrap();
            let (r, v) = geo.state();
            assert_relative_eq!(r.norm(), d, max_relative = 1e-12);
            assert_relative_eq!(0.5 * v.norm_sq() - mu / r.norm(), 0.5 * v_inf * v_inf, max_relative = 1e-12);
            // The angular momentum to the rounding of the state itself: at
            // a small b the cross product of the world-frame vectors, each
            // of order d |v|, cancels down to b v∞.
            assert_relative_eq!(r.cross(v).norm(), b * v_inf, epsilon = 1e-14 * d * v.norm(), max_relative = 1e-12);
            assert!(r.dot(v) < 0.0 && v.normalized().dot(dir.normalized()) > 0.9, "b = {b_au} au");
            // The periapsis two ways (the geometry's a(e − 1), the helper's
            // b²/(sqrt(a² + b²) + a)), and to leading order b²/2a while
            // b ≪ a, where sqrt(a² + b²) − a rounded to zero below b = 1e-8 a.
            let q = orbit::hyperbolic_periapsis(mu, v_inf, b);
            assert!(q > 0.0, "b = {b_au} au: q = {q}");
            assert_relative_eq!(geo.periapsis_distance, q, max_relative = 1e-12);
            assert_relative_eq!(geo.periapsis.norm(), q, max_relative = 1e-12);
            if b < 1e-2 * a {
                assert_relative_eq!(q, b * b / (2.0 * a), max_relative = (b / a).powi(2).max(1e-12));
            }
            assert!(geo.time_to_periapsis.is_finite() && geo.time_to_periapsis > 0.0, "b = {b_au} au: {}", geo.time_to_periapsis);
            // With the periapsis deep inside the Sun the flight is the fall.
            if b_au <= 1e-4 {
                assert_relative_eq!(geo.time_to_periapsis, radial, max_relative = 1e-9);
            }
        }
        // The state `inject` makes carries the requested energy exactly, however small b.
        let mut s = NBodySystem::si();
        s.add(Body::uniform("Sun", Material::Plasma, M_SUN, Vec3::ZERO, Vec3::ZERO).unwrap());
        let rock = SphericalStructure::uniform_with_mass(Material::Rock, 1e-9 * M_SUN).unwrap();
        let spec = ProjectileSpec::new("p", rock, v_inf, 1e-7 * AU).with_start_distance(d);
        let (_, tracker) = inject(&mut s, &spec).unwrap();
        assert_relative_eq!(tracker.specific_energy, 0.5 * v_inf * v_inf, max_relative = 1e-9);
    }

    /// With nothing to pull on it (`mu = 0`, a system of `G = 0`) the path
    /// is a straight line past the barycentre at the impact parameter,
    /// which the hyperbola's formulas, with `a = 0`, cannot express; it
    /// used to come out NaN for any `b > 0`.
    #[test]
    fn without_gravity_the_approach_is_a_straight_line() {
        let (v_inf, b, d) = (2.0, 3.0, 5.0);
        let geo = approach_geometry(0.0, v_inf, b, d, Vec3::X, None).unwrap();
        let off = Vec3::Z.cross(Vec3::X);
        assert_relative_eq!((geo.position - (off * b - Vec3::X * 4.0)).norm(), 0.0, epsilon = 1e-12);
        assert_eq!(geo.velocity, Vec3::X * v_inf);
        assert_relative_eq!(geo.time_to_periapsis, 4.0 / v_inf, max_relative = 1e-12);
        assert_eq!((geo.periapsis, geo.periapsis_distance, geo.deflection), (off * b, b, 0.0));
        assert!(geo.eccentricity.is_infinite());
        let head_on = approach_geometry(0.0, v_inf, 0.0, d, Vec3::X, None).unwrap();
        assert_eq!((head_on.position, head_on.velocity, head_on.time_to_periapsis), (-Vec3::X * d, Vec3::X * v_inf, d / v_inf));
        assert!(matches!(
            approach_geometry(0.0, v_inf, b, 2.0, Vec3::X, None),
            Err(ProjectileError::StartInsidePeriapsis { start, periapsis }) if start == 2.0 && periapsis == b
        ));
    }

    /// A speed, impact parameter or start distance that is infinite is
    /// refused by name, as NaN and the wrong sign are: `--v-inf inf` (and
    /// `1e400`, which reads as infinity) put the projectile at NaN with
    /// "periapsis NaN after NaN", `--distance inf` at `(-inf, NaN, NaN)`,
    /// and `--b inf` was refused as a start inside a periapsis of
    /// infinity. An offset direction with an infinite component fell back
    /// to the default offset without a word, and a launch from a point
    /// took an infinite velocity (a speed typed as `inf` in the GUI's
    /// panel) into the system, NaN everywhere a step later.
    #[test]
    fn an_approach_that_is_not_finite_is_refused() {
        let (mu, v_inf, b, d) = (1.0, 0.7, 2.5, 40.0);
        assert!(approach_geometry(mu, v_inf, b, d, Vec3::X, Some(Vec3::Y)).is_ok());
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let e = approach_geometry(mu, bad, b, d, Vec3::X, None).unwrap_err();
            assert!(matches!(e, ProjectileError::NonPositiveSpeed(_)) && e.to_string().contains("positive and finite"), "{e}");
            let e = approach_geometry(mu, v_inf, bad, d, Vec3::X, None).unwrap_err();
            assert!(matches!(e, ProjectileError::NegativeImpactParameter(_)) && e.to_string().contains("non-negative and finite"), "{e}");
            let e = approach_geometry(mu, v_inf, b, bad, Vec3::X, None).unwrap_err();
            assert!(matches!(e, ProjectileError::NonPositiveStartDistance(_)) && e.to_string().contains("positive and finite"), "{e}");
            let e = approach_geometry(mu, v_inf, b, d, Vec3::new(bad, 0.0, 0.0), None).unwrap_err();
            assert!(matches!(e, ProjectileError::BadDirection), "{e}");
            let e = approach_geometry(mu, v_inf, b, d, Vec3::X, Some(Vec3::new(0.0, bad, 0.0))).unwrap_err();
            assert!(matches!(e, ProjectileError::BadOffsetDirection(_)) && e.to_string().contains("finite vector"), "{e}");
        }
        // The same through a system: `inject` refuses the spec, and
        // `inject_at` a state with an infinite or NaN component.
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("M", Material::Iron, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        let rock = SphericalStructure::uniform_with_mass(Material::Rock, 1e-9).unwrap();
        assert!(inject(&mut s, &ProjectileSpec::new("p", rock.clone(), f64::INFINITY, 1.0)).is_err());
        assert!(inject(&mut s, &ProjectileSpec::new("p", rock.clone(), 1.0, 1.0).with_start_distance(f64::INFINITY)).is_err());
        for (position, velocity) in [
            (Vec3::new(f64::INFINITY, 0.0, 0.0), Vec3::Y),
            (Vec3::X, Vec3::new(f64::INFINITY, f64::NAN, f64::NAN)),
            (Vec3::new(0.0, f64::NAN, 0.0), Vec3::Y),
        ] {
            let e = inject_at(&mut s, "p", rock.clone(), position, velocity).unwrap_err();
            assert!(matches!(e, ProjectileError::NonFiniteState { .. }), "{e:?}");
            assert!(e.to_string().starts_with("a launch needs a finite position and velocity"), "{e}");
        }
        assert_eq!(s.len(), 1, "nothing was added");
        assert!(inject_at(&mut s, "p", rock, Vec3::X, Vec3::Y).is_ok());
    }

    /// A start distance of zero or less, or NaN, is refused by name: at
    /// zero the speed there is infinite and the state NaN.
    #[test]
    fn a_start_distance_that_is_not_positive_is_refused() {
        for d in [0.0, -1.0, f64::NAN] {
            let e = approach_geometry(1.0, 1.0, 0.5, d, Vec3::X, None).unwrap_err();
            assert!(matches!(e, ProjectileError::NonPositiveStartDistance(x) if x.is_nan() == d.is_nan() && (x == d || d.is_nan())), "{e}");
            assert!(e.to_string().contains("start distance must be positive"), "{e}");
        }
        assert!(matches!(
            approach_geometry(1.0, 1.0, 2.0, 0.5, Vec3::X, None),
            Err(ProjectileError::StartInsidePeriapsis { start, .. }) if start == 0.5
        ));
    }

    /// A negative gravitational parameter, gravity that repels, has no
    /// approach hyperbola and is refused by name, as NaN and infinity
    /// are: taken as given, `a = μ/v∞²` and with it the periapsis and the
    /// flight time came out negative ("periapsis -0.028 au after -3.84
    /// year" for the comet of a scenario with `g < 0`). Through a system
    /// of `G < 0`, `inject` refuses the spec and adds nothing, and the
    /// default run time falls back to its floor; `mu = 0` is still the
    /// straight line.
    #[test]
    fn a_negative_gravitational_parameter_is_refused() {
        for mu in [-1.0, -1e-300, f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            let e = approach_geometry(mu, 1.0, 0.5, 10.0, Vec3::X, None).unwrap_err();
            assert!(matches!(e, ProjectileError::NegativeMu(x) if x.is_nan() == mu.is_nan() && (x == mu || mu.is_nan())), "{mu}: {e:?}");
            assert!(e.to_string().starts_with("gravitational parameter must be non-negative and finite"), "{e}");
        }
        assert!(approach_geometry(0.0, 1.0, 0.5, 10.0, Vec3::X, None).is_ok());
        let mut s = NBodySystem::new(-1.0);
        s.add(Body::uniform("M", Material::Iron, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        let rock = SphericalStructure::uniform_with_mass(Material::Rock, 1e-9).unwrap();
        let spec = ProjectileSpec::new("p", rock, 1.0, 0.5);
        assert!(matches!(inject(&mut s, &spec), Err(ProjectileError::NegativeMu(_))));
        assert_eq!(s.len(), 1, "nothing was added");
        assert_eq!(default_max_time(&s, &spec, 7.0), 7.0, "a spec the geometry refuses gets the floor");
        s.g = 1.0;
        assert!(inject(&mut s, &spec).is_ok());
    }

    /// The time a run gives a projectile when nothing says: the floor, or
    /// three flight times to periapsis when the approach takes longer. A
    /// rogue planet at the Solar System preset starts 300 au out and takes
    /// some 226 years to come in, so the 100-year floor alone gave up with
    /// the projectile still approaching, and a sweep at the preset was all
    /// question marks; at the inner Solar System the approach is a few
    /// years and the floor stands. An explicit start distance counts, and
    /// a spec the geometry refuses gets the floor.
    #[test]
    fn default_max_time_covers_the_approach_from_the_start_distance() {
        use crate::units::{AU, YEAR};
        let built = crate::presets::preset("solar-system").unwrap().build().unwrap();
        let rock = SphericalStructure::uniform_with_mass(Material::Rock, 1e-6 * crate::units::M_SUN).unwrap();
        let spec = ProjectileSpec::new("Rogue", rock.clone(), AU / YEAR, 5.0 * AU);
        let mu = built.system.g * (built.system.total_mass() + rock.mass());
        let d = default_start_distance(&built.system, mu, spec.v_infinity, spec.impact_parameter);
        assert!(d > 290.0 * AU && d < 310.0 * AU, "{} au", d / AU);
        let t_peri = approach_geometry(mu, spec.v_infinity, spec.impact_parameter, d, spec.direction, None).unwrap().time_to_periapsis;
        assert!(t_peri > 200.0 * YEAR, "{} yr", t_peri / YEAR);
        let t = default_max_time(&built.system, &spec, 100.0 * YEAR);
        assert_relative_eq!(t, 3.0 * t_peri, max_relative = 1e-12);
        // Started a third as far out, the approach is quicker; from 30 au
        // it takes some 25 years and the floor stands.
        let near = default_max_time(&built.system, &spec.clone().with_start_distance(100.0 * AU), 100.0 * YEAR);
        assert!(near > 100.0 * YEAR && near < 0.5 * t, "{} yr against {} yr", near / YEAR, t / YEAR);
        assert_eq!(default_max_time(&built.system, &spec.clone().with_start_distance(30.0 * AU), 100.0 * YEAR), 100.0 * YEAR);
        // A compact system: the floor.
        let inner = crate::presets::preset("inner-solar-system").unwrap().build().unwrap();
        let fast = ProjectileSpec::new("p", rock.clone(), 2.0 * AU / YEAR, AU);
        assert_eq!(default_max_time(&inner.system, &fast, 100.0 * YEAR), 100.0 * YEAR);
        // Nothing to compute from: the floor.
        assert_eq!(default_max_time(&built.system, &ProjectileSpec::new("p", rock, 0.0, AU), 100.0 * YEAR), 100.0 * YEAR);
    }

    /// `approach_of` is the hyperbola `inject` starts a projectile on, from
    /// the start distance given or the default, about the system's
    /// barycentre: the body is created at its state exactly, the tracker
    /// takes its start distance from it, and its time to periapsis is the
    /// one the two-body problem gives, which the reports quote and the
    /// default give-up time is taken from. The default start of the
    /// Solar System preset lies 300 au out, where the approach at 1 au/yr
    /// takes some 226 years.
    #[test]
    fn inject_starts_the_projectile_on_the_approach_it_predicts() {
        use crate::units::{AU, M_EARTH, YEAR};
        let built = crate::presets::preset("solar-system").unwrap().build().unwrap();
        let mut s = built.system;
        let rock = SphericalStructure::uniform_with_mass(Material::Rock, M_EARTH).unwrap();
        for spec in [
            ProjectileSpec::new("Rogue", rock.clone(), AU / YEAR, 5.0 * AU).with_direction(Vec3::new(0.3, 1.0, 0.1)),
            ProjectileSpec::new("Near", rock.clone(), 2.0 * AU / YEAR, 0.0).with_start_distance(40.0 * AU),
        ] {
            let geo = approach_of(&s, &spec).unwrap();
            let mu = s.g * (s.total_mass() + rock.mass());
            let d = spec.start_distance.unwrap_or_else(|| default_start_distance(&s, mu, spec.v_infinity, spec.impact_parameter));
            assert_eq!(geo.start_distance, d);
            assert_relative_eq!(geo.position.norm(), d, max_relative = 1e-12);
            let (com, vcom) = (s.center_of_mass(), s.com_velocity());
            let (id, tracker) = inject(&mut s, &spec).unwrap();
            let b = s.get(id).unwrap();
            assert_eq!((b.position, b.velocity), (com + geo.position, vcom + geo.velocity));
            assert_eq!(tracker.start_distance, d);
            s.remove(id);
        }
        let rogue = ProjectileSpec::new("Rogue", rock, AU / YEAR, 5.0 * AU);
        let geo = approach_of(&s, &rogue).unwrap();
        assert!(geo.start_distance > 290.0 * AU && geo.start_distance < 310.0 * AU, "{} au", geo.start_distance / AU);
        assert!((geo.time_to_periapsis / YEAR - 226.0).abs() < 2.0, "{} yr", geo.time_to_periapsis / YEAR);
    }

    /// A projectile under a name in use is numbered rather than duplicated:
    /// a scenario with two bodies of one name will not build. The match is
    /// case-insensitive, as `find` is.
    #[test]
    fn a_name_in_use_gets_a_number() {
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("M", Material::Iron, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        let proj = SphericalStructure::uniform_with_mass(Material::Rock, 1e-9).unwrap();
        let spec = ProjectileSpec::new("p", proj.clone(), 1.0, 2.0).with_start_distance(60.0);
        let (a, _) = inject(&mut s, &spec).unwrap();
        let (b, _) = inject(&mut s, &spec).unwrap();
        let (c, _) = inject_at(&mut s, "P", proj, Vec3::new(5.0, 0.0, 0.0), Vec3::new(0.0, 0.3, 0.0)).unwrap();
        let name = |id: BodyId| s.get(id).unwrap().name.clone();
        assert_eq!((name(a), name(b), name(c)), ("p".to_string(), "p 2".to_string(), "P 3".to_string()));
        assert_eq!(s.len(), 4);
    }

    #[test]
    fn single_body_flyby_is_ejected_with_rutherford_deflection() {
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("M", Material::Iron, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        let proj = SphericalStructure::uniform_with_mass(Material::Rock, 1e-9).unwrap();
        let (v_inf, b) = (1.0, 2.0);
        let spec = ProjectileSpec::new("p", proj, v_inf, b).with_start_distance(60.0);
        let cfg = SimulationConfig {
            integrator: IntegratorKind::Pefrl,
            timestep: TimestepPolicy::Adaptive { eta: 0.01, dt_min: 1e-6, dt_max: 0.05 },
            force: ForceMethod::Direct,
            collisions: CollisionMode::Physical,
        };
        let mut sim = Simulation::new(s, cfg);
        sim.inject_projectile(&spec).unwrap();
        let outcome = sim.run_projectile(1e4);
        match outcome {
            Outcome::Ejected { v_infinity_out, deflection, .. } => {
                assert_relative_eq!(v_infinity_out, v_inf, max_relative = 1e-4);
                let expected = orbit::hyperbolic_deflection(1.0 + 1e-9, v_inf, b);
                assert_relative_eq!(deflection, expected, max_relative = 2e-3);
            }
            other => panic!("expected ejection, got {other:?}"),
        }
        let t = sim.trackers.last().unwrap();
        let q = orbit::hyperbolic_periapsis(1.0, v_inf, b);
        assert_relative_eq!(t.closest_approach, q, max_relative = 1e-3);
        assert!(t.displaced(&sim.system).is_empty());
    }

    /// The list of original bodies the visit unbound is worked out when a
    /// report asks for it, from the state at that moment, not kept up to
    /// date every step: empty while everything stays bound, and naming a
    /// planet as soon as it is thrown above the escape speed.
    #[test]
    fn displaced_bodies_are_listed_on_request() {
        let mut s = NBodySystem::new(1.0);
        let star = s.add(Body::uniform("M", Material::Plasma, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        let p1 = s.add(Body::uniform("P1", Material::Rock, 1e-3, Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO).unwrap());
        let p2 = s.add(Body::uniform("P2", Material::Rock, 1e-3, Vec3::new(-3.0, 0.0, 0.0), Vec3::ZERO).unwrap());
        s.set_circular_orbit(p1, star, Vec3::Z).unwrap();
        s.set_circular_orbit(p2, star, Vec3::Z).unwrap();
        let proj = SphericalStructure::uniform_with_mass(Material::Rock, 1e-9).unwrap();
        let spec = ProjectileSpec::new("p", proj, 1.0, 2.0).with_start_distance(50.0);
        let (_, tracker) = inject(&mut s, &spec).unwrap();
        assert!(tracker.displaced(&s).is_empty());
        assert!(!tracker.summary(&s).contains("unbound"));
        // Three times its circular speed, well above escape: P2 is leaving,
        // the star and P1 remain bound to the rest.
        s.get_mut(p2).unwrap().velocity *= 3.0;
        assert_eq!(tracker.displaced(&s), vec!["P2".to_string()]);
        assert!(tracker.summary(&s).contains("unbound by the encounter: P2"));
    }

    /// The energies `displaced` reads for every original body are gathered
    /// in one pass over the pairs; each must be the one-body function's to
    /// round-off (the sums run in another order), for a heavy body among
    /// light ones as well, where the rest-of-system barycentre is a small
    /// difference of two large momenta. A pass over the whole 244-body
    /// galaxy preset took three passes' worth of work per body before,
    /// 365 µs a call against 730 µs for a step of the simulation.
    #[test]
    fn energies_in_one_pass_match_the_one_body_function() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(21);
        let mut s = NBodySystem::new(1.3);
        for k in 0..40 {
            let p = Vec3::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0));
            let v = Vec3::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0));
            let mass = if k == 7 { 500.0 } else { rng.gen_range(0.1..1.0) };
            s.add(Body::uniform(format!("b{k}"), Material::Rock, mass, p, v).unwrap());
        }
        let mut all = Vec::new();
        specific_energies_relative(&s, &mut all);
        assert_eq!(all.len(), s.len());
        for (j, e) in all.iter().enumerate() {
            let (one, ..) = specific_energy_relative(&s, j).unwrap();
            assert!((e / one - 1.0).abs() < 1e-12, "body {j}: {e} against {one}");
        }
        // A lone body has nothing to be relative to, in either form.
        let mut lone = NBodySystem::new(1.0);
        lone.add(Body::uniform("a", Material::Rock, 1.0, Vec3::ZERO, Vec3::X).unwrap());
        specific_energies_relative(&lone, &mut all);
        assert!(all[0].is_nan() && specific_energy_relative(&lone, 0).is_none());
    }

    #[test]
    fn launched_projectiles_are_classified() {
        let cfg = SimulationConfig {
            integrator: IntegratorKind::Pefrl,
            timestep: TimestepPolicy::Adaptive { eta: 0.01, dt_min: 1e-6, dt_max: 0.05 },
            force: ForceMethod::Direct,
            collisions: CollisionMode::Physical,
        };
        let proj = SphericalStructure::uniform_with_mass(Material::Rock, 1e-9).unwrap();
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("M", Material::Iron, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        // Below the escape speed: a bound orbit, reported with its elements.
        let mut sim = Simulation::new(s.clone(), cfg.clone());
        let id = sim.inject_projectile_at("slow", proj.clone(), Vec3::new(2.0, 0.0, 0.0), Vec3::new(0.0, 0.5, 0.0)).unwrap();
        assert!(sim.tracker(id).unwrap().launched);
        let outcome = sim.run_projectile(200.0);
        match outcome {
            Outcome::Captured { elements, .. } => {
                let expected = elements_from_launch(1.0, Vec3::new(2.0, 0.0, 0.0), Vec3::new(0.0, 0.5, 0.0));
                assert_relative_eq!(elements.elements.a, expected, max_relative = 1e-3);
            }
            other => panic!("expected a bound orbit, got {other:?}"),
        }
        // Above it: escapes, and the tracker reports the excess speed.
        let mut sim = Simulation::new(s, cfg);
        sim.inject_projectile_at("fast", proj, Vec3::new(2.0, 0.0, 0.0), Vec3::new(0.0, 1.5, 0.0)).unwrap();
        let outcome = sim.run_projectile(500.0);
        match outcome {
            Outcome::Ejected { v_infinity_out, .. } => {
                let v_inf = (1.5f64 * 1.5 - 2.0 / 2.0).sqrt();
                assert_relative_eq!(v_infinity_out, v_inf, max_relative = 1e-3);
            }
            other => panic!("expected an escape, got {other:?}"),
        }
    }

    /// Each sample of a sweep stands for the annulus between the midpoints
    /// to its neighbours, the end samples for half a spacing beyond the ends:
    /// a sweep that starts far from b = 0 must not credit its first sample
    /// with the whole inner disc.
    #[test]
    fn sweep_fractions_weight_the_swept_annuli() {
        use OutcomeClass::*;
        let one_row =
            |bs: Vec<f64>, row: Vec<OutcomeClass>| SweepResult { impact_parameters: bs, v_infinities: vec![1.0], grid: vec![row] };
        let area = |lo: f64, hi: f64| hi * hi - lo * lo;
        let bs = vec![19.0, 20.0, 21.0, 22.0, 23.0, 24.0];
        let row = vec![Captured, Ejected, Ejected, Ejected, Ejected, Merged];
        let f = one_row(bs.clone(), row.clone()).cross_section_fractions()[0];
        let total = area(18.5, 24.5);
        assert_relative_eq!(f[0], area(18.5, 19.5) / total, max_relative = 1e-12);
        assert_relative_eq!(f[2], area(23.5, 24.5) / total, max_relative = 1e-12);
        assert_relative_eq!(f.iter().sum::<f64>(), 1.0, max_relative = 1e-12);
        // Listing b from high to low changes nothing.
        let g = one_row(bs.into_iter().rev().collect(), row.into_iter().rev().collect()).cross_section_fractions()[0];
        for (a, b) in g.iter().zip(&f) {
            assert_relative_eq!(*a, *b, max_relative = 1e-12);
        }
        // A sweep from b = 0: the first sample covers the disc out to the first midpoint.
        let f = one_row(vec![0.0, 1.0, 2.0], vec![Captured, Ejected, Ejected]).cross_section_fractions()[0];
        assert_relative_eq!(f[0], area(0.0, 0.5) / area(0.0, 2.5), max_relative = 1e-12);
        // Repeated b values have no annuli to weigh: count them equally.
        let f = one_row(vec![5.0, 5.0], vec![Captured, Ejected]).cross_section_fractions()[0];
        assert_eq!(f, [0.5, 0.5, 0.0, 0.0]);
    }

    /// A sweep's experiments are independent, and with the `parallel`
    /// feature (on in a workspace build) they run on the thread pool; the
    /// grid must be what running each cell alone gives, in its place, and
    /// the progress callback must hear of every experiment once, one call
    /// at a time with the count rising by one, whichever thread finished it.
    #[test]
    fn a_sweep_is_its_experiments_run_one_by_one() {
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("M", Material::Iron, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        let cfg = SimulationConfig {
            integrator: IntegratorKind::Pefrl,
            timestep: TimestepPolicy::Adaptive { eta: 0.01, dt_min: 1e-6, dt_max: 0.05 },
            force: ForceMethod::Direct,
            collisions: CollisionMode::Physical,
        };
        let template = ProjectileSpec::new("p", SphericalStructure::uniform_with_mass(Material::Rock, 1e-9).unwrap(), 1.0, 0.0);
        let (bs, vs) = ([0.0, 0.1, 0.2, 0.3, 0.4], [0.5, 1.0, 2.0]);
        let total = bs.len() * vs.len();
        let mut calls = Vec::new();
        let mut progress = |done: usize, of: usize| calls.push((done, of));
        let r = sweep(&s, &cfg, &template, &bs, &vs, 50.0, Some(&mut progress));
        assert_eq!(calls, (1..=total).map(|k| (k, total)).collect::<Vec<_>>());
        for (iv, &v) in vs.iter().enumerate() {
            for (ib, &b) in bs.iter().enumerate() {
                let mut sim = Simulation::new(s.clone(), cfg.clone());
                sim.inject_projectile(&ProjectileSpec { v_infinity: v, impact_parameter: b, ..template.clone() }).unwrap();
                assert_eq!(r.grid[iv][ib], sim.run_projectile(50.0).class(), "v = {v}, b = {b}");
            }
        }
        let flat: Vec<OutcomeClass> = r.grid.concat();
        assert!(flat.contains(&OutcomeClass::Merged) && flat.contains(&OutcomeClass::Ejected), "{:?}", r.grid);
        // No impact parameters: one empty row per speed, as before.
        assert_eq!(sweep(&s, &cfg, &template, &[], &vs, 50.0, None).grid, vec![Vec::<OutcomeClass>::new(); vs.len()]);
    }

    fn elements_from_launch(mu: f64, r: Vec3, v: Vec3) -> f64 {
        orbit::elements_from_state(mu, r, v).elements.a
    }

    /// The tracker's ε must be the energy of the relative motion, the one the
    /// approach hyperbola was built with (`μ = G(M + m)`): at the start
    /// distance it equals `½ v_∞²` exactly, however heavy the projectile.
    /// Without the reduced-mass factor it would be off by `G m/d`, here a
    /// third of `½ v_∞²`.
    #[test]
    fn tracker_energy_is_the_two_body_relative_energy() {
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("M", Material::Iron, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        let proj = SphericalStructure::uniform_with_mass(Material::Rock, 0.5).unwrap();
        let (v_inf, b, d) = (0.3, 4.0, 10.0);
        let spec = ProjectileSpec::new("heavy", proj, v_inf, b).with_start_distance(d);
        let (id, tracker) = inject(&mut s, &spec).unwrap();
        assert_relative_eq!(tracker.specific_energy, 0.5 * v_inf * v_inf, max_relative = 1e-9);
        assert_relative_eq!(tracker.initial_specific_energy, 0.5 * v_inf * v_inf, max_relative = 1e-9);
        // The same quantity, computed from the state by hand.
        let (eps, r, v, m_rest) = specific_energy_relative(&s, s.index_of(id).unwrap()).unwrap();
        assert_relative_eq!(m_rest, 1.0, max_relative = 1e-12);
        let mu = s.g * (m_rest + s.get(id).unwrap().mass());
        assert_relative_eq!(eps, 0.5 * v.norm_sq() - mu / r.norm(), max_relative = 1e-12);
        assert_relative_eq!(r.norm(), d, max_relative = 1e-12);
        // And it is the energy of the elements the tracker reports.
        let el = tracker.current_elements(&s).unwrap();
        assert_relative_eq!(el.specific_energy, eps, max_relative = 1e-12);
        assert_relative_eq!(el.v_infinity.unwrap(), v_inf, max_relative = 1e-9);
    }

    /// The tracker updates every step. The names it reports, the body with
    /// the closest surface and the one whose Hill sphere the projectile is
    /// in, are copied only when they change: the copy each step the
    /// projectile closed in on a body or stayed inside its Hill sphere was
    /// an allocation per step through most of a run.
    #[test]
    fn tracker_names_are_copied_only_when_they_change() {
        let built = crate::presets::projectile_capture().build().unwrap();
        let (spec, max_t) = (built.projectile.clone().unwrap(), built.projectile_max_time.unwrap());
        let mut sim = built.into_simulation();
        sim.inject_projectile(&spec).unwrap();
        // Each name with the address of its heap buffer.
        let names = |t: &ProjectileTracker| {
            let name = |n: &String| (n.clone(), n.as_ptr());
            [t.closest_body.as_ref().map(|(n, _)| name(n)), t.encounter_with.as_ref().map(name)]
        };
        let (mut copies, mut changes, mut steps, mut encounter_steps) = (0, 0, 0, 0);
        let mut last = names(&sim.trackers[0]);
        while !sim.trackers[0].outcome.is_terminal() && sim.system.time < max_t {
            sim.step();
            steps += 1;
            let now = names(&sim.trackers[0]);
            for (a, b) in last.iter().zip(&now) {
                copies += usize::from(a.as_ref().map(|x| x.1) != b.as_ref().map(|x| x.1));
                changes += usize::from(a.as_ref().map(|x| &x.0) != b.as_ref().map(|x| &x.0));
            }
            encounter_steps += usize::from(now[1].is_some());
            last = now;
        }
        assert!(matches!(sim.trackers[0].outcome, Outcome::Captured { .. }), "{:?}", sim.trackers[0].outcome);
        assert!(steps > 10_000 && encounter_steps > 100, "{steps} steps, {encounter_steps} in an encounter");
        assert!(changes > 0 && copies == changes, "{copies} copies for {changes} changes of name in {steps} steps");
    }

    #[test]
    fn head_on_projectile_merges() {
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("M", Material::Iron, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        let proj = SphericalStructure::uniform_with_mass(Material::Rock, 1e-3).unwrap();
        let spec = ProjectileSpec::new("p", proj, 0.5, 0.0).with_start_distance(20.0);
        let cfg = SimulationConfig {
            integrator: IntegratorKind::Leapfrog,
            timestep: TimestepPolicy::Adaptive { eta: 0.01, dt_min: 1e-7, dt_max: 0.05 },
            force: ForceMethod::Direct,
            collisions: CollisionMode::Physical,
        };
        let mut sim = Simulation::new(s, cfg);
        sim.inject_projectile(&spec).unwrap();
        let outcome = sim.run_projectile(1e3);
        assert!(matches!(outcome, Outcome::Merged { .. }), "{outcome:?}");
        assert_eq!(sim.system.len(), 1);
        assert_relative_eq!(sim.system.total_mass(), 1.0 + 1e-3, max_relative = 1e-12);
    }

    /// The tracker measures the gaps after each step's collisions have been
    /// resolved, when a bounced pair has been pushed clear and a merged pair
    /// is one body, so a projectile that struck a body was reported as never
    /// closer to it than the last gap before the contact: 342 km for the
    /// rogue planet that hits Jupiter, a part in 10¹² for Theia's bounce. A
    /// contact is a gap of zero, whether the projectile is swallowed or does
    /// the swallowing, and a wider gap after a bounce does not replace it.
    #[test]
    fn a_struck_body_was_reached_at_zero_gap() {
        let cfg = SimulationConfig {
            integrator: IntegratorKind::Leapfrog,
            timestep: TimestepPolicy::Adaptive { eta: 0.01, dt_min: 1e-7, dt_max: 0.05 },
            force: ForceMethod::Direct,
            collisions: CollisionMode::Physical,
        };
        for (proj_mass, absorbed) in [(1e-3, false), (10.0, true)] {
            let mut s = NBodySystem::new(1.0);
            s.add(Body::uniform("M", Material::Iron, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
            let proj = SphericalStructure::uniform_with_mass(Material::Rock, proj_mass).unwrap();
            let mut sim = Simulation::new(s, cfg.clone());
            sim.inject_projectile(&ProjectileSpec::new("p", proj, 0.5, 0.0).with_start_distance(20.0)).unwrap();
            sim.run_projectile(100.0);
            assert_eq!(sim.collisions.len(), 1, "{:?}", sim.collisions);
            let t = &sim.trackers[0];
            assert_eq!(t.absorbed.len(), usize::from(absorbed), "mass {proj_mass}: {:?}", t.absorbed);
            assert_eq!(t.closest_body, Some(("M".to_string(), 0.0)), "mass {proj_mass}");
        }
        // A bounce, then the fall back and the merger.
        let built = crate::presets::preset("giant-impact").unwrap().build().unwrap();
        let (spec, max_t) = (built.projectile.clone().unwrap(), built.projectile_max_time.unwrap());
        let mut sim = built.into_simulation();
        sim.inject_projectile(&spec).unwrap();
        sim.run_projectile(max_t);
        let t = &sim.trackers[0];
        assert_eq!((t.bounces, t.closest_body.clone()), (1, Some(("Proto-Earth".to_string(), 0.0))));
    }

    /// A capture is a verdict, not the end of the flight: `run_projectile`
    /// stops there, but the GUI and the shell run on, and the tracker must
    /// go on following the projectile. It stopped at the verdict, so the
    /// rogue planet Jupiter captures was reported on its capture-time orbit
    /// with "0 full orbits" for ever after, and a launch already bound
    /// (called a bound orbit at once) kept that verdict after it had fallen
    /// into the body it was thrown from.
    #[test]
    fn a_captured_projectile_is_still_followed() {
        let built = crate::presets::projectile_capture().build().unwrap();
        let (spec, max_t) = (built.projectile.clone().unwrap(), built.projectile_max_time.unwrap());
        let year = built.units.time;
        let mut sim = built.into_simulation();
        sim.inject_projectile(&spec).unwrap();
        let Outcome::Captured { orbits: 0, elements: at_capture } = sim.run_projectile(max_t) else {
            panic!("{:?}", sim.trackers[0].outcome)
        };
        let energy_at_capture = sim.trackers[0].specific_energy;
        // A 13-year orbit that crosses Jupiter's: a century and a half of
        // orbits counted and passes by Jupiter, during which the verdict is
        // suspended, with the elements kept current between them.
        let t_end = sim.system.time + 150.0 * year;
        let (mut orbits, mut encounters, mut last) = (0, 0, at_capture);
        while sim.system.time < t_end {
            sim.step();
            let t = &sim.trackers[0];
            match &t.outcome {
                Outcome::Captured { orbits: n, elements } => {
                    assert_eq!(*n, t.apoapsis_passages);
                    assert_eq!(Some(*elements), t.current_elements(&sim.system), "the orbit it is on now");
                    (orbits, last) = (*n, *elements);
                }
                Outcome::InFlight { phase: Phase::Encounter } => encounters += 1,
                other => panic!("{other:?} at t = {} yr", sim.system.time / year),
            }
        }
        assert!(orbits >= 8, "{orbits} orbits in 150 years");
        assert!(encounters > 0);
        assert!((last.elements.a / at_capture.elements.a - 1.0).abs() > 0.01, "{} vs {}", last.elements.a, at_capture.elements.a);
        let t = &sim.trackers[0];
        let now = specific_energy_relative(&sim.system, sim.system.index_of(t.id).unwrap()).unwrap().0;
        assert_eq!(t.specific_energy, now);
        assert_ne!(t.specific_energy, energy_at_capture);

        // Lobbed up from a body below its escape speed, on an orbit whose
        // periapsis lies inside it: bound at once, then back down onto it.
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("M", Material::Iron, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        let cfg = SimulationConfig {
            integrator: IntegratorKind::Leapfrog,
            timestep: TimestepPolicy::Adaptive { eta: 0.01, dt_min: 1e-7, dt_max: 0.05 },
            force: ForceMethod::Direct,
            collisions: CollisionMode::Physical,
        };
        let mut sim = Simulation::new(s, cfg);
        let rock = SphericalStructure::uniform_with_mass(Material::Rock, 1e-6).unwrap();
        sim.inject_projectile_at("lob", rock, Vec3::new(2.0, 0.0, 0.0), Vec3::new(0.3, 0.05, 0.0)).unwrap();
        assert!(matches!(sim.trackers[0].outcome, Outcome::Captured { .. }), "{:?}", sim.trackers[0].outcome);
        sim.advance(10.0);
        assert_eq!(sim.system.len(), 1);
        assert!(matches!(&sim.trackers[0].outcome, Outcome::Merged { into, .. } if into == "M"), "{:?}", sim.trackers[0].outcome);
    }

    /// A launch from inside a secondary's Hill sphere (the panel's
    /// click-to-aim, fired from a planet) starts in an encounter, where no
    /// verdict is given. The energy it started with is the launch energy
    /// all the same: it was taken again at every step of that opening
    /// encounter, so the energy a report says it "started" with, and the
    /// Δε an escape reports, left out the exchange with the planet it was
    /// thrown from.
    #[test]
    fn initial_energy_is_the_launch_energy_inside_a_hill_sphere_too() {
        let mut s = NBodySystem::new(1.0);
        let star = s.add(Body::uniform("Star", Material::Plasma, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        let planet = s.add(Body::uniform("Planet", Material::Rock, 1e-3, Vec3::X, Vec3::ZERO).unwrap());
        s.set_circular_orbit(planet, star, Vec3::Z).unwrap();
        s.move_to_barycentre();
        let p = s.get(planet).unwrap().clone();
        // From two planet radii out, straight away from the star, at 1.5
        // times the planet's escape speed there: bound to the system still.
        let position = p.position + Vec3::X * (2.0 * p.radius());
        let velocity = p.velocity + Vec3::X * (1.5 * (2.0 * p.mass() / (2.0 * p.radius())).sqrt());
        let cfg = SimulationConfig {
            integrator: IntegratorKind::Pefrl,
            timestep: TimestepPolicy::Adaptive { eta: 0.01, dt_min: 0.0, dt_max: 0.01 },
            force: ForceMethod::Direct,
            collisions: CollisionMode::Physical,
        };
        let mut sim = Simulation::new(s, cfg);
        let rock = SphericalStructure::uniform_with_mass(Material::Rock, 1e-12).unwrap();
        let id = sim.inject_projectile_at("rock", rock, position, velocity).unwrap();
        let t = sim.tracker(id).unwrap();
        assert_eq!(t.encounter_with.as_deref(), Some("Planet"));
        assert_eq!(t.outcome, Outcome::InFlight { phase: Phase::Encounter });
        let at_launch = t.initial_specific_energy;
        assert_eq!(at_launch, t.specific_energy);
        assert!(at_launch < 0.0, "{at_launch}");
        while sim.tracker(id).unwrap().encounter_with.is_some() {
            sim.step();
            assert!(sim.system.time < 5.0, "still in the encounter at t = {}", sim.system.time);
        }
        let t = sim.tracker(id).unwrap();
        // The planet moved on while the rock climbed out of its well, and
        // so did work on it: the energy changed over the encounter.
        assert!((t.specific_energy / at_launch - 1.0).abs() > 1e-4, "{} against {at_launch} at launch", t.specific_energy);
        assert_eq!(t.initial_specific_energy, at_launch);
    }
}
