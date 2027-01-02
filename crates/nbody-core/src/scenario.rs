//! Scenario files: a TOML description of units, numerics, bodies and an
//! optional projectile, convertible to a ready-to-run [`Simulation`].
//!
//! ```toml
//! name = "Sun, Jupiter and a rogue planet"
//!
//! [units]
//! length = "au"
//! mass = "solar"
//! time = "year"
//!
//! [simulation]
//! integrator = "yoshida4"      # leapfrog | yoshida4 | pefrl | rk4
//! dt = 0.001                   # or [simulation.adaptive] eta = 0.01, dt_min = 1e-6, dt_max = 0.01
//! collisions = "physical"      # none | merge | bounce | physical
//! force = "direct"             # direct | barnes_hut (with theta = 0.5)
//!
//! [[bodies]]
//! name = "Sun"
//! kind = "star"
//! mass = 1.0
//! material = "plasma"
//!
//! [[bodies]]
//! name = "Jupiter"
//! mass = 9.546e-4
//! radius = 4.673e-4
//! material = "gas"             # mantle material; with `core = "rock"` a two-layer fit is made
//! core = "rock"
//! orbit = { around = "Sun", a = 5.2, e = 0.0489, inclination = 1.3, mean_anomaly = 20.0 }
//!
//! [projectile]
//! name = "Rogue"
//! mass = 3.0e-6
//! material = "rock"
//! v_infinity = 1.0             # length/time units
//! impact_parameter = 5.0       # length units
//! direction = [1, 0, 0]
//! max_time = 50.0
//! ```
//!
//! Angles are in degrees, densities of custom materials always in kg/m³,
//! everything else in the declared units. Bodies may be positioned either
//! explicitly (`position`, `velocity`) or by Keplerian elements relative to
//! a previously listed body (`orbit`), not both. Every key is optional, but
//! a key the code does not know (`v_inf` for `v_infinity`, `[simulaton]`)
//! is an error naming it, so a misspelling cannot quietly leave the default
//! in place, and so is a table whose keys contradict each other (an `orbit`
//! beside a `position`, a `true_anomaly` beside a `mean_anomaly`, `layers`
//! beside the `mass` or `material` they fix, a `core` without both the
//! `mass` and the `radius` that fit it), which would otherwise be built from
//! some of its keys and ignore the rest.

use crate::body::{Body, BodyKind};
use crate::collision::CollisionMode;
use crate::force::{self, ForceMethod};
use crate::integrator::IntegratorKind;
use crate::material::Material;
use crate::orbit::{self, Elements};
use crate::projectile::ProjectileSpec;
use crate::simulation::{Simulation, SimulationConfig, TimestepPolicy};
use crate::structure::{self, Layer, SphericalStructure};
use crate::system::NBodySystem;
use crate::units::{UnitError, UnitSystem, G_SI};
use crate::vector::Vec3;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ScenarioError {
    #[error("TOML parse error: {0}")]
    Parse(String),
    #[error("TOML write error: {0}")]
    Serialize(String),
    #[error("I/O error: {0}")]
    Io(String),
    #[error(transparent)]
    Units(#[from] UnitError),
    #[error("body '{name}': {reason}")]
    Body { name: String, reason: String },
    #[error("unknown force method '{0}' (direct | barnes_hut)")]
    Force(String),
    #[error("projectile: {0}")]
    Projectile(String),
    #[error("simulation: {0}")]
    Simulation(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UnitSpec {
    pub length: String,
    pub mass: String,
    pub time: String,
}

impl Default for UnitSpec {
    fn default() -> Self {
        UnitSpec { length: "m".into(), mass: "kg".into(), time: "s".into() }
    }
}

impl UnitSpec {
    pub fn new(length: &str, mass: &str, time: &str) -> Self {
        UnitSpec { length: length.into(), mass: mass.into(), time: time.into() }
    }

    pub fn astronomical() -> Self {
        Self::new("au", "solar", "year")
    }

    pub fn resolve(&self) -> Result<UnitSystem, UnitError> {
        UnitSystem::from_names(&self.length, &self.mass, &self.time)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AdaptiveSpec {
    pub eta: f64,
    pub dt_min: f64,
    pub dt_max: f64,
}

impl Default for AdaptiveSpec {
    fn default() -> Self {
        AdaptiveSpec { eta: 0.01, dt_min: 0.0, dt_max: f64::INFINITY }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SimulationSpec {
    pub integrator: IntegratorKind,
    /// Fixed step in time units. Omitted: 1/1000 of the shortest orbital period.
    pub dt: Option<f64>,
    pub adaptive: Option<AdaptiveSpec>,
    /// Plummer softening in length units.
    pub softening: f64,
    pub collisions: CollisionMode,
    /// `direct` or `barnes_hut`.
    pub force: String,
    pub theta: f64,
    /// Override of G in the scenario's units (e.g. `1.0` for textbook problems).
    pub g: Option<f64>,
    /// Suggested run length in time units.
    pub duration: Option<f64>,
    /// Shift to the barycentric frame after building.
    pub barycentric: bool,
}

impl Default for SimulationSpec {
    fn default() -> Self {
        SimulationSpec {
            integrator: IntegratorKind::Yoshida4,
            dt: None,
            adaptive: None,
            softening: 0.0,
            collisions: CollisionMode::Physical,
            force: "direct".into(),
            theta: 0.5,
            g: None,
            duration: None,
            barycentric: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerSpec {
    pub outer_radius: f64,
    pub material: Material,
}

/// Keplerian placement relative to another body; angles in degrees.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OrbitSpec {
    pub around: String,
    pub a: f64,
    pub e: f64,
    pub inclination: f64,
    pub raan: f64,
    pub arg_periapsis: f64,
    pub true_anomaly: Option<f64>,
    pub mean_anomaly: Option<f64>,
}

impl Default for OrbitSpec {
    fn default() -> Self {
        OrbitSpec {
            around: String::new(),
            a: 1.0,
            e: 0.0,
            inclination: 0.0,
            raan: 0.0,
            arg_periapsis: 0.0,
            true_anomaly: None,
            mean_anomaly: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct BodySpec {
    pub name: String,
    pub kind: Option<BodyKind>,
    pub mass: Option<f64>,
    pub radius: Option<f64>,
    /// Material of a uniform body, or of the mantle when `core` is set.
    pub material: Option<Material>,
    /// With `mass`, `radius` and `material`: fit a core of this material.
    pub core: Option<Material>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<LayerSpec>,
    pub position: Option<Vec3>,
    pub velocity: Option<Vec3>,
    pub orbit: Option<OrbitSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProjectileFileSpec {
    pub name: String,
    pub mass: Option<f64>,
    pub radius: Option<f64>,
    pub material: Option<Material>,
    pub core: Option<Material>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<LayerSpec>,
    pub v_infinity: f64,
    pub impact_parameter: f64,
    pub direction: Vec3,
    pub offset_direction: Option<Vec3>,
    pub start_distance: Option<f64>,
    /// How long to run before giving up on a verdict, time units.
    pub max_time: Option<f64>,
}

impl Default for ProjectileFileSpec {
    fn default() -> Self {
        ProjectileFileSpec {
            name: "projectile".into(),
            mass: None,
            radius: None,
            material: None,
            core: None,
            layers: Vec::new(),
            v_infinity: 1.0,
            impact_parameter: 0.0,
            direction: Vec3::X,
            offset_direction: None,
            start_distance: None,
            max_time: None,
        }
    }
}

/// Hints for an interactive viewer. The physics ignores them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct ViewSpec {
    /// Draw the Lagrange points of this `[primary, secondary]` pair of bodies.
    pub lagrange_points: Option<[String; 2]>,
    /// Start in the frame that co-rotates with that pair.
    pub corotating: bool,
    /// Simulated time the trails should cover, in time units (default: the run's duration).
    pub trail_span: Option<f64>,
    /// Initial tilt of the view out of the x-y plane, degrees.
    pub tilt: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Scenario {
    pub name: String,
    pub description: String,
    pub units: UnitSpec,
    pub simulation: SimulationSpec,
    pub bodies: Vec<BodySpec>,
    pub projectile: Option<ProjectileFileSpec>,
    pub view: ViewSpec,
}

/// Everything a scenario resolves to, in SI.
#[derive(Debug)]
pub struct Built {
    pub system: NBodySystem,
    pub config: SimulationConfig,
    pub units: UnitSystem,
    pub unit_spec: UnitSpec,
    pub projectile: Option<ProjectileSpec>,
    pub projectile_max_time: Option<f64>,
    pub duration: Option<f64>,
    /// The fixed step was chosen here, from the shortest dynamical time,
    /// because the scenario gave neither `dt` nor `adaptive`.
    pub auto_dt: bool,
}

impl Built {
    pub fn into_simulation(self) -> Simulation {
        Simulation::new(self.system, self.config)
    }
}

/// Build a body's structure from what a scenario table or a shell command
/// gives, all in SI. Explicit `layers` fix everything, and nothing may be
/// given beside them. A `mass` alone or a `radius` alone makes a uniform
/// sphere of the `material` (rock by default). Both together make a
/// uniform sphere of exactly that mass and radius, in a custom material at
/// the implied density that keeps the base material's name, restitution
/// and colour; with a `core` as well, a two-layer fit of the core and the
/// `material` (rock by default, as elsewhere) as mantle. A `core` with only
/// one of the two is refused: the fit solves for the core that gives both,
/// and a core that cannot be fitted would otherwise be dropped without a
/// word. `label` names the body in the error. The shell's `add`, `set` and
/// `projectile` and the GUI's "Add body" build through here, so a body made
/// at the prompt or in the panel is the body the same table would make.
pub fn build_structure(
    label: &str,
    mass: Option<f64>,
    radius: Option<f64>,
    material: Option<Material>,
    core: Option<Material>,
    layers: Vec<Layer>,
) -> Result<SphericalStructure, ScenarioError> {
    let err = |reason: String| ScenarioError::Body { name: label.to_string(), reason };
    if !layers.is_empty() {
        let beside: Vec<&str> =
            [mass.map(|_| "mass"), radius.map(|_| "radius"), material.as_ref().map(|_| "material"), core.as_ref().map(|_| "core")]
                .into_iter()
                .flatten()
                .collect();
        if !beside.is_empty() {
            return Err(err(format!("layers fix the mass, radius and materials: give {} or layers, not both", beside.join(", "))));
        }
        return SphericalStructure::from_layers(layers).map_err(|e| err(e.to_string()));
    }
    if let (Some(core), false) = (&core, mass.is_some() && radius.is_some()) {
        return Err(err(format!("a core of {} needs both a mass and a radius to be fitted under the mantle", core.name())));
    }
    match (mass, radius) {
        (Some(m), None) => SphericalStructure::uniform_with_mass(material.unwrap_or(Material::Rock), m).map_err(|e| err(e.to_string())),
        (None, Some(r)) => SphericalStructure::uniform_with_radius(material.unwrap_or(Material::Rock), r).map_err(|e| err(e.to_string())),
        (Some(m), Some(r)) => {
            let base = material.unwrap_or(Material::Rock);
            if let Some(core) = core {
                return structure::fit_two_layer(core, base, m, r).map_err(|e| err(e.to_string()));
            }
            let density = m / structure::sphere_volume(r);
            let mut custom = Material::custom(base.name(), density, base.restitution());
            if let Material::Custom { colour, .. } = &mut custom {
                *colour = base.colour();
            }
            SphericalStructure::uniform_with_radius(custom, r).map_err(|e| err(e.to_string()))
        }
        (None, None) => Err(err("needs a mass, a radius or layers".into())),
    }
}

/// [`build_structure`] for a scenario table, whose numbers are in the
/// scenario's units.
fn structure_of(
    label: &str,
    mass: Option<f64>,
    radius: Option<f64>,
    material: &Option<Material>,
    core: &Option<Material>,
    layers: &[LayerSpec],
    u: &UnitSystem,
) -> Result<SphericalStructure, ScenarioError> {
    let layers = layers.iter().map(|l| Layer { outer_radius: l.outer_radius * u.length, material: l.material.clone() }).collect();
    build_structure(label, mass.map(|m| m * u.mass), radius.map(|r| r * u.length), material.clone(), core.clone(), layers)
}

/// A vector as a scenario file writes it, for an error about one.
fn array(v: Vec3) -> String {
    format!("[{}, {}, {}]", v.x, v.y, v.z)
}

fn parse_force(name: &str, theta: f64) -> Result<ForceMethod, ScenarioError> {
    match name.trim().to_ascii_lowercase().as_str() {
        "direct" | "n2" | "exact" => Ok(ForceMethod::Direct),
        "barnes_hut" | "barnes-hut" | "bh" | "tree" => Ok(ForceMethod::BarnesHut { theta }),
        other => Err(ScenarioError::Force(other.to_string())),
    }
}

impl Scenario {
    pub fn from_toml(text: &str) -> Result<Scenario, ScenarioError> {
        toml::from_str(text).map_err(|e| ScenarioError::Parse(e.to_string()))
    }

    pub fn to_toml(&self) -> Result<String, ScenarioError> {
        toml::to_string_pretty(self).map_err(|e| ScenarioError::Serialize(e.to_string()))
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Scenario, ScenarioError> {
        let text = std::fs::read_to_string(path.as_ref()).map_err(|e| ScenarioError::Io(format!("{}: {e}", path.as_ref().display())))?;
        Self::from_toml(&text)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), ScenarioError> {
        std::fs::write(path.as_ref(), self.to_toml()?).map_err(|e| ScenarioError::Io(format!("{}: {e}", path.as_ref().display())))
    }

    /// Resolve units, build the system and the numerical configuration.
    pub fn build(&self) -> Result<Built, ScenarioError> {
        let u = self.units.resolve()?;
        // A number that means nothing is refused, not reinterpreted: a
        // negative softening acted as its absolute value (the force law
        // squares it) and was written back as given by a snapshot, and a
        // duration or max_time of zero or less ran nothing and said so
        // as if it had run.
        let positive = |x: f64| x > 0.0 && x.is_finite();
        let softening = self.simulation.softening;
        if !(softening >= 0.0 && softening.is_finite()) {
            return Err(ScenarioError::Simulation(format!("softening must be a non-negative finite length, got {softening}")));
        }
        if let Some(d) = self.simulation.duration.filter(|d| !positive(*d)) {
            return Err(ScenarioError::Simulation(format!("duration must be positive and finite, got {d}")));
        }
        if let Some(t) = self.projectile.as_ref().and_then(|p| p.max_time).filter(|t| !positive(*t)) {
            return Err(ScenarioError::Projectile(format!("max_time must be positive and finite, got {t}")));
        }
        // A number that would put a body at NaN or infinity is refused
        // where it is given, naming it: an infinite `g` made every
        // acceleration infinite, an infinite or NaN position, velocity,
        // eccentricity or angle (a TOML file writes them as `inf` and
        // `nan`) a body at NaN, which the barycentric shift then spread
        // over every other body, and an infinite `v_infinity` or
        // `start_distance` a projectile at NaN. A negative `g` is refused
        // with them: gravity that repels is a system none of the formulas
        // here are written for, and one so given ran all the same, with a
        // dynamical time of NaN (so an adaptive step nothing else bounded
        // was infinite, and `run` crossed each interval in one step), a
        // negative periapsis, flight time and Hill radius in every report,
        // and a body placed by its `orbit` refused for its gravitational
        // parameter without a word about `g`. Zero is allowed: nothing
        // pulls, and every body flies straight on.
        if let Some(gu) = self.simulation.g.filter(|g| !(*g >= 0.0 && g.is_finite())) {
            return Err(ScenarioError::Simulation(format!("g must be a non-negative finite number, got {gu}")));
        }
        if let Some(p) = &self.projectile {
            use ScenarioError::Projectile;
            if !positive(p.v_infinity) {
                return Err(Projectile(format!("v_infinity must be positive and finite, got {}", p.v_infinity)));
            }
            if !(p.impact_parameter >= 0.0 && p.impact_parameter.is_finite()) {
                return Err(Projectile(format!("impact_parameter must be non-negative and finite, got {}", p.impact_parameter)));
            }
            if let Some(d) = p.start_distance.filter(|d| !positive(*d)) {
                return Err(Projectile(format!("start_distance must be positive and finite, got {d}")));
            }
            if p.direction.try_normalized().is_none() {
                return Err(Projectile(format!("direction must be a non-zero finite vector, got {}", array(p.direction))));
            }
            if let Some(o) = p.offset_direction.filter(|o| !o.is_finite()) {
                return Err(Projectile(format!("offset_direction must be finite, got {}", array(o))));
            }
        }
        let g = match self.simulation.g {
            Some(gu) => gu * u.length.powi(3) / (u.mass * u.time * u.time),
            None => G_SI,
        };
        let mut system = NBodySystem::new(g);
        system.softening = self.simulation.softening * u.length;

        for spec in &self.bodies {
            let name = if spec.name.is_empty() { format!("body{}", system.len() + 1) } else { spec.name.clone() };
            let err = |reason: String| ScenarioError::Body { name: name.clone(), reason };
            if system.find(&name).is_some() {
                return Err(err("duplicate name".into()));
            }
            if let Some(o) = &spec.orbit {
                // Alternatives, like dt and [simulation.adaptive]: the orbit
                // gave the state and a position or velocity typed beside it
                // changed nothing, as quietly as a misspelt key once did.
                if spec.position.is_some() || spec.velocity.is_some() {
                    return Err(err("give orbit or position and velocity, not both: the orbit fixes them".into()));
                }
                if o.true_anomaly.is_some() && o.mean_anomaly.is_some() {
                    return Err(err("orbit: give true_anomaly or mean_anomaly, not both".into()));
                }
            }
            let structure = structure_of(&name, spec.mass, spec.radius, &spec.material, &spec.core, &spec.layers, &u)?;
            let (position, velocity) = if let Some(o) = &spec.orbit {
                let primary = system
                    .find(&o.around)
                    .ok_or_else(|| err(format!("orbit.around = '{}' is not a body listed above it", o.around)))?
                    .clone();
                let mu = g * (primary.mass() + structure.mass());
                let nu = match (o.true_anomaly, o.mean_anomaly) {
                    (Some(t), _) => t.to_radians(),
                    // Kepler's equation has no root for an infinite or NaN
                    // mean anomaly; the solver would return NaN and the
                    // error below would name the true anomaly instead.
                    (None, Some(m)) if !m.is_finite() => {
                        return Err(err(format!("orbit: mean_anomaly must be a finite angle, got {m}")));
                    }
                    (None, Some(m)) => orbit::mean_to_true_anomaly(m.to_radians(), o.e),
                    (None, None) => 0.0,
                };
                let el = Elements {
                    a: o.a * u.length,
                    e: o.e,
                    inclination: o.inclination.to_radians(),
                    raan: o.raan.to_radians(),
                    arg_periapsis: o.arg_periapsis.to_radians(),
                    true_anomaly: nu,
                };
                let (r, v) = orbit::state_from_elements(mu, &el).map_err(|e| err(e.to_string()))?;
                (primary.position + r, primary.velocity + v)
            } else {
                let position = spec.position.unwrap_or(Vec3::ZERO);
                let velocity = spec.velocity.unwrap_or(Vec3::ZERO);
                if !position.is_finite() {
                    return Err(err(format!("position must be finite, got {}", array(position))));
                }
                if !velocity.is_finite() {
                    return Err(err(format!("velocity must be finite, got {}", array(velocity))));
                }
                (position * u.length, velocity * u.velocity())
            };
            let body = Body::new(name.clone(), structure, position, velocity).with_kind(spec.kind.unwrap_or_default());
            system.add(body);
        }
        if self.simulation.barycentric && !system.is_empty() {
            system.move_to_barycentre();
        }

        let timestep = match (self.simulation.dt, self.simulation.adaptive) {
            // Alternatives: a `dt` beside the table would be ignored, and a
            // step edited in such a file would then change nothing, as
            // quietly as a misspelt key once did.
            (Some(_), Some(_)) => {
                return Err(ScenarioError::Simulation("give dt or [simulation.adaptive], not both".into()));
            }
            (None, Some(a)) => TimestepPolicy::Adaptive { eta: a.eta, dt_min: a.dt_min * u.time, dt_max: a.dt_max * u.time },
            (Some(dt), None) => TimestepPolicy::Fixed { dt: dt * u.time },
            (None, None) => {
                let t = force::min_dynamical_time(&system.positions(), &system.masses(), g, system.softening);
                TimestepPolicy::Fixed { dt: if t.is_finite() { 2.0 * std::f64::consts::PI * t / 1000.0 } else { u.time } }
            }
        };
        timestep.validate().map_err(ScenarioError::Simulation)?;
        let force = parse_force(&self.simulation.force, self.simulation.theta)?;
        force.validate().map_err(ScenarioError::Simulation)?;
        let config = SimulationConfig { integrator: self.simulation.integrator, timestep, force, collisions: self.simulation.collisions };

        let (projectile, projectile_max_time) = match &self.projectile {
            Some(p) => {
                let structure = structure_of(&p.name, p.mass, p.radius, &p.material, &p.core, &p.layers, &u)
                    .map_err(|e| ScenarioError::Projectile(e.to_string()))?;
                let spec = ProjectileSpec {
                    name: p.name.clone(),
                    structure,
                    v_infinity: p.v_infinity * u.velocity(),
                    impact_parameter: p.impact_parameter * u.length,
                    direction: p.direction,
                    offset_direction: p.offset_direction,
                    start_distance: p.start_distance.map(|d| d * u.length),
                };
                (Some(spec), p.max_time.map(|t| t * u.time))
            }
            None => (None, None),
        };

        Ok(Built {
            system,
            config,
            units: u,
            unit_spec: self.units.clone(),
            projectile,
            projectile_max_time,
            duration: self.simulation.duration.map(|d| d * u.time),
            auto_dt: self.simulation.dt.is_none() && self.simulation.adaptive.is_none(),
        })
    }

    /// Snapshot a live system as a scenario with explicit states and layers.
    ///
    /// `source` is the scenario the system was loaded from: its description,
    /// suggested `duration`, `[projectile]` and `[view]` are carried into the
    /// snapshot (converted when `unit_spec` differs from the source's units),
    /// so a saved preset keeps its explanatory text and `nbody run` and
    /// `nbody projectile` work on the saved file as they did on the original.
    /// A source without a description is described by the clock time of the
    /// snapshot.
    pub fn snapshot(
        system: &NBodySystem,
        config: &SimulationConfig,
        unit_spec: &UnitSpec,
        name: &str,
        source: &Scenario,
    ) -> Result<Scenario, ScenarioError> {
        let u = unit_spec.resolve()?;
        let bodies = system
            .bodies()
            .iter()
            .map(|b| BodySpec {
                name: b.name.clone(),
                kind: Some(b.kind),
                layers: b
                    .structure()
                    .layers()
                    .iter()
                    .map(|l| LayerSpec { outer_radius: l.outer_radius / u.length, material: l.material.clone() })
                    .collect(),
                position: Some(b.position / u.length),
                velocity: Some(b.velocity / u.velocity()),
                ..Default::default()
            })
            .collect();
        let (dt, adaptive) = match config.timestep {
            TimestepPolicy::Fixed { dt } => (Some(dt / u.time), None),
            TimestepPolicy::Adaptive { eta, dt_min, dt_max } => {
                (None, Some(AdaptiveSpec { eta, dt_min: dt_min / u.time, dt_max: dt_max / u.time }))
            }
        };
        let (force, theta) = match config.force {
            ForceMethod::Direct => ("direct".to_string(), 0.5),
            ForceMethod::BarnesHut { theta } => ("barnes_hut".to_string(), theta),
        };
        let g_units = system.g * u.mass * u.time * u.time / u.length.powi(3);
        let g = if (system.g / G_SI - 1.0).abs() > 1e-9 { Some(g_units) } else { None };
        // The source's own quantities are in its units; the factors are
        // exactly 1 when the snapshot is written in the same ones.
        let s = source.units.resolve()?;
        let (length, mass, time) = (s.length / u.length, s.mass / u.mass, s.time / u.time);
        let projectile = source.projectile.as_ref().map(|p| ProjectileFileSpec {
            name: p.name.clone(),
            mass: p.mass.map(|m| m * mass),
            radius: p.radius.map(|r| r * length),
            material: p.material.clone(),
            core: p.core.clone(),
            layers: p.layers.iter().map(|l| LayerSpec { outer_radius: l.outer_radius * length, material: l.material.clone() }).collect(),
            v_infinity: p.v_infinity * length / time,
            impact_parameter: p.impact_parameter * length,
            direction: p.direction,
            offset_direction: p.offset_direction,
            start_distance: p.start_distance.map(|d| d * length),
            max_time: p.max_time.map(|t| t * time),
        });
        let view = ViewSpec { trail_span: source.view.trail_span.map(|t| t * time), ..source.view.clone() };
        Ok(Scenario {
            name: name.to_string(),
            description: if source.description.is_empty() {
                format!("snapshot at t = {} {}", system.time / u.time, unit_spec.time)
            } else {
                source.description.clone()
            },
            units: unit_spec.clone(),
            simulation: SimulationSpec {
                integrator: config.integrator,
                dt,
                adaptive,
                softening: system.softening / u.length,
                collisions: config.collisions,
                force,
                theta,
                g,
                duration: source.simulation.duration.map(|d| d * time),
                barycentric: false,
            },
            bodies,
            projectile,
            view,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::*;
    use approx::assert_relative_eq;

    const SAMPLE: &str = r#"
name = "test"
[units]
length = "au"
mass = "solar"
time = "year"

[simulation]
integrator = "pefrl"
dt = 0.001
collisions = "merge"

[[bodies]]
name = "Sun"
kind = "star"
mass = 1.0
material = "plasma"

[[bodies]]
name = "Earth"
mass = 3.003e-6
radius = 4.2635e-5
material = "rock"
core = "iron"
orbit = { around = "Sun", a = 1.0, e = 0.0167, mean_anomaly = 90.0 }

[projectile]
name = "Rogue"
mass = 1.0e-6
material = "ice"
v_infinity = 2.0
impact_parameter = 0.5
max_time = 20
"#;

    #[test]
    fn parse_and_build_sample() {
        let sc = Scenario::from_toml(SAMPLE).unwrap();
        let built = sc.build().unwrap();
        assert_eq!(built.system.len(), 2);
        let earth = built.system.find("Earth").unwrap();
        assert_relative_eq!(earth.mass(), 3.003e-6 * M_SUN, max_relative = 1e-9);
        assert_eq!(earth.structure().layers().len(), 2, "core/mantle fit");
        assert_relative_eq!(earth.radius(), 4.2635e-5 * AU, max_relative = 1e-9);
        let sun = built.system.find("Sun").unwrap();
        let rel = earth.position - sun.position;
        let a = AU;
        assert!(rel.norm() > a * (1.0 - 0.0167) && rel.norm() < a * (1.0 + 0.0167));
        assert_relative_eq!(built.config.timestep.nominal_dt(), 0.001 * YEAR, max_relative = 1e-12);
        assert_eq!(built.config.integrator, IntegratorKind::Pefrl);
        assert_eq!(built.config.collisions, CollisionMode::Merge);
        let p = built.projectile.unwrap();
        assert_relative_eq!(p.v_infinity, 2.0 * AU / YEAR, max_relative = 1e-12);
        assert_relative_eq!(built.projectile_max_time.unwrap(), 20.0 * YEAR, max_relative = 1e-12);
        // Barycentric frame.
        assert!(built.system.momentum().norm() < 1e-3 * M_SUN);
    }

    /// The sample with the tables a snapshot used to drop: a suggested
    /// duration and viewer hints (it has a `[projectile]` already).
    fn sample_with_duration_and_view() -> Scenario {
        let mut sc = Scenario::from_toml(SAMPLE).unwrap();
        sc.simulation.duration = Some(12.0);
        sc.view =
            ViewSpec { lagrange_points: Some(["Sun".into(), "Earth".into()]), corotating: true, trail_span: Some(1.5), tilt: Some(20.0) };
        sc
    }

    /// A snapshot rebuilds to the same bodies, and keeps the duration, the
    /// `[projectile]` and the `[view]` of the scenario it came from, so
    /// `nbody run` and `nbody projectile` work on the saved file.
    #[test]
    fn snapshot_round_trip_preserves_state() {
        let sc = sample_with_duration_and_view();
        let built = sc.build().unwrap();
        let snap = Scenario::snapshot(&built.system, &built.config, &built.unit_spec, "snap", &sc).unwrap();
        let text = snap.to_toml().unwrap();
        let saved = Scenario::from_toml(&text).unwrap();
        assert_eq!(saved.simulation.duration, Some(12.0));
        assert_eq!(saved.projectile, sc.projectile);
        assert_eq!(saved.view, sc.view);
        let again = saved.build().unwrap();
        for (a, b) in built.system.bodies().iter().zip(again.system.bodies()) {
            assert_eq!(a.name, b.name);
            assert!((a.position - b.position).norm() < 1e-6 * AU);
            assert!((a.velocity - b.velocity).norm() < 1e-9 * AU / YEAR);
            assert_relative_eq!(a.mass(), b.mass(), max_relative = 1e-9);
        }
        assert_eq!(again.duration, built.duration);
        assert_eq!(again.projectile_max_time, built.projectile_max_time);
        let (p, q) = (built.projectile.unwrap(), again.projectile.unwrap());
        assert_eq!((p.v_infinity, p.impact_parameter, p.structure.layers()), (q.v_infinity, q.impact_parameter, q.structure.layers()));
    }

    /// Saved in other units than the source's, the carried tables are
    /// converted with the bodies: the same physics in different numbers.
    #[test]
    fn snapshot_converts_the_carried_tables_to_its_units() {
        let sc = sample_with_duration_and_view();
        let built = sc.build().unwrap();
        let units = UnitSpec::new("km", "earth", "day");
        let snap = Scenario::snapshot(&built.system, &built.config, &units, "snap", &sc).unwrap();
        let p = snap.projectile.as_ref().unwrap();
        assert_relative_eq!(p.v_infinity, 2.0 * AU / YEAR / (KILOMETRE / DAY), max_relative = 1e-12);
        assert_relative_eq!(p.impact_parameter, 0.5 * AU / KILOMETRE, max_relative = 1e-12);
        assert_relative_eq!(p.mass.unwrap(), 1.0e-6 * M_SUN / M_EARTH, max_relative = 1e-12);
        assert_relative_eq!(p.max_time.unwrap(), 20.0 * YEAR / DAY, max_relative = 1e-12);
        assert_relative_eq!(snap.simulation.duration.unwrap(), 12.0 * YEAR / DAY, max_relative = 1e-12);
        assert_relative_eq!(snap.view.trail_span.unwrap(), 1.5 * YEAR / DAY, max_relative = 1e-12);
        assert_eq!(snap.view.lagrange_points, sc.view.lagrange_points);
        let again = Scenario::from_toml(&snap.to_toml().unwrap()).unwrap().build().unwrap();
        assert_relative_eq!(again.duration.unwrap(), built.duration.unwrap(), max_relative = 1e-12);
        let (p, q) = (built.projectile.unwrap(), again.projectile.unwrap());
        assert_relative_eq!(p.v_infinity, q.v_infinity, max_relative = 1e-12);
        assert_relative_eq!(p.structure.mass(), q.structure.mass(), max_relative = 1e-12);
    }

    /// A saved scenario keeps the explanatory text of the one it was loaded
    /// from; only a scenario without one is described by its clock time, in
    /// the scenario's own time unit.
    #[test]
    fn snapshot_keeps_the_scenario_description() {
        let mut sc = Scenario::from_toml(SAMPLE).unwrap();
        sc.description = "What to look for: the Earth comes back to where it started.".to_string();
        let mut built = sc.build().unwrap();
        built.system.time = 3.0 * YEAR;
        let snap = Scenario::snapshot(&built.system, &built.config, &built.unit_spec, "snap", &sc).unwrap();
        assert_eq!(snap.description, sc.description);
        let again = Scenario::from_toml(&snap.to_toml().unwrap()).unwrap();
        assert_eq!(again.description, sc.description);
        let unnamed = Scenario { description: String::new(), ..sc.clone() };
        let bare = Scenario::snapshot(&built.system, &built.config, &built.unit_spec, "snap", &unnamed).unwrap();
        assert_eq!(bare.description, "snapshot at t = 3 year");
    }

    /// A scenario that gives `[simulation.adaptive]` without a `dt_max`
    /// leaves the step unbounded, and so must the snapshot `--save` and the
    /// shell's `save` write of it: the file carries `inf`, which the strict
    /// parser reads back as an infinite `dt_max`.
    #[test]
    fn snapshot_round_trips_an_unbounded_adaptive_step() {
        let text = "[simulation.adaptive]\neta = 0.02\n\n[[bodies]]\nname = \"a\"\nmass = 1\n\n[[bodies]]\nname = \"b\"\nmass = 1\nposition = [1, 0, 0]\nvelocity = [0, 1, 0]\n";
        let sc = Scenario::from_toml(text).unwrap();
        let built = sc.build().unwrap();
        assert_eq!(built.config.timestep, TimestepPolicy::Adaptive { eta: 0.02, dt_min: 0.0, dt_max: f64::INFINITY });
        let snap = Scenario::snapshot(&built.system, &built.config, &built.unit_spec, "snap", &sc).unwrap();
        let toml = snap.to_toml().unwrap();
        assert!(toml.contains("dt_max = inf"), "{toml}");
        let again = Scenario::from_toml(&toml).unwrap().build().unwrap();
        assert_eq!(again.config.timestep, built.config.timestep);
        assert_eq!(again.system.len(), 2);
    }

    #[test]
    fn g_override_and_auto_dt() {
        let text = r#"
[simulation]
g = 1.0
[[bodies]]
name = "a"
mass = 1.0
position = [0, 0, 0]
[[bodies]]
name = "b"
mass = 1.0
position = [1, 0, 0]
velocity = [0, 1, 0]
"#;
        let built = Scenario::from_toml(text).unwrap().build().unwrap();
        assert_eq!(built.system.g, 1.0);
        // t_dyn = sqrt(1 / 2) → dt = 2π t_dyn / 1000
        let expected = 2.0 * std::f64::consts::PI * (0.5f64).sqrt() / 1000.0;
        assert_relative_eq!(built.config.timestep.nominal_dt(), expected, max_relative = 1e-12);
    }

    /// A hyperbolic orbit given by its mean anomaly is placed by the
    /// hyperbolic Kepler equation, whose solver started from `M/(e − 1)`
    /// and ran away near `e = 1`: this comet, on a pass of `e = 1.001` with
    /// a periapsis of 0.001 au and a mean anomaly of −30° (a negative one
    /// is before periapsis), is 1.18 au out on its way in, and was put on
    /// its asymptote (or refused as beyond it) instead, with NaN where
    /// `sinh` of the start overflowed. The state built must have the
    /// elements the table gives.
    #[test]
    fn a_near_parabolic_hyperbolic_orbit_is_placed_by_its_mean_anomaly() {
        let text = r#"
[units]
length = "au"
mass = "solar"
time = "year"
[[bodies]]
name = "Sun"
mass = 1.0
[[bodies]]
name = "Comet"
mass = 1e-12
orbit = { around = "Sun", a = -1.0, e = 1.001, mean_anomaly = -30.0 }
"#;
        let built = Scenario::from_toml(text).unwrap().build().unwrap();
        let (sun, comet) = (built.system.find("Sun").unwrap(), built.system.find("Comet").unwrap());
        let (r, v) = (comet.position - sun.position, comet.velocity - sun.velocity);
        assert!(r.is_finite() && v.is_finite(), "{r} {v}");
        assert_relative_eq!(r.norm() / AU, 1.181_691_471_204_6, max_relative = 1e-9);
        assert!(r.dot(v) < 0.0, "on its way in");
        let mu = built.system.g * (sun.mass() + comet.mass());
        let el = orbit::elements_from_state(mu, r, v);
        assert_eq!(el.kind, orbit::OrbitKind::Hyperbolic);
        assert_relative_eq!(el.elements.a, -AU, max_relative = 1e-9);
        assert_relative_eq!(el.elements.e, 1.001, max_relative = 1e-9);
        assert_relative_eq!(el.periapsis, 0.001 * AU, max_relative = 1e-6);
        assert_relative_eq!(el.elements.true_anomaly.to_degrees(), 360.0 - 175.795_994_874, max_relative = 1e-9);
    }

    /// `dt` and `[simulation.adaptive]` are alternatives. A file that gave
    /// both was run with the adaptive step and its `dt` ignored, so a step
    /// edited in such a file changed nothing; it is refused when it is
    /// built, naming both, while either alone builds as before.
    #[test]
    fn a_fixed_step_beside_an_adaptive_one_is_refused() {
        let both = "[simulation]\ndt = 0.001\n\n[simulation.adaptive]\neta = 0.01\n";
        let e = Scenario::from_toml(both).unwrap().build().unwrap_err();
        assert!(matches!(e, ScenarioError::Simulation(_)), "{e:?}");
        assert!(e.to_string().contains("dt") && e.to_string().contains("[simulation.adaptive]"), "{e}");
        let fixed = Scenario::from_toml("[simulation]\ndt = 0.001\n").unwrap().build().unwrap();
        assert_eq!(fixed.config.timestep, TimestepPolicy::Fixed { dt: 0.001 });
        let adaptive = Scenario::from_toml("[simulation.adaptive]\neta = 0.01\n").unwrap().build().unwrap();
        assert_eq!(adaptive.config.timestep, TimestepPolicy::Adaptive { eta: 0.01, dt_min: 0.0, dt_max: f64::INFINITY });
    }

    /// A number that means nothing is refused when the scenario is built,
    /// not reinterpreted: a negative `softening` acted as its absolute value
    /// (the force law squares it) and a snapshot wrote the minus sign back,
    /// a `duration` or `max_time` of zero or less ran nothing while the
    /// run reported itself done, and a Barnes–Hut `theta` that is negative
    /// (squared by the acceptance test, so −0.5 acted as 0.5), NaN (every
    /// node opened) or infinite (every node accepted) ran the tree as
    /// something else. Zero softening, positive times and a `theta` of
    /// zero or more build, and direct summation has no angle to check.
    #[test]
    fn meaningless_numbers_are_refused() {
        let base = Scenario::from_toml(SAMPLE).unwrap();
        let built = |edit: &dyn Fn(&mut Scenario)| {
            let mut sc = base.clone();
            edit(&mut sc);
            sc.build()
        };
        for bad in [-0.1, f64::NEG_INFINITY, f64::NAN] {
            let e = built(&|sc| sc.simulation.softening = bad).unwrap_err().to_string();
            assert!(e.contains("softening") && e.contains("non-negative"), "{bad}: {e}");
        }
        for bad in [0.0, -3.0, f64::INFINITY, f64::NAN] {
            let e = built(&|sc| sc.simulation.duration = Some(bad)).unwrap_err().to_string();
            assert!(e.contains("duration") && e.contains("positive"), "{bad}: {e}");
            let e = built(&|sc| sc.projectile.as_mut().unwrap().max_time = Some(bad)).unwrap_err().to_string();
            assert!(e.contains("max_time") && e.contains("positive"), "{bad}: {e}");
        }
        let ok = built(&|sc| {
            sc.simulation.softening = 0.01;
            sc.simulation.duration = Some(12.0);
            sc.projectile.as_mut().unwrap().max_time = Some(5.0);
        })
        .unwrap();
        assert_relative_eq!(ok.system.softening, 0.01 * AU, max_relative = 1e-12);
        assert!(built(&|sc| sc.simulation.softening = 0.0).is_ok());
        for bad in [-0.5, f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            let e = built(&|sc| {
                sc.simulation.force = "barnes_hut".into();
                sc.simulation.theta = bad;
            })
            .unwrap_err()
            .to_string();
            assert!(e.contains("theta") && e.contains("non-negative finite"), "{bad}: {e}");
            assert!(built(&|sc| sc.simulation.theta = bad).is_ok(), "{bad}: direct summation has no angle to check");
        }
        for good in [0.0, 0.5, 2.0] {
            let ok = built(&|sc| {
                sc.simulation.force = "barnes_hut".into();
                sc.simulation.theta = good;
            })
            .unwrap();
            assert_eq!(ok.config.force, ForceMethod::BarnesHut { theta: good });
        }
    }

    /// A number that would put a body at NaN or infinity is refused when
    /// the file is built, naming the key: TOML writes infinity and NaN as
    /// `inf` and `nan`, and a position, velocity, eccentricity, angle or
    /// mean anomaly so given made a body of NaN, which the barycentric
    /// shift then spread over every other body, while an infinite `g`
    /// made every acceleration infinite and an infinite `v_infinity` or
    /// `start_distance` a projectile at NaN ("periapsis NaN after NaN").
    /// The same keys given finite still build, the direction normalised
    /// as before.
    #[test]
    fn numbers_that_would_put_a_body_at_nan_are_refused() {
        let file = |bodies: &str, extra: &str| {
            format!("[units]\nlength = \"au\"\nmass = \"solar\"\ntime = \"year\"\n{extra}\n[[bodies]]\nname = \"Sun\"\nmass = 1\n{bodies}")
        };
        let refused = |text: &str, words: &[&str]| {
            let e = Scenario::from_toml(text).unwrap_or_else(|e| panic!("{text}: {e}")).build().expect_err(text).to_string();
            for w in words {
                assert!(e.contains(w), "{e:?} does not mention {w:?} for {text}");
            }
        };
        let planet = |state: &str| format!("[[bodies]]\nname = \"P\"\nmass = 1e-6\n{state}\n");
        for bad in ["inf", "-inf", "nan"] {
            // The number as the error writes it (Rust spells NaN so).
            let shown = &bad.parse::<f64>().unwrap().to_string();
            refused(&file(&planet(&format!("position = [{bad}, 0, 0]")), ""), &["P", "position must be finite", shown]);
            refused(&file(&planet(&format!("velocity = [0, {bad}, 0]")), ""), &["P", "velocity must be finite", shown]);
            let orbit = |element: &str| planet(&format!("orbit = {{ around = \"Sun\", a = 1, {element} }}"));
            refused(&file(&orbit(&format!("e = {bad}")), ""), &["P", "eccentricity must be non-negative and finite"]);
            refused(&file(&orbit(&format!("inclination = {bad}")), ""), &["P", "inclination must be a finite angle"]);
            refused(&file(&orbit(&format!("raan = {bad}")), ""), &["P", "ascending node must be a finite angle"]);
            refused(&file(&orbit(&format!("arg_periapsis = {bad}")), ""), &["P", "argument of periapsis must be a finite angle"]);
            refused(&file(&orbit(&format!("true_anomaly = {bad}")), ""), &["P", "true anomaly must be a finite angle"]);
            refused(&file(&orbit(&format!("mean_anomaly = {bad}")), ""), &["P", "mean_anomaly must be a finite angle", shown]);
            refused(&file("", &format!("[simulation]\ng = {bad}")), &["g must be a non-negative finite number", shown]);
            let projectile = |key: &str| file("", &format!("[projectile]\nmass = 1e-6\n{key}"));
            refused(&projectile(&format!("v_infinity = {bad}")), &["projectile", "v_infinity must be positive and finite", shown]);
            refused(&projectile(&format!("impact_parameter = {bad}")), &["projectile", "impact_parameter must be non-negative and finite"]);
            refused(&projectile(&format!("start_distance = {bad}")), &["projectile", "start_distance must be positive and finite"]);
            refused(&projectile(&format!("direction = [{bad}, 0, 0]")), &["projectile", "direction must be a non-zero finite vector"]);
            refused(&projectile(&format!("offset_direction = [0, {bad}, 0]")), &["projectile", "offset_direction must be finite"]);
        }
        refused(&file("", "[projectile]\nmass = 1e-6\nv_infinity = 0"), &["v_infinity must be positive and finite, got 0"]);
        refused(&file("", "[projectile]\nmass = 1e-6\nimpact_parameter = -1"), &["impact_parameter must be non-negative and finite"]);
        refused(&file("", "[projectile]\nmass = 1e-6\nstart_distance = 0"), &["start_distance must be positive and finite"]);
        refused(&file("", "[projectile]\nmass = 1e-6\ndirection = [0, 0, 0]"), &["direction must be a non-zero finite vector"]);
        let ok = Scenario::from_toml(&file(
            &planet("orbit = { around = \"Sun\", a = 1, e = 0.1, inclination = 2, raan = 3, arg_periapsis = 4, mean_anomaly = 5 }"),
            "[simulation]\ng = 39.5\n[projectile]\nmass = 1e-6\nv_infinity = 1\nimpact_parameter = 2\nstart_distance = 30\ndirection = [2, 0, 0]\noffset_direction = [0, 1, 0]",
        ))
        .unwrap()
        .build()
        .unwrap();
        assert!(ok.system.bodies().iter().all(|b| b.position.is_finite() && b.velocity.is_finite()));
        assert_eq!(ok.projectile.unwrap().direction, Vec3::new(2.0, 0.0, 0.0));
    }

    /// A negative `g`, gravity that repels, is refused when the file is
    /// built, as `inf` and `nan` are: nothing here is written for it, yet
    /// a file of `g = -39.478` (the au–solar–year value with its sign
    /// turned) built and ran, its dynamical time NaN, so an adaptive step
    /// with no `dt_max` was infinite and `run` crossed each interval in
    /// one step; `nbody info` read a periapsis and a Hill radius below
    /// zero and the comet's flight time as `-3.84 year`, while a body
    /// placed by its `orbit` was refused for "gravitational parameter
    /// must be positive ... (got -1.3e20)", naming no key. Zero still
    /// builds (nothing pulls: a body given its state flies straight on,
    /// and one given an `orbit` is refused, there being no orbit to place
    /// it on), and so does any positive value.
    #[test]
    fn a_negative_g_is_refused() {
        let file = |g: &str, body: &str| {
            format!(
                "[units]\nlength = \"au\"\nmass = \"solar\"\ntime = \"year\"\n[simulation]\ng = {g}\n\
                 [[bodies]]\nname = \"Sun\"\nmass = 1\n[[bodies]]\nname = \"Rock\"\nmass = 3e-6\n{body}\n"
            )
        };
        let state = "position = [1, 0, 0]\nvelocity = [0, 6.28, 0]";
        let orbit = "orbit = { around = \"Sun\", a = 1 }";
        for g in ["-39.478", "-1", "-0.5"] {
            for body in [state, orbit] {
                let e = Scenario::from_toml(&file(g, body)).unwrap().build().expect_err(g).to_string();
                assert!(e.contains("g must be a non-negative finite number") && e.contains(&format!("got {g}")), "{g}: {e}");
            }
        }
        let free = Scenario::from_toml(&file("0", state)).unwrap().build().unwrap();
        assert_eq!(free.system.g, 0.0);
        assert!(free.system.bodies().iter().all(|b| b.position.is_finite() && b.velocity.is_finite()));
        let e = Scenario::from_toml(&file("0", orbit)).unwrap().build().expect_err("no orbit without gravity").to_string();
        assert!(e.contains("Rock") && e.contains("gravitational parameter must be positive"), "{e}");
        let bound = Scenario::from_toml(&file("39.478", orbit)).unwrap().build().unwrap();
        assert!(bound.system.bodies().iter().all(|b| b.position.is_finite() && b.velocity.is_finite()));
    }

    /// A misspelt key is refused by name instead of silently falling back
    /// to its default, in every table of the file.
    #[test]
    fn unknown_keys_are_refused_by_name() {
        for (text, key) in [
            ("[projectile]\nv_inf = 3.0\n", "v_inf"),
            ("[simulation]\nintergrator = \"rk4\"\n", "intergrator"),
            ("[simulaton]\ndt = 0.1\n", "simulaton"),
            ("[simulation.adaptive]\neta = 0.01\ndtmin = 1e-6\n", "dtmin"),
            ("[units]\nlenght = \"au\"\n", "lenght"),
            ("[[bodies]]\nname = \"a\"\nmass = 1\nmaterail = \"rock\"\n", "materail"),
            ("[[bodies]]\nname = \"a\"\nmass = 1\norbit = { around = \"b\", a = 1, eccentricity = 0.5 }\n", "eccentricity"),
            ("[[bodies]]\nlayers = [{ outer_radius = 1, material = \"rock\", thickness = 2 }]\n", "thickness"),
            ("[view]\ntrail = 20\n", "trail"),
        ] {
            let e = Scenario::from_toml(text).unwrap_err();
            assert!(matches!(e, ScenarioError::Parse(_)), "{text}: {e:?}");
            assert!(e.to_string().contains(key), "{text}: {e}");
        }
    }

    /// Every file in `scenarios/` loads under the strict parser and builds,
    /// so the directory cannot carry a key the code does not know.
    #[test]
    fn every_scenario_file_loads_and_builds() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios");
        let mut loaded = 0;
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("toml") {
                continue;
            }
            let sc = Scenario::load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            sc.build().unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            loaded += 1;
        }
        assert_eq!(loaded, crate::presets::names().len(), "one file per preset");
    }

    #[test]
    fn errors_are_descriptive() {
        let text = r#"
[[bodies]]
name = "x"
orbit = { around = "nobody", a = 1 }
mass = 1
"#;
        let e = Scenario::from_toml(text).unwrap().build().unwrap_err();
        assert!(e.to_string().contains("nobody"), "{e}");
        let e = Scenario::from_toml("[units]\nlength = \"cubit\"").unwrap().build().unwrap_err();
        assert!(e.to_string().contains("cubit"));
        // An inverted adaptive range is reported instead of panicking later.
        let text = "[simulation.adaptive]\neta = 0.01\ndt_min = 1.0\ndt_max = 0.1\n";
        let e = Scenario::from_toml(text).unwrap().build().unwrap_err();
        assert!(e.to_string().contains("dt_min"), "{e}");
    }

    /// A body or projectile table that gives a `mass`, a `radius` and a
    /// `core` but no `material` is fitted as that core under a mantle of the
    /// default material, rock, exactly as the same table with `material =
    /// "rock"` is. The core used to be dropped without a word and a uniform
    /// ball of the mass and radius made instead, in the shell's `add` too,
    /// which builds through the same function.
    #[test]
    fn a_core_without_a_mantle_material_is_fitted_under_rock() {
        let built = |material: &str| {
            let text = format!(
                "[[bodies]]\nname = \"Earth\"\nmass = {M_EARTH:e}\nradius = {R_EARTH:e}\ncore = \"iron\"\n{material}\n\
                 [projectile]\nmass = {M_EARTH:e}\nradius = {R_EARTH:e}\ncore = \"iron\"\n{material}\nv_infinity = 1\n"
            );
            Scenario::from_toml(&text).unwrap().build().unwrap()
        };
        let (bare, rock) = (built(""), built("material = \"rock\""));
        let body = &bare.system.bodies()[0];
        let layers = body.structure().layers();
        assert_eq!(layers.len(), 2, "{layers:?}");
        assert_eq!((&layers[0].material, &layers[1].material), (&Material::Iron, &Material::Rock));
        assert_eq!(layers, rock.system.bodies()[0].structure().layers());
        assert_relative_eq!(body.mass(), M_EARTH, max_relative = 1e-10);
        assert_relative_eq!(body.radius(), R_EARTH, max_relative = 1e-12);
        let (p, q) = (bare.projectile.unwrap().structure, rock.projectile.unwrap().structure);
        assert_eq!(p.layers().len(), 2);
        assert_eq!(p.layers(), q.layers());
    }

    /// A table whose keys contradict each other is refused by name rather
    /// than built from some of them: an `orbit` beside a `position` or
    /// `velocity` (the orbit fixed the state and the typed position changed
    /// nothing), a `true_anomaly` beside a `mean_anomaly` (the true one won),
    /// `layers` beside a `mass`, `radius`, `material` or `core` (the layers
    /// won), and a `core` with only a `mass` or only a `radius`, which the
    /// fit cannot place and which was dropped, a uniform ball made instead,
    /// in a body table, a `[projectile]` and the shell's `add` alike. The
    /// same keys given consistently still build, a snapshot's `layers` with
    /// its `kind`, `position` and `velocity` among them.
    #[test]
    fn contradictory_body_keys_are_refused() {
        let refused = |table: &str, words: &[&str]| {
            let e = Scenario::from_toml(table).unwrap_or_else(|e| panic!("{table}: {e}")).build().expect_err(table).to_string();
            for w in words {
                assert!(e.contains(w), "{e:?} does not mention {w:?} for {table}");
            }
        };
        let sun = "[[bodies]]\nname = \"Sun\"\nmass = 1e30\n";
        let orbit = "orbit = { around = \"Sun\", a = 1e11";
        refused(
            &format!("{sun}[[bodies]]\nname = \"Earth\"\nmass = 1e24\nposition = [1e11, 0, 0]\n{orbit} }}\n"),
            &["Earth", "orbit", "position"],
        );
        refused(
            &format!("{sun}[[bodies]]\nname = \"Earth\"\nmass = 1e24\nvelocity = [0, 3e4, 0]\n{orbit} }}\n"),
            &["Earth", "orbit", "velocity"],
        );
        refused(
            &format!("{sun}[[bodies]]\nname = \"Earth\"\nmass = 1e24\n{orbit}, true_anomaly = 10, mean_anomaly = 20 }}\n"),
            &["Earth", "true_anomaly", "mean_anomaly"],
        );
        let layers = "layers = [{ outer_radius = 1e6, material = \"iron\" }, { outer_radius = 2e6, material = \"rock\" }]\n";
        refused(&format!("[[bodies]]\nname = \"Onion\"\nmass = 1e24\n{layers}"), &["Onion", "layers", "mass"]);
        refused(&format!("[[bodies]]\nname = \"Onion\"\nmaterial = \"ice\"\ncore = \"iron\"\n{layers}"), &["Onion", "material, core"]);
        refused("[[bodies]]\nname = \"Cored\"\nmass = 1e24\ncore = \"iron\"\n", &["Cored", "core of iron", "mass and a radius"]);
        refused("[[bodies]]\nname = \"Cored\"\nradius = 1e6\nmaterial = \"rock\"\ncore = \"iron\"\n", &["Cored", "core of iron"]);
        refused(
            &format!("{sun}[projectile]\nname = \"Rogue\"\nmass = 1e24\ncore = \"iron\"\nv_infinity = 1\n"),
            &["projectile", "Rogue", "core of iron"],
        );
        refused(
            &format!("{sun}[projectile]\nname = \"Rogue\"\nradius = 1e6\n{layers}v_infinity = 1\n"),
            &["projectile", "Rogue", "layers", "radius"],
        );
        assert!(build_structure("x", Some(1e24), None, None, Some(Material::Iron), Vec::new()).is_err());
        assert!(build_structure("x", None, None, Some(Material::Rock), Some(Material::Iron), Vec::new()).is_err());
        // Consistent tables still build: each key where it belongs, and a
        // snapshot's layered bodies with their kind and state.
        let built = Scenario::from_toml(&format!(
            "{sun}[[bodies]]\nname = \"Earth\"\nmass = 6e24\nradius = 6.4e6\ncore = \"iron\"\n{orbit}, mean_anomaly = 20 }}\n\
             [[bodies]]\nname = \"Onion\"\nkind = \"moon\"\nposition = [2e11, 0, 0]\nvelocity = [0, 2e4, 0]\n{layers}"
        ))
        .unwrap()
        .build()
        .unwrap();
        assert_eq!(built.system.len(), 3);
        assert_eq!(built.system.find("Earth").unwrap().structure().layers().len(), 2);
        assert_eq!(built.system.find("Onion").unwrap().structure().layers().len(), 2);
        let sc = sample_with_duration_and_view();
        let built = sc.build().unwrap();
        let snap = Scenario::snapshot(&built.system, &built.config, &built.unit_spec, "snap", &sc).unwrap();
        assert!(snap.bodies.iter().all(|b| !b.layers.is_empty() && b.kind.is_some() && b.position.is_some()));
        Scenario::from_toml(&snap.to_toml().unwrap()).unwrap().build().expect("a snapshot builds");
    }

    /// A custom material is deserialised as written, so the file can carry a
    /// coefficient of restitution outside [0, 1]. Building the body must
    /// refuse it, naming the body and the offending property, on both the
    /// mass-and-material path and the explicit-layers path.
    #[test]
    fn custom_material_restitution_is_validated() {
        let text = r#"
[[bodies]]
name = "foam"
mass = 1.0
material = { custom = { name = "foam", density = 50, restitution = -0.5 } }
"#;
        let e = Scenario::from_toml(text).unwrap().build().unwrap_err();
        assert!(e.to_string().contains("restitution"), "{e}");
        assert!(e.to_string().contains("foam"), "{e}");
        let text = r#"
[[bodies]]
name = "layered"
layers = [{ outer_radius = 1.0, material = { custom = { name = "springy", density = 50, restitution = 1.5 } } }]
"#;
        let e = Scenario::from_toml(text).unwrap().build().unwrap_err();
        assert!(e.to_string().contains("restitution"), "{e}");
        assert!(e.to_string().contains("layered"), "{e}");
    }
}
