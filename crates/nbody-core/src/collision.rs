//! Finite-size collisions between spherical bodies.
//!
//! Two bodies collide when their surfaces overlap, `|r_ij| < R_i + R_j`.
//! Three resolutions are available:
//!
//! * **Merge**: perfectly inelastic. Mass and momentum are conserved, the
//!   survivor sits at the centre of mass and the internal structure is the
//!   differentiated union of both bodies (see
//!   [`SphericalStructure::merged_with`](crate::structure::SphericalStructure::merged_with)).
//!   The pair's orbital angular momentum about its centre of mass becomes
//!   spin of the remnant, which is not modelled.
//! * **Bounce**: an impulsive normal collision with the geometric-mean
//!   coefficient of restitution of the two materials, plus a positional
//!   correction that removes the overlap. Momentum is conserved exactly;
//!   kinetic energy along the normal is reduced by `1 − e²`.
//! * **Physical** (default): the regime map of Leinhardt & Stewart (2012,
//!   *ApJ* 745, 79) without fragmentation. If the impact speed is below the
//!   mutual escape speed the bodies cannot separate again, so they merge;
//!   faster impacts merge unless they are grazing, `sin θ > R_t / (R_t +
//!   R_p)` (above 30° for equal spheres), in which case they *hit and run*:
//!   a bounce with the materials' restitution. The bounce only frees the
//!   projectile if it leaves the pair unbound; a grazing hit not far above
//!   the escape speed (below `v_esc / sqrt(e² cos² θ + sin² θ)`) keeps the
//!   pair bound, so the projectile falls back and merges at the second
//!   contact. That two-step *graze-and-merge* of Leinhardt & Stewart emerges
//!   from the two rules rather than being imposed as a transition speed; the
//!   giant-impact preset does it. Catastrophic disruption is not modelled: a
//!   fast head-on impact accretes instead of shattering.

use crate::body::{Body, BodyId, BodyKind};
use crate::system::NBodySystem;
use crate::vector::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CollisionMode {
    /// Bodies pass through each other (pure point masses).
    None,
    Merge,
    Bounce,
    #[default]
    Physical,
}

impl CollisionMode {
    pub const ALL: [CollisionMode; 4] = [CollisionMode::None, CollisionMode::Merge, CollisionMode::Bounce, CollisionMode::Physical];

    pub fn name(self) -> &'static str {
        match self {
            CollisionMode::None => "none",
            CollisionMode::Merge => "merge",
            CollisionMode::Bounce => "bounce",
            CollisionMode::Physical => "physical",
        }
    }

    pub fn parse(s: &str) -> Option<CollisionMode> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "ignore" => CollisionMode::None,
            "merge" | "accrete" => CollisionMode::Merge,
            "bounce" | "elastic" => CollisionMode::Bounce,
            "physical" | "auto" => CollisionMode::Physical,
            _ => return None,
        })
    }
}

impl std::fmt::Display for CollisionMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollisionOutcome {
    Merged { survivor: BodyId, removed: BodyId },
    Bounced { restitution: f64 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollisionEvent {
    pub time: f64,
    pub a: BodyId,
    pub a_name: String,
    pub b: BodyId,
    pub b_name: String,
    /// Relative speed at contact, m/s.
    pub impact_speed: f64,
    /// Mutual escape speed `sqrt(2G(m_a+m_b)/(R_a+R_b))`, m/s.
    pub escape_speed: f64,
    /// Impact angle: 0 is head-on, π/2 is a graze, rad.
    pub impact_angle: f64,
    /// Change of the system's mechanical energy `K + U` caused by the event, J.
    ///
    /// A bounce removes the fraction `1 − e²` of the kinetic energy of the
    /// relative motion along the normal, then pushes the spheres apart from
    /// the overlapped separation `d` to just clear of touching,
    /// `D = R_a + R_b`, which adds the potential energy
    /// `G m_a m_b (1/d − 1/D)` of that separation (small when the step
    /// resolves the approach). A merger also deletes the pair's mutual
    /// potential term `−G m_a m_b / d` (it becomes internal binding energy
    /// of the remnant), so its `energy_change` can have either sign; what is
    /// always dissipated is the kinetic energy of relative motion
    /// `½ μ v_rel²`.
    pub energy_change: f64,
    /// Change of the system's orbital angular momentum about the origin
    /// caused by the event, kg m² s⁻¹. A merger removes the pair's relative
    /// term `μ r_rel × v_rel` (it becomes spin of the remnant, which is not
    /// modelled); a bounce changes it only through the positional correction
    /// that separates the spheres.
    #[serde(default)]
    pub angular_momentum_change: Vec3,
    pub outcome: CollisionOutcome,
    /// How many consecutive bounces of this pair the entry stands for. An
    /// event as [`resolve`] returns it is always one; the simulation's log
    /// folds a pair that keeps bouncing (a resting contact in Bounce mode
    /// re-overlaps under gravity and bounces again every step) into one
    /// entry whose `energy_change` and `angular_momentum_change` are the
    /// totals, whose `time` and contact quantities are the first bounce's
    /// and whose `last_time` is the latest.
    #[serde(default = "one")]
    pub count: u32,
    /// Time of the last bounce folded into this entry (`time` for a single event).
    #[serde(default)]
    pub last_time: f64,
}

fn one() -> u32 {
    1
}

impl CollisionEvent {
    /// A line for a log with the speeds in km/s:
    /// [`describe_with`](Self::describe_with) for a caller without units of
    /// its own.
    pub fn describe(&self) -> String {
        self.describe_with(&|v| format!("{:.3} km/s", v / 1e3))
    }

    /// A line for a log, the impact and escape speeds written by `speed`:
    /// in the scenario's units, as the CLI's reports and the GUI's log
    /// write every other quantity, where km/s read "0.005 km/s" for the
    /// Klemperer stars, whose speeds are of order one with `G = 1`.
    pub fn describe_with(&self, speed: &dyn Fn(f64) -> String) -> String {
        match &self.outcome {
            CollisionOutcome::Merged { survivor, .. } => {
                let keep = if *survivor == self.a { &self.a_name } else { &self.b_name };
                format!(
                    "{} and {} merged into {} (impact {} vs escape {}, angle {:.0}°)",
                    self.a_name,
                    self.b_name,
                    keep,
                    speed(self.impact_speed),
                    speed(self.escape_speed),
                    self.impact_angle.to_degrees()
                )
            }
            CollisionOutcome::Bounced { restitution } => {
                let mut s = format!(
                    "{} and {} bounced, e={:.2} (impact {} vs escape {}, angle {:.0}°)",
                    self.a_name,
                    self.b_name,
                    restitution,
                    speed(self.impact_speed),
                    speed(self.escape_speed),
                    self.impact_angle.to_degrees()
                );
                if self.count > 1 {
                    s.push_str(&format!("; {} bounces in a row, the first shown", self.count));
                }
                s
            }
        }
    }
}

/// Fraction of the contact separation `R_i + R_j` that a step may carry an
/// approaching pair past the point of contact: [`time_to_contact`] asks for
/// no finer resolution than this. It is what keeps a pair resting against
/// each other, or closing slowly, from demanding ever smaller steps.
pub const CONTACT_RESOLUTION: f64 = 0.25;

/// Longest step that cannot carry any approaching pair through each other if
/// every body kept its present velocity:
///
/// ```text
/// min over pairs with r_ij · v_ij < 0 of max(d_ij − R_i − R_j, CONTACT_RESOLUTION (R_i + R_j)) / |v_ij|
/// ```
///
/// The gap divided by the full relative speed is a lower bound on the
/// straight-line time to contact, so a step no longer than it ends with the
/// pair at most touching; once the gap is smaller than a quarter of the
/// contact separation the step is allowed to overlap them by that much,
/// which the end-of-step overlap test then catches. Pairs that are separating
/// or at rest relative to each other do not count. Infinite when no pair is
/// closing. The caller (`Simulation::choose_dt`) only ever shortens a step
/// with this, never lengthens one.
pub fn time_to_contact(pos: &[Vec3], vel: &[Vec3], radius: &[f64]) -> f64 {
    let n = pos.len();
    let mut best = f64::INFINITY;
    for i in 0..n {
        for j in (i + 1)..n {
            let r = pos[j] - pos[i];
            let v = vel[j] - vel[i];
            if r.dot(v) >= 0.0 {
                continue;
            }
            let sum = radius[i] + radius[j];
            let reach = (r.norm() - sum).max(CONTACT_RESOLUTION * sum);
            let t = reach / v.norm();
            if t < best {
                best = t;
            }
        }
    }
    best
}

/// Indices of all overlapping pairs, `(i, j)` with `i < j`, in order of `i`
/// then `j`.
pub fn detect_overlaps(bodies: &[Body]) -> Vec<(usize, usize)> {
    let n = bodies.len();
    let mut out = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let sum = bodies[i].radius() + bodies[j].radius();
            if bodies[i].position.distance_sq(bodies[j].position) < sum * sum {
                out.push((i, j));
            }
        }
    }
    out
}

/// Reusable scratch for the two pair scans a step makes over the
/// integrator's structure-of-arrays state: which pairs overlap, and how soon
/// the fastest-closing pair could touch.
///
/// Both are sort-and-sweep passes along `x`. The body indices are kept
/// sorted by `x` between calls (the order barely changes from one step to
/// the next, so re-sorting is close to linear), and for each body only the
/// bodies within reach along `x` are examined: no pair further apart in `x`
/// than the sum of their radii can overlap, and none further apart than that
/// plus the distance the fastest pair could close within the horizon can
/// touch in time. A well-separated system therefore costs O(N) per step
/// instead of the `N(N−1)/2` tests of [`detect_overlaps`] and
/// [`time_to_contact`], whose results the two methods reproduce exactly.
#[derive(Debug, Clone, Default)]
pub struct PairScanner {
    /// Body indices sorted by `x`.
    order: Vec<u32>,
    pairs: Vec<(usize, usize)>,
}

impl PairScanner {
    pub fn new() -> PairScanner {
        PairScanner::default()
    }

    /// Sort the body indices by `x`, starting from the previous order.
    fn sort(&mut self, pos: &[Vec3]) {
        if self.order.len() != pos.len() {
            self.order.clear();
            self.order.extend(0..pos.len() as u32);
        }
        // `total_cmp` puts NaNs at the ends, where a sweep that stops at
        // them cannot miss a real pair; `sort_by` is stable and close to
        // linear on an almost sorted sequence.
        self.order.sort_by(|&a, &b| pos[a as usize].x.total_cmp(&pos[b as usize].x));
    }

    /// Indices of all overlapping pairs: the list [`detect_overlaps`] gives
    /// for bodies at these positions with these radii.
    pub fn overlaps(&mut self, pos: &[Vec3], radius: &[f64]) -> &[(usize, usize)] {
        self.sort(pos);
        self.pairs.clear();
        let r_max = radius.iter().copied().fold(0.0, f64::max);
        for (k, &a) in self.order.iter().enumerate() {
            let i = a as usize;
            let (pi, ri) = (pos[i], radius[i]);
            // No body further along x than this can touch body i.
            let reach = ri + r_max;
            for &b in &self.order[k + 1..] {
                let j = b as usize;
                let dx = pos[j].x - pi.x;
                if dx >= reach || dx.is_nan() {
                    break;
                }
                let sum = ri + radius[j];
                if pi.distance_sq(pos[j]) < sum * sum {
                    self.pairs.push((i.min(j), i.max(j)));
                }
            }
        }
        self.pairs.sort_unstable();
        &self.pairs
    }

    /// [`time_to_contact`] restricted to the pairs that could touch within
    /// `horizon`: the same value when it is shorter than `horizon`, otherwise
    /// some value no shorter than `horizon`. A pair whose gap exceeds
    /// `horizon` times twice the fastest body's speed cannot close it in
    /// time and is not examined.
    pub fn time_to_contact(&mut self, pos: &[Vec3], vel: &[Vec3], radius: &[f64], horizon: f64) -> f64 {
        let v_max = vel.iter().map(|v| v.norm_sq()).fold(0.0, f64::max).sqrt();
        if v_max == 0.0 {
            return f64::INFINITY; // nothing moves, so nothing closes
        }
        self.sort(pos);
        let r_max = radius.iter().copied().fold(0.0, f64::max);
        let closing = 2.0 * v_max * horizon;
        let mut best = f64::INFINITY;
        for (k, &a) in self.order.iter().enumerate() {
            let i = a as usize;
            let (pi, vi, ri) = (pos[i], vel[i], radius[i]);
            let reach = ri + r_max + closing;
            for &b in &self.order[k + 1..] {
                let j = b as usize;
                let dx = pos[j].x - pi.x;
                if dx >= reach || dx.is_nan() {
                    break;
                }
                let r = pos[j] - pi;
                let v = vel[j] - vi;
                if r.dot(v) >= 0.0 {
                    continue;
                }
                let sum = ri + radius[j];
                let t = (r.norm() - sum).max(CONTACT_RESOLUTION * sum) / v.norm();
                if t < best {
                    best = t;
                }
            }
        }
        best
    }
}

struct Contact {
    normal: Vec3,
    impact_speed: f64,
    escape_speed: f64,
    impact_angle: f64,
    approaching: bool,
}

/// Geometry of a contact between two overlapping spheres.
///
/// Overlaps are found at the end of a step, when the centres are already
/// closer than the contact separation `D = R_a + R_b`. Between contact and
/// now the pair's relative motion is, to the accuracy of the step, a
/// two-body problem, which conserves its energy and its angular momentum
/// `h = |r × v|` per unit reduced mass; the speed and angle *at contact* are
/// therefore backed out of the present state:
///
/// ```text
/// v_c² = v² − 2 G (m_a + m_b) (1/d − 1/D),   sin θ_c = h / (D v_c)
/// ```
///
/// The present values would bias both towards hit-and-run: the pair has
/// fallen deeper into its mutual well since contact, and `h = d v sin θ` is
/// fixed while `d v` has grown. The normal, along which a bounce acts, is
/// the present separation direction.
fn contact(a: &Body, b: &Body, g: f64) -> Contact {
    let r = b.position - a.position;
    let d = r.norm();
    let big_d = a.radius() + b.radius();
    let m = a.mass() + b.mass();
    let v_rel = b.velocity - a.velocity;
    let normal = r.try_normalized().unwrap_or_else(|| v_rel.try_normalized().unwrap_or(Vec3::X));
    let (impact_speed, impact_angle) = if d > 0.0 {
        // A pair placed overlapping by hand may carry too little energy to
        // have come in from contact at all; it is then treated as at rest.
        let v_c = (v_rel.norm_sq() - 2.0 * g * m * (1.0 / d - 1.0 / big_d)).max(0.0).sqrt();
        let h = r.cross(v_rel).norm();
        let sin_theta = if v_c > 0.0 { (h / (big_d * v_c)).min(1.0) } else { 0.0 };
        (v_c, sin_theta.asin())
    } else {
        // Coincident centres: no separation to back the state out along.
        (v_rel.norm(), 0.0)
    };
    Contact { normal, impact_speed, escape_speed: (2.0 * g * m / big_d).sqrt(), impact_angle, approaching: v_rel.dot(normal) < 0.0 }
}

/// Decide merge vs bounce for a contact in `Physical` mode.
fn physical_merges(a: &Body, b: &Body, c: &Contact) -> bool {
    if c.impact_speed <= c.escape_speed {
        return true;
    }
    // Leinhardt & Stewart (2012): grazing when sin(θ) > R_target / (R_target + R_projectile).
    let (rt, rp) = if a.radius() >= b.radius() { (a.radius(), b.radius()) } else { (b.radius(), a.radius()) };
    let b_crit = rt / (rt + rp);
    c.impact_angle.sin() <= b_crit
}

/// Merge bodies `i` and `j` into the heavier one; returns the survivor's
/// and the removed body's ids and the survivor's index afterwards.
fn merge(system: &mut NBodySystem, i: usize, j: usize) -> (BodyId, BodyId, usize) {
    let (ia, ib) = if system.bodies()[i].mass() >= system.bodies()[j].mass() { (i, j) } else { (j, i) };
    let removed = system.remove_at(ib);
    // Removing shifts indices above `ib` down by one.
    let ia = if ib < ia { ia - 1 } else { ia };
    let survivor = &mut system.bodies_mut()[ia];
    let m_total = survivor.mass() + removed.mass();
    let com = (survivor.position * survivor.mass() + removed.position * removed.mass()) / m_total;
    let vel = (survivor.velocity * survivor.mass() + removed.velocity * removed.mass()) / m_total;
    let structure = survivor.structure().merged_with(removed.structure());
    survivor.set_structure(structure);
    survivor.position = com;
    survivor.velocity = vel;
    if survivor.kind != BodyKind::Star && removed.kind != BodyKind::Star {
        if matches!(survivor.kind, BodyKind::Projectile | BodyKind::Asteroid | BodyKind::Comet | BodyKind::Particle) {
            survivor.kind = BodyKind::Remnant;
        }
    } else if removed.kind == BodyKind::Star {
        survivor.kind = BodyKind::Star;
    }
    (survivor.id(), removed.id(), ia)
}

/// Potential energy of body `idx` with every other body: the terms of the
/// system's potential energy that involve it.
fn potential_of(system: &NBodySystem, idx: usize) -> f64 {
    let bodies = system.bodies();
    let me = &bodies[idx];
    let eps2 = system.softening * system.softening;
    let mut u = 0.0;
    for (k, b) in bodies.iter().enumerate() {
        if k != idx {
            let r2 = me.position.distance_sq(b.position) + eps2;
            if r2 > 0.0 {
                u -= system.g * me.mass() * b.mass() / r2.sqrt();
            }
        }
    }
    u
}

/// The part of the system's mechanical energy and orbital angular momentum
/// (about the origin) that the listed bodies account for: their kinetic
/// energies and angular momenta, and every potential term involving at
/// least one of them, counted once. A collision changes nothing else, so an
/// event's `ΔE` and `ΔL` are the change of this share, found in O(N)
/// instead of two sums over every pair; it equals the change of the system
/// totals to round-off.
fn share(system: &NBodySystem, indices: &[usize]) -> (f64, Vec3) {
    let bodies = system.bodies();
    let eps2 = system.softening * system.softening;
    let mut energy = 0.0;
    let mut angular = Vec3::ZERO;
    for (n, &i) in indices.iter().enumerate() {
        energy += bodies[i].kinetic_energy() + potential_of(system, i);
        angular += bodies[i].angular_momentum(Vec3::ZERO);
        // The mutual term of two listed bodies is in both their potentials.
        for &j in &indices[n + 1..] {
            let r2 = bodies[i].position.distance_sq(bodies[j].position) + eps2;
            if r2 > 0.0 {
                energy += system.g * bodies[i].mass() * bodies[j].mass() / r2.sqrt();
            }
        }
    }
    (energy, angular)
}

/// Clearance that a bounce's positional correction leaves between the
/// surfaces, as a fraction of the larger of the contact separation and the
/// pair's distance from the origin. Pushed apart to exactly touching, a pair
/// can be found overlapping again by rounding in the very same [`resolve`]
/// call, and since a bounce leaves it slower than escape the Physical map
/// would then merge it on the spot instead of letting it fall back and hit
/// again hours later: whether a hit-and-run re-impacts or merges at once
/// must not depend on an ulp. The rounding in question is that of the
/// positions themselves, a few parts in 10¹⁶ of their magnitude, so a
/// clearance scaled by `D` alone would be swamped for a pair a thousand or
/// more contact separations from the origin (an impact at 1 au, say). A
/// part in 10¹² of the larger length is still far below any physical length
/// here.
const BOUNCE_CLEARANCE: f64 = 1e-12;

fn bounce(system: &mut NBodySystem, i: usize, j: usize, c: &Contact, restitution: f64) {
    let bodies = system.bodies_mut();
    let (ma, mb) = (bodies[i].mass(), bodies[j].mass());
    let inv = 1.0 / ma + 1.0 / mb;
    let v_rel = bodies[j].velocity - bodies[i].velocity;
    let vn = v_rel.dot(c.normal);
    // Impulse magnitude along the normal for restitution e.
    let impulse = -(1.0 + restitution) * vn / inv;
    bodies[i].velocity -= c.normal * (impulse / ma);
    bodies[j].velocity += c.normal * (impulse / mb);
    // Positional correction: push apart along the normal by the overlap (and
    // a hair more, see BOUNCE_CLEARANCE), split by inverse mass.
    let sum = bodies[i].radius() + bodies[j].radius();
    let scale = sum.max(bodies[i].position.max_abs_component()).max(bodies[j].position.max_abs_component());
    let overlap = sum - bodies[i].position.distance(bodies[j].position) + BOUNCE_CLEARANCE * scale;
    if overlap > 0.0 {
        let total = inv;
        bodies[i].position -= c.normal * (overlap * (1.0 / ma) / total);
        bodies[j].position += c.normal * (overlap * (1.0 / mb) / total);
    }
}

/// Detect and resolve all overlaps according to `mode`. Returns the events.
///
/// Each event's energy and angular-momentum change is worked out from the
/// bodies it touched (their kinetic energies, orbital angular momenta and
/// potential terms with every other body; O(N), see `share`) and equals the
/// change of the system totals to round-off, so callers can separate the
/// changes the collision model makes from integration error.
pub fn resolve(system: &mut NBodySystem, mode: CollisionMode) -> Vec<CollisionEvent> {
    if mode == CollisionMode::None {
        return Vec::new();
    }
    resolve_pairs(system, mode, &detect_overlaps(system.bodies()))
}

/// [`resolve`] for a caller that has already found the overlapping `pairs`
/// (as [`detect_overlaps`] lists them, for the system as it stands), so the
/// scan is not repeated. After a merge, or a pass that bounced something,
/// the overlaps are detected afresh until no approaching pair remains. A
/// pair of the list that an earlier bounce of the same pass has pushed
/// clear of each other is passed over: it is not in contact, and the next
/// step's scan finds it again if it still closes.
pub fn resolve_pairs(system: &mut NBodySystem, mode: CollisionMode, pairs: &[(usize, usize)]) -> Vec<CollisionEvent> {
    let mut events = Vec::new();
    if mode == CollisionMode::None {
        return events;
    }
    let mut fresh;
    let mut pairs = pairs;
    // Repeat until no approaching overlaps remain (a merge can create new overlaps).
    for _pass in 0..16 {
        let mut acted = false;
        for &(i, j) in pairs {
            if i >= system.len() || j >= system.len() {
                break; // indices invalidated by a merge; re-detect
            }
            let (a, b) = (&system.bodies()[i], &system.bodies()[j]);
            // A body in two overlaps at once is moved by the first bounce,
            // and may no longer touch the body of the second: resolving
            // that pair would bounce (or, below the escape speed, merge)
            // two bodies with a gap between them.
            let sum = a.radius() + b.radius();
            if a.position.distance_sq(b.position) >= sum * sum {
                continue;
            }
            let c = contact(a, b, system.g);
            let merge_it = match mode {
                CollisionMode::Merge => true,
                CollisionMode::Bounce => false,
                CollisionMode::Physical => physical_merges(a, b, &c),
                CollisionMode::None => unreachable!(),
            };
            if !merge_it && !c.approaching {
                continue; // overlapping but already separating
            }
            let (a_id, a_name, b_id, b_name) = (a.id(), a.name.clone(), b.id(), b.name.clone());
            let (e_before, l_before) = share(system, &[i, j]);
            let (outcome, (e_after, l_after)) = if merge_it {
                let (survivor, removed, at) = merge(system, i, j);
                // The survivor moved to the pair's centre of mass, so its
                // potential with every other body changed too.
                (CollisionOutcome::Merged { survivor, removed }, share(system, &[at]))
            } else {
                let restitution = (system.bodies()[i].restitution() * system.bodies()[j].restitution()).sqrt();
                bounce(system, i, j, &c, restitution);
                (CollisionOutcome::Bounced { restitution }, share(system, &[i, j]))
            };
            events.push(CollisionEvent {
                time: system.time,
                a: a_id,
                a_name,
                b: b_id,
                b_name,
                impact_speed: c.impact_speed,
                escape_speed: c.escape_speed,
                impact_angle: c.impact_angle,
                energy_change: e_after - e_before,
                angular_momentum_change: l_after - l_before,
                outcome,
                count: 1,
                last_time: system.time,
            });
            acted = true;
            if merge_it {
                break; // indices changed; re-detect from scratch
            }
        }
        if !acted {
            break;
        }
        fresh = detect_overlaps(system.bodies());
        pairs = &fresh;
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Material;
    use approx::assert_relative_eq;

    fn pair(mode_speed: f64) -> NBodySystem {
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("A", Material::Rock, 2.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        let r = s.bodies()[0].radius();
        s.add(Body::uniform("B", Material::Ice, 1.0, Vec3::new(1.5 * r, 0.0, 0.0), Vec3::new(-mode_speed, 0.1, 0.0)).unwrap());
        s
    }

    #[test]
    fn merge_conserves_mass_and_momentum() {
        let mut s = pair(1.0);
        let p0 = s.momentum();
        let m0 = s.total_mass();
        let (a, b) = (&s.bodies()[0], &s.bodies()[1]);
        let d = a.position.distance(b.position);
        let (r_rel, v_rel) = (b.position - a.position, b.velocity - a.velocity);
        let mu_red = a.mass() * b.mass() / (a.mass() + b.mass());
        // Lost relative kinetic energy, plus the pair's potential term that
        // becomes internal binding energy of the remnant.
        let expected_de = -0.5 * mu_red * (b.velocity - a.velocity).norm_sq() + s.g * a.mass() * b.mass() / d;
        let ev = resolve(&mut s, CollisionMode::Merge);
        assert_eq!(ev.len(), 1);
        assert_eq!(s.len(), 1);
        assert_relative_eq!(s.total_mass(), m0, max_relative = 1e-12);
        assert!((s.momentum() - p0).norm() < 1e-12);
        assert_eq!(s.bodies()[0].name, "A");
        assert_eq!(s.bodies()[0].structure().layers().len(), 2);
        assert_relative_eq!(ev[0].energy_change, expected_de, max_relative = 1e-9);
        // The relative orbital angular momentum μ r × v goes into the remnant's (unmodelled) spin.
        let expected_dl = -(r_rel.cross(v_rel) * mu_red);
        assert!(expected_dl.norm() > 0.0);
        assert!((ev[0].angular_momentum_change - expected_dl).norm() < 1e-9 * expected_dl.norm());
    }

    #[test]
    fn bounce_conserves_momentum_and_dissipates_by_restitution() {
        let mut s = pair(1.0);
        let p0 = s.momentum();
        let vn0 = (s.bodies()[1].velocity - s.bodies()[0].velocity).x;
        let ev = resolve(&mut s, CollisionMode::Bounce);
        assert_eq!(ev.len(), 1);
        assert_eq!(s.len(), 2);
        assert!((s.momentum() - p0).norm() < 1e-12);
        let vn1 = (s.bodies()[1].velocity - s.bodies()[0].velocity).x;
        let e = (Material::Rock.restitution() * Material::Ice.restitution()).sqrt();
        assert_relative_eq!(vn1, -e * vn0, max_relative = 1e-12);
        // Separated after the positional correction.
        let d = s.bodies()[0].position.distance(s.bodies()[1].position);
        assert!(d >= s.bodies()[0].radius() + s.bodies()[1].radius() - 1e-9);
        // Separating bodies are left alone on a second pass.
        assert!(resolve(&mut s, CollisionMode::Bounce).is_empty());
    }

    /// After a bounce the pair must be clear of each other, not touching to
    /// within rounding: found overlapping again in the same `resolve` call it
    /// would be merged at once in Physical mode (it is now slower than
    /// escape), so a hit-and-run would re-impact or merge on the spot
    /// depending on an ulp. Random overlapped grazing states, each resolved
    /// once: exactly one bounce, two bodies left, no overlap afterwards. The
    /// second round puts the pair 10⁴ units from the origin, two hundred
    /// thousand contact separations away, where the positions carry a
    /// rounding of about 10⁻¹² (a few parts in 10¹⁶ of 10⁴) and a clearance
    /// of 10⁻¹² `D` ≈ 5 × 10⁻¹⁴ let half the bounces be re-detected.
    #[test]
    fn a_bounce_leaves_the_pair_clear_of_each_other() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        for offset in [0.0_f64, 1e4] {
            for _ in 0..200 {
                let mut s = NBodySystem::new(1.0);
                let ma = rng.gen_range(0.5..5.0);
                let mb = rng.gen_range(0.1..ma);
                let centre = Vec3::new(offset + rng.gen_range(-3.0..3.0), offset + rng.gen_range(-3.0..3.0), offset);
                s.add(Body::uniform("A", Material::Iron, ma, centre, Vec3::ZERO).unwrap());
                let ra = s.bodies()[0].radius();
                let rb = Body::uniform("B", Material::Rock, mb, Vec3::ZERO, Vec3::ZERO).unwrap().radius();
                let big_d = ra + rb;
                let v_esc = (2.0 * (ma + mb) / big_d).sqrt();
                // Overlapped by up to a quarter of D, coming in fast at a grazing angle.
                let d = big_d * rng.gen_range(0.75..1.0);
                let dir = Vec3::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0)).normalized();
                let tangent = dir.any_orthonormal();
                let speed = v_esc * rng.gen_range(1.5..4.0);
                let angle: f64 = rng.gen_range(1.2..1.5);
                let v = -dir * (speed * angle.cos()) + tangent * (speed * angle.sin());
                s.add(Body::uniform("B", Material::Rock, mb, centre + dir * d, v).unwrap());
                let ev = resolve(&mut s, CollisionMode::Physical);
                assert_eq!(ev.len(), 1, "offset {offset}: {ev:?}");
                assert!(matches!(ev[0].outcome, CollisionOutcome::Bounced { .. }), "{:?}", ev[0]);
                assert_eq!(s.len(), 2);
                assert!(detect_overlaps(s.bodies()).is_empty(), "offset {offset}: still overlapping after the bounce");
                // Clear, but only by the clearance: a part in 10¹² of the
                // larger of D and the distance from the origin.
                let gap = s.bodies()[0].position.distance(s.bodies()[1].position) - big_d;
                assert!(gap >= 0.0 && gap < 1e-9 * big_d.max(offset), "offset {offset}: gap {gap}");
            }
        }
    }

    #[test]
    fn physical_mode_merges_slow_and_bounces_fast_grazing() {
        let mut slow = pair(1e-6);
        let ev = resolve(&mut slow, CollisionMode::Physical);
        assert!(matches!(ev[0].outcome, CollisionOutcome::Merged { .. }));

        // Fast and grazing: approach mostly tangential.
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("A", Material::Iron, 2.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        let r = s.bodies()[0].radius();
        let rb = Body::uniform("B", Material::Iron, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap().radius();
        let sum = r + rb;
        s.add(Body::uniform("B", Material::Iron, 1.0, Vec3::new(0.0, 0.999 * sum, 0.0), Vec3::new(-100.0, -0.1, 0.0)).unwrap());
        let ev = resolve(&mut s, CollisionMode::Physical);
        assert_eq!(ev.len(), 1);
        assert!(matches!(ev[0].outcome, CollisionOutcome::Bounced { .. }), "{:?}", ev[0]);
        assert!(ev[0].impact_angle > 1.4);
    }

    /// Relative velocity of B, placed at `(d, 0, 0)` from A with the pair
    /// overlapping (`d < D`), that `contact()` backs out to the contact speed
    /// `v_c` and a contact angle with `sin θ_c = sin_theta`: the inverse of
    /// the energy and angular-momentum relations, so that a pair can be put
    /// exactly on a regime boundary.
    fn overlapped_velocity(g: f64, m: f64, d: f64, big_d: f64, v_c: f64, sin_theta: f64) -> Vec3 {
        let v_sq = v_c * v_c + 2.0 * g * m * (1.0 / d - 1.0 / big_d);
        let v_t = big_d * v_c * sin_theta / d; // h = D v_c sin θ_c = d v_t
        Vec3::new(-(v_sq - v_t * v_t).sqrt(), v_t, 0.0)
    }

    /// The third branch of the Physical regime map: faster than escape but
    /// not grazing merges (no disruption is modelled), and the decision flips
    /// at `sin θ = R_target / (R_target + R_projectile)`.
    #[test]
    fn physical_mode_merges_fast_non_grazing_hits_and_flips_at_b_crit() {
        let a = Body::uniform("A", Material::Iron, 2.0, Vec3::ZERO, Vec3::ZERO).unwrap();
        let rb = Body::uniform("B", Material::Iron, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap().radius();
        let big_d = a.radius() + rb;
        let d = 0.99 * big_d;
        let b_crit = a.radius() / big_d; // A is the larger body
        let v_esc = (2.0 * 3.0 / big_d).sqrt();
        let run = |v_rel: Vec3| {
            let mut s = NBodySystem::new(1.0);
            s.add(a.clone());
            s.add(Body::uniform("B", Material::Iron, 1.0, Vec3::new(d, 0.0, 0.0), v_rel).unwrap());
            let mut ev = resolve(&mut s, CollisionMode::Physical);
            assert_eq!(ev.len(), 1);
            ev.remove(0)
        };
        // Head-on at twenty escape speeds.
        let ev = run(Vec3::new(-20.0 * v_esc, 0.0, 0.0));
        assert!(matches!(ev.outcome, CollisionOutcome::Merged { .. }), "{ev:?}");
        assert!(ev.impact_speed > ev.escape_speed);
        assert!(ev.impact_angle < 0.05);
        // Either side of the grazing boundary at the same speed, the state
        // built so that the backed-out contact angle is exactly b_crit ± 1e-3.
        for (delta, merges) in [(-1e-3, true), (1e-3, false)] {
            let ev = run(overlapped_velocity(1.0, 3.0, d, big_d, 20.0 * v_esc, b_crit + delta));
            assert_relative_eq!(ev.impact_angle.sin(), b_crit + delta, max_relative = 1e-9);
            assert_relative_eq!(ev.impact_speed, 20.0 * v_esc, max_relative = 1e-9);
            assert_eq!(matches!(ev.outcome, CollisionOutcome::Merged { .. }), merges, "{ev:?}");
        }
    }

    /// Overlaps are found after the step, with the centres already inside
    /// the contact separation D. The reported speed and angle must be those
    /// at contact, backed out through the pair's conserved energy and
    /// angular momentum, not the present (faster, more tangential) ones.
    #[test]
    fn contact_quantities_are_backed_out_to_the_contact_separation() {
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("A", Material::Iron, 2.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        let rb = Body::uniform("B", Material::Iron, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap().radius();
        let big_d = s.bodies()[0].radius() + rb;
        let d = 0.8 * big_d;
        let r = Vec3::new(d, 0.0, 0.0);
        let v = Vec3::new(-30.0, 40.0, 0.0); // present relative velocity: 50 at 53° from the normal
        s.add(Body::uniform("B", Material::Iron, 1.0, r, v).unwrap());
        let ev = resolve(&mut s, CollisionMode::Bounce);
        assert_eq!(ev.len(), 1);
        let h = r.cross(v).norm(); // = d · |v| · sin θ_now, conserved along the approach
        let v_c = (v.norm_sq() - 2.0 * 3.0 * (1.0 / d - 1.0 / big_d)).sqrt();
        assert_relative_eq!(ev[0].impact_speed, v_c, max_relative = 1e-12);
        assert_relative_eq!(ev[0].impact_angle, (h / (big_d * v_c)).asin(), max_relative = 1e-12);
        // Slower and less grazing than the overlapped state suggests.
        assert!(ev[0].impact_speed < v.norm());
        assert!(ev[0].impact_angle < (0.8f64).asin());
        // A pair exactly at contact reads its present state.
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("A", Material::Iron, 2.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        s.add(Body::uniform("B", Material::Iron, 1.0, Vec3::new(big_d * (1.0 - 1e-15), 0.0, 0.0), v).unwrap());
        let ev = resolve(&mut s, CollisionMode::Bounce);
        assert_relative_eq!(ev[0].impact_speed, 50.0, max_relative = 1e-9);
        assert_relative_eq!(ev[0].impact_angle, (0.8f64).asin(), max_relative = 1e-9);
    }

    /// Only pairs that are closing count, the gap is measured between the
    /// surfaces, and the clamp asks for no finer resolution than a quarter of
    /// the contact separation.
    #[test]
    fn time_to_contact_counts_closing_pairs_only() {
        let radius = vec![1.0, 1.0, 1.0];
        let pos = vec![Vec3::ZERO, Vec3::new(10.0, 0.0, 0.0), Vec3::new(0.0, 10.0, 0.0)];
        // Body 1 closes on body 0 at speed 2 across a gap of 8; body 2 recedes.
        let vel = vec![Vec3::ZERO, Vec3::new(-2.0, 0.0, 0.0), Vec3::new(0.0, 5.0, 0.0)];
        assert_relative_eq!(time_to_contact(&pos, &vel, &radius), 4.0, max_relative = 1e-12);
        // Nothing closing: no limit.
        let vel = vec![Vec3::ZERO, Vec3::new(2.0, 0.0, 0.0), Vec3::new(0.0, 5.0, 0.0)];
        assert_eq!(time_to_contact(&pos, &vel, &radius), f64::INFINITY);
        // Touching and still closing: a quarter of the contact separation at the closing speed.
        let pos = vec![Vec3::ZERO, Vec3::new(2.0, 0.0, 0.0)];
        let vel = vec![Vec3::ZERO, Vec3::new(-4.0, 0.0, 0.0)];
        assert_relative_eq!(time_to_contact(&pos, &vel, &radius[..2]), CONTACT_RESOLUTION * 2.0 / 4.0, max_relative = 1e-12);
    }

    /// The sort-and-sweep scans must give exactly what the all-pairs
    /// functions give: the same overlap list, and the same time to contact
    /// whenever it is within the horizon. A cloud dense enough that dozens
    /// of pairs overlap, scanned again after every body has moved so that
    /// the kept order is re-sorted rather than built afresh.
    #[test]
    fn pair_scanner_reproduces_the_all_pairs_scans() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let mut scanner = PairScanner::new();
        let mut s = NBodySystem::new(1.0);
        for k in 0..300 {
            let p = Vec3::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0));
            let v = Vec3::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0));
            s.add(Body::uniform(format!("b{k}"), Material::Rock, rng.gen_range(0.1..10.0), p, v).unwrap());
        }
        let (mut pos, mut vel, mut mass) = (Vec::new(), Vec::new(), Vec::new());
        let radius: Vec<f64> = s.bodies().iter().map(|b| b.radius()).collect();
        let mut overlapping = 0;
        for round in 0..4 {
            s.fill_state(&mut pos, &mut vel, &mut mass);
            let expected = detect_overlaps(s.bodies());
            overlapping += expected.len();
            assert_eq!(scanner.overlaps(&pos, &radius), &expected[..], "round {round}");
            let full = time_to_contact(&pos, &vel, &radius);
            assert!(full.is_finite());
            for horizon in [0.5 * full, full, 2.0 * full, f64::INFINITY] {
                let t = scanner.time_to_contact(&pos, &vel, &radius, horizon);
                if full < horizon {
                    assert_eq!(t, full, "round {round}, horizon {horizon}");
                } else {
                    assert!(t >= horizon, "round {round}, horizon {horizon}: {t}");
                }
            }
            for b in s.bodies_mut() {
                b.position += b.velocity * 0.05;
            }
        }
        assert!(overlapping > 40, "only {overlapping} overlaps found over the rounds");
        // Nothing moving: no pair is closing.
        let still = vec![Vec3::ZERO; pos.len()];
        assert_eq!(scanner.time_to_contact(&pos, &still, &radius, 1.0), f64::INFINITY);
    }

    /// An event's ΔE and ΔL are found from the bodies it touched, in O(N),
    /// and must equal the change of the system totals for a bounce and for
    /// a merger alike, with softening on and bystanders near enough to feel
    /// the pair move (the merger's survivor shifts to the centre of mass).
    #[test]
    fn event_bookkeeping_matches_the_system_totals() {
        for mode in [CollisionMode::Bounce, CollisionMode::Merge] {
            let mut s = NBodySystem::new(1.0);
            s.softening = 0.05;
            s.add(Body::uniform("A", Material::Rock, 2.0, Vec3::ZERO, Vec3::new(0.0, 0.2, 0.0)).unwrap());
            let r = s.bodies()[0].radius();
            s.add(Body::uniform("B", Material::Ice, 1.0, Vec3::new(1.5 * r, 0.0, 0.0), Vec3::new(-1.0, 0.1, 0.0)).unwrap());
            s.add(Body::uniform("C", Material::Iron, 0.7, Vec3::new(3.0 * r, 2.0 * r, 0.0), Vec3::new(0.3, 0.0, 0.1)).unwrap());
            s.add(Body::uniform("D", Material::Rock, 1.5, Vec3::new(-1.0, 0.5, 0.2), Vec3::new(0.0, -0.4, 0.0)).unwrap());
            s.add(Body::uniform("E", Material::Ice, 0.3, Vec3::new(0.4, -1.2, 0.8), Vec3::new(0.2, 0.2, -0.3)).unwrap());
            assert_eq!(detect_overlaps(s.bodies()), [(0, 1)]);
            let (e0, l0) = (s.total_energy(), s.angular_momentum());
            let ev = resolve(&mut s, mode);
            assert_eq!(ev.len(), 1, "{mode}: {ev:?}");
            assert_eq!(ev[0].count, 1);
            assert_eq!(ev[0].last_time, ev[0].time);
            let (e1, l1) = (s.total_energy(), s.angular_momentum());
            assert!(ev[0].energy_change.abs() > 1e-3, "{mode}: {}", ev[0].energy_change);
            assert_relative_eq!(ev[0].energy_change, e1 - e0, max_relative = 1e-9);
            let dl = l1 - l0;
            assert!(
                (ev[0].angular_momentum_change - dl).norm() <= 1e-12 * l0.norm().max(l1.norm()),
                "{mode}: {:?} vs {dl:?}",
                ev[0].angular_momentum_change
            );
        }
    }

    /// A body overlapping two others at once is moved by its first bounce,
    /// and may be pushed clear of the second before that pair's turn in the
    /// same pass: A sits in B's way and brushes D, and B's bounce shoves A
    /// a quarter of a radius off D, leaving a gap of 0.055 radii between
    /// them. D, still closing, was then bounced through that gap, an
    /// impulse with nothing in contact, and in Physical mode judged, at a
    /// speed and angle backed out of a contact that had not happened, to
    /// bounce or merge across it. The pair is passed over now: one event in
    /// the pass, D untouched and three bodies left, and the simulation
    /// finds the two when they do touch, about a tenth of a radius-crossing
    /// time on.
    #[test]
    fn a_pair_an_earlier_bounce_has_separated_is_not_resolved() {
        let r = Body::uniform("A", Material::Rubber, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap().radius();
        let v = 1.0;
        // D overlaps A by 0.035 radii but not B (|BD| = 2.08 radii), and
        // A's recoil from B (a quarter of a radius along -x) takes it clear.
        let system = |v_b: Vec3| {
            let mut s = NBodySystem::new(1e-12);
            s.add(Body::uniform("A", Material::Rubber, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
            s.add(Body::uniform("B", Material::Rubber, 1.0, Vec3::new(1.5 * r, 0.0, 0.0), v_b * v).unwrap());
            s.add(Body::uniform("D", Material::Rubber, 1.0, Vec3::new(0.6 * r, 3.5f64.sqrt() * r, 0.0), Vec3::new(0.0, -v, 0.0)).unwrap());
            s
        };
        let gap = |s: &NBodySystem, i: usize, j: usize| s.bodies()[i].position.distance(s.bodies()[j].position) - 2.0 * r;
        // Bounce mode, B head on; Physical mode, B fast (G is negligible)
        // and grazing (sin θ = 0.72 at contact), so it bounces too.
        for (mode, v_b) in [(CollisionMode::Bounce, Vec3::new(-1.0, 0.0, 0.0)), (CollisionMode::Physical, Vec3::new(-0.3, 1.0, 0.0))] {
            let mut s = system(v_b);
            assert_eq!(detect_overlaps(s.bodies()), [(0, 1), (0, 2)], "{mode}");
            let v_d = s.bodies()[2].velocity;
            let ev = resolve(&mut s, mode);
            assert_eq!(ev.len(), 1, "{mode}: {ev:?}");
            assert_eq!((ev[0].a_name.as_str(), ev[0].b_name.as_str()), ("A", "B"), "{mode}");
            assert!(matches!(ev[0].outcome, CollisionOutcome::Bounced { .. }), "{mode}: {:?}", ev[0]);
            assert!(gap(&s, 0, 2) > 0.05 * r, "{mode}: A was pushed clear of D, gap {} radii", gap(&s, 0, 2) / r);
            assert_eq!(s.bodies()[2].velocity, v_d, "{mode}: D was not bounced through the gap");
            assert_eq!(s.len(), 3, "{mode}: D was not merged across the gap");
            // D still closes on A: left to the simulation, the two are
            // found in contact when they touch, 0.07 to 0.12 r/v later.
            let a = &s.bodies()[0];
            let d = &s.bodies()[2];
            assert!((d.position - a.position).dot(d.velocity - a.velocity) < 0.0, "{mode}: D is closing on A");
            let cfg = crate::simulation::SimulationConfig {
                integrator: crate::integrator::IntegratorKind::Leapfrog,
                timestep: crate::simulation::TimestepPolicy::fixed(1e-3 * r / v),
                force: crate::force::ForceMethod::Direct,
                collisions: mode,
            };
            let mut sim = crate::simulation::Simulation::new(s, cfg);
            sim.advance(0.3 * r / v);
            let first =
                sim.collisions.iter().find(|e| e.a_name == "D" || e.b_name == "D").unwrap_or_else(|| panic!("{mode}: D hit nothing"));
            assert_eq!((first.a_name.as_str(), first.b_name.as_str()), ("A", "D"), "{mode}: {first:?}");
            assert!(first.time > 0.05 * r / v && first.time < 0.15 * r / v, "{mode}: at t = {} r/v", first.time * v / r);
        }
    }

    #[test]
    fn none_mode_ignores_overlaps() {
        let mut s = pair(1.0);
        assert!(resolve(&mut s, CollisionMode::None).is_empty());
        assert_eq!(s.len(), 2);
    }
}
