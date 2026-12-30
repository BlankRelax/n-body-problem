//! The simulation driver: owns a system, an integrator, a force method, a
//! time-step policy and the collision handling, and keeps the bookkeeping
//! (energy error, collision log, projectile trackers) up to date.

use crate::body::BodyId;
use crate::collision::{self, CollisionEvent, CollisionMode, CollisionOutcome};
use crate::diagnostics::{ConservationTracker, Diagnostics};
use crate::force::{self, ForceMethod};
use crate::integrator::{Integrator, IntegratorKind, State};
use crate::projectile::{Outcome, ProjectileError, ProjectileSpec, ProjectileTracker};
use crate::system::NBodySystem;
use crate::vector::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimestepPolicy {
    Fixed {
        dt: f64,
    },
    /// `dt = η · t_dyn` clamped to `[dt_min, dt_max]`, where `t_dyn` is the
    /// shortest pairwise two-body dynamical time. Breaks exact symplecticity
    /// (the step depends on the state) but keeps close encounters resolved.
    Adaptive {
        eta: f64,
        dt_min: f64,
        dt_max: f64,
    },
}

impl TimestepPolicy {
    pub fn fixed(dt: f64) -> Self {
        TimestepPolicy::Fixed { dt }
    }

    pub fn nominal_dt(&self) -> f64 {
        match *self {
            TimestepPolicy::Fixed { dt } => dt,
            TimestepPolicy::Adaptive { dt_max, .. } => dt_max,
        }
    }

    /// Check that the policy can drive a run: a positive finite fixed step,
    /// or a positive finite `η` with `0 ≤ dt_min ≤ dt_max` (`dt_max` may be
    /// infinite).
    pub fn validate(&self) -> Result<(), String> {
        let positive = |x: f64| x > 0.0 && x.is_finite();
        match *self {
            TimestepPolicy::Fixed { dt } if !positive(dt) => Err(format!("time step must be positive and finite, got {dt}")),
            TimestepPolicy::Fixed { .. } => Ok(()),
            TimestepPolicy::Adaptive { eta, .. } if !positive(eta) => Err(format!("adaptive eta must be positive and finite, got {eta}")),
            TimestepPolicy::Adaptive { dt_min, dt_max, .. } if !(dt_min == 0.0 || positive(dt_min)) || dt_max.is_nan() || dt_max <= 0.0 => {
                Err(format!("adaptive steps need 0 <= dt_min and 0 < dt_max, got dt_min = {dt_min}, dt_max = {dt_max}"))
            }
            TimestepPolicy::Adaptive { dt_min, dt_max, .. } if dt_min > dt_max => {
                Err(format!("adaptive dt_min ({dt_min}) exceeds dt_max ({dt_max})"))
            }
            TimestepPolicy::Adaptive { .. } => Ok(()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimulationConfig {
    pub integrator: IntegratorKind,
    pub timestep: TimestepPolicy,
    pub force: ForceMethod,
    pub collisions: CollisionMode,
}

impl Default for SimulationConfig {
    fn default() -> Self {
        SimulationConfig {
            integrator: IntegratorKind::Yoshida4,
            timestep: TimestepPolicy::Fixed { dt: 1.0 },
            force: ForceMethod::Direct,
            collisions: CollisionMode::Physical,
        }
    }
}

/// The shortest step that still moves a clock reading `t` forward: a few
/// units in the last place of `t`.
pub fn clock_resolution(t: f64) -> f64 {
    4.0 * f64::EPSILON * t.abs()
}

/// The time-to-contact clamp never shortens the policy's step by more than
/// this factor, so a step cannot collapse towards zero however fast and
/// small a closing pair is. An unbounded step (see
/// [`Simulation::choose_dt`]) is cut to the time to contact itself.
pub const CONTACT_STEP_FLOOR: f64 = 1e-3;

/// A step towards the end of an interval that would leave less than this
/// fraction of itself still to go is stretched to the end instead (see
/// [`Simulation::step_toward`]). What it absorbs is the rounding the clock
/// gathers step by step: a fixed-step run whose interval is a whole number
/// of steps falls short of the end by a few parts in 10¹⁰ of a step, and
/// would otherwise pay a whole step's force evaluations to cover that
/// sliver. A part in a million of a step is far above that rounding and
/// far below anything the integrator or the contact clamp could notice.
pub const SLIVER: f64 = 1e-6;

/// How far back from the end of the collision log a new bounce looks for
/// an earlier bounce of the same pair to fold into (see
/// [`Simulation::collisions`]): a few pairs can rest against each other at
/// once and take turns in the log.
const LOG_FOLD_LOOKBACK: usize = 16;

pub struct Simulation {
    pub system: NBodySystem,
    config: SimulationConfig,
    integrator: Box<dyn Integrator>,
    state: State,
    mass: Vec<f64>,
    /// Body radii alongside `mass`, for the overlap and time-to-contact scans.
    radius: Vec<f64>,
    /// Scratch for those scans (the body order sorted by `x`).
    scanner: collision::PairScanner,
    /// Pair statistics gathered by the last force evaluation of the last
    /// step, when that evaluation was at the current positions (the
    /// accelerations in `state` are then valid too); `None` otherwise.
    pair_stats: Option<force::PairStats>,
    /// The tree's arena and traversal stack, kept between evaluations.
    workspace: force::ForceWorkspace,
    /// System generation, `G` and softening that `state` (and the
    /// accelerations it caches for the next kick) was built under. `g` and
    /// `softening` are public fields, so writing them does not bump the
    /// generation; they are part of the key instead.
    synced: Option<(u64, f64, f64)>,
    pub steps: u64,
    pub force_evaluations: u64,
    pub last_dt: f64,
    /// The collision log. A pair that keeps bouncing (a resting contact in
    /// Bounce mode is pulled back into overlap by gravity every step and
    /// bounces again) is folded into one entry whose `count` grows and
    /// whose energy and angular-momentum changes are the totals, so the log
    /// stays short while the physics is untouched;
    /// [`collision_count`](Self::collision_count) counts every event.
    pub collisions: Vec<CollisionEvent>,
    /// Every collision event so far, including those folded into one log entry.
    pub collision_count: u64,
    pub trackers: Vec<ProjectileTracker>,
    pub conservation: ConservationTracker,
}

impl std::fmt::Debug for Simulation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Simulation")
            .field("bodies", &self.system.len())
            .field("time", &self.system.time)
            .field("config", &self.config)
            .field("steps", &self.steps)
            .field("force_evaluations", &self.force_evaluations)
            .field("collisions", &self.collisions.len())
            .field("collision_count", &self.collision_count)
            .field("trackers", &self.trackers.len())
            .finish()
    }
}

impl Simulation {
    pub fn new(system: NBodySystem, config: SimulationConfig) -> Simulation {
        let conservation = ConservationTracker::new(&system);
        Simulation {
            integrator: config.integrator.build(),
            last_dt: config.timestep.nominal_dt(),
            system,
            config,
            state: State::default(),
            mass: Vec::new(),
            radius: Vec::new(),
            scanner: collision::PairScanner::new(),
            pair_stats: None,
            workspace: force::ForceWorkspace::new(),
            synced: None,
            steps: 0,
            force_evaluations: 0,
            collisions: Vec::new(),
            collision_count: 0,
            trackers: Vec::new(),
            conservation,
        }
    }

    pub fn config(&self) -> &SimulationConfig {
        &self.config
    }

    /// Replace the whole configuration. A change of integrator or of force
    /// method (including θ) drops the accelerations cached for the next
    /// kick, so the next step is computed throughout under the new scheme.
    pub fn set_config(&mut self, config: SimulationConfig) {
        if config.integrator != self.config.integrator {
            self.integrator = config.integrator.build();
        }
        if config.integrator != self.config.integrator || config.force != self.config.force {
            self.state.acc_valid = false;
        }
        self.config = config;
    }

    pub fn set_integrator(&mut self, kind: IntegratorKind) {
        let mut c = self.config.clone();
        c.integrator = kind;
        self.set_config(c);
    }

    pub fn set_timestep(&mut self, policy: TimestepPolicy) {
        self.config.timestep = policy;
    }

    pub fn set_collisions(&mut self, mode: CollisionMode) {
        self.config.collisions = mode;
    }

    pub fn set_force(&mut self, force: ForceMethod) {
        let mut c = self.config.clone();
        c.force = force;
        self.set_config(c);
    }

    /// Re-baseline the conservation tracker (after manual edits, say).
    pub fn reset_baseline(&mut self) {
        self.conservation = ConservationTracker::new(&self.system);
    }

    /// Take a body out of the system, and with it any tracker that
    /// followed it as a projectile, then take the baseline afresh as after
    /// any edit. A projectile deleted by hand has no outcome left to
    /// report: its tracker, left behind, went on reporting the flight as
    /// it stood until the next step and "undetermined" from then on, with
    /// the closest approach and energy of its last step beneath, in the
    /// shell's `outcome` and the GUI's projectile panel. A merged
    /// projectile's tracker, which reports the merger, is not touched by
    /// the removal of the body that swallowed it. `None`, and nothing
    /// changed, when no body has the id.
    pub fn remove_body(&mut self, id: BodyId) -> Option<crate::body::Body> {
        let body = self.system.remove(id)?;
        self.trackers.retain(|t| t.id != id);
        self.reset_baseline();
        Some(body)
    }

    fn sync_state(&mut self) {
        let key = (self.system.generation(), self.system.g, self.system.softening);
        if self.synced != Some(key) || self.state.len() != self.system.len() {
            let (mut pos, mut vel) = (std::mem::take(&mut self.state.pos), std::mem::take(&mut self.state.vel));
            self.system.fill_state(&mut pos, &mut vel, &mut self.mass);
            self.radius.clear();
            self.radius.extend(self.system.bodies().iter().map(|b| b.radius()));
            self.state = State::new(pos, vel);
            self.pair_stats = None;
            self.synced = Some(key);
        }
    }

    /// Time step the policy selects for the current state.
    ///
    /// The adaptive policy needs the shortest pairwise dynamical time. When
    /// the last force evaluation of the previous step was at the present
    /// positions (leapfrog and Yoshida end a step that way) and used direct
    /// summation, that kernel gathered the statistic in passing
    /// ([`force::PairStats`]) and no second pass over the pairs is made;
    /// PEFRL, RK4 and the tree fall back to [`force::min_dynamical_time`].
    ///
    /// Neither policy's step is shorter than [`clock_resolution`] at the
    /// current time. During a near-singular encounter with `dt_min = 0` (the
    /// default) an adaptive `η · t_dyn` can otherwise shrink below the
    /// spacing of `f64` values around `t`, so that `t + dt == t`: the bodies
    /// would move while the clock stood still, and loops that run "until the
    /// clock reaches t_end" would burn steps without getting any closer. A
    /// fixed step smaller than that spacing (`dt 1e-20` typed for `1e-2` in
    /// the shell, a year in) did exactly that: [`run_until`](Self::run_until)
    /// added nothing to the clock, step after step, and never returned. Such
    /// a step is taken at the clock's resolution instead, the smallest step
    /// that moves the clock, so the run creeps on (and `last_dt` says by how
    /// much) rather than spinning in place for ever; a step the clock can
    /// resolve, which is every step a run could finish, is taken as given.
    ///
    /// When collisions are on, either policy's step is then shortened to the
    /// time-to-contact of the fastest-closing pair
    /// ([`collision::time_to_contact`], found by the sort-and-sweep scan of
    /// [`collision::PairScanner`]), so that no pair can pass through
    /// each other between two end-of-step overlap checks. Neither policy
    /// knows about approach speed on its own: a fixed step is whatever the
    /// scenario says, and the adaptive step `η · t_dyn` depends on
    /// separation and mass only, so at `v ≫ v_esc` both can carry a pair
    /// many contact separations per step. The clamp bites only in the last
    /// step before a contact and never shortens a finite step by more than
    /// [`CONTACT_STEP_FLOOR`].
    ///
    /// The step is infinite when nothing bounds it: an adaptive policy
    /// whose `dt_max` is infinite (the default of a scenario's
    /// `[simulation.adaptive]` and of the shell's `adaptive <eta>`), on a
    /// system where no pair has a finite dynamical time (fewer than two
    /// bodies, or `G = 0`) and no pair is closing. The motion is then free
    /// and any finite step is exact: [`run_until`](Self::run_until) takes
    /// what is left of its interval, and [`step`](Self::step) declines to
    /// move.
    pub fn choose_dt(&mut self) -> f64 {
        self.sync_state();
        let dt = match self.config.timestep {
            // A step of zero or less (which `validate` refuses) or NaN is
            // left as it is, for `step_toward` to decline.
            TimestepPolicy::Fixed { dt } if dt > 0.0 => dt.max(clock_resolution(self.system.time)),
            TimestepPolicy::Fixed { dt } => dt,
            TimestepPolicy::Adaptive { eta, dt_min, dt_max } => {
                let t = match self.pair_stats {
                    Some(stats) if self.state.acc_valid => stats.min_dynamical_time(self.system.g),
                    _ => force::min_dynamical_time(&self.state.pos, &self.mass, self.system.g, self.system.softening),
                };
                // `max`/`min` rather than `clamp`, which panics if a hand-made
                // policy has dt_min > dt_max (`validate` reports that case).
                let dt = if t.is_finite() { (eta * t).max(dt_min).min(dt_max) } else { dt_max };
                dt.max(clock_resolution(self.system.time).min(dt_max))
            }
        };
        if self.config.collisions == CollisionMode::None {
            return dt;
        }
        let contact = self.scanner.time_to_contact(&self.state.pos, &self.state.vel, &self.radius, dt);
        if contact >= dt {
            return dt;
        }
        // An unbounded step has no fraction to floor the clamp at: the
        // floor would be infinite too and let a closing pair through.
        let floor = if dt.is_finite() { CONTACT_STEP_FLOOR * dt } else { 0.0 };
        contact.max(floor).max(clock_resolution(self.system.time).min(dt))
    }

    /// Advance by one step; returns the step size used. A step the policy
    /// leaves unbounded (see [`choose_dt`](Self::choose_dt)) is not taken:
    /// nothing moves and 0 is returned.
    pub fn step(&mut self) -> f64 {
        let dt = self.choose_dt();
        if !dt.is_finite() {
            return 0.0;
        }
        self.step_with(dt);
        dt
    }

    /// Advance by exactly `dt`.
    pub fn step_with(&mut self, dt: f64) {
        self.sync_state();
        if self.system.is_empty() {
            self.system.time += dt;
            return;
        }
        let g = self.system.g;
        let eps = self.system.softening;
        let force = self.config.force;
        let mass = &self.mass;
        let mut evals = 0u64;
        // Only the adaptive policy wants the pair statistics, and only from
        // an evaluation at the positions the step ends on (each overwrites
        // the previous): PEFRL, which ends on a drift, and RK4 would gather
        // them in every evaluation only to throw them away.
        self.workspace.pair_stats = matches!(self.config.timestep, TimestepPolicy::Adaptive { .. }) && self.integrator.ends_on_evaluation();
        let workspace = &mut self.workspace;
        let mut last_stats = None;
        self.integrator.step(&mut self.state, dt, &mut |p: &[Vec3], out: &mut Vec<Vec3>| {
            last_stats = force.evaluate(workspace, p, mass, g, eps, out);
            evals += 1;
        });
        self.force_evaluations += evals;
        // Valid accelerations mean the last evaluation was at the final positions.
        self.pair_stats = if self.state.acc_valid { last_stats } else { None };
        self.system.write_state(&self.state.pos, &self.state.vel);
        self.system.time += dt;
        self.steps += 1;
        self.last_dt = dt;

        let mut new_events = Vec::new();
        if self.config.collisions != CollisionMode::None {
            // The state arrays hold the positions just written back to the bodies.
            let pairs = self.scanner.overlaps(&self.state.pos, &self.radius);
            if !pairs.is_empty() {
                new_events = collision::resolve_pairs(&mut self.system, self.config.collisions, pairs);
                for e in &new_events {
                    self.conservation.account_collision(e);
                }
            }
        }
        for t in &mut self.trackers {
            t.update(&self.system, &new_events);
        }
        for e in new_events {
            self.log_collision(e);
        }
    }

    /// Append an event to the log, folding a bounce into the entry of an
    /// earlier bounce of the same pair when that entry is among the last
    /// few and only bounces have been logged since (a merger in between
    /// means it is no longer the same resting contact).
    fn log_collision(&mut self, event: CollisionEvent) {
        self.collision_count += 1;
        if matches!(event.outcome, CollisionOutcome::Bounced { .. }) {
            let pair = (event.a.min(event.b), event.a.max(event.b));
            for prev in self.collisions.iter_mut().rev().take(LOG_FOLD_LOOKBACK) {
                if !matches!(prev.outcome, CollisionOutcome::Bounced { .. }) {
                    break;
                }
                if (prev.a.min(prev.b), prev.a.max(prev.b)) == pair {
                    prev.count += event.count;
                    prev.last_time = event.last_time;
                    prev.energy_change += event.energy_change;
                    prev.angular_momentum_change += event.angular_momentum_change;
                    return;
                }
            }
        }
        self.collisions.push(event);
    }

    /// Advance until `duration` has elapsed; returns the number of steps.
    pub fn advance(&mut self, duration: f64) -> u64 {
        let t_end = self.system.time + duration;
        self.run_until(t_end)
    }

    /// Advance until the clock reaches `t_end` (the final step is shortened
    /// so the end time is hit exactly); returns the number of steps.
    pub fn run_until(&mut self, t_end: f64) -> u64 {
        let mut n = 0;
        while self.step_toward(t_end) > 0.0 {
            n += 1;
        }
        n
    }

    /// Take one step towards `t_end` and return its length, or take none
    /// and return 0 once the clock is there. The step is the policy's
    /// ([`choose_dt`](Self::choose_dt)), or what is left of the interval
    /// when that is shorter, or when the policy's step would leave less than
    /// [`SLIVER`] of itself to go: the clock's rounding then makes the last
    /// step of an interval that is a whole number of steps fall short by a
    /// few parts in 10¹⁰, and covering that sliver would cost a step of its
    /// own (and be reported as the last step taken). An unbounded step is
    /// the rest of the interval, which free motion covers exactly.
    pub fn step_toward(&mut self, t_end: f64) -> f64 {
        let left = t_end - self.system.time;
        if left.is_nan() || left <= 0.0 {
            return 0.0;
        }
        let dt = self.choose_dt();
        if dt.is_nan() || dt <= 0.0 {
            return 0.0; // a policy `validate` refuses; do not spin in place
        }
        let dt = if left - dt <= SLIVER * dt { left } else { dt };
        self.step_with(dt);
        dt
    }

    pub fn diagnostics(&self) -> Diagnostics {
        Diagnostics::compute(&self.system)
    }

    /// Relative energy error since the baseline, net of collision losses.
    pub fn energy_error(&mut self) -> f64 {
        let d = self.diagnostics();
        self.conservation.record(&d)
    }

    // ---- projectiles --------------------------------------------------------------

    /// Add a projectile on its incoming hyperbola and start tracking it.
    pub fn inject_projectile(&mut self, spec: &ProjectileSpec) -> Result<BodyId, ProjectileError> {
        let (id, tracker) = crate::projectile::inject(&mut self.system, spec)?;
        self.trackers.push(tracker);
        self.reset_baseline();
        Ok(id)
    }

    /// Add a projectile at an explicit position and velocity (a launch from
    /// inside the system) and start tracking it.
    pub fn inject_projectile_at(
        &mut self,
        name: impl Into<String>,
        structure: crate::structure::SphericalStructure,
        position: Vec3,
        velocity: Vec3,
    ) -> Result<BodyId, ProjectileError> {
        let (id, tracker) = crate::projectile::inject_at(&mut self.system, name, structure, position, velocity)?;
        self.trackers.push(tracker);
        self.reset_baseline();
        Ok(id)
    }

    pub fn tracker(&self, id: BodyId) -> Option<&ProjectileTracker> {
        self.trackers.iter().find(|t| t.id == id)
    }

    /// Latest projectile's outcome, if any projectile has been injected.
    pub fn projectile_outcome(&self) -> Option<&Outcome> {
        self.trackers.last().map(|t| &t.outcome)
    }

    /// Run until the latest projectile reaches a terminal outcome or
    /// `max_time` of simulation time has elapsed. Returns the outcome.
    pub fn run_projectile(&mut self, max_time: f64) -> Outcome {
        let t_end = self.system.time + max_time;
        while self.trackers.last().is_some_and(|t| !t.outcome.is_terminal()) {
            if self.step_toward(t_end) <= 0.0 {
                break;
            }
        }
        self.trackers.last().map(|t| t.outcome.clone()).unwrap_or(Outcome::Undetermined)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::Body;
    use crate::material::Material;
    use crate::orbit;
    use crate::units::*;
    use approx::assert_relative_eq;
    use std::f64::consts::PI;

    fn sun_earth() -> NBodySystem {
        let mut s = NBodySystem::si();
        let sun =
            s.add(Body::uniform("Sun", Material::Plasma, M_SUN, Vec3::ZERO, Vec3::ZERO).unwrap().with_kind(crate::body::BodyKind::Star));
        let earth = s.add(Body::uniform("Earth", Material::Rock, M_EARTH, Vec3::new(AU, 0.0, 0.0), Vec3::ZERO).unwrap());
        s.set_circular_orbit(earth, sun, Vec3::Z).unwrap();
        s.move_to_barycentre();
        s
    }

    #[test]
    fn earth_returns_after_one_year_with_tiny_energy_error() {
        let s = sun_earth();
        let x0 = s.find("Earth").unwrap().position;
        let mu = G_SI * (M_SUN + M_EARTH);
        let period = orbit::kepler_period(mu, AU);
        let cfg = SimulationConfig {
            integrator: IntegratorKind::Yoshida4,
            timestep: TimestepPolicy::fixed(period / 2000.0),
            force: ForceMethod::Direct,
            collisions: CollisionMode::Physical,
        };
        let mut sim = Simulation::new(s, cfg);
        sim.advance(period);
        let x1 = sim.system.find("Earth").unwrap().position;
        assert!((x1 - x0).norm() / AU < 1e-6, "position error {}", (x1 - x0).norm() / AU);
        assert!(sim.energy_error().abs() < 1e-10);
        assert!((sim.system.time - period).abs() < 1e-6);
    }

    #[test]
    fn adaptive_steps_shrink_near_periapsis() {
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("A", Material::Rock, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        // e = 0.9 orbit, start at apoapsis.
        let (r, v) = orbit::state_from_elements(
            1.0,
            &orbit::Elements { a: 1.0, e: 0.9, inclination: 0.0, raan: 0.0, arg_periapsis: 0.0, true_anomaly: PI },
        )
        .unwrap();
        s.add(Body::uniform("B", Material::Rock, 1e-9, r, v).unwrap());
        s.softening = 0.0;
        let cfg = SimulationConfig {
            integrator: IntegratorKind::Leapfrog,
            timestep: TimestepPolicy::Adaptive { eta: 0.02, dt_min: 1e-6, dt_max: 1.0 },
            force: ForceMethod::Direct,
            collisions: CollisionMode::None,
        };
        let mut sim = Simulation::new(s, cfg);
        let dt_apo = sim.choose_dt();
        sim.advance(PI); // half a period: now at periapsis
        let dt_peri = sim.choose_dt();
        assert!(dt_peri < dt_apo / 20.0, "apo {dt_apo} peri {dt_peri}");
        assert!(sim.energy_error().abs() < 1e-3);
    }

    /// Two point masses falling straight onto each other with adaptive steps
    /// and no lower bound on dt: the step shrinks geometrically as they close
    /// in, far below the clock's resolution. Every step must still move the
    /// clock forward, or the bodies would move while the time stood still.
    #[test]
    fn adaptive_steps_always_advance_the_clock() {
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("A", Material::Rock, 0.5, Vec3::new(-0.5, 0.0, 0.0), Vec3::ZERO).unwrap());
        s.add(Body::uniform("B", Material::Rock, 0.5, Vec3::new(0.5, 0.0, 0.0), Vec3::ZERO).unwrap());
        let cfg = SimulationConfig {
            integrator: IntegratorKind::Leapfrog,
            timestep: TimestepPolicy::Adaptive { eta: 0.05, dt_min: 0.0, dt_max: 0.01 },
            force: ForceMethod::Direct,
            collisions: CollisionMode::None,
        };
        let mut sim = Simulation::new(s, cfg);
        // Free fall from rest at separation 1 under G(m1+m2) = 1 takes π/(2√2) ≈ 1.11.
        let mut steps = 0;
        while sim.system.time < 2.0 {
            let before = sim.system.time;
            let dt = sim.choose_dt().min(2.0 - before);
            sim.step_with(dt);
            assert!(sim.system.time > before, "step {steps}: dt = {dt:e} left the clock at {before}");
            steps += 1;
            assert!(steps < 100_000);
        }
        assert_eq!(sim.system.time, 2.0);
    }

    /// An adaptive policy without `dt_max` has nothing to bound its step on
    /// a lone body (no pair, so no dynamical time), and `choose_dt` says so
    /// with an infinite step. `step` must decline it rather than kick and
    /// drift by infinity, which sent the clock to infinity and the body to
    /// NaN; `run_until` covers its interval in one free-flight step, exact
    /// for a body that feels no force. With `G = 0` a closing pair must
    /// still bound the step through the contact clamp, whose floor of a
    /// thousandth of an infinite step let the pair pass through each other.
    #[test]
    fn unbounded_adaptive_steps_are_never_taken() {
        let unbounded = TimestepPolicy::Adaptive { eta: 0.01, dt_min: 0.0, dt_max: f64::INFINITY };
        assert!(unbounded.validate().is_ok());
        let (x0, v) = (Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.5, 0.0, -0.25));
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("A", Material::Rock, 1.0, x0, v).unwrap());
        for integrator in IntegratorKind::ALL {
            let cfg = SimulationConfig { integrator, timestep: unbounded, ..Default::default() };
            let mut sim = Simulation::new(s.clone(), cfg);
            assert_eq!(sim.choose_dt(), f64::INFINITY, "{integrator}");
            assert_eq!(sim.step(), 0.0, "{integrator}");
            assert_eq!((sim.system.time, sim.steps, sim.system.bodies()[0].position), (0.0, 0, x0), "{integrator}");
            assert_eq!(sim.run_until(4.0), 1, "{integrator}");
            assert_eq!(sim.system.time, 4.0, "{integrator}");
            let b = &sim.system.bodies()[0];
            assert!((b.position - (x0 + v * 4.0)).norm() < 1e-14, "{integrator}: {}", b.position);
            assert_eq!(b.velocity, v, "{integrator}");
        }

        let mut s = NBodySystem::new(0.0);
        let r = Body::uniform("A", Material::Rock, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap().radius();
        s.add(Body::uniform("A", Material::Rock, 1.0, Vec3::new(-10.0 * r, 0.0, 0.0), Vec3::X).unwrap());
        s.add(Body::uniform("B", Material::Rock, 1.0, Vec3::new(10.0 * r, 0.0, 0.0), -Vec3::X).unwrap());
        let cfg = SimulationConfig {
            integrator: IntegratorKind::Leapfrog,
            timestep: unbounded,
            force: ForceMethod::Direct,
            collisions: CollisionMode::Merge,
        };
        let mut sim = Simulation::new(s, cfg);
        // Surfaces 18 r apart, closing at 2: the clamp allows 9 r, to touching.
        assert!((sim.choose_dt() / (9.0 * r) - 1.0).abs() < 1e-12, "{}", sim.choose_dt());
        sim.advance(20.0 * r);
        assert_eq!(sim.collisions.len(), 1, "{:?}", sim.collisions);
        assert_eq!(sim.system.len(), 1);
        // The remnant is at rest and alone: unbounded again, and declined.
        assert_eq!(sim.choose_dt(), f64::INFINITY);
        assert_eq!(sim.step(), 0.0);
        assert!(sim.system.bodies()[0].position.is_finite());
    }

    /// A fixed step smaller than the clock's rounding at the time reached
    /// (`dt 1e-20` typed in the shell for `1e-2`, a year in) added nothing
    /// to the clock, step after step, and `run_until` never returned: the
    /// floor at the clock's resolution applied to adaptive steps alone. It
    /// applies to a fixed step too now, so every step moves the clock and
    /// the run ends, exactly at the end of its interval; a step the clock
    /// can resolve is taken as given, and one of zero is still declined.
    #[test]
    fn fixed_steps_below_the_clock_resolution_still_advance_the_clock() {
        let mut s = sun_earth();
        s.time = YEAR;
        let tiny = 1e-20 * YEAR;
        let cfg = SimulationConfig { timestep: TimestepPolicy::fixed(tiny), collisions: CollisionMode::None, ..Default::default() };
        let mut sim = Simulation::new(s, cfg);
        let floor = clock_resolution(YEAR);
        assert!(tiny < floor && floor < 1e-7, "{floor}");
        assert_eq!(sim.choose_dt(), floor);
        assert_eq!(sim.step(), floor);
        assert!(sim.system.time > YEAR, "the clock moved");
        assert_eq!(sim.last_dt, floor);
        let t_end = YEAR + 1e-6;
        let steps = sim.run_until(t_end);
        assert_eq!(sim.system.time, t_end);
        assert!(steps > 10 && steps < 100, "{steps} steps of the clock's resolution over a microsecond");
        // A step the clock resolves is the step given.
        sim.set_timestep(TimestepPolicy::fixed(DAY));
        assert_eq!(sim.choose_dt(), DAY);
        // A step of zero, which only a hand-made policy can hold, is not
        // lifted to the resolution: the run stops, as before.
        sim.set_timestep(TimestepPolicy::fixed(0.0));
        let t = sim.system.time;
        assert_eq!((sim.run_until(t + DAY), sim.system.time), (0, t));
    }

    /// `g` and `softening` are plain fields (the shell's `softening` command
    /// writes one directly). After a change the next step must use the new
    /// force law throughout, not kick first with accelerations cached under
    /// the old one.
    #[test]
    fn force_law_edits_invalidate_cached_accelerations() {
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("A", Material::Rock, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        s.add(Body::uniform("B", Material::Rock, 1e-3, Vec3::X, Vec3::new(0.0, 1.0, 0.0)).unwrap());
        for integrator in IntegratorKind::ALL {
            let cfg = SimulationConfig {
                integrator,
                timestep: TimestepPolicy::fixed(0.01),
                collisions: CollisionMode::None,
                ..Default::default()
            };
            let mut sim = Simulation::new(s.clone(), cfg.clone());
            sim.step();
            sim.system.softening = 0.3;
            sim.system.g = 1.5;
            // Reference: a fresh simulation of the same state under the new law.
            let mut fresh = Simulation::new(sim.system.clone(), cfg);
            sim.step();
            fresh.step();
            for (a, b) in sim.system.bodies().iter().zip(fresh.system.bodies()) {
                assert_eq!((a.position, a.velocity), (b.position, b.velocity), "{integrator}");
            }
        }
    }

    /// Switching the force method, or only θ, through `set_config` or
    /// `set_force` must drop the cached accelerations too, or a kick-first
    /// integrator's next half-kick would still use the old method.
    #[test]
    fn force_method_changes_invalidate_cached_accelerations() {
        use rand::{Rng, SeedableRng};
        // A cloud wide enough that the tree accepts nodes at θ = 1.
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let mut s = NBodySystem::new(1.0);
        for k in 0..24 {
            let p = Vec3::new(rng.gen_range(-10.0..10.0), rng.gen_range(-10.0..10.0), rng.gen_range(-10.0..10.0));
            s.add(Body::uniform(format!("b{k}"), Material::Rock, 1.0, p, Vec3::ZERO).unwrap());
        }
        s.softening = 0.1;
        let same_state = |a: &Simulation, b: &Simulation| {
            a.system.bodies().iter().zip(b.system.bodies()).all(|(x, y)| (x.position, x.velocity) == (y.position, y.velocity))
        };
        for integrator in IntegratorKind::ALL {
            let direct = SimulationConfig {
                integrator,
                timestep: TimestepPolicy::fixed(0.01),
                force: ForceMethod::Direct,
                collisions: CollisionMode::None,
            };
            let coarse = SimulationConfig { force: ForceMethod::BarnesHut { theta: 1.0 }, ..direct.clone() };
            let fine = SimulationConfig { force: ForceMethod::BarnesHut { theta: 0.3 }, ..direct.clone() };
            let mut sim = Simulation::new(s.clone(), direct.clone());
            sim.step();
            // The tree at θ = 1 really does give a different step from direct summation.
            let mut stale = Simulation::new(sim.system.clone(), direct);
            stale.step();
            // Reference: a fresh simulation of the same state under the new method.
            let mut fresh = Simulation::new(sim.system.clone(), coarse.clone());
            sim.set_config(coarse);
            sim.step();
            fresh.step();
            assert!(same_state(&sim, &fresh), "{integrator}: set_config");
            assert!(!same_state(&stale, &fresh), "{integrator}: θ = 1 is indistinguishable from direct here");
            // Only θ changes, through set_force.
            let mut fresh = Simulation::new(sim.system.clone(), fine.clone());
            sim.set_force(fine.force);
            sim.step();
            fresh.step();
            assert!(same_state(&sim, &fresh), "{integrator}: set_force");
        }
    }

    /// Leapfrog and Yoshida end a step with a force evaluation at the final
    /// positions, so the adaptive policy takes its dynamical time from the
    /// statistics that evaluation gathered instead of walking the pairs
    /// again; PEFRL and RK4 (whose last evaluation is elsewhere) and the
    /// tree (which does not visit every pair) fall back to the standalone
    /// pass. Either way the step must be the one `min_dynamical_time` gives.
    #[test]
    fn adaptive_steps_reuse_the_force_kernel_pair_statistics() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(4);
        let mut s = NBodySystem::new(1.0);
        for k in 0..12 {
            let p = Vec3::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0));
            let v = Vec3::new(rng.gen_range(-0.5..0.5), rng.gen_range(-0.5..0.5), rng.gen_range(-0.5..0.5));
            s.add(Body::uniform(format!("b{k}"), Material::Rock, rng.gen_range(0.1..1.0), p, v).unwrap());
        }
        s.softening = 0.05;
        let policy = TimestepPolicy::Adaptive { eta: 0.02, dt_min: 0.0, dt_max: 0.1 };
        for force in [ForceMethod::Direct, ForceMethod::BarnesHut { theta: 0.5 }] {
            for integrator in IntegratorKind::ALL {
                let cfg = SimulationConfig { integrator, timestep: policy, force, collisions: CollisionMode::None };
                let mut sim = Simulation::new(s.clone(), cfg);
                let fused = force == ForceMethod::Direct && matches!(integrator, IntegratorKind::Leapfrog | IntegratorKind::Yoshida4);
                for step in 0..20 {
                    sim.step();
                    assert_eq!(sim.pair_stats.is_some(), fused, "{force:?} {integrator}: step {step}");
                    // PEFRL and RK4 are not asked to gather what they would discard.
                    assert_eq!(sim.workspace.pair_stats, sim.integrator.ends_on_evaluation(), "{integrator}");
                    let t = force::min_dynamical_time(&sim.state.pos, &sim.mass, sim.system.g, sim.system.softening);
                    let expected = (0.02 * t).min(0.1);
                    let dt = sim.choose_dt();
                    assert!((dt / expected - 1.0).abs() < 1e-12, "{force:?} {integrator}: step {step}: {dt} vs {expected}");
                }
                // An edit to the bodies drops the statistics along with the cached accelerations.
                sim.system.bodies_mut()[0].velocity.x += 1.0;
                sim.choose_dt();
                assert!(sim.pair_stats.is_none());
            }
        }
    }

    #[test]
    fn timestep_policies_are_validated() {
        assert!(TimestepPolicy::fixed(0.1).validate().is_ok());
        assert!(TimestepPolicy::fixed(0.0).validate().is_err());
        assert!(TimestepPolicy::fixed(f64::NAN).validate().is_err());
        let adaptive = |eta, dt_min, dt_max| TimestepPolicy::Adaptive { eta, dt_min, dt_max };
        assert!(adaptive(0.01, 0.0, f64::INFINITY).validate().is_ok());
        assert!(adaptive(0.01, 1e-6, 1e-2).validate().is_ok());
        assert!(adaptive(0.0, 0.0, 1.0).validate().is_err());
        assert!(adaptive(0.01, -1.0, 1.0).validate().is_err());
        assert!(adaptive(0.01, 2.0, 1.0).validate().is_err());

        // An inverted policy set directly is reported by `validate` but must
        // not bring the simulation down: dt_max wins.
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("A", Material::Rock, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap());
        s.add(Body::uniform("B", Material::Rock, 1.0, Vec3::X, Vec3::ZERO).unwrap());
        let cfg = SimulationConfig { timestep: adaptive(0.01, 2.0, 1.0), collisions: CollisionMode::None, ..Default::default() };
        let mut sim = Simulation::new(s.clone(), cfg);
        assert_eq!(sim.choose_dt(), 1.0);

        // A step of zero, set directly, is not taken over and over: the run stops.
        let cfg = SimulationConfig { timestep: TimestepPolicy::fixed(0.0), collisions: CollisionMode::None, ..Default::default() };
        let mut sim = Simulation::new(s, cfg);
        assert_eq!((sim.run_until(1.0), sim.system.time), (0, 0.0));
    }

    /// `nbody run` stops at 200 sample times and the shell's `run` at 20,
    /// in most fixed-step presets a whole number of steps apart. The clock's
    /// rounding left the last step of such an interval a few parts in 10¹⁰
    /// short of its end, and covering that sliver cost a step of its own
    /// (57 of the solar-system preset's 24057 steps, three force
    /// evaluations each) and was then reported as the last step taken.
    /// Such a step is now stretched to the end; an interval that is not a
    /// whole number of steps still ends on a shortened step, exactly there.
    #[test]
    fn intervals_of_whole_steps_take_no_sliver_steps() {
        let built = crate::presets::preset("solar-system").unwrap().build().unwrap();
        let duration = built.duration.unwrap();
        let mut sim = built.into_simulation();
        let dt = sim.config().timestep.nominal_dt();
        let samples = 200;
        assert_eq!(duration / (samples as f64 * dt), 120.0, "each sample is 120 whole steps");
        for k in 1..=samples {
            sim.run_until(duration * k as f64 / samples as f64);
            assert!((sim.last_dt / dt - 1.0).abs() <= SLIVER, "sample {k}: last step {:e} of a step", sim.last_dt / dt);
        }
        assert_eq!((sim.steps, sim.system.time), (24_000, duration));
        let t = sim.system.time;
        assert_eq!(sim.run_until(t + 2.5 * dt), 3);
        assert_eq!(sim.system.time, t + 2.5 * dt);
        assert!((sim.last_dt / (0.5 * dt) - 1.0).abs() < 1e-9, "{}", sim.last_dt / dt);
    }

    /// Overlaps are only looked for at the end of a step, so a pair whose
    /// relative displacement per step is many times its size can pass
    /// straight through each other between two checks. The time-to-contact
    /// clamp in `choose_dt` must catch the contact under either stepping
    /// policy: here each step would carry the pair ten contact separations
    /// (fixed), or with η = 1 the dynamical time at a speed of 20 escape
    /// speeds (adaptive).
    #[test]
    fn fast_head_on_pairs_do_not_tunnel_through_each_other() {
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("A", Material::Rock, 1.0, Vec3::new(-2.0, 0.0, 0.0), Vec3::ZERO).unwrap());
        s.add(Body::uniform("B", Material::Rock, 1.0, Vec3::new(2.0, 0.0, 0.0), Vec3::ZERO).unwrap());
        let big_d = s.bodies()[0].radius() + s.bodies()[1].radius();
        let v_esc = (2.0 * 2.0 / big_d).sqrt();
        let v_rel = 20.0 * v_esc;
        s.bodies_mut()[0].velocity = Vec3::new(0.5 * v_rel, 0.0, 0.0);
        s.bodies_mut()[1].velocity = Vec3::new(-0.5 * v_rel, 0.0, 0.0);
        let policies = [TimestepPolicy::fixed(10.0 * big_d / v_rel), TimestepPolicy::Adaptive { eta: 1.0, dt_min: 0.0, dt_max: 1.0 }];
        for timestep in policies {
            let cfg = SimulationConfig { integrator: IntegratorKind::Leapfrog, timestep, ..Default::default() };
            let mut sim = Simulation::new(s.clone(), cfg);
            // Straight-line contact time is (4 − D)/v_rel; gravity only hastens it.
            sim.advance(2.0 * 4.0 / v_rel);
            assert_eq!(sim.collisions.len(), 1, "{timestep:?}: {:?}", sim.collisions);
            assert!(matches!(sim.collisions[0].outcome, CollisionOutcome::Merged { .. }), "{timestep:?}");
            assert_eq!(sim.system.len(), 1, "{timestep:?}");
            assert!(sim.collisions[0].time <= 4.0 / v_rel, "{timestep:?}: merged late, at t = {}", sim.collisions[0].time);
            // Head-on and far faster than escape: the contact is reported as such.
            assert!(sim.collisions[0].impact_angle < 1e-6);
            assert!(sim.collisions[0].impact_speed > 19.0 * sim.collisions[0].escape_speed);
        }
    }

    /// In Bounce mode a pair that has come to rest against each other is
    /// pulled back into overlap by gravity every step and bounces again,
    /// which used to add an event to the log each time without end. Those
    /// repeats fold into one entry per pair whose count, energy and
    /// angular-momentum changes total them, while `collision_count` still
    /// counts every event. Two resting pairs taking turns stay two entries.
    #[test]
    fn resting_contact_is_logged_as_one_entry() {
        let mut s = NBodySystem::new(1.0);
        let r = Body::uniform("A", Material::Rock, 1.0, Vec3::ZERO, Vec3::ZERO).unwrap().radius();
        for (name, x) in [("A", 0.0), ("B", 2.0 * r), ("C", 100.0), ("D", 100.0 + 2.0 * r)] {
            s.add(Body::uniform(name, Material::Rock, 1.0, Vec3::new(x, 0.0, 0.0), Vec3::ZERO).unwrap());
        }
        let cfg = SimulationConfig {
            integrator: IntegratorKind::Leapfrog,
            timestep: TimestepPolicy::fixed(1e-4),
            force: ForceMethod::Direct,
            collisions: CollisionMode::Bounce,
        };
        let mut sim = Simulation::new(s, cfg);
        for _ in 0..300 {
            sim.step();
        }
        assert!(sim.collision_count > 40, "{}", sim.collision_count);
        assert_eq!(sim.collisions.len(), 2, "{:?}", sim.collisions);
        let mut counted = 0;
        let mut energy = 0.0;
        for e in &sim.collisions {
            assert!(matches!(e.outcome, CollisionOutcome::Bounced { .. }), "{e:?}");
            assert!(e.count > 20 && e.last_time > e.time, "{e:?}");
            counted += e.count as u64;
            energy += e.energy_change;
        }
        assert_eq!(counted, sim.collision_count);
        assert_relative_eq!(energy, sim.conservation.collision_energy_change, max_relative = 1e-12);
        assert_eq!(sim.system.len(), 4);
        let pairs: Vec<_> = sim.collisions.iter().map(|e| (e.a_name.as_str(), e.b_name.as_str())).collect();
        assert_eq!(pairs, [("A", "B"), ("C", "D")]);
    }

    /// A body taken out by `remove_body` takes any tracker that followed
    /// it as a projectile, so no report speaks of a flight that is over;
    /// the baseline is taken afresh, a body no tracker follows leaves the
    /// trackers alone, and an id no body has changes nothing.
    #[test]
    fn removing_a_body_drops_the_tracker_that_followed_it() {
        let built = crate::presets::preset("projectile-capture").unwrap().build().unwrap();
        let spec = built.projectile.clone().unwrap();
        let mut sim = built.into_simulation();
        let rogue = sim.inject_projectile(&spec).unwrap();
        for _ in 0..3 {
            sim.step();
        }
        assert!(matches!(sim.projectile_outcome(), Some(Outcome::InFlight { .. })));
        let jupiter = sim.system.id_of("Jupiter").unwrap();
        assert_eq!(sim.remove_body(jupiter).map(|b| b.name), Some("Jupiter".to_string()));
        assert_eq!((sim.system.len(), sim.trackers.len()), (2, 1), "Jupiter went, the tracker stayed");
        let generation = sim.system.generation();
        assert!(sim.remove_body(BodyId(u64::MAX)).is_none());
        assert_eq!((sim.system.len(), sim.trackers.len(), sim.system.generation()), (2, 1, generation));
        let removed = sim.remove_body(rogue).unwrap();
        assert_eq!((removed.id(), removed.name.as_str()), (rogue, "Rogue"));
        assert!(sim.system.get(rogue).is_none() && sim.trackers.is_empty() && sim.projectile_outcome().is_none());
        assert_eq!(sim.energy_error(), 0.0, "the baseline is the system as it stands");
        sim.step();
        assert_eq!(sim.system.len(), 1);
    }

    #[test]
    fn collision_energy_is_booked_separately() {
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("A", Material::Rock, 1.0, Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0)).unwrap());
        s.add(Body::uniform("B", Material::Rock, 1.0, Vec3::new(1.0, 0.0, 0.0), Vec3::new(-0.5, 0.0, 0.0)).unwrap());
        let cfg = SimulationConfig {
            integrator: IntegratorKind::Pefrl,
            timestep: TimestepPolicy::Adaptive { eta: 0.005, dt_min: 1e-9, dt_max: 1e-2 },
            force: ForceMethod::Direct,
            collisions: CollisionMode::Merge,
        };
        let mut sim = Simulation::new(s, cfg);
        sim.advance(3.0);
        assert_eq!(sim.system.len(), 1);
        assert_eq!(sim.collisions.len(), 1);
        assert_relative_eq!(sim.conservation.collision_energy_change, sim.collisions[0].energy_change, max_relative = 1e-12);
        assert!(sim.conservation.collision_energy_change != 0.0);
        // Net of the booked collision change, the integration error is tiny.
        assert!(sim.energy_error().abs() < 1e-6, "numerical error {}", sim.energy_error());
    }

    /// An off-centre merger turns the pair's orbital angular momentum into
    /// spin of the remnant, which is not modelled. That change is booked like
    /// the energy change, so the reported drift stays purely numerical.
    #[test]
    fn collision_angular_momentum_is_booked_separately() {
        let mut s = NBodySystem::new(1.0);
        s.add(Body::uniform("A", Material::Rock, 1.0, Vec3::new(-1.0, -0.03, 0.0), Vec3::new(0.5, 0.0, 0.0)).unwrap());
        s.add(Body::uniform("B", Material::Rock, 1.0, Vec3::new(1.0, 0.03, 0.0), Vec3::new(-0.5, 0.0, 0.0)).unwrap());
        let l0 = s.angular_momentum();
        assert!(l0.norm() > 0.0);
        let cfg = SimulationConfig {
            integrator: IntegratorKind::Pefrl,
            timestep: TimestepPolicy::Adaptive { eta: 0.005, dt_min: 1e-9, dt_max: 1e-2 },
            force: ForceMethod::Direct,
            collisions: CollisionMode::Merge,
        };
        let mut sim = Simulation::new(s, cfg);
        sim.advance(3.0);
        assert_eq!(sim.system.len(), 1);
        // The remnant sits at rest at the centre of mass: all of L0 went into its spin.
        assert!(sim.system.angular_momentum().norm() < 1e-12 * l0.norm());
        assert!((sim.collisions[0].angular_momentum_change + l0).norm() < 1e-12 * l0.norm());
        let d = sim.diagnostics();
        let drift = sim.conservation.angular_momentum_error(&d);
        assert!(drift < 1e-12, "angular momentum drift {drift} after the merger");
    }
}
