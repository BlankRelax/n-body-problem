//! Gravitational acceleration kernels.
//!
//! Two evaluators share one physical model, the Plummer-softened pair force
//!
//! ```text
//! a_i = −G Σ_j m_j (r_i − r_j) / (|r_i − r_j|² + ε²)^{3/2}
//! ```
//!
//! * [`direct`] sums every pair exactly: O(N²), the right choice below a
//!   thousand or so bodies and the reference the tree is tested against.
//! * [`barnes_hut`] groups distant bodies into multipole (monopole) nodes of
//!   an octree: O(N log N) with a controllable error set by the opening angle;
//!   with the crate's `parallel` feature (which the CLI enables and the web
//!   build never does) its traversal of a large system uses every core.
//!
//! Softening removes the singularity of the point-mass potential; with ε = 0
//! the kernel is exact Newtonian gravity. Collisions between finite-size
//! bodies are handled separately (see [`crate::collision`]), so ε can stay
//! zero for planetary systems and is mainly useful for collisionless clusters.

pub mod barnes_hut;
pub mod direct;

use crate::vector::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ForceMethod {
    #[default]
    Direct,
    /// Octree with multipole-acceptance criterion `s/d < θ`.
    BarnesHut { theta: f64 },
}

impl ForceMethod {
    pub fn name(&self) -> &'static str {
        match self {
            ForceMethod::Direct => "direct",
            ForceMethod::BarnesHut { .. } => "barnes_hut",
        }
    }

    /// Check that the method can be evaluated as meant: a Barnes–Hut
    /// opening angle must be a non-negative finite number. The acceptance
    /// test squares θ, so a negative angle acted as its absolute value
    /// (while every report and saved file carried the sign), NaN opened
    /// every node (direct summation at the tree's cost) and infinity
    /// accepted every node the body itself does not lie in, each without a
    /// word. Zero is allowed: it reproduces direct summation exactly.
    pub fn validate(&self) -> Result<(), String> {
        match *self {
            ForceMethod::BarnesHut { theta } if !(theta >= 0.0 && theta.is_finite()) => {
                Err(format!("Barnes-Hut opening angle theta must be a non-negative finite number, got {theta}"))
            }
            ForceMethod::Direct | ForceMethod::BarnesHut { .. } => Ok(()),
        }
    }

    /// Fill `out` with the acceleration of every body.
    pub fn accelerations(&self, pos: &[Vec3], mass: &[f64], g: f64, softening: f64, out: &mut Vec<Vec3>) {
        match *self {
            ForceMethod::Direct => direct::accelerations(pos, mass, g, softening, out),
            ForceMethod::BarnesHut { theta } => barnes_hut::accelerations(pos, mass, g, softening, theta, out),
        }
    }

    /// [`accelerations`](Self::accelerations) for a caller that evaluates
    /// repeatedly: the tree is rebuilt in the workspace's arena, so nothing
    /// is allocated once it has grown to size, and when the workspace asks
    /// for them the direct kernel returns the pair statistics it gathers in
    /// passing (the tree does not visit every pair and returns `None`).
    pub fn evaluate(
        &self,
        workspace: &mut ForceWorkspace,
        pos: &[Vec3],
        mass: &[f64],
        g: f64,
        softening: f64,
        out: &mut Vec<Vec3>,
    ) -> Option<PairStats> {
        match *self {
            ForceMethod::Direct if workspace.pair_stats => Some(direct::accelerations_with_stats(pos, mass, g, softening, out)),
            ForceMethod::Direct => {
                direct::accelerations(pos, mass, g, softening, out);
                None
            }
            ForceMethod::BarnesHut { theta } => {
                barnes_hut::accelerations_with(&mut workspace.tree, pos, mass, g, softening, theta, out);
                None
            }
        }
    }
}

/// What a caller that evaluates the force repeatedly keeps between
/// evaluations ([`ForceMethod::evaluate`]): the tree's arena and traversal
/// stack, and whether the direct kernel should gather [`PairStats`] for the
/// adaptive time-step policy (about a tenth of the kernel's time, so it is
/// only asked for when a policy will read them).
#[derive(Debug, Clone, Default)]
pub struct ForceWorkspace {
    /// Gather pair statistics in the direct kernel.
    pub pair_stats: bool,
    tree: barnes_hut::Scratch,
}

impl ForceWorkspace {
    pub fn new() -> ForceWorkspace {
        ForceWorkspace::default()
    }
}

/// Pair statistics the direct kernel gathers while it sums the forces, so
/// that the adaptive time-step policy need not walk the pairs again.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PairStats {
    /// `max_{i<j} (m_i + m_j) / (r_ij² + ε²)^{3/2}`, which is `1 / (G t_dyn²)`
    /// of the tightest pair; zero when there is no pair.
    pub max_inv_t2: f64,
}

impl PairStats {
    /// The shortest two-body dynamical time, as [`min_dynamical_time`]
    /// computes it from the positions (infinite when there is no pair).
    pub fn min_dynamical_time(&self, g: f64) -> f64 {
        1.0 / (g * self.max_inv_t2).sqrt()
    }
}

/// Plummer-softened potential energy `−G Σ_{i<j} m_i m_j / sqrt(r² + ε²)`,
/// the exact conjugate of the softened force so that `K + U` is conserved.
pub fn potential_energy(pos: &[Vec3], mass: &[f64], g: f64, softening: f64) -> f64 {
    let n = pos.len();
    let eps2 = softening * softening;
    let mut u = 0.0;
    for i in 0..n {
        for j in (i + 1)..n {
            let r2 = pos[i].distance_sq(pos[j]) + eps2;
            if r2 > 0.0 {
                u -= g * mass[i] * mass[j] / r2.sqrt();
            }
        }
    }
    u
}

/// Shortest two-body dynamical time over all pairs,
/// `min_{i<j} sqrt((r_ij² + ε²)^{3/2} / (G (m_i + m_j)))`, i.e. `1/ω` of the
/// tightest local Kepler problem. Used by the adaptive time-step policy
/// when the force kernel has not already gathered it (see [`PairStats`]).
///
/// The pair loop minimises `t⁴ = r⁶ / m²` and takes the roots once at the
/// end, so it costs one divide and no square root per pair.
pub fn min_dynamical_time(pos: &[Vec3], mass: &[f64], g: f64, softening: f64) -> f64 {
    let n = pos.len();
    let eps2 = softening * softening;
    let mut best4 = f64::INFINITY;
    for i in 0..n {
        for j in (i + 1)..n {
            let r2 = pos[i].distance_sq(pos[j]) + eps2;
            let msum = mass[i] + mass[j];
            if r2 > 0.0 && msum > 0.0 {
                let t4 = r2 * r2 * r2 / (msum * msum);
                if t4 < best4 {
                    best4 = t4;
                }
            }
        }
    }
    best4.sqrt().sqrt() / g.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The force must be minus the gradient of the potential; check by central
    /// finite differences on a random 5-body configuration with softening.
    #[test]
    fn force_is_gradient_of_potential() {
        let pos = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.2, -0.3),
            Vec3::new(-0.7, 1.1, 0.4),
            Vec3::new(0.3, -0.9, 1.2),
            Vec3::new(-1.3, -0.4, -0.8),
        ];
        let mass = vec![3.0, 1.0, 0.5, 2.0, 0.7];
        let (g, eps) = (1.3, 0.1);
        let mut acc = Vec::new();
        direct::accelerations(&pos, &mass, g, eps, &mut acc);
        let h = 1e-6;
        for i in 0..pos.len() {
            for k in 0..3 {
                let mut p = pos.clone();
                p[i][k] += h;
                let up = potential_energy(&p, &mass, g, eps);
                p[i][k] -= 2.0 * h;
                let um = potential_energy(&p, &mass, g, eps);
                let f_fd = -(up - um) / (2.0 * h);
                let f = mass[i] * acc[i][k];
                assert!((f - f_fd).abs() < 1e-6 * f.abs().max(1.0), "body {i} axis {k}: {f} vs {f_fd}");
            }
        }
    }

    /// An opening angle that means nothing is refused by `validate`, as a
    /// negative softening is by a scenario: the criterion squares θ, so
    /// −0.5 acted as 0.5, NaN opened every node and infinity accepted
    /// every node. Zero (exact summation) and any positive angle pass, and
    /// direct summation has no angle to check.
    #[test]
    fn an_opening_angle_that_means_nothing_is_refused() {
        for theta in [-0.5, -0.0, f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            let r = ForceMethod::BarnesHut { theta }.validate();
            if theta == 0.0 {
                assert!(r.is_ok(), "{theta}: {r:?}");
            } else {
                let e = r.unwrap_err();
                assert!(e.contains("theta") && e.contains("non-negative finite"), "{theta}: {e}");
            }
        }
        assert!(ForceMethod::BarnesHut { theta: 0.5 }.validate().is_ok());
        assert!(ForceMethod::BarnesHut { theta: 2.0 }.validate().is_ok());
        assert!(ForceMethod::Direct.validate().is_ok());
    }

    #[test]
    fn dynamical_time_of_unit_binary() {
        let pos = vec![Vec3::ZERO, Vec3::X];
        let mass = vec![0.5, 0.5];
        assert!((min_dynamical_time(&pos, &mass, 1.0, 0.0) - 1.0).abs() < 1e-12);
    }

    /// The square-root-free loop must agree with the defining formula to
    /// round-off, in SI magnitudes as well as in code units.
    #[test]
    fn dynamical_time_matches_its_definition_to_round_off() {
        use crate::units::{AU, G_SI, M_EARTH, M_SUN};
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(9);
        for (scale_r, scale_m, g, eps) in
            [(1.0, 1.0, 1.0, 0.0), (1.0, 1.0, 2.5, 0.1), (AU, M_SUN, G_SI, 0.0), (AU, M_EARTH, G_SI, 1e-3 * AU)]
        {
            let pos: Vec<Vec3> = (0..30)
                .map(|_| Vec3::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0)) * scale_r)
                .collect();
            let mass: Vec<f64> = (0..30).map(|_| rng.gen_range(0.01..1.0) * scale_m).collect();
            let mut reference = f64::INFINITY;
            for i in 0..pos.len() {
                for j in (i + 1)..pos.len() {
                    let r2 = pos[i].distance_sq(pos[j]) + eps * eps;
                    reference = reference.min((r2.powf(1.5) / (g * (mass[i] + mass[j]))).sqrt());
                }
            }
            let t = min_dynamical_time(&pos, &mass, g, eps);
            assert!((t / reference - 1.0).abs() < 1e-12, "{t} vs {reference}");
        }
        // Massless pairs do not count; no pair at all means no limit.
        assert_eq!(min_dynamical_time(&[Vec3::ZERO, Vec3::X], &[0.0, 0.0], 1.0, 0.0), f64::INFINITY);
        assert_eq!(min_dynamical_time(&[], &[], 1.0, 0.0), f64::INFINITY);
    }
}
