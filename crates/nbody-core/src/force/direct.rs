//! Exact pairwise summation, O(N²).
//!
//! Each pair is visited once and Newton's third law is applied, halving the
//! work. The inner loop walks the three slices past `i` together, so there
//! is no bounds check per pair, and the coincident-point guard is a select
//! on the inverse cube rather than a branch. The same loop can gather the
//! pair statistics the adaptive time-step policy needs ([`PairStats`]) for
//! one multiply and one compare per pair, sparing it a second pass over the
//! pairs.

use super::PairStats;
use crate::vector::Vec3;

/// Softened accelerations of every body by direct summation.
pub fn accelerations(pos: &[Vec3], mass: &[f64], g: f64, softening: f64, out: &mut Vec<Vec3>) {
    kernel::<false>(pos, mass, g, softening, out);
}

/// [`accelerations`], also returning the pair statistics gathered in passing.
pub fn accelerations_with_stats(pos: &[Vec3], mass: &[f64], g: f64, softening: f64, out: &mut Vec<Vec3>) -> PairStats {
    PairStats { max_inv_t2: kernel::<true>(pos, mass, g, softening, out) }
}

/// The pair loop; with `STATS` it also returns `max_{i<j} (m_i + m_j) / (r_ij² + ε²)^{3/2}`
/// (zero when there is no pair), the quantity [`PairStats`] carries. The
/// flag is a compile-time constant, so the plain kernel pays nothing for it.
fn kernel<const STATS: bool>(pos: &[Vec3], mass: &[f64], g: f64, softening: f64, out: &mut Vec<Vec3>) -> f64 {
    let n = pos.len();
    out.clear();
    out.resize(n, Vec3::ZERO);
    let eps2 = softening * softening;
    let mass = &mass[..n];
    let mut max_inv_t2: f64 = 0.0;
    for i in 0..n {
        // Body `i` and the bodies after it, as three slices of equal length
        // walked in step: the compiler then knows every index is in range.
        let (pos_i, pos_rest) = pos.split_at(i + 1);
        let (mass_i, mass_rest) = mass.split_at(i + 1);
        let (out_i, out_rest) = out.split_at_mut(i + 1);
        let (pi, mi) = (pos_i[i], mass_i[i]);
        let mut ai = Vec3::ZERO;
        for ((pj, mj), oj) in pos_rest.iter().zip(mass_rest).zip(out_rest.iter_mut()) {
            let d = *pj - pi;
            let r2 = d.norm_sq() + eps2;
            // Coincident unsoftened points (r2 == 0) contribute nothing: `d`
            // is then the zero vector, so a zero inverse cube does the same
            // as skipping the pair, without a branch in the loop.
            let inv_r3 = if r2 > 0.0 { 1.0 / (r2 * r2.sqrt()) } else { 0.0 };
            ai += d * (g * *mj * inv_r3);
            *oj -= d * (g * mi * inv_r3);
            if STATS {
                // A compare rather than `f64::max`, whose NaN handling costs
                // several instructions per pair; a NaN simply never wins.
                let inv_t2 = inv_r3 * (mi + *mj);
                if inv_t2 > max_inv_t2 {
                    max_inv_t2 = inv_t2;
                }
            }
        }
        out_i[i] += ai;
    }
    max_inv_t2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_bodies_attract_with_inverse_square() {
        let pos = vec![Vec3::ZERO, Vec3::new(2.0, 0.0, 0.0)];
        let mass = vec![3.0, 5.0];
        let mut acc = Vec::new();
        accelerations(&pos, &mass, 1.0, 0.0, &mut acc);
        assert!((acc[0].x - 5.0 / 4.0).abs() < 1e-15);
        assert!((acc[1].x + 3.0 / 4.0).abs() < 1e-15);
        // Momentum conservation: Σ m a = 0.
        let p: Vec3 = acc.iter().zip(&mass).map(|(a, m)| *a * *m).sum();
        assert!(p.norm() < 1e-15);
    }

    /// Gathering the pair statistics must not change the accelerations by
    /// an ulp, and the statistics must give the dynamical time of the
    /// all-pairs function.
    #[test]
    fn pair_statistics_leave_the_accelerations_untouched() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let pos: Vec<Vec3> =
            (0..40).map(|_| Vec3::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0))).collect();
        let mass: Vec<f64> = (0..40).map(|_| rng.gen_range(0.1..1.0)).collect();
        let (mut plain, mut with) = (Vec::new(), Vec::new());
        accelerations(&pos, &mass, 1.3, 0.05, &mut plain);
        let stats = accelerations_with_stats(&pos, &mass, 1.3, 0.05, &mut with);
        assert_eq!(plain, with);
        let t = crate::force::min_dynamical_time(&pos, &mass, 1.3, 0.05);
        assert!((stats.min_dynamical_time(1.3) / t - 1.0).abs() < 1e-12, "{} vs {t}", stats.min_dynamical_time(1.3));
        // No pair: no limit.
        assert_eq!(accelerations_with_stats(&pos[..1], &mass[..1], 1.0, 0.0, &mut with).min_dynamical_time(1.0), f64::INFINITY);
    }

    #[test]
    fn coincident_bodies_do_not_produce_nan() {
        let pos = vec![Vec3::ZERO, Vec3::ZERO];
        let mass = vec![1.0, 1.0];
        let mut acc = Vec::new();
        accelerations(&pos, &mass, 1.0, 0.0, &mut acc);
        assert!(acc[0].is_finite() && acc[1].is_finite());
    }
}
