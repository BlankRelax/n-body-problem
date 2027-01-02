//! Two-body (Keplerian) orbital mechanics.
//!
//! Everything here is the analytic solution of the two-body problem with
//! gravitational parameter `μ = G(M + m)`. It is used to *place* bodies
//! (orbital elements → state vector), to *describe* their motion (state
//! vector → osculating elements), and for the classical scale lengths of
//! planetary dynamics (Hill sphere, Roche limit, sphere of influence) that
//! tell you whether a configuration is stable before you simulate it.

use crate::vector::Vec3;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum OrbitError {
    #[error("gravitational parameter must be positive and finite (got {0})")]
    NonPositiveMu(f64),
    #[error("eccentricity must be non-negative and finite (got {0})")]
    BadEccentricity(f64),
    #[error("semi-major axis must be non-zero and finite (got {0})")]
    BadSemiMajorAxis(f64),
    #[error("{0} must be a finite angle (got {1})")]
    BadAngle(&'static str, f64),
    #[error("exactly parabolic orbits (e = 1) have no semi-major axis; use e = 1 ± 1e-9")]
    Parabolic,
    #[error("true anomaly {0} rad is beyond the asymptote of this hyperbola")]
    BeyondAsymptote(f64),
}

/// Classical Keplerian elements, SI and radians.
///
/// For hyperbolic orbits (`e > 1`) the semi-major axis is negative by the
/// usual convention; a positive value is accepted and interpreted as `|a|`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Elements {
    /// Semi-major axis, m.
    pub a: f64,
    /// Eccentricity.
    pub e: f64,
    /// Inclination to the reference (x-y) plane, rad.
    pub inclination: f64,
    /// Longitude of the ascending node Ω, rad.
    pub raan: f64,
    /// Argument of periapsis ω, rad.
    pub arg_periapsis: f64,
    /// True anomaly ν, rad.
    pub true_anomaly: f64,
}

impl Elements {
    pub fn circular(a: f64) -> Elements {
        Elements { a, e: 0.0, inclination: 0.0, raan: 0.0, arg_periapsis: 0.0, true_anomaly: 0.0 }
    }

    /// Semi-latus rectum `p = a(1 − e²)` (always positive).
    pub fn semi_latus_rectum(&self) -> f64 {
        (self.a * (1.0 - self.e * self.e)).abs()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrbitKind {
    Elliptic,
    Parabolic,
    Hyperbolic,
}

/// Osculating elements plus the derived quantities people actually ask for.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrbitalElements {
    pub elements: Elements,
    pub kind: OrbitKind,
    /// Specific orbital energy `v²/2 − μ/r`, J/kg.
    pub specific_energy: f64,
    /// Specific angular momentum vector `r × v`.
    pub h: Vec3,
    /// Periapsis distance, m.
    pub periapsis: f64,
    /// Apoapsis distance, m (bound orbits only).
    pub apoapsis: Option<f64>,
    /// Orbital period, s (bound orbits only).
    pub period: Option<f64>,
    /// Hyperbolic excess speed, m/s (unbound orbits only).
    pub v_infinity: Option<f64>,
}

impl OrbitalElements {
    pub fn is_bound(&self) -> bool {
        self.specific_energy < 0.0
    }
}

/// Rotation from the perifocal frame to the reference frame: `R_z(Ω) R_x(i) R_z(ω)`.
fn perifocal_to_inertial(el: &Elements, v: Vec3) -> Vec3 {
    let (sw, cw) = el.arg_periapsis.sin_cos();
    let (si, ci) = el.inclination.sin_cos();
    let (so, co) = el.raan.sin_cos();
    // R_z(ω)
    let v = Vec3::new(cw * v.x - sw * v.y, sw * v.x + cw * v.y, v.z);
    // R_x(i)
    let v = Vec3::new(v.x, ci * v.y - si * v.z, si * v.y + ci * v.z);
    // R_z(Ω)
    Vec3::new(co * v.x - so * v.y, so * v.x + co * v.y, v.z)
}

/// Position and velocity relative to the focus for the given elements.
///
/// Every element, and `mu`, must be a finite number (NaN fails each test
/// below, as it fails every comparison): an infinite eccentricity or
/// angle, which a scenario file can write as `inf` and a drag value take
/// as typed, gave a state of NaN or infinity that the barycentric shift
/// then spread over every body, and nothing said so.
pub fn state_from_elements(mu: f64, el: &Elements) -> Result<(Vec3, Vec3), OrbitError> {
    if !(mu > 0.0 && mu.is_finite()) {
        return Err(OrbitError::NonPositiveMu(mu));
    }
    if !(el.e >= 0.0 && el.e.is_finite()) {
        return Err(OrbitError::BadEccentricity(el.e));
    }
    if el.a == 0.0 || !el.a.is_finite() {
        return Err(OrbitError::BadSemiMajorAxis(el.a));
    }
    for (name, value) in [
        ("inclination", el.inclination),
        ("longitude of the ascending node", el.raan),
        ("argument of periapsis", el.arg_periapsis),
        ("true anomaly", el.true_anomaly),
    ] {
        if !value.is_finite() {
            return Err(OrbitError::BadAngle(name, value));
        }
    }
    if (el.e - 1.0).abs() < 1e-12 {
        return Err(OrbitError::Parabolic);
    }
    let p = el.semi_latus_rectum();
    let nu = el.true_anomaly;
    let denom = 1.0 + el.e * nu.cos();
    if denom <= 0.0 {
        return Err(OrbitError::BeyondAsymptote(nu));
    }
    let r = p / denom;
    let r_pf = Vec3::new(r * nu.cos(), r * nu.sin(), 0.0);
    let k = (mu / p).sqrt();
    let v_pf = Vec3::new(-k * nu.sin(), k * (el.e + nu.cos()), 0.0);
    Ok((perifocal_to_inertial(el, r_pf), perifocal_to_inertial(el, v_pf)))
}

/// Osculating elements of a body with relative position `r` and velocity `v`.
///
/// With nothing to pull on it (`mu = 0`, a system of `G = 0`) the body
/// flies straight on, which is the limit `e → ∞` of a hyperbola: `a =
/// μ/v²` is zero, and the periapsis is the line's closest point to the
/// focus, `h/v` away (the body's own position when it is at rest). The
/// eccentricity vector `(v² r − (r·v) v)/μ` points at that point (it is
/// `v² r_⊥/μ`, with `r_⊥` the part of `r` across `v`) and grows without
/// bound, so the angles are taken from its direction and `e` is infinite.
/// Taken as written it was 0/0, and every report of a `G = 0` scenario
/// read `e = NaN`, `q = NaN` and a Hill radius of NaN.
pub fn elements_from_state(mu: f64, r: Vec3, v: Vec3) -> OrbitalElements {
    let tiny = 1e-11;
    let rn = r.norm();
    let v2 = v.norm_sq();
    let h = r.cross(v);
    let hn = h.norm();
    let n = Vec3::Z.cross(h);
    let nn = n.norm();
    let free = mu == 0.0;
    // The eccentricity vector and its length; for the straight line the
    // direction of its closest point, `r_⊥`, and infinity.
    let (e_vec, e) = if free {
        (r.reject_from_unit(v.normalized()), f64::INFINITY)
    } else {
        let e_vec = (r * (v2 - mu / rn) - v * r.dot(v)) / mu;
        (e_vec, e_vec.norm())
    };
    // The vector's own length, which the angles below divide by: `e`
    // itself wherever that is finite.
    let e_len = e_vec.norm();
    let energy = 0.5 * v2 - mu / rn;
    let p = hn * hn / mu;

    // The conic is told by the sign of the energy, not by `e`: a body
    // falling straight in (released from rest, say) has `e = 1` exactly
    // with `h = 0`, and is bound all the same, on the degenerate ellipse
    // `a = −μ/2ε` with its periapsis at the focus, not on a parabola. Only
    // an energy that vanishes against the scale of its two terms, `μ/r`,
    // is parabolic.
    let kind = if energy.abs() < tiny * mu / rn {
        OrbitKind::Parabolic
    } else if energy < 0.0 {
        OrbitKind::Elliptic
    } else {
        OrbitKind::Hyperbolic
    };
    let a = match kind {
        OrbitKind::Parabolic => f64::INFINITY,
        _ if free => 0.0,
        _ => -mu / (2.0 * energy),
    };

    let inclination = if hn > 0.0 { (h.z / hn).clamp(-1.0, 1.0).acos() } else { 0.0 };
    let equatorial = nn < tiny * hn.max(1.0);
    let circular = e < tiny;

    let raan = if equatorial { 0.0 } else { n.y.atan2(n.x).rem_euclid(2.0 * PI) };

    let arg_periapsis = if circular {
        0.0
    } else if equatorial {
        // Longitude of periapsis measured from +x; sign from the orbit's sense.
        let w = e_vec.y.atan2(e_vec.x);
        (if h.z >= 0.0 { w } else { -w }).rem_euclid(2.0 * PI)
    } else {
        let mut w = (n.dot(e_vec) / (nn * e_len)).clamp(-1.0, 1.0).acos();
        if e_vec.z < 0.0 {
            w = 2.0 * PI - w;
        }
        w
    };

    let true_anomaly = if circular {
        // Argument of latitude (from the node) or true longitude (equatorial).
        if equatorial {
            let l = r.y.atan2(r.x);
            (if h.z >= 0.0 { l } else { -l }).rem_euclid(2.0 * PI)
        } else {
            let mut u = (n.dot(r) / (nn * rn)).clamp(-1.0, 1.0).acos();
            if r.z < 0.0 {
                u = 2.0 * PI - u;
            }
            u
        }
    } else if free && e_len == 0.0 {
        // Straight through the focus: the periapsis is the focus itself,
        // a quarter turn ahead on the way in and behind on the way out.
        if r.dot(v) < 0.0 {
            1.5 * PI
        } else {
            0.5 * PI
        }
    } else {
        let mut nu = (e_vec.dot(r) / (e_len * rn)).clamp(-1.0, 1.0).acos();
        if r.dot(v) < 0.0 {
            nu = 2.0 * PI - nu;
        }
        nu
    };

    // The straight line's periapsis is `r_⊥` itself, where `p/(1 + e)` is ∞/∞.
    let periapsis = if free { e_len } else { p / (1.0 + e) };
    // The apoapsis as `a(1 + e)` rather than `p/(1 − e)`: the two agree,
    // and the radial ellipse (`p = 0`, `e = 1`) has one, `2a`, where the
    // quotient is 0/0.
    let (apoapsis, period, v_infinity) = match kind {
        OrbitKind::Elliptic => (Some(a * (1.0 + e)), Some(2.0 * PI * (a * a * a / mu).sqrt()), None),
        OrbitKind::Parabolic => (None, None, Some(0.0)),
        OrbitKind::Hyperbolic => (None, None, Some((2.0 * energy).sqrt())),
    };

    OrbitalElements {
        elements: Elements { a, e, inclination, raan, arg_periapsis, true_anomaly },
        kind,
        specific_energy: energy,
        h,
        periapsis,
        apoapsis,
        period,
        v_infinity,
    }
}

// ---- Kepler's equation -------------------------------------------------------

/// Solve `E − e sin E = M` for the eccentric anomaly (elliptic case) by
/// Newton–Raphson with a starting guess that converges for every `e < 1`.
pub fn solve_kepler_elliptic(mean_anomaly: f64, e: f64) -> f64 {
    let m = mean_anomaly.rem_euclid(2.0 * PI);
    let mut ecc = if e < 0.8 { m } else { PI };
    for _ in 0..60 {
        let f = ecc - e * ecc.sin() - m;
        let fp = 1.0 - e * ecc.cos();
        let d = f / fp;
        ecc -= d;
        if d.abs() < 1e-15 {
            break;
        }
    }
    ecc
}

/// Solve `e sinh H − H = M` for the hyperbolic anomaly by Newton's method.
///
/// `f(H) = e sinh H − H − M` is odd in `(H, M)`, and for `H > 0` it is
/// increasing and convex, so Newton's steps converge from any start at or
/// above the root, and from below after one overshoot, each step smaller
/// than the last. The start is the smallest of three upper bounds on the
/// root: `M/(e − 1)`, from `e sinh H − H ≥ (e − 1) H`, tight for an `e`
/// well above one; `(6M/e)^{1/3}`, from `e sinh H − H ≥ e H³/6`, tight
/// while `H` is small; and `asinh(M/e) + ln 2`, which bounds the root once
/// `M ≥ H` (there `e sinh H = M + H ≤ 2M`) and is tight for a large `M`.
/// The first was the only start used before, for `|M| ≤ 1`, and it grows
/// without bound as `e → 1`: at `e = 1 + 10⁻⁹` and `M = 0.9` it is 900,
/// where `sinh` overflows and the iteration ended in NaN, and at `M = 0.5`
/// it is 500, from which the steps crept down by about one per iteration
/// and ran out far from the root, so a near-parabolic comet given
/// by its mean anomaly (the `e = 1 ± 1e-9` the elements' error message
/// suggests) was placed at NaN or anywhere along its asymptote. The
/// iteration stops when a step no longer shrinks: the root is then found
/// to the rounding of `f`.
pub fn solve_kepler_hyperbolic(mean_anomaly: f64, e: f64) -> f64 {
    let m = mean_anomaly.abs();
    if m == 0.0 {
        return mean_anomaly;
    }
    // `m / (e − 1)` is infinite at e = 1 and drops out of the minimum.
    let mut h = (m / (e - 1.0)).min((6.0 * m / e).cbrt()).min((m / e).asinh() + std::f64::consts::LN_2);
    let mut last = f64::INFINITY;
    for _ in 0..100 {
        let f = e * h.sinh() - h - m;
        let fp = e * h.cosh() - 1.0;
        // At e = 1 and a tiny M the slope rounds to zero, where the
        // cube-root bound is the root to rounding already.
        if fp <= 0.0 {
            break;
        }
        let d = f / fp;
        if d.abs() >= last {
            break;
        }
        last = d.abs();
        h -= d;
        if last < 1e-14 * h.abs().max(1.0) {
            break;
        }
    }
    h.copysign(mean_anomaly)
}

/// True anomaly from eccentric anomaly (elliptic).
pub fn true_from_eccentric(ecc_anomaly: f64, e: f64) -> f64 {
    2.0 * ((1.0 + e).sqrt() * (0.5 * ecc_anomaly).sin()).atan2((1.0 - e).sqrt() * (0.5 * ecc_anomaly).cos())
}

/// True anomaly from hyperbolic anomaly.
pub fn true_from_hyperbolic(h: f64, e: f64) -> f64 {
    2.0 * ((e + 1.0).sqrt() * (0.5 * h).tanh()).atan2((e - 1.0).sqrt())
}

/// Mean anomaly → true anomaly for any non-parabolic eccentricity.
pub fn mean_to_true_anomaly(mean_anomaly: f64, e: f64) -> f64 {
    if e < 1.0 {
        true_from_eccentric(solve_kepler_elliptic(mean_anomaly, e), e)
    } else {
        true_from_hyperbolic(solve_kepler_hyperbolic(mean_anomaly, e), e)
    }
}

// ---- scale lengths and speeds ----------------------------------------------------

pub fn circular_velocity(mu: f64, r: f64) -> f64 {
    (mu / r).sqrt()
}

pub fn escape_velocity(mu: f64, r: f64) -> f64 {
    (2.0 * mu / r).sqrt()
}

/// Kepler's third law: `T = 2π sqrt(a³/μ)`.
pub fn kepler_period(mu: f64, a: f64) -> f64 {
    2.0 * PI * (a.abs().powi(3) / mu).sqrt()
}

/// Semi-major axis for a given period.
pub fn semi_major_axis_for_period(mu: f64, period: f64) -> f64 {
    (mu * (period / (2.0 * PI)).powi(2)).cbrt()
}

/// Hill radius of a secondary of mass `m` on an orbit `(a, e)` about `big_m`,
/// evaluated at periapsis: `a(1 − e) (m / 3M)^{1/3}`.
pub fn hill_radius(a: f64, e: f64, m: f64, big_m: f64) -> f64 {
    hill_radius_at(a * (1.0 - e), m, big_m)
}

/// Hill radius of a secondary of mass `m` at a distance `r` from a primary
/// of mass `big_m`: `r (m / 3M)^{1/3}`. With `r` the periapsis it is what
/// [`hill_radius`] gives for an ellipse, and it is the form to use for the
/// elements of any body: a hyperbolic pass has `a < 0` and `e > 1`, and a
/// radial fall `e = 1`, so `|a|` with `e` clamped below one, which the
/// reports once fed [`hill_radius`], is no Hill radius at all, while the
/// periapsis of [`OrbitalElements`] is defined for every conic.
pub fn hill_radius_at(r: f64, m: f64, big_m: f64) -> f64 {
    r * (m / (3.0 * big_m)).cbrt()
}

/// Laplace sphere of influence `a (m/M)^{2/5}`.
pub fn sphere_of_influence(a: f64, m: f64, big_m: f64) -> f64 {
    a * (m / big_m).powf(0.4)
}

/// Rigid-body Roche limit: a satellite of density `rho_s` is torn apart
/// inside `R_p (2 ρ_p / ρ_s)^{1/3}` of a primary of radius `R_p`, density `ρ_p`.
pub fn roche_limit_rigid(primary_radius: f64, rho_primary: f64, rho_satellite: f64) -> f64 {
    primary_radius * (2.0 * rho_primary / rho_satellite).cbrt()
}

/// Fluid Roche limit `≈ 2.44 R_p (ρ_p / ρ_s)^{1/3}`.
pub fn roche_limit_fluid(primary_radius: f64, rho_primary: f64, rho_satellite: f64) -> f64 {
    2.44 * primary_radius * (rho_primary / rho_satellite).cbrt()
}

// ---- hyperbolic encounters --------------------------------------------------------

/// Periapsis distance of a hyperbolic flyby with excess speed `v_inf` and
/// impact parameter `b`: `q = sqrt(a² + b²) − a` with `a = μ / v_inf²`,
/// taken as `b² / (sqrt(a² + b²) + a)`, which keeps the periapsis of a
/// nearly head-on pass (`b ≪ a`) where the subtraction rounds it to zero.
pub fn hyperbolic_periapsis(mu: f64, v_inf: f64, b: f64) -> f64 {
    if b == 0.0 {
        return 0.0;
    }
    let a = mu / (v_inf * v_inf);
    b * b / (a.hypot(b) + a)
}

/// Impact parameter that produces periapsis `q`: `b = q sqrt(1 + 2μ/(q v_inf²))`
/// (gravitational focusing).
pub fn impact_parameter_for_periapsis(mu: f64, v_inf: f64, q: f64) -> f64 {
    q * (1.0 + 2.0 * mu / (q * v_inf * v_inf)).sqrt()
}

/// Rutherford deflection angle of a two-body hyperbolic flyby:
/// `θ = 2 atan(μ / (b v_inf²))`.
pub fn hyperbolic_deflection(mu: f64, v_inf: f64, b: f64) -> f64 {
    2.0 * (mu / (b * v_inf * v_inf)).atan()
}

/// Gravitationally focused collision cross-section `π R² (1 + v_esc²/v_inf²)`.
pub fn focused_cross_section(mu: f64, radius: f64, v_inf: f64) -> f64 {
    PI * radius * radius * (1.0 + 2.0 * mu / (radius * v_inf * v_inf))
}

// ---- Lagrange points --------------------------------------------------------------

/// Routh's limit: in the circular restricted three-body problem L4 and L5
/// are linearly stable only while `m₂/(m₁+m₂)` is below this value
/// (Gascheau 1843): `(1 − sqrt(23/27)) / 2`.
pub const ROUTH_MASS_RATIO: f64 = 0.038_520_896_504_551_38;

/// Barycentric positions of L1, L2 and L3 on the m₁→m₂ axis, in units of the
/// separation, for mass ratio `mu = m₂/(m₁+m₂)` (m₁ sits at `−μ`, m₂ at
/// `1 − μ`). Each is the unique root of
///
/// ```text
/// x − (1−μ)(x+μ)/|x+μ|³ − μ(x−1+μ)/|x−1+μ|³ = 0
/// ```
///
/// on its interval, found by bisection (the function is increasing there).
pub fn collinear_lagrange_points(mu: f64) -> [f64; 3] {
    let f = |x: f64| {
        let d1 = x + mu;
        let d2 = x - 1.0 + mu;
        x - (1.0 - mu) * d1 / d1.abs().powi(3) - mu * d2 / d2.abs().powi(3)
    };
    let bisect = |mut lo: f64, mut hi: f64| {
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if f(mid) > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
            if hi - lo < 1e-15 {
                break;
            }
        }
        0.5 * (lo + hi)
    };
    let eps = 1e-12;
    [bisect(-mu + eps, 1.0 - mu - eps), bisect(1.0 - mu + eps, 3.0 - mu), bisect(-3.0 - mu, -mu - eps)]
}

/// Growth rate of the unstable mode at a collinear Lagrange point, in units
/// of the pair's mean motion `n`. Linearised about a point `x` on the axis
/// (barycentric units, as `collinear_lagrange_points` returns them), the
/// motion in the frame turning with the pair obeys
///
/// ```text
/// ξ'' − 2η' = (1 + 2c) ξ,   η'' + 2ξ' = (1 − c) η,
/// c = (1−μ)/|x+μ|³ + μ/|x−1+μ|³,
/// ```
///
/// whose characteristic equation `λ⁴ + (2 − c) λ² + (1 + 2c)(1 − c) = 0`
/// has exactly one real positive root, because `c > 1` at all three
/// points: they are saddles, and a displacement grows as `e^{λ n t}`. In
/// the small-μ limit `λ = sqrt(1 + sqrt(28)) ≈ 2.508` at L1 and L2 and
/// `λ ≈ sqrt(21μ/8)` at L3, which is why L3 is the slowest to let go.
pub fn collinear_lagrange_growth_rate(mu: f64, x: f64) -> f64 {
    let c = (1.0 - mu) / (x + mu).abs().powi(3) + mu / (x - 1.0 + mu).abs().powi(3);
    let b = 2.0 - c;
    let q = (1.0 + 2.0 * c) * (1.0 - c);
    (0.5 * (-b + (b * b - 4.0 * q).sqrt())).max(0.0).sqrt()
}

/// The five Lagrange points of a primary (`r1`, `m1`) and a secondary (`r2`,
/// `m2`) on a circular orbit whose angular-momentum direction is `normal`.
/// Returned in order: L1 (between the two), L2 (beyond the secondary), L3
/// (opposite the secondary), L4 (60° ahead of the secondary along its
/// motion) and L5 (60° behind). For an eccentric pair the points are the
/// instantaneous ones of the osculating circular problem.
pub fn lagrange_points(r1: Vec3, m1: f64, r2: Vec3, m2: f64, normal: Vec3) -> [Vec3; 5] {
    let d = r2 - r1;
    let a = d.norm();
    let mu = m2 / (m1 + m2);
    let bary = r1 + d * mu;
    let x_hat = d / a;
    let n = normal.reject_from_unit(x_hat).try_normalized().unwrap_or_else(|| x_hat.any_orthonormal());
    let y_hat = n.cross(x_hat);
    let [l1, l2, l3] = collinear_lagrange_points(mu);
    let (s, c) = (PI / 3.0).sin_cos();
    [
        bary + x_hat * (l1 * a),
        bary + x_hat * (l2 * a),
        bary + x_hat * (l3 * a),
        r1 + (x_hat * c + y_hat * s) * a,
        r1 + (x_hat * c - y_hat * s) * a,
    ]
}

/// Velocity of the point `p` when it rides rigidly with the pair
/// (`r1`, `v1`, `m1`), (`r2`, `v2`, `m2`): the pair's barycentric velocity
/// plus `ω × (p − r_cm)`, with `ω` the pair's instantaneous orbital angular
/// velocity. A test mass given this velocity at a Lagrange point stays there
/// (for as long as the point is stable).
pub fn corotating_velocity(r1: Vec3, v1: Vec3, m1: f64, r2: Vec3, v2: Vec3, m2: f64, p: Vec3) -> Vec3 {
    let d = r2 - r1;
    let omega = d.cross(v2 - v1) / d.norm_sq();
    let m = m1 + m2;
    let r_cm = (r1 * m1 + r2 * m2) / m;
    let v_cm = (v1 * m1 + v2 * m2) / m;
    v_cm + omega.cross(p - r_cm)
}

// ---- drawing helpers -------------------------------------------------------------

/// Points along the osculating conic of a body with relative state (`r`, `v`)
/// about a focus of gravitational parameter `mu`, relative to that focus:
/// the whole ellipse for a bound orbit, or the branch from the current
/// position out to distance `r_max` for an unbound one. Empty for the
/// degenerate (radial or parabolic) cases.
pub fn conic_points(mu: f64, r: Vec3, v: Vec3, n: usize, r_max: f64) -> Vec<Vec3> {
    let oe = elements_from_state(mu, r, v);
    let el = oe.elements;
    let p = el.semi_latus_rectum();
    if n < 2 || !el.a.is_finite() || p.is_nan() || p <= 0.0 || oe.kind == OrbitKind::Parabolic {
        return Vec::new();
    }
    let nu0 = if el.true_anomaly > PI { el.true_anomaly - 2.0 * PI } else { el.true_anomaly };
    let nu1 = match oe.kind {
        OrbitKind::Elliptic => nu0 + 2.0 * PI,
        _ => ((p / r_max.max(r.norm()) - 1.0) / el.e).clamp(-1.0, 1.0).acos(),
    };
    if nu1 <= nu0 {
        return Vec::new();
    }
    (0..n)
        .map(|k| {
            let nu = nu0 + (nu1 - nu0) * k as f64 / (n - 1) as f64;
            let denom = (1.0 + el.e * nu.cos()).max(1e-12);
            let rr = p / denom;
            perifocal_to_inertial(&el, Vec3::new(rr * nu.cos(), rr * nu.sin(), 0.0))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn circular_orbit_round_trip() {
        let mu = 3.986e14;
        let el = Elements::circular(7.0e6);
        let (r, v) = state_from_elements(mu, &el).unwrap();
        assert_relative_eq!(r.norm(), 7.0e6, max_relative = 1e-12);
        assert_relative_eq!(v.norm(), circular_velocity(mu, 7.0e6), max_relative = 1e-12);
        let back = elements_from_state(mu, r, v);
        assert_relative_eq!(back.elements.a, 7.0e6, max_relative = 1e-9);
        assert!(back.elements.e < 1e-9);
        assert_eq!(back.kind, OrbitKind::Elliptic);
        assert_relative_eq!(back.period.unwrap(), kepler_period(mu, 7.0e6), max_relative = 1e-9);
    }

    #[test]
    fn general_elliptic_round_trip() {
        let mu = 1.327e20;
        let el = Elements { a: 2.3e11, e: 0.37, inclination: 0.42, raan: 1.1, arg_periapsis: 2.9, true_anomaly: 4.0 };
        let (r, v) = state_from_elements(mu, &el).unwrap();
        let back = elements_from_state(mu, r, v).elements;
        assert_relative_eq!(back.a, el.a, max_relative = 1e-9);
        assert_relative_eq!(back.e, el.e, max_relative = 1e-9);
        assert_relative_eq!(back.inclination, el.inclination, max_relative = 1e-9);
        assert_relative_eq!(back.raan, el.raan, max_relative = 1e-9);
        assert_relative_eq!(back.arg_periapsis, el.arg_periapsis, max_relative = 1e-9);
        assert_relative_eq!(back.true_anomaly, el.true_anomaly, max_relative = 1e-9);
    }

    #[test]
    fn hyperbolic_round_trip_and_v_infinity() {
        let mu = 1.0;
        let el = Elements { a: -2.0, e: 1.5, inclination: 0.3, raan: 0.2, arg_periapsis: 0.7, true_anomaly: -1.0 };
        let (r, v) = state_from_elements(mu, &el).unwrap();
        let back = elements_from_state(mu, r, v);
        assert_eq!(back.kind, OrbitKind::Hyperbolic);
        assert_relative_eq!(back.elements.a, -2.0, max_relative = 1e-9);
        assert_relative_eq!(back.elements.e, 1.5, max_relative = 1e-9);
        assert_relative_eq!(back.v_infinity.unwrap(), (mu / 2.0f64).sqrt(), max_relative = 1e-9);
        assert_relative_eq!(back.elements.true_anomaly, 2.0 * PI - 1.0, max_relative = 1e-9);
    }

    /// A body released from rest falls straight in: `e = 1` with no angular
    /// momentum, and bound. That is the degenerate ellipse with `a = r/2`,
    /// its periapsis at the focus, its apoapsis where the body starts and a
    /// period of twice the free-fall time `(π/2) sqrt(r³/2μ)`, not a
    /// parabola: classed by its eccentricity it was parabolic and unbound,
    /// `a = ∞` and `T` undefined against a negative energy (the Pythagorean
    /// bodies, which start at rest, read so, with an infinite Hill radius).
    /// Released at the escape speed it is parabolic, faster hyperbolic, and
    /// a near-parabolic ellipse is still an ellipse with the apoapsis
    /// `p/(1 − e)` gives.
    #[test]
    fn a_body_released_from_rest_falls_along_a_radial_ellipse() {
        let mu = 1.3;
        let r = Vec3::new(0.0, 3.0, 4.0);
        let el = elements_from_state(mu, r, Vec3::ZERO);
        assert_eq!(el.kind, OrbitKind::Elliptic);
        assert!(el.is_bound());
        assert_relative_eq!(el.elements.a, 2.5, max_relative = 1e-12);
        assert_relative_eq!(el.elements.e, 1.0, max_relative = 1e-12);
        assert_eq!(el.periapsis, 0.0);
        assert_relative_eq!(el.apoapsis.unwrap(), 5.0, max_relative = 1e-12);
        let fall = 0.5 * PI * (125.0 / (2.0 * mu)).sqrt();
        assert_relative_eq!(el.period.unwrap(), 2.0 * fall, max_relative = 1e-12);
        assert_relative_eq!(el.elements.true_anomaly, PI, max_relative = 1e-12);
        assert_eq!(el.v_infinity, None);
        // Thrown outward along the radius: bound below the escape speed, parabolic at it, unbound above.
        let v_esc = (2.0 * mu / 5.0).sqrt();
        let radial = |v: f64| elements_from_state(mu, r, r.normalized() * v);
        assert_eq!(radial(0.5 * v_esc).kind, OrbitKind::Elliptic);
        assert_relative_eq!(radial(0.5 * v_esc).apoapsis.unwrap(), 2.0 * radial(0.5 * v_esc).elements.a, max_relative = 1e-12);
        assert_eq!(radial(v_esc).kind, OrbitKind::Parabolic);
        assert_eq!(radial(v_esc).v_infinity, Some(0.0));
        let out = radial(1.5 * v_esc);
        assert_eq!(out.kind, OrbitKind::Hyperbolic);
        assert!(out.elements.a < 0.0 && out.v_infinity.unwrap() > 0.0);
        // A thin ellipse, e = 1 − 1e-9, from its elements and back.
        let thin = Elements { a: 2.0, e: 1.0 - 1e-9, inclination: 0.4, raan: 1.0, arg_periapsis: 2.0, true_anomaly: 0.3 };
        let (rt, vt) = state_from_elements(mu, &thin).unwrap();
        let back = elements_from_state(mu, rt, vt);
        assert_eq!(back.kind, OrbitKind::Elliptic);
        assert_relative_eq!(back.elements.a, 2.0, max_relative = 1e-6);
        assert_relative_eq!(back.apoapsis.unwrap(), back.elements.semi_latus_rectum() / (1.0 - back.elements.e), max_relative = 1e-9);
    }

    /// With nothing to pull on it (`mu = 0`, a system of `G = 0`) a body
    /// flies straight on, the limit `e → ∞` of a hyperbola: `a = μ/v²` is
    /// zero, the periapsis is the line's closest point to the focus, `h/v`
    /// away, and `v∞` is the speed itself, with no period or apoapsis.
    /// Taken as written the eccentricity vector was 0/0, and `nbody info`,
    /// `show` and the body editor read `e = NaN`, `q = NaN` and a Hill
    /// radius of NaN for every body of such a scenario. The angles are the
    /// line's: a body at (3, 4) moving along −x, prograde, has yet to reach
    /// its closest point (0, 4), so the argument of periapsis is 90° and
    /// the true anomaly 2π − acos(4/5); past it the anomaly is acos(4/5).
    /// A body at rest has its own position for periapsis, a line through
    /// the focus a periapsis of zero a quarter turn ahead, none of them
    /// draws a conic, and the straight line `approach_geometry` makes at
    /// `mu = 0` has the periapsis the elements read off its state.
    #[test]
    fn without_gravity_the_elements_are_those_of_a_straight_line() {
        let (r, v) = (Vec3::new(3.0, 4.0, 0.0), Vec3::new(-2.0, 0.0, 0.0));
        let el = elements_from_state(0.0, r, v);
        assert_eq!(el.kind, OrbitKind::Hyperbolic);
        assert!(!el.is_bound());
        assert_eq!(el.elements.a, 0.0);
        assert!(el.elements.e.is_infinite() && el.elements.e > 0.0);
        assert_relative_eq!(el.periapsis, 4.0, max_relative = 1e-12);
        assert_eq!((el.apoapsis, el.period, el.v_infinity), (None, None, Some(2.0)));
        assert_relative_eq!(el.specific_energy, 2.0, max_relative = 1e-12);
        assert_eq!(el.elements.inclination, 0.0);
        assert_relative_eq!(el.elements.arg_periapsis, 0.5 * PI, max_relative = 1e-12);
        assert_relative_eq!(el.elements.true_anomaly, 2.0 * PI - (0.8f64).acos(), max_relative = 1e-12);
        let past = elements_from_state(0.0, Vec3::new(-3.0, 4.0, 0.0), v);
        assert_relative_eq!(past.elements.true_anomaly, (0.8f64).acos(), max_relative = 1e-12);
        assert_relative_eq!(past.periapsis, 4.0, max_relative = 1e-12);
        // Out of the plane: the angles describe the line's closest point.
        let (r3, v3) = (Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.5, -1.0, 0.25));
        let el3 = elements_from_state(0.0, r3, v3);
        let h3 = r3.cross(v3);
        let closest = r3.reject_from_unit(v3.normalized());
        assert_relative_eq!(el3.periapsis, h3.norm() / v3.norm(), max_relative = 1e-12);
        assert_relative_eq!(el3.elements.inclination, (h3.z / h3.norm()).acos(), max_relative = 1e-12);
        let from_angles = perifocal_to_inertial(&el3.elements, Vec3::X);
        assert!((from_angles - closest.normalized()).norm() < 1e-12, "{from_angles} vs {}", closest.normalized());
        assert_relative_eq!(el3.elements.true_anomaly.cos(), closest.norm() / r3.norm(), max_relative = 1e-12);
        assert!(el3.elements.true_anomaly > PI, "still on its way to the closest point");
        // At rest: where it is, it stays.
        let still = elements_from_state(0.0, r, Vec3::ZERO);
        assert_eq!((still.periapsis, still.elements.true_anomaly, still.v_infinity), (5.0, 0.0, Some(0.0)));
        assert!(still.elements.e.is_infinite() && still.elements.a == 0.0);
        // Straight through the focus.
        let through = |vy: f64| elements_from_state(0.0, Vec3::new(0.0, 5.0, 0.0), Vec3::new(0.0, vy, 0.0));
        assert_eq!((through(-1.0).periapsis, through(-1.0).elements.true_anomaly), (0.0, 1.5 * PI));
        assert_eq!((through(1.0).periapsis, through(1.0).elements.true_anomaly), (0.0, 0.5 * PI));
        assert!(conic_points(0.0, r, v, 50, 100.0).is_empty());
        assert_eq!(hill_radius_at(el.periapsis, 1e-3, 1.0), 4.0 * (1e-3f64 / 3.0).cbrt());
        let geo = crate::projectile::approach_geometry(0.0, 2.0, 3.0, 5.0, Vec3::X, None).unwrap();
        assert_relative_eq!(elements_from_state(0.0, geo.position, geo.velocity).periapsis, 3.0, max_relative = 1e-12);
    }

    #[test]
    fn kepler_equation_solvers() {
        for &e in &[0.0, 0.1, 0.5, 0.9, 0.99, 0.999] {
            for k in 0..20 {
                let m = k as f64 * 0.33;
                let ecc = solve_kepler_elliptic(m, e);
                assert!((ecc - e * ecc.sin() - m.rem_euclid(2.0 * PI)).abs() < 1e-12, "e={e} M={m}");
            }
        }
        for &e in &[1.1, 1.5, 3.0, 10.0] {
            for k in -10..10 {
                let m = k as f64 * 1.7;
                let h = solve_kepler_hyperbolic(m, e);
                assert!((e * h.sinh() - h - m).abs() < 1e-9 * m.abs().max(1.0), "e={e} M={m} H={h}");
            }
        }
    }

    /// The hyperbolic solver near `e = 1`, where its old start `M/(e − 1)`
    /// ran away: a comet of `e = 1 + 10⁻⁹` (the value the elements' error
    /// suggests for a near-parabolic orbit) at 30° of mean anomaly was put
    /// at a start of 500 and left, a hundred steps of about one each later,
    /// a long way from the root, and from 41° on `sinh` of the start
    /// overflowed and the iteration ended in NaN. Every eccentricity from
    /// one up and every mean anomaly from the tiny to the enormous, either
    /// sign, must solve the equation to rounding, in a few steps; `M = 0`
    /// is `H = 0`, and the solution is odd in `M`.
    #[test]
    fn hyperbolic_kepler_equation_is_solved_near_the_parabolic_limit() {
        let residual = |h: f64, e: f64, m: f64| (e * h.sinh() - h - m).abs() / m.abs().max(1.0);
        for &e in &[1.0, 1.0 + 1e-12, 1.0 + 1e-9, 1.0 + 1e-6, 1.0001, 1.001, 1.005, 1.01, 1.1, 1.5, 3.0, 10.0, 1e4] {
            for &m in &[1e-300, 1e-24, 1e-12, 1e-6, 1e-3, 0.1, 0.3, 0.5, 0.9, 0.99, 1.0, 1.2, 2.0, 5.0, 17.0, 1e3, 1e6, 1e12, 1e100] {
                let h = solve_kepler_hyperbolic(m, e);
                assert!(h.is_finite() && h > 0.0, "e={e} M={m}: H={h}");
                assert!(residual(h, e, m) < 1e-13 * h.max(1.0), "e={e} M={m}: H={h}, residual {}", residual(h, e, m));
                assert_eq!(solve_kepler_hyperbolic(-m, e), -h, "e={e} M={m}: odd in M");
            }
            assert_eq!(solve_kepler_hyperbolic(0.0, e), 0.0);
        }
        // The comet in question.
        let e = 1.0 + 1e-9;
        let h = solve_kepler_hyperbolic(30f64.to_radians(), e);
        assert!((h - 1.416_539_409_933).abs() < 1e-9, "{h}");
        assert!(true_from_hyperbolic(h, e).is_finite());
        // A fine grid of near-parabolic cases, each solved to rounding.
        for k in 1..2000 {
            let m = k as f64 * 1e-3 * PI;
            for e in [1.0 + 1e-9, 1.0 + 1e-6, 1.001, 1.02] {
                let h = solve_kepler_hyperbolic(m, e);
                assert!(h.is_finite() && residual(h, e, m) < 1e-13 * h.max(1.0), "e={e} M={m}: H={h}");
            }
        }
    }

    /// An element that is not finite is refused by name rather than placed
    /// at NaN: a scenario file can write `inf` and `nan`, and a drag value
    /// takes them as typed. The sign tests stand, and a finite set of
    /// elements, a hyperbola's negative `a` among them, still builds.
    #[test]
    fn elements_that_are_not_finite_are_refused() {
        let good = Elements { a: 2.0, e: 0.3, inclination: 0.4, raan: 1.0, arg_periapsis: 2.0, true_anomaly: 0.5 };
        assert!(state_from_elements(1.0, &good).is_ok());
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let e = state_from_elements(1.0, &Elements { e: bad, ..good }).unwrap_err();
            assert!(matches!(e, OrbitError::BadEccentricity(x) if x.is_nan() == bad.is_nan()), "{e:?}");
            assert!(e.to_string().contains("eccentricity must be non-negative and finite"), "{e}");
            for (name, el) in [
                ("inclination", Elements { inclination: bad, ..good }),
                ("longitude of the ascending node", Elements { raan: bad, ..good }),
                ("argument of periapsis", Elements { arg_periapsis: bad, ..good }),
                ("true anomaly", Elements { true_anomaly: bad, ..good }),
            ] {
                let e = state_from_elements(1.0, &el).unwrap_err();
                assert!(matches!(e, OrbitError::BadAngle(n, x) if n == name && x.is_nan() == bad.is_nan()), "{name}: {e:?}");
                assert!(e.to_string().starts_with(&format!("{name} must be a finite angle")), "{e}");
            }
            assert!(matches!(state_from_elements(1.0, &Elements { a: bad, ..good }), Err(OrbitError::BadSemiMajorAxis(_))));
            assert!(matches!(state_from_elements(bad, &good), Err(OrbitError::NonPositiveMu(_))), "mu = {bad}");
        }
        assert!(matches!(state_from_elements(1.0, &Elements { e: -0.1, ..good }), Err(OrbitError::BadEccentricity(_))));
        assert!(matches!(state_from_elements(0.0, &good), Err(OrbitError::NonPositiveMu(_))));
        let (r, v) = state_from_elements(1.0, &Elements { a: -2.0, e: 1.5, ..good }).unwrap();
        assert!(r.is_finite() && v.is_finite());
    }

    #[test]
    fn rutherford_deflection_limits() {
        let mu = 1.0;
        // Impact parameter equal to a = μ/v² gives 90° deflection.
        assert_relative_eq!(hyperbolic_deflection(mu, 1.0, 1.0), PI / 2.0, max_relative = 1e-12);
        assert!(hyperbolic_deflection(mu, 1.0, 1e6) < 1e-5);
        assert_relative_eq!(hyperbolic_periapsis(mu, 1.0, 0.0), 0.0, epsilon = 1e-15);
        let q = hyperbolic_periapsis(mu, 2.0, 3.0);
        assert_relative_eq!(impact_parameter_for_periapsis(mu, 2.0, q), 3.0, max_relative = 1e-12);
        // A nearly head-on pass: q = b²/2a to leading order, where sqrt(a² + b²) − a rounded to zero.
        assert_relative_eq!(hyperbolic_periapsis(mu, 1.0, 1e-9), 5e-19, max_relative = 1e-12);
        assert_relative_eq!(impact_parameter_for_periapsis(mu, 1.0, 5e-19), 1e-9, max_relative = 1e-9);
    }

    /// At every Lagrange point the two gravitational pulls and the
    /// centrifugal term of the co-rotating frame cancel exactly.
    #[test]
    fn lagrange_points_are_equilibria() {
        for &(m1, m2) in &[(1.0, 1e-3), (1.0, 0.0123), (1.0, 0.3), (2.0, 1.0)] {
            let a = 1.7;
            let r1 = Vec3::new(0.3, -0.2, 0.0);
            let r2 = r1 + Vec3::new(a, 0.0, 0.0);
            let n2 = (m1 + m2) / (a * a * a); // G = 1
            let bary = (r1 * m1 + r2 * m2) / (m1 + m2);
            let pts = lagrange_points(r1, m1, r2, m2, Vec3::Z);
            for (k, p) in pts.iter().enumerate() {
                let g1 = (r1 - *p) * (m1 / (r1 - *p).norm().powi(3));
                let g2 = (r2 - *p) * (m2 / (r2 - *p).norm().powi(3));
                let centrifugal = (*p - bary) * n2;
                let residual = (g1 + g2 + centrifugal).norm() / n2 / a;
                assert!(residual < 1e-9, "m2/m1 = {}: L{} residual {residual}", m2 / m1, k + 1);
            }
            // L4 leads: it is 60° from both masses, ahead in the direction of motion (+y for a +z normal).
            assert_relative_eq!(pts[3].distance(r1), a, max_relative = 1e-12);
            assert_relative_eq!(pts[3].distance(r2), a, max_relative = 1e-12);
            assert!(pts[3].y > r1.y && pts[4].y < r1.y);
        }
        // Small-μ expansions: L1/L2 at (μ/3)^{1/3} from the secondary, L3 at −1 − 5μ/12.
        let mu = 1e-4;
        let [l1, l2, l3] = collinear_lagrange_points(mu);
        let hill = (mu / 3.0f64).cbrt();
        assert!(((1.0 - mu - l1) / hill - 1.0).abs() < 0.05, "{l1}");
        assert!(((l2 - 1.0 + mu) / hill - 1.0).abs() < 0.05, "{l2}");
        assert!((l3 - (-1.0 - 5.0 * mu / 12.0)).abs() < 1e-6, "{l3}");
    }

    /// The collinear points are saddles. The growth rate must be that of
    /// the linearised motion itself (integrated here, with no eigenvalue
    /// algebra in common with the function), and it must reach the known
    /// limits: `sqrt(1 + sqrt(28)) n` at L1 and L2, `sqrt(21μ/8) n` at L3.
    #[test]
    fn collinear_points_are_saddles_with_the_known_growth_rates() {
        let mu = 1e-5;
        let [l1, l2, l3] = collinear_lagrange_points(mu);
        let hill = (1.0f64 + 28.0f64.sqrt()).sqrt();
        assert!((collinear_lagrange_growth_rate(mu, l1) / hill - 1.0).abs() < 0.02, "L1 {}", collinear_lagrange_growth_rate(mu, l1));
        assert!((collinear_lagrange_growth_rate(mu, l2) / hill - 1.0).abs() < 0.02, "L2 {}", collinear_lagrange_growth_rate(mu, l2));
        let l3_rate = collinear_lagrange_growth_rate(mu, l3);
        assert!((l3_rate / (21.0 * mu / 8.0).sqrt() - 1.0).abs() < 0.02, "L3 {l3_rate}");

        // Integrate ξ'' − 2η' = (1 + 2c) ξ, η'' + 2ξ' = (1 − c) η from a generic
        // nudge (n = 1): once the growing mode dominates, the displacement
        // over a further interval T grows by e^{λT}.
        let mu = 1e-3;
        for (k, x, t1, t2) in [(1, collinear_lagrange_points(mu)[0], 10.0, 20.0), (3, collinear_lagrange_points(mu)[2], 200.0, 300.0)] {
            let c = (1.0 - mu) / (x + mu).abs().powi(3) + mu / (x - 1.0 + mu).abs().powi(3);
            let f = |s: [f64; 4]| [s[2], s[3], (1.0 + 2.0 * c) * s[0] + 2.0 * s[3], (1.0 - c) * s[1] - 2.0 * s[2]];
            let dt = 1e-3;
            let mut s = [1e-9, 0.0, 0.0, 0.0];
            let mut t = 0.0;
            let size = |s: [f64; 4]| (s[0] * s[0] + s[1] * s[1]).sqrt();
            let mut at_t1 = 0.0;
            while t < t2 - 0.5 * dt {
                let k1 = f(s);
                let k2 = f(std::array::from_fn(|i| s[i] + 0.5 * dt * k1[i]));
                let k3 = f(std::array::from_fn(|i| s[i] + 0.5 * dt * k2[i]));
                let k4 = f(std::array::from_fn(|i| s[i] + dt * k3[i]));
                s = std::array::from_fn(|i| s[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
                t += dt;
                if (t - t1).abs() < 0.5 * dt {
                    at_t1 = size(s);
                }
            }
            let measured = (size(s) / at_t1).ln() / (t2 - t1);
            let predicted = collinear_lagrange_growth_rate(mu, x);
            assert!((measured / predicted - 1.0).abs() < 1e-3, "L{k}: integrated {measured}, predicted {predicted}");
        }
    }

    #[test]
    fn corotating_velocity_matches_circular_motion() {
        let (m1, m2, a) = (1.0, 0.01, 2.0);
        let r1 = Vec3::ZERO;
        let r2 = Vec3::new(a, 0.0, 0.0);
        let n = ((m1 + m2) / (a * a * a)).sqrt();
        let v1 = Vec3::ZERO;
        let v2 = Vec3::new(0.0, n * a, 0.0);
        let pts = lagrange_points(r1, m1, r2, m2, Vec3::Z);
        let bary = r2 * (m2 / (m1 + m2));
        let v_bary = v2 * (m2 / (m1 + m2));
        for p in pts {
            let v = corotating_velocity(r1, v1, m1, r2, v2, m2, p);
            let expected = v_bary + Vec3::Z.cross(p - bary) * n;
            assert!((v - expected).norm() < 1e-12 * n * a, "{v} vs {expected}");
        }
    }

    #[test]
    fn conic_points_lie_on_the_orbit() {
        let mu = 1.0;
        // Ellipse: every sample has the same specific energy and closes on itself.
        let (r, v) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.2, 0.1));
        let pts = conic_points(mu, r, v, 200, 1e9);
        assert_eq!(pts.len(), 200);
        assert!((pts[0] - r).norm() < 1e-9);
        assert!((pts[199] - r).norm() < 1e-9);
        let a = elements_from_state(mu, r, v).elements.a;
        let p = elements_from_state(mu, r, v).elements.semi_latus_rectum();
        for q in &pts {
            let h = r.cross(v);
            assert!(q.dot(h).abs() < 1e-9, "in the orbital plane");
            // Conic equation r = p / (1 + e cos ν) ⇔ |q| + e_vec·q = p.
            let e_vec = (r * (v.norm_sq() - mu / r.norm()) - v * r.dot(v)) / mu;
            assert_relative_eq!(q.norm() + e_vec.dot(*q), p, max_relative = 1e-9);
            assert!(q.norm() <= a * 2.0 + 1e-9);
        }
        // Hyperbola: runs outward from the current point to about r_max.
        let (r, v) = (Vec3::new(2.0, 0.0, 0.0), Vec3::new(-0.3, 1.5, 0.0));
        let pts = conic_points(mu, r, v, 50, 20.0);
        assert!((pts[0] - r).norm() < 1e-9);
        assert_relative_eq!(pts[49].norm(), 20.0, max_relative = 1e-6);
        assert!(conic_points(mu, Vec3::X, Vec3::X, 10, 10.0).is_empty(), "radial orbit has no conic");
    }

    /// The Hill radius of a body is taken at its periapsis, which every
    /// conic has: for an ellipse that is `a(1 − e)`, for a hyperbola the
    /// `q = |a|(e − 1)` of the pass, for a radial fall zero (it goes
    /// through the primary). `nbody info`, `show` and the body editor fed
    /// `hill_radius` the elements with `|a|` and `e` clamped to 0.999, a
    /// radius off by the factor `1000 (e − 1)` for a hyperbola (2000 times
    /// too small at `e = 3`) and of `0.001 a` for a fall from rest.
    #[test]
    fn hill_radius_is_taken_at_the_periapsis_of_every_conic() {
        let (mu, m, big_m): (f64, f64, f64) = (1.0, 1e-3, 1.0);
        let factor = (m / (3.0 * big_m)).cbrt();
        let ellipse = elements_from_state(mu, Vec3::new(1.5, 0.0, 0.0), Vec3::new(0.0, 0.6, 0.0));
        assert_eq!(ellipse.kind, OrbitKind::Elliptic);
        let a = ellipse.elements.a;
        let e = ellipse.elements.e;
        assert_relative_eq!(hill_radius_at(ellipse.periapsis, m, big_m), hill_radius(a, e, m, big_m), max_relative = 1e-12);
        assert_relative_eq!(hill_radius(a, e, m, big_m), a * (1.0 - e) * factor, max_relative = 1e-12);
        // A hyperbola with e = 3 and q = 1: a = −0.5.
        let hyperbola = elements_from_state(mu, Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 2.0, 0.0));
        assert_eq!(hyperbola.kind, OrbitKind::Hyperbolic);
        assert_relative_eq!(hyperbola.elements.e, 3.0, max_relative = 1e-12);
        assert_relative_eq!(hyperbola.periapsis, 1.0, max_relative = 1e-12);
        let hill = hill_radius_at(hyperbola.periapsis, m, big_m);
        assert_relative_eq!(hill, factor, max_relative = 1e-12);
        // The signed elements agree; the clamped ones gave q/2000.
        assert_relative_eq!(hill_radius(hyperbola.elements.a, hyperbola.elements.e, m, big_m), hill, max_relative = 1e-12);
        let clamped = hill_radius(hyperbola.elements.a.abs(), hyperbola.elements.e.min(0.999), m, big_m);
        assert!(clamped < hill / 1000.0, "{clamped} against {hill}");
        // Released from rest: the periapsis is the primary itself.
        let radial = elements_from_state(mu, Vec3::new(0.0, 2.0, 0.0), Vec3::ZERO);
        assert_eq!((radial.kind, radial.periapsis), (OrbitKind::Elliptic, 0.0));
        assert_eq!(hill_radius_at(radial.periapsis, m, big_m), 0.0);
    }

    #[test]
    fn scale_lengths() {
        use crate::units::*;
        let hill = hill_radius(AU, 0.0167, M_EARTH, M_SUN);
        assert!((hill / 1.47e9 - 1.0).abs() < 0.02, "Earth Hill radius {hill}");
        let roche = roche_limit_rigid(R_EARTH, 5514.0, 3344.0);
        assert!((roche / 9.5e6 - 1.0).abs() < 0.02, "Moon rigid Roche limit {roche}");
        let p = kepler_period(G_SI * (M_SUN + M_EARTH), AU);
        assert!((p / YEAR - 1.0).abs() < 1e-3);
    }
}
