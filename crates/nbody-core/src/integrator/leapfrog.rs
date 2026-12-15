//! Kick–drift–kick leapfrog (velocity Verlet).
//!
//! ```text
//! v_{n+1/2} = v_n + a(x_n) Δt/2
//! x_{n+1}   = x_n + v_{n+1/2} Δt
//! v_{n+1}   = v_{n+1/2} + a(x_{n+1}) Δt/2
//! ```
//!
//! Second order, symplectic and time-reversible. One force evaluation per
//! step because `a(x_{n+1})` is cached for the next step's first kick.

use super::{IntegratorKind, Splitting};

pub const LEAPFROG: Splitting = Splitting { kind: IntegratorKind::Leapfrog, kick_first: true, kicks: &[0.5, 0.5], drifts: &[1.0] };
