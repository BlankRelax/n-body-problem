# Physics and numerics notes

This document records the equations the code implements and the choices
behind them, with pointers to the source. It assumes a reader comfortable
with classical mechanics; the README has the plain-language version.

## 1. Equations of motion

For `N` point masses the Hamiltonian is

```
H = Σ_i p_i² / (2 m_i)  −  Σ_{i<j} G m_i m_j / |q_i − q_j|
```

so that

```
a_i = −G Σ_{j≠i} m_j (q_i − q_j) / |q_i − q_j|³
```

With a Plummer softening length `ε` the pair term becomes
`−G m_i m_j / sqrt(r² + ε²)`, whose gradient is the force actually evaluated
(`force/mod.rs`, `force/direct.rs`). The force and potential are therefore
exactly conjugate and `K + U` is an exact invariant of the softened system,
which is what `diagnostics.rs` monitors. `ε = 0` is the default for planetary
systems: finite-size collisions are handled geometrically instead, so the
singularity is never reached.

**Shell theorem.** The gravitational field outside a spherically symmetric
mass distribution equals that of a point mass at its centre. Every body here
is a stack of concentric uniform shells (`structure.rs`), so the layered
structure changes only its radius, moment of inertia and merger behaviour,
never the orbital dynamics. This is exact, not an approximation.

## 2. Integrators (`integrator/`)

The Hamiltonian is separable, `H = T(p) + U(q)`, so the flow can be split
into exact kicks `p ← p − ∇U Δt` and drifts `q ← q + p/m Δt`. Compositions of
these are *symplectic maps*: they preserve phase-space volume and, by
backward-error analysis, exactly conserve a modified Hamiltonian
`H̃ = H + O(Δt^k)`. The energy error therefore stays bounded for
exponentially long times rather than growing secularly, which is why
symplectic schemes are the standard for long orbital integrations
(Wisdom & Holman 1991; Hairer, Lubich & Wanner 2006).

| scheme | order | force evals / step | notes |
|--------|-------|--------------------|-------|
| Leapfrog KDK | 2 | 1 | time-reversible; the workhorse for collisionless N-body |
| Yoshida (1990) | 4 | 3 | triple-jump composition `S₂(w₁h) S₂(w₀h) S₂(w₁h)`, `w₁ = 1/(2−2^{1/3})`, `w₀ = 1 − 2w₁`; the middle stage runs backwards in time |
| PEFRL (Omelyan, Mryglod & Folk 2002) | 4 | 4 | position-extended Forest–Ruth-like; coefficients optimised for the smallest error constant |
| RK4 | 4 | 4 | not symplectic; included as the control: its energy error grows linearly |

The three symplectic schemes are one table-driven composition
(`integrator::Splitting`): each is its list of kick and drift coefficients,
applied alternately with a force evaluation after every drift that a kick
follows. The opening kick of a kick-first scheme (leapfrog, Yoshida) reuses
the acceleration the previous step's closing evaluation left in the cache,
which is why those cost one evaluation fewer than they have kicks, while
PEFRL ends on a drift and pays for all four every step
(`force_evaluation_counts_match_the_table` checks that K steps cost exactly
K times the table's count, plus one to warm the cache for the kick-first
schemes).

`integrator/mod.rs` contains convergence tests that verify the observed
orders on an eccentric Kepler orbit and that RK4 drifts while the symplectic
schemes do not.

**Adaptive steps.** `TimestepPolicy::Adaptive` sets
`Δt = η · min_{i<j} sqrt((r_ij² + ε²)^{3/2} / (G (m_i + m_j)))`, i.e. a
fraction of the shortest local two-body dynamical time `1/ω`. A state-
dependent step breaks exact symplecticity (the map is no longer the flow of a
fixed modified Hamiltonian), but for the few-body close encounters of
projectile mode it is far better than a fixed step that is either wasteful
far away or unresolved at periapsis. Measured on the `projectile-capture`
preset (release build, the projectile followed for 120 years and the error
checked after every step), the maximum |ΔE/E| is 2.4e-12, reached as the
projectile passes Jupiter 32 years in and is captured; by the end of the
run it is back to 2e-13 (README §4).

The dynamical time is a pair quantity, `1/t² = G (m_i + m_j) / (r_ij² +
ε²)^{3/2}`, and the direct force kernel has `(r_ij² + ε²)^{-3/2}` in hand for
every pair, so it gathers `max_{i<j} (m_i + m_j)/(r_ij² + ε²)^{3/2}` in
passing (`force::PairStats`, one multiply and one compare per pair) and
the policy reads `t_min = 1/sqrt(G · max)` from it. Leapfrog and Yoshida
end each step with a force evaluation at the final positions, so for them
an adaptive run costs no second pass over the pairs; PEFRL and RK4 (whose
last evaluation is elsewhere, so they are not asked to gather statistics
they would throw away) and the tree (which does not visit every pair) fall
back to `force::min_dynamical_time`, itself written to minimise
`t⁴ = r⁶/m²` with no square root per pair. The two agree to round-off
(`adaptive_steps_reuse_the_force_kernel_pair_statistics`).

The step is clamped to `[dt_min, dt_max]` and, whatever `dt_min` says, never
falls below `4 ε_mach |t|` (`simulation::clock_resolution`): in a near
head-on encounter with `dt_min = 0` the formula can otherwise ask for steps
smaller than the spacing of floating-point numbers around the current time,
so that `t + Δt == t` and the bodies move while the clock stands still. A
fixed step has the same floor: one smaller than that spacing (`dt 1e-20`
typed for `1e-2` in the shell, a year in) added nothing to the clock, step
after step, and `run_until` never returned; it is taken at the clock's
resolution instead, so the run creeps on at the smallest step the clock
can show (`last_dt`) rather than spinning in place
(`fixed_steps_below_the_clock_resolution_still_advance_the_clock`).
Scenario files, `nbody run --dt` and the shell's `dt` / `adaptive` commands
reject non-positive steps and `dt_min > dt_max` with an error
(`TimestepPolicy::validate`). An infinite `dt_max` is allowed (it is the
default), and then nothing may bound the step: with fewer than two bodies
or `G = 0` there is no dynamical time, and unless two bodies are closing
on each other the step is infinite. The motion is free then, so any finite
step is exact: `run_until` and the GUI's frames cover what is left of
their interval in one step, while `Simulation::step` takes none rather
than kick and drift by infinity (`unbounded_adaptive_steps_are_never_taken`).

`run_until` (and so each of `nbody run`'s samples and the shell's `run`)
shortens the last step of an interval to land on its end. The clock is a
sum of steps and gathers rounding as it goes, so after the last whole step
of an interval that is a whole number of fixed steps it can still be a few
parts in 10¹⁰ of a step short of the end; covering that sliver used to
take a step of its own, with all its force evaluations. A step that would
leave less than a millionth of itself to go (`simulation::SLIVER`) is
stretched to the end instead (`Simulation::step_toward`), a change no
integrator can tell from the step it replaces
(`intervals_of_whole_steps_take_no_sliver_steps`).

**Time-to-contact clamp.** Overlaps are only looked for at the end of a
step, so a pair whose relative displacement per step exceeds its size can
pass straight through each other between two checks. Neither policy guards
against this by itself: a fixed step is whatever the scenario says, and
`η · t_dyn` depends on separation and mass but not on approach speed, so at
contact the relative displacement per step is `η √2 · v / v_esc` contact
separations, a whole one already at `v ≈ 70 v_esc` for `η = 0.01`. When
collisions are enabled, `choose_dt` therefore shortens either policy's step
to

```
min over closing pairs (r_ij · v_ij < 0) of max(d_ij − R_i − R_j, (R_i + R_j)/4) / |v_ij|
```

whenever that is shorter (`collision::time_to_contact`). The gap over the
full relative speed is a lower bound on the straight-line time to contact,
so the shortened step ends with the pair at most touching, and the clamp
bites only in the last step before a contact. The quarter-separation term
stops a pair resting against each other, or closing slowly, from demanding
ever smaller steps, and the step is never shortened by more than a factor
of 1000 (`simulation::CONTACT_STEP_FLOOR`) nor below the clock resolution;
it may, though, go below an adaptive policy's `dt_min`, which bounds only
the dynamical-time estimate, and an infinite step is cut to the time to
contact itself, as a thousandth of it would still be infinite. The test
`fast_head_on_pairs_do_not_tunnel_through_each_other` fires a pair at
twenty times its escape speed with a fixed step of ten contact separations
and with `η = 1`, and requires exactly one merger either way.

Neither this clamp nor the end-of-step overlap test visits every pair.
Both are sort-and-sweep passes along `x` over the integrator's state arrays
(`collision::PairScanner`): the body order sorted by `x` is kept from step
to step, so re-sorting it is close to linear, and for each body only the
bodies within reach along `x` are examined, where the reach is the body's
radius plus the largest radius present for an overlap and, for the clamp,
that plus the distance the two fastest bodies could close within the step.
The sweeps give exactly the lists and times of the all-pairs functions
`detect_overlaps` and `time_to_contact` (tested against them on a dense
random cloud), at O(N) per step for a well-separated system; a step in
which pairs do overlap hands the list straight to the resolver instead of
scanning again.

## 3. Barnes–Hut tree (`force/barnes_hut.rs`)

An octree is rebuilt at every force evaluation, in an arena the simulation
keeps from one evaluation to the next (`force::ForceWorkspace`), sized for
the roughly `4N` nodes a random cloud needs so that, once it has grown,
nothing is allocated per evaluation; a node keeps a bit for each child that
holds a body, so opening it puts just those on the traversal stack without
reading the eight children (on eight further cache lines, about half of
them empty in a random cloud), which saves 7% of a 1000-body evaluation and
16% of a 4000-body one. Each node stores its total
mass and centre of mass; a body interacts with a node as a single monopole
when the opening criterion `s / d < θ` holds (`s` the node width, `d` the
distance to its centre of mass), otherwise the node's children are visited.
A node that contains the body itself is always opened: the body and the
node's centre of mass both lie inside the cube, whose diagonal is `s √3`,
so for `θ > 1/√3` the distance test alone could accept it and the body
would feel its own mass (the test
`a_node_containing_the_body_is_never_accepted` puts a light body and one a
thousand times heavier in opposite corners of the root cube at `θ = 0.7`).
Cost is `O(N log N)` with a controllable error: with `θ = 0.5` the RMS
relative force error on a random cloud is ~1e-2, with `θ = 0` the result is
identical to direct summation (tested). An opening angle that is negative,
NaN or infinite is refused when a scenario is built or the shell's `force
bh,theta` is given (`ForceMethod::validate`): the criterion squares `θ`, so
a negative one acted as its absolute value while every report and saved
file carried the sign, NaN opened every node and infinity accepted every
node the body itself does not lie in, each without a word. Each body's
traversal only reads the
finished tree, so native builds with the crate's `parallel` feature (the CLI)
spread the traversal of 256 or more bodies over a thread pool, each thread
with its own stack; a body's terms are summed in the same order on any
thread, so the result equals the single-threaded one bit for bit (tested on
a 1000-body cloud). Because the tree force is not exactly
antisymmetric, momentum is conserved only to the force-error level; the
Plummer-cluster preset shows this as a ~1e-4 momentum drift per crossing
time.

## 4. Collisions (`collision.rs`)

Two spheres collide when `|r_ij| < R_i + R_j`. Three resolutions exist:

* **Merge** conserves mass and momentum exactly. The remnant is placed at the
  centre of mass; its structure is the *differentiated* union of both bodies:
  every material keeps its volume and the shells are re-stacked densest-first,
  so iron sinks to the core and ice floats to the surface. The system's
  mechanical energy `K + U` changes by the lost relative kinetic energy
  `−½ μ v_rel²` (μ the reduced mass) *plus* the removed pair potential
  `+G m_i m_j / d`, which becomes internal binding energy of the remnant.
* **Bounce** applies the impulse `J = −(1 + e) (v_rel·n) / (1/m_i + 1/m_j)`
  along the contact normal `n`, with `e = sqrt(e_i e_j)` the geometric mean of
  the materials' coefficients of restitution, then separates the spheres. The
  impulse removes the fraction `1 − e²` of the kinetic energy of relative
  motion along the normal; the separation, from the overlapped `d` out to
  `D = R_i + R_j`, adds the potential energy `G m_i m_j (1/d − 1/D)`, small
  when the step resolves the approach. Both are in the event's `ΔE`. The
  separation leaves the surfaces clear of each other by a part in 10¹² of
  the larger of `D` and the pair's distance from the origin, rather than
  exactly touching: found overlapping again by rounding in the same pass, a
  bounced pair (now slower than escape) would be merged on the spot in
  Physical mode, and whether a hit-and-run falls back for hours or merges at
  once must not depend on an ulp. The rounding is that of the positions
  themselves, a few parts in 10¹⁶ of their magnitude, which is why the
  clearance cannot be a fraction of `D` alone for an impact far from the
  origin (`a_bounce_leaves_the_pair_clear_of_each_other` checks a pair two
  hundred thousand contact separations out as well as one at the origin).
* **Physical** (default) follows the regime map of Leinhardt & Stewart (2012):
  impacts slower than the mutual escape speed `sqrt(2G(m_i+m_j)/(R_i+R_j))`
  always merge; faster impacts merge when non-grazing and hit-and-run (bounce)
  when grazing, with the grazing boundary `sin θ > R_target / (R_target +
  R_projectile)`, the angle at which the projectile's centre passes the
  target's surface (30° for equal spheres, 41° for Theia on the proto-Earth),
  so a fast impact merges at any angle below that and not only head-on.
  Catastrophic disruption and fragmentation are not modelled.

  A hit-and-run is resolved as the bounce above, so it only frees the
  projectile when the pair is left unbound. The relative speed after the
  bounce is `v sqrt(e² cos² θ + sin² θ)`, below the escape speed whenever
  `v < v_esc / sqrt(e² cos² θ + sin² θ)` (1.26 v_esc at 45° with e = 0.51),
  and the pair is then bound on an orbit whose periapsis lies inside the
  target (the projectile left the surface moving outward), so it falls back
  and the second contact, at a speed below escape since the pair is bound,
  merges. That is the *graze-and-merge* of Leinhardt & Stewart (2012,
  section 5.1: the bodies "hit, separate as nearly intact bodies with
  decreased velocity, and then merge upon a second collision"), emerging
  from the two rules rather than imposed as a fitted transition speed; its
  upper edge is set by the restitution. The giant-impact preset, a tenth of
  an Earth mass at 45° and 1.04 v_esc, is the canonical Moon-forming impact
  (Canup 2004 favoured an angle near 45°, a speed at infinity below 4 km/s
  and an impactor of 0.11 to 0.14 Earth masses) and does exactly this: a
  bounce 6.4 h into the run (9.5 against 9.1 km/s, e = 0.51) that leaves
  the pair at 0.83 v_esc, then the merger at 11.1 h (7.6 km/s, 63°), two
  entries in the collision log (`giant_impact_bounces_then_merges`).

Overlaps are found at the end of a step, when the centres are already inside
`D = R_i + R_j`. The speed and angle that the regime decision uses, and that
the event reports, are those *at contact*, backed out of the overlapped state
through the pair's conserved two-body energy and angular momentum
`h = |r × v|` per unit reduced mass:

```
v_c² = v² − 2G(m_i + m_j)(1/d − 1/D),   sin θ_c = h / (D v_c)
```

The present values would bias both towards hit-and-run: the pair has fallen
deeper into its mutual well since contact, and `h = d v sin θ` is fixed
while `d v` has grown (by `D/d` for `v ≫ v_esc`, by `sqrt(D/d)` near
`v_esc`). The time-to-contact clamp of section 2 keeps `d` close to `D` in
the first place.

A merger also removes the pair's orbital angular momentum about its centre
of mass, `μ r_rel × v_rel`, which becomes spin of the remnant; spin is not
modelled, so that part of `L` leaves the simulation (a bounce changes `L`
only through the positional correction that separates the spheres). The
conservation tracker books every event's `ΔE` and `ΔL`, so the reported
energy and angular-momentum errors are purely numerical.

An event's `ΔE` and `ΔL` are worked out from the bodies it touched: their
kinetic energies and orbital angular momenta, and the potential terms
between them and every other body (after a merger, the survivor's against
the rest of the system, since it has moved to the pair's centre of mass).
That is O(N) per event instead of two sums over every pair, and equals the
change of the system totals to round-off
(`event_bookkeeping_matches_the_system_totals`). The simulation's log folds
a pair that keeps bouncing into one entry: a resting contact in Bounce mode
is pulled back into overlap by gravity every step and bounces again, so the
entry carries the count of bounces, the time of the last one and the summed
`ΔE` and `ΔL`, and `Simulation::collision_count` counts every event
(`resting_contact_is_logged_as_one_entry`).

The overlapping pairs of a step are resolved in one pass, in index order,
and a body may be in two of them at once. Its first bounce moves it, by the
overlap split by inverse mass, and can push it clear of the second body
before that pair's turn; the pair is then passed over rather than resolved,
since the contact quantities above would be backed out of a contact that
has not happened and the impulse (or, in Physical mode, a merger of a pair
below the escape speed) applied across a gap. If the two still close, the
next step's overlap scan finds them when they touch
(`a_pair_an_earlier_bounce_has_separated_is_not_resolved`). A merger ends
the pass instead, as it renumbers the bodies: the overlaps are detected
afresh and the pass repeated until none that approaches remains.

## 5. Keplerian machinery (`orbit.rs`)

State ↔ element conversions use the standard perifocal frame with the
rotation `R_z(Ω) R_x(i) R_z(ω)`. Circular and equatorial degeneracies are
handled explicitly (argument of latitude / true longitude), and so is the
radial one: the conic is told by the sign of the specific energy, so a
body released from rest, with `e = 1` and no angular momentum, is on the
degenerate ellipse `a = −μ/2ε` with its apoapsis where it starts and a
period of twice the fall time, not on a parabola; only an energy that
vanishes against `μ/r` is parabolic, and the apoapsis is taken as
`a(1 + e)`, which the radial ellipse has where `p/(1 − e)` is 0/0. With
`μ = 0` (a system of `G = 0`) the path is a straight line, the limit
`e → ∞`: `a` is zero, the periapsis is the line's closest point to the
focus, `h/v` away, and the angles are taken from the direction of the
eccentricity vector, `v² r_⊥/μ`, whose length is infinite
(`without_gravity_the_elements_are_those_of_a_straight_line`). Kepler's
equation is solved by Newton iteration in both the elliptic (`E − e sin E =
M`) and hyperbolic (`e sinh H − H = M`) forms. The elliptic iteration starts
at `E = π` for `e ≥ 0.8`, from which it converges for every `e < 1`. The
hyperbolic one starts at the smallest of three upper bounds on the root,
`M/(e − 1)` (from `e sinh H − H ≥ (e − 1) H`, tight for an `e` well above
one), `(6M/e)^{1/3}` (from `e sinh H − H ≥ e H³/6`, tight while `H` is
small) and `asinh(M/e) + ln 2` (tight for a large `M`): `f(H) = e sinh H −
H − M` is increasing and convex for `H > 0`, so from there every Newton
step is smaller than the last and the iteration stops when a step no
longer shrinks. The first bound was the only start it used before, for
`|M| ≤ 1`, and it grows without bound as `e → 1`: at `e = 1 + 10⁻⁹` and
`M = 0.5` it is 500, from which the steps crept down by about one per
iteration and ran out far from the root, and at `M = 0.9` it is 900, where
`sinh` overflows and the iteration ended in NaN, so a near-parabolic comet
given by its mean anomaly in a scenario file was placed on its asymptote
or at NaN (`hyperbolic_kepler_equation_is_solved_near_the_parabolic_limit`,
`a_near_parabolic_hyperbolic_orbit_is_placed_by_its_mean_anomaly`). Scale
lengths provided:

* Hill radius `a(1−e)(m/3M)^{1/3}`, that is `q (m/3M)^{1/3}` at the periapsis
  `q`, the form (`hill_radius_at`) the reports use so that a hyperbolic or
  radial orbit, whose `a` is negative or whose `e` is one, gets the radius
  of its closest approach,
* Laplace sphere of influence `a (m/M)^{2/5}`,
* rigid Roche limit `R_p (2ρ_p/ρ_s)^{1/3}` and fluid limit `2.44 R_p (ρ_p/ρ_s)^{1/3}`,
* hyperbolic periapsis `q = sqrt(a² + b²) − a` with `a = μ/v∞²`,
* Rutherford deflection `θ = 2 atan(μ / (b v∞²))`,
* gravitationally focused cross-section `π R² (1 + v_esc²/v∞²)`.

### Lagrange points

For a pair on a circular orbit, `collinear_lagrange_points(μ)` solves

```text
x − (1−μ)(x+μ)/|x+μ|³ − μ(x−1+μ)/|x−1+μ|³ = 0
```

for L1, L2 and L3 in barycentric units of the separation (`μ = m₂/(m₁+m₂)`,
m₁ at `−μ`, m₂ at `1−μ`) by bisection on the three intervals where the
function is monotonic; L4 and L5 complete equilateral triangles with the
pair, L4 leading. `lagrange_points` turns these into world positions for
any pair and orbit normal (for an eccentric pair they are the points of
the osculating circular problem), and `corotating_velocity` gives the
velocity `v_cm + ω × (r − r_cm)` that parks a test mass there. L4/L5 are
linearly stable for `μ < (1 − sqrt(23/27))/2 ≈ 0.0385` (Routh); the
`lagrange_points` preset checks this numerically for the Sun–Jupiter pair
and watches the collinear probes leave. L4 and L5 are maxima of the
effective potential, not minima: a displaced body starts to roll away and
the Coriolis term `2ω × v` of the rotating frame bends its path into a
loop about the point, which only closes while `μ` is small. The collinear
points are saddles. Linearised about a point `x` on the axis, the motion
obeys `ξ'' − 2η' = (1 + 2c) ξ`, `η'' + 2ξ' = (1 − c) η` with
`c = (1−μ)/|x+μ|³ + μ/|x−1+μ|³`, so a displacement grows as `e^{λnt}`
with `λ` the positive root of `λ⁴ + (2 − c)λ² + (1 + 2c)(1 − c) = 0`
(`collinear_lagrange_growth_rate`; `c > 1` at all three points, so the
root exists). In the small-`μ` limit `λ = sqrt(1 + sqrt(28)) ≈ 2.508` at
L1 and L2 and `λ ≈ sqrt(21μ/8)` at L3; for the Sun–Jupiter pair the exact
values give e-folding times of 0.70, 0.80 and 38 years at L1, L2 and L3
(doubling times 0.49, 0.56 and 26 years, which the GUI quotes). The GUI
draws L1–L5 for a chosen pair and can turn the view with it, which is the
frame in which tadpole and horseshoe orbits (`co-orbital` preset) take
their shapes.

## 6. Projectile mode (`projectile.rs`)

An interloper is specified by its excess speed `v∞`, impact parameter `b`
and approach direction. Relative to the system's barycentre and total mass
the incoming leg is a two-body hyperbola with

```
a = μ/v∞²,   e = sqrt(1 + b²/a²),   p = b²/a,   q = p/(1+e)
```

`approach_geometry` evaluates it at the chosen start distance `d` on the
incoming branch: `e cos ν` from the conic equation `r = p/(1 + e cos ν)`,
`e sin ν` as the root of `e² − (p/d − 1)² = (e − 1 + p/d)(e + 1 − p/d)`,
the velocity from the two integrals of the motion (the angular momentum
`b v∞` gives the transverse speed `b v∞ / d`, the energy `½ v∞²` the speed),
and a rotation that maps the asymptote direction onto the requested
approach direction and the asymptote's offset `r_⊥ = v̂ × h / |v|` onto the
requested offset direction. The hyperbolic Kepler equation then gives the
flight time to periapsis, with the anomaly taken from `r = a(e cosh H − 1)`
as `cosh H − 1 = (d − q)/(a e)`, which `presets::projectile_capture_with_lag`
uses to phase Jupiter so that it is at a chosen angle from the periapsis
point when the projectile arrives. Each of those forms is chosen to stay
exact as `b → 0`, where the hyperbola closes up on a straight fall and
`e − 1` (taken as `(b/a)²/(1 + e)`), `1 + e cos ν` and `sqrt(μ/p)` are lost
or infinite: evaluated the usual way, a projectile aimed within 1e-6 au of
the Sun's centre at 1 au/yr (`b` of 2.5e-8 `a`) started with its energy
23% and its angular momentum 31% off, bound from 4e-7 au (1e-8 `a`) down,
and its flight time read as half the true one, or as zero, so the run was
given the 100-unit floor rather than three flight times. A head-on shot is
the same formulas' limit, the radial fall's time in closed form where
Simpson's rule gave it to a few parts in a million, and with `μ = 0` the
path is the straight line `e → ∞` leaves
(`a_nearly_head_on_approach_keeps_its_energy_angular_momentum_and_time`).
`approach_of` is that geometry for a projectile
spec at a system, from the start distance given or the default
(`default_start_distance`: ten times the system's extent, a hundred times
the largest radius, three times the periapsis and the impact parameter,
whichever is largest); `inject` starts the projectile on its state, the
reports and the GUI's panel quote its periapsis, flight time and
deflection, and a run told no time to give up after gets three of that
flight time, or 100 time units if that is more (`default_max_time`): the
Solar System preset's default start lies 300 au out, 226 years at 1 au/yr,
and an ejection is declared only once the projectile has gone back out
past its start distance.

**Why capture needs a third body.** In the two-body problem energy is
conserved along the hyperbola, so a body arriving with `v∞ > 0` leaves with
the same `v∞`. Only an exchange of energy with another body (a planet) can
drive the specific energy

```
ε = ½ |v − v_cm|² − (M + m)/M · Σ_j G m_j / |r − r_j|
```

negative, where `v_cm` is the velocity of the other bodies' barycentre, `M`
their total mass and `m` the projectile's. The factor `(M + m)/M` makes ε
the energy of the relative motion per unit reduced mass, which for a single
other body is exactly `½ v_rel² − G(M + m)/r`: the quantity conserved along
the approach hyperbola, so that ε = ½ v∞² at injection, and the one whose
sign agrees with the elements the tracker reports (computed with
`μ = G(M + m)`). For a planet-mass projectile the factor is within a part in
a thousand of one; it matters for a stellar interloper. The tracker therefore

* suspends all verdicts while the projectile is within three Hill radii of
  any secondary (its energy is then dominated by that body's local well and
  its barycentric radial motion is meaningless);
* declares **Captured** once it is past periapsis, clear of every secondary
  and `ε < 0`: energy changes only in encounters, so it will come back.
  `run_projectile` (and so `nbody projectile` and every sweep cell) stops
  at that verdict; the GUI and the shell run on, and the tracker keeps
  following the projectile, counting its orbits, keeping its elements
  current and suspending the verdict again at each pass by a secondary,
  so a later encounter can still eject it or merge it (only those two
  verdicts end the tracking);
* withholds that verdict after a hit-and-run bounce. The bounce turns the
  radial motion outward like a periapsis passage, but the projectile is
  then bound to the body it struck on an orbit whose periapsis lies inside
  that body (it left the surface with an outward radial velocity), so it
  falls back and hits again. While the osculating two-body periapsis about
  that body is below the contact separation the outcome stays *in flight
  (rebounding)* and the run continues to the second contact, which, at a
  speed below the escape speed since the pair is bound, merges them in
  Physical mode; a rebound fast enough to leave the projectile unbound from
  that body is judged by the ordinary rules (in a two-body preset, an
  escape). The giant-impact preset does exactly this
  (`giant_impact_bounces_then_merges`);
* declares **Ejected** once `ε > 0`, it is receding and it has passed its
  start distance, reporting the outgoing `v∞` and the deflection angle;
* reports **Merged** from the collision log;
* lists which original members were themselves unbound by the visit
  (worked out from the current state when a report asks for it, in one
  pass over the pairs for all of them, not kept up to date every step).

The scan in `presets.rs` (`scan_capture_lag`) shows the three regimes as
Jupiter's phase is varied: a pass in front of Jupiter brakes the rogue
planet into a bound heliocentric orbit, a direct hit merges, and a pass
behind slingshots it out faster than it arrived. The regression test
`jupiter_encounter_regimes` pins one representative of each.

### Launches from a point

`inject_at` creates a projectile at an explicit position and velocity
instead of on an approach hyperbola (the GUI's click-to-aim). The tracker
is the same; its "incoming" `v∞` is the excess speed implied by the launch
energy (zero when the launch is already bound), a launch that is not moving
inward counts as having passed periapsis, and an escape is declared once
the projectile has receded beyond the larger of its launch distance and
three times the system's extent.

## 7. Units

Everything internal is SI. Scenario files declare a unit system (for
instance au, solar masses and years, in which `G ≈ 4π²`) and are converted
on load; outputs are converted back. The gravitational constant is a field
of the system, so textbook problems with `G = 1` are expressed by overriding
it in the scenario. A `g` that is negative, infinite or NaN is refused when
the file is built (`Scenario::build`, `a_negative_g_is_refused`); zero is
allowed, and every body then flies straight on.

## References

* Barnes, J. & Hut, P. (1986), *Nature* 324, 446.
* Aarseth, S. J., Hénon, M. & Wielen, R. (1974), *A&A* 37, 183 (Plummer sampling).
* Canup, R. M. (2004), *Icarus* 168, 433 (the canonical Moon-forming impact).
* Chenciner, A. & Montgomery, R. (2000), *Ann. Math.* 152, 881 (figure eight).
* Hairer, E., Lubich, C. & Wanner, G. (2006), *Geometric Numerical Integration*, Springer.
* Leinhardt, Z. M. & Stewart, S. T. (2012), *ApJ* 745, 79 (collision regimes).
* Omelyan, I. P., Mryglod, I. M. & Folk, R. (2002), *Comput. Phys. Commun.* 146, 188 (PEFRL).
* Šuvakov, M. & Dmitrašinović, V. (2013), *Phys. Rev. Lett.* 110, 114301 (periodic three-body orbits).
* Szebehely, V. & Peters, C. F. (1967), *AJ* 72, 876 (Pythagorean problem).
* Toomre, A. & Toomre, J. (1972), *ApJ* 178, 623 (galactic bridges and tails).
* Wisdom, J. & Holman, M. (1991), *AJ* 102, 1528 (symplectic maps for N-body).
* Yoshida, H. (1990), *Phys. Lett. A* 150, 262.
