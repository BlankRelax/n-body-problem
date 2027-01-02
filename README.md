# n-body-problem: Newtonian gravity for layered, colliding worlds

A Rust simulator for the gravitational N-body problem that lets you build a
planetary system body by body, change each body's mass, radius, material and
internal layering, watch it evolve with symplectic integrators, and fire
projectiles at it from infinity to see whether they are **captured**,
**ejected** or **swallowed**, and whether they knock a planet out on the way.

It ships as three crates:

| crate | what it is |
|-------|------------|
| `nbody-core` | the physics library (no UI dependencies) |
| `nbody-cli` | the `nbody` command-line driver with an interactive shell |
| `nbody-gui` | an interactive window (`nbody-desktop`) and, compiled to WebAssembly, the same app in a web page |

Everything is Newtonian point-mass gravity with finite-size spheres for
collisions. There is no relativity, no tides, no spin dynamics, no
fragmentation; see [Limitations](#9-limitations) for the honest list.

---

## Contents

1. [Quick start](#1-quick-start)
2. [The physics in plain language](#2-the-physics-in-plain-language)
3. [Projectile mode](#3-projectile-mode)
4. [The numerics](#4-the-numerics)
5. [Scenario files](#5-scenario-files)
6. [Command-line reference](#6-command-line-reference)
7. [The GUI](#7-the-gui)
8. [Tour of the code](#8-tour-of-the-code)
9. [Limitations](#9-limitations)
10. [How we know it works](#10-how-we-know-it-works)

---

## 1. Quick start

You need a Rust toolchain (`rustup`, stable). Then:

```sh
git clone https://github.com/BlankRelax/n-body-problem.git
cd n-body-problem
cargo build --release            # builds nbody (CLI) and nbody-desktop (GUI)

# Integrate the Solar System for 12 years and report energy drift and orbital elements
./target/release/nbody run solar-system

# Fire a rogue Earth-mass planet at Jupiter and see what happens to it
./target/release/nbody projectile projectile-capture

# Map capture / merger / ejection over impact parameter and speed
./target/release/nbody sweep projectile-capture --b 19:24:41 --v-inf 0.5:2:4

# Open the interactive window
./target/release/nbody-desktop
```

`nbody preset` lists the 24 built-in scenarios, grouped as:

| group | presets |
|-------|---------|
| Solar System | `solar-system`, `inner-solar-system`, `earth-moon`, `trappist-1` |
| Lagrange points | `lagrange-points` (Sun, Jupiter, probes at L1–L5, Trojan swarms), `co-orbital` (tadpole and horseshoe orbits), `lagrange-triangle` (the equilateral solution) |
| Choreographies | `figure-eight` and the Šuvakov–Dmitrašinović orbits `butterfly`, `moth`, `dragonfly`, `yin-yang`, `goggles` |
| Chaos | `pythagorean`, `sitnikov` |
| Rosettes | `klemperer` (five stars on a pentagon), `rosette` (eight petals of eccentric orbits) |
| Stars and galaxies | `binary-planet`, `kepler-16` (circumbinary planet), `plummer`, `galaxy-collision` (tidal tails) |
| Projectiles and impacts | `projectile-capture`, `projectile-flyby`, `giant-impact` (Theia grazes the proto-Earth, falls back and merges) |

`nbody repl` opens a shell where you can `add`, `set`, `run`, `projectile`
and `save` interactively; a body whose name has a space in it, such as the
`klemperer` preset's `Star 1`, is addressed in quotes.

### In the browser

The GUI also compiles to WebAssembly and runs in any browser with WebGL2
(it is live at [hassaanmirza.co.uk/n-body](https://hassaanmirza.co.uk/n-body)).
You need the `wasm32-unknown-unknown` target and `wasm-bindgen-cli` at
exactly the version pinned in `crates/nbody-gui/Cargo.toml`:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.129 --locked
node scripts/build.mjs      # dist/ (a static site) and dist-single/n-body-problem.html
node scripts/check.mjs      # opens both in a headless Chromium and fails on any console error
WINDOW=390x844 node scripts/check.mjs   # the same at a phone's size
```

The script builds with the `wasm-release` cargo profile, which is the
release profile with the function-name section stripped; the web build
also leaves out eframe's accesskit feature, which its web backend does not
implement (together about an eighth of the module). A plain `--release`
build keeps the names for browser dev tools.

`scripts/check.mjs` serves `dist/` and `dist-single/` over HTTP and opens
both pages in Playwright's headless Chromium (`npm install playwright &&
npx playwright install chromium` where it is not installed). A page
passes when the simulator is up with a sized canvas and the interface
drawn on it, when the picture has changed after a second of running (the
check presses space, so the keyboard reaches the canvas and the
integration loop is live), and when nothing has been written to the
console at the error or warning level, no exception has gone uncaught and
no request has failed; a build that is missing its module, or a binding
that starts printing a deprecation notice, fails it within a few seconds.
On the static site the check then calls the module's `stop()` and
`start()` from the page, as a site that embeds the build does when it
swaps its content: `stop()` must leave the container empty, two `start`s
made at once must leave one simulator, and that one must run.
`WINDOW=<width>x<height>` opens the pages in a window of that size instead
of Playwright's 1280×720: at a phone's `390x844` the side panels start
hidden and the top bar wraps onto several rows, and the same checks
apply. Every push and pull request runs the formatter, clippy on both
targets, the tests, the web build and the check at both sizes
(`.github/workflows/ci.yml`).

`dist/` is a static site: serve it from any web server, or embed the module
elsewhere by importing `pkg/nbody_gui.js` and calling its exported
`start(container)`. Its promise rejects if the browser has no WebGL2, and
the container is then left as it was, so the page's own fallback text can
show. `stop()` takes the simulator down again (listeners, animation loop,
canvas), and `start` on a page that already has one stops that one first,
so a page that swaps its content in place can start and stop it freely,
without waiting for the promise: a `stop()` or another `start` made before
it settles cancels the earlier `start`, which then resolves having left
nothing behind (as when a page is left as soon as it is entered, or React
mounts, unmounts and mounts again in development).
`dist-single/n-body-problem.html` is one self-contained file that opens
straight from disk. Pages with a Content-Security-Policy need
`'wasm-unsafe-eval'` in `script-src`.

---

## 2. The physics in plain language

**Gravity.** Every body pulls on every other with Newton's inverse-square
force. For `N` bodies that is `N(N−1)/2` pair forces per step, which the
code sums exactly by default. A Barnes–Hut tree can approximate the sum
instead; it pays off from roughly a thousand bodies upward (on one thread
it draws level with direct summation between `N` = 1000 and 2000 and is
twice as fast at 4000, three times at 8000, with θ = 0.5; the CLI's
multi-threaded traversal brings the crossover down to about 500 on four
cores), so the `plummer` and `galaxy-collision` presets, with 200–250
bodies, use it as a demonstration rather than for speed.

**Bodies are layered spheres.** Each body is a stack of concentric shells,
each made of one material (iron, rock, ice, water, gas, stellar plasma,
carbon, regolith, rubber, or a custom density). A famous result of Newton,
the *shell theorem*, says that the gravity outside any spherically
symmetric body is the same as a point mass at its centre, so the layering
never changes the orbits. What it does fix is

* the **radius** for a given mass, and so when two bodies touch, the speed
  needed to escape from their surfaces, and the Roche limit inside which
  tides would tear a satellite apart;
* the **moment of inertia** (reported as `I/MR²`: 0.4 for a uniform sphere,
  about 0.33 for the Earth, 0.07 for the Sun);
* what a **merger** produces: the materials are re-stacked densest-first,
  the way gravity sorts a molten planet, so iron sinks to the new core and
  ice floats to the surface.

Changing a body's mass rescales it homologously (densities fixed, radius
∝ mass^(1/3)); changing its material at fixed mass recomputes its radius;
you can also add or remove shells one at a time. The Solar System presets
build each planet as a two-layer core + mantle model solved to reproduce its
real mass *and* radius (the fit tells you, for instance, that the Earth
needs a 0.8-Earth-radius iron core if iron and rock are uncompressed).

**Collisions.** When two spheres overlap the simulator either merges them
(mass and momentum conserved exactly), bounces them (an impulsive collision
with the materials' coefficients of restitution), or decides *physically*
using the regime map of Leinhardt & Stewart (2012): slower than the mutual
escape speed they cannot separate again and merge; faster, they merge unless
the hit is grazing — an impact angle above `asin(R_target / (R_target +
R_projectile))`, 30° for equal spheres — in which case they bounce apart (a
hit-and-run). The bounce only frees the projectile if it leaves the pair
unbound: a grazing hit not far above the escape speed loses enough speed in
the bounce to stay bound, falls back and merges at the second contact, so
the collision log shows a bounce and then a merger. That two-step
*graze-and-merge* is what the `giant-impact` preset does, and the route the
real Moon-forming impact is thought to have taken. The overlap is noticed at
the end of a step, when the two are already inside each other, so the speed
and angle that decide the outcome are worked back to the moment of contact.
The energy lost in each event, and the orbital angular momentum a merger
turns into the remnant's spin (which is not modelled), are booked
separately, so the reported drifts are purely numerical. A pair that settles
into resting contact in bounce mode bounces again every step; the log folds
those repeats into one entry with a count, and the CLI's reports give the
total number of events beside the energy they changed and, for a folded
entry, the time of its last repeat.

**Integration.** Orbits are advanced with *symplectic* integrators (leapfrog,
Yoshida's 4th-order scheme and the optimised PEFRL scheme), which keep the
energy error bounded over millions of orbits — it oscillates at a level
set by the step size instead of growing — whereas ordinary Runge–Kutta
(included so you can see the difference) slowly drifts. Close encounters
can use adaptive steps tied to the shortest local orbital time. Whichever
stepping is in use, while collisions are switched on a step is shortened
whenever two bodies could close the gap between them within it, so a
fast impactor cannot slip through its target between one overlap check
and the next.

---

## 3. Projectile mode

An object arriving from far away is described by two numbers: its speed at
infinity `v∞` and its *impact parameter* `b`, the sideways offset of the
straight line it would follow if gravity were switched off. Relative to the
system's centre of mass the incoming path is a hyperbola, and the simulator
starts the projectile *exactly on that hyperbola* at a chosen distance
(default: at least ten times the system's extent, and always well outside
the predicted periapsis and the impact parameter) rather than guessing a
launch velocity. The two-body prediction for the closest approach
`q = sqrt(a² + b²) − a` with `a = GM/v∞²`, the flight time to it from the
start (the hyperbolic Kepler equation) and the Rutherford deflection angle
`2 atan(GM/(b v∞²))` are printed for comparison; the time says how far to
run to see the encounter, and the run is given three of it before it gives
up when nothing else says.

A single star cannot capture anything: energy conservation sends the
visitor back out with the same `v∞`. Capture needs a planet to absorb
energy, and the same exchange can kick the planet out instead. The tracker
therefore watches the projectile's energy relative to the rest of the system
and reports

| verdict | meaning |
|---------|---------|
| **captured** | bound (ε < 0) after passing periapsis and clearing three Hill radii of every planet; the osculating orbit is printed. A hit-and-run bounce is not a capture: the projectile is followed back down to its re-impact. The GUI and the shell run on past the verdict and keep following a captured projectile: its orbits are counted, its orbit kept current, and a later encounter can still eject it or merge it |
| **ejected** | unbound and receding past its start distance; the outgoing `v∞` and deflection are printed |
| **merged** | absorbed by a body (the collision log says which, at what speed and angle) |
| plus | any original body that the visit left unbound, and how close it came to any surface (zero for a body it struck) |

The built-in `projectile-capture` scenario aims a rogue Earth-mass planet so
that its periapsis lies on Jupiter's orbit and phases Jupiter to be a chosen
angle from that point at the analytically computed arrival time. Scanning
that angle reproduces the textbook regimes of a gravity assist (output of
`cargo test -p nbody-core scan_capture_lag -- --ignored --nocapture`,
abridged):

```
lag -4.0°: captured   closest gap 0.048 au   bound orbit a = 18 au, e = 0.73
lag -2.5°: captured   closest gap 0.012 au   bound orbit a = 5.6 au, e = 0.44   <- default preset
lag -1.2°: captured   closest gap 3e-4  au   bound orbit a = 3.1 au, e = 0.69
lag  0.0°: merged     hits Jupiter
lag +1.2°: captured   closest gap 4e-4  au   bound orbit a = 3.3 au, e = 0.64
lag +3.6°: ejected    leaves at 3.3 km/s (arrived at 4.7 km/s: braked, but not enough)
lag +4.5°: ejected    leaves at 5.9 km/s (slingshot: gained energy)
lag +6.0°: ejected    leaves at 6.6 km/s
```

`nbody sweep` does the same over a grid of `(v∞, b)` and prints the map,
with each outcome's share of the swept cross-section (the annulus from the
smallest to the largest `b`, weighted by `2πb db`). The experiments are
independent and run on every core at once, so the map above takes a third
of the time it would on one (0.36 s against 1.16 s on four cores).

---

## 4. The numerics

* **Force:** softened pair force `−G m_j (r_i − r_j)/(|r_ij|² + ε²)^{3/2}`
  (ε = 0 by default; useful for collisionless clusters). Direct summation or
  Barnes–Hut octree with opening angle θ (θ = 0 reproduces direct summation
  exactly; θ = 0.5 gives ~1 % force errors).
* **Integrators:** leapfrog KDK (2nd order, 1 force evaluation per step),
  Yoshida 4 (3 evaluations), PEFRL (4 evaluations, smallest error constant),
  RK4 (4 evaluations, non-symplectic). Fixed step or adaptive
  `Δt = η · min_ij sqrt((r_ij² + ε²)^{3/2} / G(m_i + m_j))`, a fraction of
  the shortest softened two-body dynamical time.
* **Conservation tracking:** energy, momentum and angular momentum drift
  relative to a baseline, net of collision bookkeeping; the diagnostics
  gather their O(N) sums in one pass, the potential allocates nothing, and
  the GUI computes them once per frame.
* **Units:** SI inside; scenario files pick any unit system (au / solar
  masses / years, km / kg / hours, pc / solar masses / Myr, ...). `G` can be
  overridden for textbook problems with `G = 1`.

Measured on the presets (release build, defaults, the error checked after
every step):

| scenario | integrator | step | run | max \|ΔE/E\| |
|----------|-----------|------|-----|------------|
| Solar System, 9 bodies | Yoshida 4 | 0.0005 yr | 12 yr | 2e-11 |
| figure-eight, G = 1 | PEFRL | 0.002 | 3 periods | 1.5e-12 |
| Pythagorean problem (close encounters) | PEFRL, adaptive | ≤ 0.01 | t = 70 | 3e-8 |
| rogue planet past Jupiter | PEFRL, adaptive | ≤ 0.002 yr | 120 yr | 2.4e-12 |
| Plummer cluster, 200 stars | leapfrog + Barnes–Hut θ = 0.5 | 0.002 Myr | 1 Myr | 1.3e-4 |

The "max" that `nbody run` prints is the largest error among the moments
it samples, which can miss the peak of a close encounter: 6.7e-9 for the
Pythagorean problem, whose worst moment, 2.9e-8, comes at t = 15.8. The
rogue planet's error peaks as it passes Jupiter, 32 years in, and is back
to 2e-13 by the end of the run.

Details and references are in [docs/physics.md](docs/physics.md).

---

## 5. Scenario files

A scenario is a TOML file. Angles are in degrees, custom densities always in
kg/m³, everything else in the declared units. Bodies are positioned either
explicitly or by Keplerian elements relative to a body listed above them.
Every key is optional, and a key the code does not know is an error that
names it (`v_inf = 3` is refused with "unknown field `v_inf`, expected one of
... `v_infinity` ..."), so a misspelling cannot quietly leave the default in
place; `dt` and `[simulation.adaptive]` are alternatives, and a file that
gives both is refused rather than run with one of them, as is a body given
both an `orbit` and a `position` or `velocity`, an orbit given both a
`true_anomaly` and a `mean_anomaly`, `layers` given beside the `mass`,
`radius`, `material` or `core` they already fix, a `core` without both
the `mass` and the `radius` the two-layer fit needs, a negative
`softening`, a negative `g` (gravity that repels; zero, under which
nothing pulls, is allowed), a Barnes–Hut `theta` that is negative, NaN or
infinite, a `duration` or `max_time` that is not positive, or a number
that would put a body at NaN or infinity: a `position`, `velocity`, eccentricity, angle,
`g`, `v_infinity`, `impact_parameter` or `start_distance` written as `inf`
or `nan`. The unit names in
the comments below each have longer spellings too (`kilometre`,
`astronomical_unit`, `parsec`, `solar_mass`, `earth_mass`, `hours`,
`years`, ...); `units.rs` lists them all.

```toml
name = "Sun, Earth and a comet"

[units]
length = "au"          # m, km, au, ly, pc, kpc, r_sun, r_earth, r_jupiter
mass = "solar"         # kg, g, t, sun/solar, earth, jupiter, moon
time = "year"          # s, min, hour, day, year, kyr, myr, gyr

[simulation]
integrator = "yoshida4"     # leapfrog | yoshida4 | pefrl | rk4
dt = 0.001                  # or: [simulation.adaptive] eta = 0.01, dt_min = 1e-8, dt_max = 0.01
collisions = "physical"     # none | merge | bounce | physical
force = "direct"            # direct | barnes_hut (with theta = 0.5)
softening = 0.0
duration = 10.0
barycentric = true          # shift to the centre-of-mass frame once built
# g = 1.0                   # override G in these units (textbook problems)

[[bodies]]
name = "Sun"
kind = "star"
mass = 1.0
material = "plasma"         # mass + material -> radius from density

[[bodies]]
name = "Earth"
mass = 3.003e-6
radius = 4.26e-5
material = "rock"           # mass + radius + material + core -> two-layer fit
core = "iron"
orbit = { around = "Sun", a = 1.0, e = 0.0167, inclination = 0.0, mean_anomaly = 90.0 }

[[bodies]]
name = "Layered moon"
position = [1.0026, 0, 0]
velocity = [0, 6.5, 0]
layers = [                  # explicit shells, inside out
  { outer_radius = 5e-6, material = "iron" },
  { outer_radius = 1.1e-5, material = "rock" },
  { outer_radius = 1.2e-5, material = "ice" },
]

[projectile]
name = "Comet"
radius = 3.3e-8
material = "ice"
v_infinity = 3.0            # au/year
impact_parameter = 0.3      # au
direction = [1, 0, 0]       # velocity direction at infinity
max_time = 30.0

[view]                      # hints for the GUI; the physics ignores them
lagrange_points = ["Sun", "Earth"]   # draw L1-L5 of this pair
corotating = false          # start in the frame turning with the pair
trail_span = 1.0            # simulated time the trails cover (time units)
tilt = 0.0                  # initial tilt out of the x-y plane, degrees
```

`nbody preset <name> -o file.toml` writes any preset out as a starting point;
the `scenarios/` directory holds all of them, written that way, and a test
checks they still agree with the presets (`scripts/regen-scenarios.sh`
rewrites them after a preset changes). `nbody run ... --save` and the
shell's `save` command snapshot a live system with explicit states and
layers; the saved file keeps the loaded scenario's description, suggested
`duration`, `[projectile]` and `[view]` (converted if the shell's `units`
were changed), so it runs and launches as the original did.

---

## 6. Command-line reference

```
nbody run <scenario|preset> [--duration T] [--dt] [--integrator] [--collisions]
                            [--output traj.csv] [--samples N] [--save state.toml]
nbody projectile <scenario|preset> [--v-inf] [--b] [--mass] [--radius] [--material]
                            [--core] [--direction x,y,z] [--offset x,y,z]
                            [--distance] [--max-time] [--name] [--output traj.csv]
                            [--samples N]
nbody sweep <scenario|preset> --b lo:hi:n --v-inf lo:hi:n [--log-b] [--max-time]
                            [--mass] [--radius] [--material] [--json out.json]
nbody info <scenario|preset>       bodies, osculating elements, Hill radii, Roche limits, suggested dt
nbody preset [name [-o file]]      list presets by theme or print / write one out
nbody materials                    the material table
nbody repl [scenario|preset]       interactive shell
```

Every flag is described by `--help`; quantities are in the scenario's
units. `sweep --json` writes the grid with `b` and `v∞` in those units, a
`units` table saying which, and each row's share of the swept
cross-section that ends captured, ejected, merged and undetermined.

The shell's commands (type `help`):

```
add Ceres mass=4.7e-10 material=rock orbit=Sun,2.77,0.08,10.6
set Mars mass=6.4e-7 material=ice
show "Alpha A"                      # a name with spaces goes in quotes
shell Earth add 2e-5 ice            # add an icy shell
circular Moon around Earth
orbit Probe around Earth a=6e-5 e=0.3 i=28
run 5                               # 5 time units
dt 0.001                            # until set, dt is 1/1000 of the shortest orbit
projectile vinf=2 b=0.4 mass=1e-9 material=ice dir=1,0,0
outcome
sweep vinf=0.5:2:4 b=0.1:3:30
save my_system.toml
```

---

## 7. The GUI

`nbody-desktop` (or the web build at `/n-body`) opens with the Solar System loaded.

* **Top bar:** choose a preset (grouped by theme; it loads on selection) or,
  on the desktop, open/save a scenario file (the web build has no file
  access: write a preset out with `nbody preset <name> -o` and edit it for
  the desktop app); run / pause / step / reset; simulation speed
  (log slider: how much simulated time each frame buys; steps are always
  whole ones, the odd fraction carried into the next frame, so a fixed-step
  run in the GUI is the same sequence of steps as `nbody run` with that dt);
  integrator; collision mode; time step or adaptive stepping; barycentre
  (the view, the trails and a launch point move with the bodies, so nothing
  jumps); fit view; labels; trails and the simulated time they span (each trail
  holds up to 2500 points; from sixty bodies upward they share a budget of
  150,000, never falling below 64 each, so a 200-body cluster's trails cover
  the same span with 750 points each; on screen, points closer than half a
  point to the last one are left out, and of the rest only those that shape
  the line to within a third of a point are kept, so a smooth arc is drawn
  as a chord every few points rather than a segment per sample); the
  Lagrange-point overlay and
  the co-rotating view, which turns by the angle of the positions it draws;
  full screen (also F11; Esc leaves). On a window too narrow for the bar
  its controls move whole onto further rows, the speed slider with its
  value and a drop-down with its text. Under the bar, "About this scenario"
  gives the loaded scenario's description, the text `nbody info` prints;
  fold it away with its header. It stays through Reset.
* **Left panel:** the body list, with masses in the scenario's unit written
  out ("solar masses", "Earth masses"); a body selected on the canvas is
  scrolled into view in it, and only the rows in view are laid out, so a
  cluster's list costs a frame no more than the Solar System's nine rows.
  Select one to edit its name (a name typed
  there is kept when the selection moves on, Enter or not; one that another
  body has is refused, as a saved file would not load again), mass, radius,
  material, kind, position and velocity, inspect and edit its shells, put it
  on a circular orbit around another body (its osculating elements, Hill
  radius, sphere of influence and rigid and fluid Roche limits relative to
  that body are shown, with a warning when it sits inside a Roche limit),
  park it at one of the pair's Lagrange points, follow it with the camera,
  or delete it. The "Add a body" section creates a new body either on a
  Keplerian orbit (semi-major axis, eccentricity, inclination) about any
  existing body, at an explicit position and velocity (choose "(none)" as
  the body to orbit), or straight onto L1–L5; "Clear all" empties the
  canvas. The "Lagrange points" section picks the primary–secondary pair,
  reports the mass ratio and Routh stability, says why L4 and L5 hold
  (hilltops that the Coriolis force makes stable) and how fast a probe
  leaves L1, L2 and L3 (the doubling time at each, for the chosen pair),
  notes where the points appear in the Solar System, and toggles the
  overlay and the co-rotating frame (in which trails are drawn too, so
  Trojans trace tadpoles and horseshoe orbits look like horseshoes). On a
  phone-width screen the side panels stack a vector's three components and
  scroll sideways to any row that still will not fit.
* **Right panel:** projectile mode. Either an arrival from infinity (set
  `v∞`, `b`, mass, material, approach direction and which side of the
  system to pass on; the two-body periapsis, when it is reached from the
  start and the deflection are predicted live, and the event log says when
  a launch made comes in; a scenario's own projectile is fired as the scenario builds it,
  layers and radius and all, rescaled if its mass is changed, until
  another material makes it a uniform sphere) or, with "aim by clicking"
  ticked, a launch from a point you click on the view: drag from there to
  aim and fire, the drag's length setting the speed (100 px = the local
  escape speed), with the predicted conic drawn as you aim. "Launch"
  injects it and runs; the verdict (captured / bound, ejected / escaped,
  merged), closest approach, closest miss distance, energy history and
  any displaced bodies update as it flies. The outcome sweep runs a grid
  of from-infinity experiments on a copy of the system; its "give up
  after" must be a positive time, as the shell's `sweep` requires of
  `maxtime`.
* **Bottom:** clock, step counts, energy and virial ratio, relative drifts
  of energy / momentum / angular momentum, a warning, while the run is
  on, when the speed asks for more steps than a frame's 30 ms can take
  (the row flows onto a second line where the window is too narrow for
  it), an energy-error sparkline and the event log (collisions, launches;
  on a phone the sparkline narrows to leave the log room).
* **Canvas:** drag to pan, scroll to zoom about the pointer (the point
  under it stays put), right-drag to tilt into 3-D,
  click a body, anywhere on its disc, to select it (its osculating orbit is
  drawn), space to run/pause, F to fit, Delete to remove, F11 for full
  screen; in aim mode,
  click places the launch point, drag fires, shift-drag pans, Esc clears.
  Until you pan, zoom or tilt it, the view is fitted again whenever the
  canvas changes size (a side panel toggled, the window resized, full
  screen), so the picture fills what it is given; a view you have shaped
  keeps its scale and centre until Fit view.

---

## 8. Tour of the code

```
crates/nbody-core/src
  vector.rs        3-vector
  units.rs         constants, unit systems, formatting
  material.rs      densities, restitution, colours
  structure.rs     layered spheres: mass, radius, inertia, enclosed mass, two-layer fit, differentiated merger
  body.rs          a body and its edits (set_mass / set_radius / set_material)
  system.rs        the body collection, G, softening, clock; circular / Keplerian placement
  force/           direct summation and Barnes-Hut octree; softened potential; dynamical time
  integrator/      leapfrog, Yoshida 4, PEFRL, RK4
  collision.rs     merge / bounce / physical regimes with energy bookkeeping
  orbit.rs         elements <-> state, Kepler's equation, Hill / Roche / SOI, hyperbolic flybys, Lagrange points
  diagnostics.rs   energy, momentum, angular momentum, virial ratio; conservation tracker
  projectile.rs    hyperbolic injection, launches from a point, approach geometry, outcome tracker, sweeps
  simulation.rs    the driver: time-step policy, stepping, collisions, trackers
  scenario.rs      TOML format, build to a Simulation, snapshots
  presets.rs       built-in scenarios (incl. the phased Jupiter encounter), grouped for menus
crates/nbody-cli/src
  main.rs          clap subcommands     repl.rs  interactive shell     report.rs  tables
crates/nbody-gui/src
  lib.rs           eframe/egui application (desktop and WebAssembly)     main.rs  desktop entry point
```

Every crate is `#![forbid(unsafe_code)]`. The core depends only on `serde`,
`toml`, `rand` and `thiserror`, plus `rayon` behind its optional `parallel`
feature.

---

## 9. Limitations

* Point-mass Newtonian gravity only: no post-Newtonian terms, no tides, no
  oblateness, no radiation pressure or drag.
* Bodies do not rotate; the moment of inertia is reported but unused by the
  dynamics.
* Collisions never fragment. A fast head-on impact accretes where reality
  would shatter both bodies.
* Mergers assume complete differentiation (densest material innermost).
* The Barnes–Hut tree uses monopoles only and is rebuilt every evaluation.
  Native builds with nbody-core's `parallel` cargo feature traverse it on
  every core from 256 bodies up, and run a sweep's experiments on every
  core: the CLI enables the feature, and a workspace build (`cargo build
  --release`) gives it to `nbody-desktop` as well; the web build never has
  it. The tree build, the direct kernel, a single run and the web GUI are
  single-threaded.
* Adaptive stepping is global (one Δt for all bodies) and breaks exact
  symplecticity; use it for few-body encounters, not for long cluster runs.
* The GUI runs the integration on the UI thread and gives it 30 ms of each
  frame at most, so very expensive settings slow the clock rather than the
  display, which says so in the bottom panel.

---

## 10. How we know it works

`cargo test --workspace` runs 221 unit tests and a doctest, among them:

* **Force = −∇U** by finite differences on a softened 5-body configuration.
* **Barnes–Hut vs direct summation:** identical at θ = 0, RMS error < 1 % at
  θ = 0.5 on a 2000-body cloud; coincident bodies terminate; a node the body
  itself lies in is never accepted, so two bodies in opposite corners of the
  root cube get direct summation exactly even at θ = 0.7; the multi-threaded
  traversal of a 1000-body cloud equals the single-threaded one bit for bit;
  a tree over bodies of no mass builds (an internal node of them alone had
  no first body to sit at, and indexing it panicked) and pulls on nothing,
  the massless bodies feeling the massive ones as direct summation has it.
* **Integrator orders** measured on an eccentric Kepler orbit (≥ 2 for
  leapfrog, ≥ 4 for the others); symplectic schemes keep bounded energy error
  over 200 orbits while RK4 drifts; PEFRL beats Yoshida at equal step.
* The symplectic schemes' coefficient tables sum to one step and imply the
  stated evaluation counts; K steps cost exactly K times that count, plus
  one evaluation to warm the force cache for the kick-first schemes, which
  alone end a step on an evaluation and so alone are asked for the pair
  statistics an adaptive step reads. The three are symmetric compositions
  and so time-reversible: a hundred steps round an eccentric orbit and a
  hundred back with the step negated return the state to rounding, where
  RK4 comes back with its truncation error, many orders of magnitude more.
* **Earth returns to its starting point** after one year with position error
  < 1e-6 au and energy error < 1e-10.
* **Kepler element round trips** (elliptic and hyperbolic, all angles) and
  both forms of Kepler's equation to 1e-12, the hyperbolic one at every
  eccentricity from one up and every mean anomaly from 1e-300 to 1e100: its
  Newton iteration started from `M/(e − 1)`, which grows without bound as
  `e → 1`, so a near-parabolic comet given by its mean anomaly (`e =
  1.001`, 30° before periapsis, 1.18 au out on its way in) was placed on
  its asymptote, or at NaN where `sinh` of a start of 900 overflowed; it
  starts from the
  smallest of three bounds on the root now and solves the equation in a
  handful of steps. A body released from rest is
  reported on the radial ellipse it falls along, `a = r/2` with its
  apoapsis where the body starts and a period of twice the fall time,
  bound as its energy says: the conic is told by the sign of the energy,
  where `e = 1` had it classed parabolic and unbound, with `a = ∞`, no
  period and an infinite Hill radius against a negative energy, which is
  how `nbody info`, `show` and the body editor read the Pythagorean
  bodies, which start at rest. Thrown out at the escape speed it is
  parabolic, faster hyperbolic, and a near-parabolic ellipse keeps the
  apoapsis `p/(1 − e)` gives. A body that nothing pulls on (a scenario
  of `G = 0`) is on the straight line it flies along, the limit `e = ∞`
  of a hyperbola with `a = 0`, its periapsis the line's closest point to
  the primary and its `v∞` its speed, where the eccentricity vector was
  0/0 and every report of such a scenario read `e = NaN`, `q = NaN` and
  a Hill radius of NaN. The Hill radius those three report is
  taken at the periapsis, `q (m/3M)^{1/3}`, which every conic has:
  `a(1 − e)` for an ellipse, `|a|(e − 1)` for a hyperbola and zero for a
  fall from rest, where they fed the formula `|a|` with `e` clamped to
  0.999, a radius off by the factor `1000 (e − 1)` for a hyperbola (2.3
  for the flyby preset's comet, on `e ≈ 1.002`; 2000 for one of `e = 3`)
  and of 1.2 mm for the Pythagorean bodies, whose orbits go through the
  primary.
* **Solar System preset periods** match `a^{3/2}` for all eight planets.
* **Lagrange points** are equilibria of the co-rotating frame for mass
  ratios from 1e-3 to 1:2; the collinear points' growth rates equal those
  of the integrated linearised motion to 0.1 % and reach the small-μ
  limits (2.508 n at L1 and L2, `sqrt(21μ/8) n` at L3).
* **Hyperbolic injection** has exactly the requested energy and angular
  momentum, at every impact parameter down to zero: the hyperbola is
  evaluated in forms that stay exact as `b → 0`, where it closes up on a
  straight fall and `e − 1` and `1 + e cos ν` become differences of nearly
  equal numbers, through which a rogue planet aimed at the Sun within
  1e-6 au at 1 au/yr started with its energy 23 % and its angular momentum
  31 % off, bound from 4e-7 au down, and its flight time to periapsis read
  as half the true 225 years, or as zero, so the run was given the 100-year
  floor rather than three flight times; a head-on shot is the same formulas'
  limit, with the fall time in closed form, and a start distance that is
  not positive is refused by name. The analytic time and point of
  periapsis agree with a numerical integration; a single-body flyby is
  classified *ejected* with the Rutherford deflection angle to 0.2 %; a
  head-on shot *merges* with exact mass conservation.
* **Collision laws:** merger conserves mass and momentum and changes the
  energy by exactly `−½μv² + G m₁m₂/d` and the orbital angular momentum by
  `−μ r × v` (booked, like the energy, so an off-centre merger leaves no
  angular-momentum drift); bounce conserves momentum with the prescribed
  restitution; the physical regime map merges slow impacts, merges fast
  non-grazing ones and bounces fast grazing ones, flipping exactly at
  `sin θ = R_t / (R_t + R_p)`.
* Each event's energy and angular-momentum change, found from the bodies
  it touched, equals the change of the system totals for a bounce and a
  merger among bystanders with softening on; two pairs resting against each
  other in bounce mode leave two log entries whose counts add up to every
  event. A body overlapping two others at once that its first bounce
  pushes clear of the second is not bounced (or, in physical mode, merged)
  with that second body across the gap in the same pass, as it was; the
  pair is left to the step in which the two touch.
* **Giant impact:** Theia's grazing hit just above the escape speed bounces,
  falls back and merges, leaving one Earth-mass body with an iron core under
  a rock mantle; the tracker follows the fall-back instead of calling the
  bounce a capture.
* Changing the force method or θ through `set_config` or `set_force`
  recomputes the cached accelerations under the new method, for every
  integrator.
* **No tunnelling:** a pair fired head-on at twenty times its escape speed
  merges exactly once, whether the step is fixed at ten contact separations
  or adaptive with η = 1; the impact speed and angle an event reports are
  those at contact, backed out from the overlapped state found after the
  step.
* A scenario file whose custom material has a coefficient of restitution
  outside [0, 1] is refused when it is built, naming the body and the
  property, and so is one that gives a `dt` beside `[simulation.adaptive]`,
  which ran with the adaptive step and ignored the `dt`, or a body an
  `orbit` beside a `position` or `velocity`, an orbit both anomalies,
  `layers` beside a `mass`, `radius`, `material` or `core`, or a `core`
  with only a `mass` or only a `radius`, each of which was built from one
  of the two and ignored the other without a word (the GUI's "Add a body"
  sends its core only with a radius, as its label says); a misspelt key
  in any table (`v_inf`, `intergrator`, `[simulaton]`, `eccentricity` in
  an orbit) is refused by name when it is parsed, and every file in
  `scenarios/` loads and builds under that rule and agrees, key for key,
  with the preset it was written from. A body or projectile given a
  `mass`, a `radius` and a `core` but no `material` is fitted as that
  core under a mantle of rock, the default material, as the same table
  with `material = "rock"` is (and as the shell's `add ... core=iron`
  is), where the core was dropped without a word and a uniform ball of
  the mass and radius made instead. A negative `softening`, which the
  force law squared into its absolute value while a snapshot wrote the
  sign back, a `duration` or `max_time` of zero or less, which ran
  nothing and reported the run done, and a Barnes–Hut `theta` that is
  negative (squared by the acceptance test too, so −0.5 ran as 0.5), NaN
  (every node opened) or infinite (every node accepted), are refused when
  the file is built, as `nbody run --duration` and `--max-time` refuse
  such a value and the shell's `force bh,theta` refuses such an angle;
  `theta = 0`, exact summation through the tree, is allowed.
* **A number that is not finite is refused wherever it would put a body
  at NaN.** TOML writes infinity and NaN as `inf` and `nan`, the command
  line and the shell read `1e400` as infinity, and the GUI's drag values
  take them as typed. A `position`, `velocity`, eccentricity, angle or
  mean anomaly so given made a body of NaN, which the barycentric shift
  then spread over every other body; an infinite `g` made every
  acceleration infinite; `--v-inf inf` injected a projectile at NaN
  ("periapsis NaN au after NaN year"), `--distance inf` one at
  `(−inf, NaN, NaN)`, and `--b inf` was refused as a start inside a
  periapsis of infinity; the shell's `add X pos=inf,0,0` put a body at
  infinity, the energy and every force NaN from the next step on; and
  the GUI took such a position or velocity in the body editor and in
  "Add a body", a launch speed of infinity from the panel's launch point
  (a body of infinite velocity), and a trail span of infinity, which
  stopped the trails being sampled at all. Each is refused by name now,
  by the elements, the approach geometry and the scenario builder, the
  shell's vectors and the panels, with an error saying what was wrong
  and nothing changed, a field showing the body's own value again on
  the next frame; a mass or radius typed so, which snapped back without
  a word, says why too. A negative `g`, gravity that repels, is refused
  with them: a file of `g = -39.478` (the au–solar–year value with its
  sign turned) built and ran, its dynamical time NaN, so an adaptive
  step nothing else bounded was infinite and `run` crossed each interval
  in one step, `nbody info` read a periapsis and a Hill radius below
  zero and the comet's flight time as `-3.84 year`, and a body placed by
  its `orbit` was refused for its gravitational parameter, naming no
  key; the approach geometry refuses a negative `μ` by name too, and
  `g = 0`, under which nothing pulls, still builds.
* **Saved snapshots** rebuild to the same bodies and keep the source
  scenario's duration, `[projectile]` and `[view]`, converted with the
  bodies when they are saved in other units (a 2 au/year projectile in
  km/day), so `nbody run` and `nbody projectile` work on a `--save`d file.
  An adaptive step left unbounded (no `dt_max`) is written as `inf` and
  read back as one.
* **Projectile energy** is the two-body relative energy: a projectile half
  as massive as its target starts with ε = ½ v∞² exactly, the energy of the
  elements the tracker reports. A launch from inside a planet's Hill
  sphere, where no verdict is given until it is clear, keeps its launch
  energy as the one it started with: that energy was taken again at every
  step of the opening encounter, so the Δε an escape reports left out the
  exchange with the planet it was thrown from.
* The bodies a visit unbound are worked out when a report asks, from the
  state at that moment: none while everything stays bound, the one planet
  thrown above its escape speed afterwards. Their energies are gathered in
  one pass over the pairs, each the one-body sum's to round-off, where a
  pass per body cost the 244-body galaxy's projectile panel 365 µs a frame
  against 730 µs for a step of the simulation (155 µs now). The names the
  tracker reports (the nearest surface, the Hill sphere it is in) are
  copied only when they change, not on every step of a run. A body the
  projectile struck, whether it was swallowed, did the swallowing or
  bounced, was reached at a gap of zero, not at the last gap seen before
  the contact.
* **Jupiter encounter regimes:** the default lag captures, zero lag merges,
  +4.5° ejects. A capture ends `run_projectile` but not the tracking: the
  rogue planet's orbits are counted after it (11 in the next 150 years)
  and its reported orbit is the one it is on, a = 5.5 au at the capture
  and 7.5 au after later passes by Jupiter, and a rock lobbed up from a
  body below the escape speed, bound from the start, is reported merged
  when it falls back.
* **A projectile is given the time its approach needs.** `nbody
  projectile`, `nbody sweep`, the shell's `sweep` and the GUI's sweep,
  told no time to give up after by the command or the scenario, allowed
  100 time units; the default start lies ten times the system's extent
  out, 300 au for the Solar System preset, and an ejection is declared
  only once the projectile has gone back out past it, so a rogue planet
  at 1 au/yr was given up on after 100 years with 186 au still to go and
  every cell of a sweep at the preset was a `?`. The default is now the
  longer of those 100 units and three times the analytic flight time to
  periapsis (in, past and out again take two), for a sweep the longest
  any of its cells needs, and the GUI's "give up after" starts at the
  value its default grid's slowest, widest cell needs; a scenario's own
  `max_time`, a `--max-time` or a `maxtime=` still rule.
* **Sweep percentages** weight each sampled `b` by its annulus within the
  swept range, whichever way round the range is given; a sweep run on the
  thread pool gives each cell the outcome that cell's experiment gives run
  alone, and reports its progress once per experiment, in order.
* The figure-eight choreography returns to its initial state after one
  period; the Plummer sampler produces a cluster in virial equilibrium.
* **Every step advances the clock**: an adaptive one even in a head-on
  fall with no lower bound on Δt, and a fixed one smaller than the clock's
  rounding at the time reached (`dt 1e-20` typed for `1e-2` a year in),
  which added nothing to the clock, step after step, so that `run` never
  returned; it is taken at the clock's resolution instead, the smallest
  step that moves the clock, which the GUI's `last dt` then shows.
  Inverted or non-positive step settings are
  rejected with an error rather than a panic. After `G` or the softening
  changes, every integrator steps exactly as a fresh run would. With no
  `dt_max`, one body (or `G = 0`) leaves the step unbounded: `run` takes
  what is left of each interval in one exact free-flight step and `step`
  declines, where an infinite step sent the clock to infinity and the body
  to NaN, and with `G = 0` a closing pair still bounds it through the
  contact clamp. An interval that is a whole number of steps (each of
  `nbody run`'s 200 samples of the Solar System is 120) takes exactly that
  many: the step that would leave the clock's rounding, a few parts in
  10¹⁰ of a step, still to go is stretched to the end of the interval
  instead of being followed by a step of its own.
* **Shell:** an `add` whose `orbit=` cannot be placed leaves the system as
  it was; `sweep` builds its projectile from every option typed, taking the
  `vinf` and `b` ranges itself, so it runs on a scenario without a
  `[projectile]` from `mass=` alone and overrides a launched projectile's
  material, name and direction rather than dropping them; the command line
  is split like a shell's, so `show "Star 1"`, `set 'Star 1' name="Star
  One"` and `remove Star\ 2` reach the bodies whose names have spaces in
  them, and an unclosed quote is refused; a vector or range typed with
  spaces after its commas or colons (`pos="1, 2, 3"` in quotes, `--b "19 :
  24 : 41"` on the command line) is read as its numbers, where `' 2'` was
  refused as not a number, and a vector whose first component is negative
  (`--direction -1,0,0`, a projectile coming in from the +x side) is read
  as one, where the command line took its `-1` for a flag of its own and
  refused it. `set` applies its properties in a fixed order,
  so `mass=` and `radius=` together give exactly that mass and radius
  whichever is typed first, an unknown key changes nothing, and a
  rename onto a name in use is refused; a body added or `set` with `mass=`
  and `radius=` is built as a scenario table builds it, through the one
  builder in core, so its custom material keeps the base material's colour,
  and a mass of zero is refused before anything is applied; a key that
  `add`, `projectile`, `sweep` or `orbit` does not read (`materail=ice`,
  `dirr=0,1,0`, `ecc=0.3`) is refused by name, as `set` refuses one and a
  scenario file refuses a key it does not know, where each went ahead
  without it (a body of rock, a launch along +x, a circular orbit), and so
  is an `add` given `orbit=` beside `pos=` or `vel=`, as a body table is,
  where the orbit won and the position typed changed nothing; `projectile
  material=ice` re-makes the loaded projectile in ice at its mass instead
  of firing the loaded one, and a second launch under the same name is
  numbered (`Rogue 2`) so the saved file reloads; a shell that starts
  empty picks its step from the bodies added (a thousandth of a year once
  the Earth orbits the Sun, Mercury's thousandth once it is added) until
  `dt` or `adaptive` is given, and `step` refuses an adaptive step that
  nothing bounds, saying why; `run` needs a positive duration,
  `softening` a non-negative length, `sweep` a positive `maxtime` and
  `force bh,theta` a non-negative finite angle, where `run -1` ran
  nothing and printed the status as if it had, `softening -0.5` acted as
  0.5, the force law squaring it, with the sign in every report and saved
  file, and `force bh,-0.5` ran the tree at 0.5; a geometric `b` range
  with a zero bound and
  `nbody preset -o file` without a name are refused; `nbody preset` lists
  the presets under their theme headings, each once, `sweep --json`
  writes its axes in the scenario's units with a `units` table saying
  which, `elements` with a name no body has is an error naming it rather
  than a report of no bodies, a body whose name holds a comma or a
  quote takes one column of the trajectory CSV `nbody run --output`
  writes, quoted as RFC 4180 has it, where it split its row into nine,
  and `remove` of a launched projectile takes its tracker with it, so
  `outcome` does not report the flight of a body that is gone, as it
  did ("in flight (approaching)" until the next step, "undetermined"
  from then on, over the figures of its last step).
* **Diagnostics** gathered in one pass equal the system's own sums bit for
  bit, and the allocation-free potential equals the force module's. A lone
  body has no potential and so no virial ratio, which `status`, `nbody
  info` and the GUI's bottom bar leave out with a dash rather than print
  as NaN, as they did for the giant impact until Theia was launched.
* **`nbody info`** reads without a NaN or an infinity for every preset,
  and for a scenario of `G = 0` writes the straight line's `e = inf` and
  nothing else that is not a number: its periapsis and Hill radius are
  those of the line's closest point to the primary.
* **The collision log** writes its impact and escape speeds in the
  scenario's units, as every other line of a report and of the GUI's
  event log does: Theia's bounce and merger in km/hour, a `G = 1` merger
  in m/s, where the log said km/s for both and read "impact 0.005 km/s
  vs escape 0.006 km/s" for the Klemperer stars, whose speeds are of
  order one.
* **The web build** is opened in a headless Chromium by `scripts/check.mjs`
  after `scripts/build.mjs` has made it: the static site and the one-file
  page must each start the simulator, draw the interface on a sized canvas
  and move the picture over a second of running, with nothing on the
  console at the error or warning level, no uncaught exception and no
  failed request, in a laptop's window and (`WINDOW=390x844`) a phone's.
  On the static site, whose module the page can import again, the check
  then calls `stop()` and `start()` as the website's page does when it
  swaps its content, and requires `stop()` to leave the container empty
  (no canvas, no `nbody-host` or `nbody-fill` class, no keyboard relay),
  two `start`s made at once to leave exactly one simulator, and that one
  to run as the first did. The CI workflow runs it both ways after the
  formatter, clippy on both targets and the tests, on every push.
* **GUI logic** runs headless: editing dt or η keeps the scenario's floor on
  adaptive steps, merely selecting a body does not mark the system as
  edited (which would discard the integrator's force cache every frame),
  trails hidden while running come back without a chord to their old end,
  the once-per-frame diagnostics follow the clock of an emptied system,
  "Clear all" forgets the ids that pointed into the old system so a body can
  be added to the empty canvas, a body combo drops a deleted body's id,
  sixty frames of a fixed-step run are whole steps only (the remainder
  carried over, capped frames leaving no backlog), a frame whose 30 ms run
  out stops stepping there, says so and does not chase the lost time
  afterwards, the co-rotating view's
  turn is that of the positions the canvas draws, the 200-body Plummer
  cluster keeps 750 trail points per body and hands the painter under a
  twentieth of them, every sample within a third of a point of the line
  drawn (checked on most of a circular orbit, a straight run, a corner, a
  Lissajous figure, a random walk and a path out and back along one line,
  whose far end is kept), a name typed for a body is kept when the
  selection moves on, choosing the pair's secondary as Lagrange primary
  swaps the two, the
  Step button logs the merger it steps into and records the energy error,
  mass units read as names, the Barycentre button carries the trails, the
  view's centre and the launch point along with the bodies, a frame that
  takes no step (a step every ten frames at a low speed) adds no sample to
  the energy sparkline, which scrolled on while the clock stood still, and
  the Step button declines a step nothing bounds, saying why, where it
  booked a trail point and a sample for a step not taken, a wheel fling
  of any size leaves the zoom positive, the scenario's description is
  shown under the top bar and stays through Reset, the Lagrange panel
  quotes the Sun–Jupiter saddle doubling times (0.49 yr at L1, 26 yr at L3),
  the body editor flags the Moon as inside Earth's fluid, then rigid, Roche
  limit as it is moved inwards, a frame with nothing to bound an adaptive
  step flies a lone body straight on instead of taking an infinite step,
  "Add body" pressed twice numbers the second "New planet 2" while a
  rename onto a name in use is refused, so the saved file reloads, and a
  body added with a radius is built as a scenario table builds it, in its
  material's colour rather than a custom grey, the projectile panel
  follows a launch that is bound from the start until it falls back into
  its star, where it kept saying "BOUND ORBIT", and it fires a scenario's
  own projectile as the scenario builds it: Theia with its iron core,
  3300 km across, bounces and falls back as `nbody projectile` has it,
  where the panel fired a uniform ball of rock 3622 km across, and a view
  the user has not shaped is fitted again when the canvas changes size (a
  side panel toggled, the window resized, full screen on the web, where
  the picture stayed the size it was, lost in the middle of the screen),
  while one they have zoomed or panned keeps its scale and centre through
  a resize until Fit view starts afresh, and a dt typed as zero, less or
  infinite goes back to the value before it with an error, the bar still
  applied to the policy, where it left the policy as it was and the
  adaptive box could be ticked over a run of fixed steps, and a body
  zoomed in on until its centre lies off the canvas is drawn while its
  disc still covers any of it, where it vanished as off-screen, a click
  anywhere on that disc selecting it rather than only one within 14
  points of its centre, and a wheel turn zooms about the point under the
  pointer, which stays where it is, in a tilted view too, where the pan
  meant to hold it there had the opposite sign, so the view zoomed about
  that point's mirror image through the centre of the canvas and a body
  under the pointer slid off the screen as it grew, the warning that
  the clock falls behind goes when the run pauses or another scenario
  loads, where it stayed on over a clock that stood still, and a body is
  not offered as its own orbit target: with the Sun selected, its editor
  read "orbit around Sun" over a Circularise button that did nothing,
  where it reads "(none)" now and keeps the target for the next body, and
  the editor's structure section, opened to add a shell, stays open when
  the shell is added, where a header keyed by its label, which counts the
  layers, shut itself after every Add and Remove, and the body list
  scrolls to a body selected on the canvas, once, when the selection
  changes (a star picked from the galaxy's 243 was highlighted far below
  the twenty rows in view), while a list the user scrolls away afterwards
  stays where they put it and a row clicked in the list moves nothing,
  and Fit view with nothing to fit (the canvas cleared, then F, a side
  panel toggled or an empty file opened) keeps the scale it has, where a
  pixel per metre made the first body added a disc that filled the
  canvas, and the bottom panel's diagnostics flow onto a second line on
  a window too narrow for them, where the row ran to 1458 points with
  the warning that the clock falls behind, its last item, which a
  1366-point screen clipped away in full, and the canvas's hint of what
  the pointer and the keys do keeps to the right of the scale bar, in
  full where there is room for it, shortened where there is room for
  that and left out on a canvas narrower still, where the full line ran
  under the bar on a 1000-point window with both panels open and off the
  left edge of a phone's, and a projectile deleted with the Delete key or
  the editor's button takes its tracker with it, as "Clear all" takes
  them all, where the projectile panel went on reporting the flight of a
  body that was gone, approaching and then undetermined, the projectile
  panel says when the launch it proposes reaches periapsis and the event
  log says it of a launch made (the two-body flight time from the start
  distance given or the default: 226 years from the Solar System's 300 au,
  32 from the rogue planet's 60), where a launch at the Solar System
  showed a dot and a far-off projectile with nothing said of the ten
  minutes' wait at the preset's speed, and the energy
  sparkline, 300 points wide where the bottom panel has room, takes two
  fifths of a phone's, where it left the event log some 60 points and a
  word a line, and the top bar keeps every control inside a window of
  375, 390, 800 or 1366 points, each moved whole to the next row where
  its row has no room for it (a control left to wrap its text was laid
  out in the room that was left and ran off the edge: on a phone the
  labels and trails boxes, the trail span's label and the "projectile
  panel" box were clipped away, with no way to switch them on; the speed
  slider and the drop-downs, which egui lays out in whatever room the row
  has left, are measured and allocated whole), while a window with room
  for the bar shows it on one row, and the outcome sweep refuses a "give
  up after" of zero or less, as the shell's `sweep` refuses `maxtime=0`,
  where every cell of the grid ended before its first step and came out
  a question mark without a word.
