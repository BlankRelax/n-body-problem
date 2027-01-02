//! `nbody`: command-line driver for the N-body simulator.

#![forbid(unsafe_code)]

mod repl;
mod report;

use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand};
use nbody_core::collision::CollisionMode;
use nbody_core::integrator::IntegratorKind;
use nbody_core::material::Material;
use nbody_core::orbit;
use nbody_core::presets;
use nbody_core::projectile::{Outcome, OutcomeClass, SweepResult};
use nbody_core::scenario::{Scenario, UnitSpec};
use nbody_core::simulation::{Simulation, TimestepPolicy};
use repl::Shell;
use report::{sig, Units};
use serde::Serialize;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "nbody",
    version,
    about = "Newtonian N-body simulator: symplectic integrators, layered bodies, collisions and projectile capture/ejection analysis",
    long_about = None
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Integrate a scenario file or preset for a duration and report conservation and orbits.
    Run {
        /// Scenario file (.toml) or preset name (see `nbody preset`).
        scenario: String,
        /// Duration in the scenario's time units (default: the scenario's own duration).
        #[arg(long)]
        duration: Option<f64>,
        /// Fixed time step in the scenario's time units.
        #[arg(long)]
        dt: Option<f64>,
        /// leapfrog | yoshida4 | pefrl | rk4
        #[arg(long)]
        integrator: Option<String>,
        /// none | merge | bounce | physical
        #[arg(long)]
        collisions: Option<String>,
        /// Write a trajectory CSV (time, name, x, y, z, vx, vy, vz in scenario units).
        #[arg(long, short)]
        output: Option<PathBuf>,
        /// Number of samples written to the CSV / progress lines.
        #[arg(long, default_value_t = 200)]
        samples: usize,
        /// Save the final state as a scenario file.
        #[arg(long)]
        save: Option<PathBuf>,
    },
    /// Fire a projectile at the system and classify the outcome (captured / ejected / merged).
    Projectile {
        /// Scenario file (.toml) or preset name.
        scenario: String,
        /// Excess speed at infinity (length/time units).
        #[arg(long)]
        v_inf: Option<f64>,
        /// Impact parameter (length units).
        #[arg(long)]
        b: Option<f64>,
        /// Projectile mass (mass units).
        #[arg(long)]
        mass: Option<f64>,
        /// Projectile radius (length units).
        #[arg(long)]
        radius: Option<f64>,
        /// Material name (iron, rock, ice, water, gas, plasma, carbon, regolith, rubber); alone, it re-makes the scenario's projectile in that material at its mass.
        #[arg(long)]
        material: Option<String>,
        /// Core material for a two-layer fit with --material as the mantle, at --mass and --radius or else the scenario projectile's.
        #[arg(long)]
        core: Option<String>,
        /// Approach direction x,y,z (velocity direction at infinity).
        #[arg(long, allow_hyphen_values = true)]
        direction: Option<String>,
        /// Direction of the impact-parameter offset x,y,z.
        #[arg(long, allow_hyphen_values = true)]
        offset: Option<String>,
        /// Start distance from the barycentre (length units).
        #[arg(long)]
        distance: Option<f64>,
        /// Give up after this much simulated time (time units; default: the scenario projectile's max_time, else 100 or three times the flight time to periapsis, whichever is longer).
        #[arg(long)]
        max_time: Option<f64>,
        /// Name of the projectile body (default: the scenario projectile's, else "projectile"; a name in use gets a number).
        #[arg(long)]
        name: Option<String>,
        /// Write a trajectory CSV.
        #[arg(long, short)]
        output: Option<PathBuf>,
        /// Number of samples written to the CSV / progress lines.
        #[arg(long, default_value_t = 400)]
        samples: usize,
    },
    /// Map outcomes over a grid of impact parameters and excess speeds.
    Sweep {
        /// Scenario file (.toml) or preset name.
        scenario: String,
        /// Impact parameters as lo:hi:n (length units).
        #[arg(long)]
        b: String,
        /// Excess speeds as lo:hi:n (length/time units).
        #[arg(long)]
        v_inf: String,
        /// Geometric spacing for b.
        #[arg(long)]
        log_b: bool,
        /// Give up on each experiment after this much simulated time (time units; default: the scenario projectile's max_time, else 100 or three times the longest flight time to periapsis in the grid, whichever is longer).
        #[arg(long)]
        max_time: Option<f64>,
        /// Projectile mass (mass units); replaces the scenario's projectile (with --radius, a body of exactly that mass and radius).
        #[arg(long)]
        mass: Option<f64>,
        /// Projectile radius (length units).
        #[arg(long)]
        radius: Option<f64>,
        /// Material name (see `nbody materials`); alone, it re-makes the scenario's projectile in that material at its mass.
        #[arg(long)]
        material: Option<String>,
        /// Write the grid as JSON: `units`, then `impact_parameters` and `v_infinities` in those units (the console's), `grid[iv][ib]`, and each row's `cross_section_fractions` (captured, ejected, merged, undetermined).
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// List presets by theme, or print / save one as a scenario file.
    Preset {
        /// Preset name (see the list printed without one).
        name: Option<String>,
        /// Write the preset to this file instead of printing it (needs a name).
        #[arg(long, short, requires = "name")]
        output: Option<PathBuf>,
    },
    /// List the built-in materials.
    Materials,
    /// Describe a scenario: bodies, orbital elements, Hill and Roche limits.
    Info {
        /// Scenario file (.toml) or preset name.
        scenario: String,
    },
    /// Interactive shell (add/edit bodies, step, launch projectiles).
    Repl {
        /// Scenario file (.toml) or preset name (default: an empty system in au, solar masses and years).
        scenario: Option<String>,
    },
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Run { scenario, duration, dt, integrator, collisions, output, samples, save } => {
            cmd_run(&scenario, duration, dt, integrator, collisions, output, samples, save)
        }
        Command::Projectile {
            scenario,
            v_inf,
            b,
            mass,
            radius,
            material,
            core,
            direction,
            offset,
            distance,
            max_time,
            name,
            output,
            samples,
        } => {
            let mut kv = HashMap::new();
            let mut put = |k: &str, v: Option<String>| {
                if let Some(v) = v {
                    kv.insert(k.to_string(), v);
                }
            };
            put("vinf", v_inf.map(|x| x.to_string()));
            put("b", b.map(|x| x.to_string()));
            put("mass", mass.map(|x| x.to_string()));
            put("radius", radius.map(|x| x.to_string()));
            put("material", material);
            put("core", core);
            put("dir", direction);
            put("offset", offset);
            put("dist", distance.map(|x| x.to_string()));
            put("name", name);
            cmd_projectile(&scenario, kv, max_time, output, samples)
        }
        Command::Sweep { scenario, b, v_inf, log_b, max_time, mass, radius, material, json } => {
            let mut kv = HashMap::new();
            if let Some(m) = mass {
                kv.insert("mass".into(), m.to_string());
            }
            if let Some(r) = radius {
                kv.insert("radius".into(), r.to_string());
            }
            if let Some(m) = material {
                kv.insert("material".into(), m);
            }
            cmd_sweep(&scenario, &b, &v_inf, log_b, max_time, kv, json)
        }
        Command::Preset { name, output } => cmd_preset(name, output),
        Command::Materials => {
            println!("{:<10} {:>14} {:>12}  description", "name", "density kg/m^3", "restitution");
            for m in Material::BUILTIN.iter() {
                println!("{:<10} {:>14.0} {:>12.2}  {}", m.name(), m.density(), m.restitution(), m.description());
            }
            Ok(())
        }
        Command::Info { scenario } => cmd_info(&scenario),
        Command::Repl { scenario } => {
            let (sc, name) = match scenario {
                Some(s) => {
                    let sc = Shell::load_scenario(&s)?;
                    let name = if sc.name.is_empty() { s } else { sc.name.clone() };
                    (sc, name)
                }
                None => {
                    (Scenario { units: nbody_core::scenario::UnitSpec::astronomical(), ..Default::default() }, "empty system".to_string())
                }
            };
            let built = sc.build()?;
            let mut shell = Shell::from_built(built, name, sc)?;
            shell.run()
        }
    }
}

/// A time given on the command line, which must be positive and finite:
/// `--duration=0` ran nothing and reported itself done, and `--max-time=-5`
/// gave a projectile no time at all and then reported no verdict within it.
fn positive_time(value: Option<f64>, flag: &str) -> Result<Option<f64>> {
    match value {
        Some(t) if !(t > 0.0 && t.is_finite()) => Err(anyhow!("{flag} must be positive and finite, got {t}")),
        other => Ok(other),
    }
}

fn open(scenario: &str) -> Result<Shell> {
    let sc = Shell::load_scenario(scenario)?;
    let name = if sc.name.is_empty() { scenario.to_string() } else { sc.name.clone() };
    let built = sc.build()?;
    Shell::from_built(built, name, sc)
}

struct CsvWriter {
    file: std::io::BufWriter<std::fs::File>,
}

impl CsvWriter {
    fn create(path: &PathBuf) -> Result<CsvWriter> {
        let mut file = std::io::BufWriter::new(std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?);
        writeln!(file, "time,name,x,y,z,vx,vy,vz")?;
        Ok(CsvWriter { file })
    }

    fn sample(&mut self, sim: &Simulation, u: &Units) -> Result<()> {
        let t = sim.system.time / u.sys.time;
        for b in sim.system.bodies() {
            let p = b.position / u.sys.length;
            let v = b.velocity / u.sys.velocity();
            let name = csv_field(&b.name);
            writeln!(self.file, "{t:.10e},{name},{:.10e},{:.10e},{:.10e},{:.10e},{:.10e},{:.10e}", p.x, p.y, p.z, v.x, v.y, v.z)?;
        }
        Ok(())
    }
}

/// A text field of a CSV record, as RFC 4180 has it: quoted, with any
/// quote in it doubled, when it holds a comma, a quote or a line break.
/// Names come from scenario files and the shell, so a body called
/// "Sun, the" must still take one column.
fn csv_field(text: &str) -> std::borrow::Cow<'_, str> {
    if text.contains([',', '"', '\n', '\r']) {
        std::borrow::Cow::Owned(format!("\"{}\"", text.replace('"', "\"\"")))
    } else {
        std::borrow::Cow::Borrowed(text)
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_run(
    scenario: &str,
    duration: Option<f64>,
    dt: Option<f64>,
    integrator: Option<String>,
    collisions: Option<String>,
    output: Option<PathBuf>,
    samples: usize,
    save: Option<PathBuf>,
) -> Result<()> {
    let mut shell = open(scenario)?;
    let u = shell.units.clone();
    if let Some(dt) = dt {
        let policy = TimestepPolicy::Fixed { dt: dt * u.sys.time };
        policy.validate().map_err(|e| anyhow!("--dt: {e}"))?;
        shell.sim.set_timestep(policy);
    }
    if let Some(i) = integrator {
        shell.sim.set_integrator(IntegratorKind::parse(&i).ok_or_else(|| anyhow!("unknown integrator '{i}'"))?);
    }
    if let Some(c) = collisions {
        shell.sim.set_collisions(CollisionMode::parse(&c).ok_or_else(|| anyhow!("unknown collision mode '{c}'"))?);
    }
    let duration = positive_time(duration, "--duration")?
        .map(|d| d * u.sys.time)
        .or_else(|| shell.scenario.simulation.duration.map(|d| d * u.sys.time))
        .ok_or_else(|| anyhow!("give --duration (the scenario has none)"))?;

    println!("== {} ==", shell.name);
    if !shell.scenario.description.is_empty() {
        println!("{}", shell.scenario.description);
    }
    print!("{}", report::body_table(&shell.sim.system, &u));
    print!("{}", report::status(&mut shell.sim, &u));
    println!("running for {} in {} samples", u.time(duration), samples);

    let mut csv = output.as_ref().map(CsvWriter::create).transpose()?;
    if let Some(c) = csv.as_mut() {
        c.sample(&shell.sim, &u)?;
    }
    let t0 = shell.sim.system.time;
    let started = std::time::Instant::now();
    let samples = samples.max(1);
    for k in 1..=samples {
        shell.sim.run_until(t0 + duration * k as f64 / samples as f64);
        if let Some(c) = csv.as_mut() {
            c.sample(&shell.sim, &u)?;
        }
        if k % (samples / 20).max(1) == 0 || k == samples {
            let d = shell.sim.diagnostics();
            let e = shell.sim.conservation.record(&d);
            repl::progress_line(&format!("  t = {:<22} bodies = {:<4} ΔE/E = {:+.2e}   ", u.time(shell.sim.system.time), d.bodies, e));
        }
    }
    repl::progress_end();
    println!("done in {:.2} s wall-clock, {} steps", started.elapsed().as_secs_f64(), shell.sim.steps);
    print!("{}", report::status(&mut shell.sim, &u));
    print!("{}", report::collisions(&shell.sim, &u));
    print!("{}", report::elements_table(&shell.sim.system, None, &u));
    if let Some(path) = save {
        Scenario::snapshot(&shell.sim.system, shell.sim.config(), &u.spec, &shell.name, &shell.scenario)?.save(&path)?;
        println!("saved final state to {}", path.display());
    }
    Ok(())
}

fn cmd_projectile(
    scenario: &str,
    kv: HashMap<String, String>,
    max_time: Option<f64>,
    output: Option<PathBuf>,
    samples: usize,
) -> Result<()> {
    let mut shell = open(scenario)?;
    let u = shell.units.clone();
    // The shell's messages speak its own syntax (`mass=<m>`); name the flags.
    let spec =
        shell.projectile_from_args(&kv).context("on the command line the projectile is given with --v-inf, --b and --mass or --radius")?;
    let max_time = positive_time(max_time, "--max-time")?
        .map(|t| t * u.sys.time)
        .or(shell.projectile_max_time)
        .unwrap_or_else(|| shell.default_max_time(&spec, [(&spec.v_infinity, &spec.impact_parameter)]));

    println!("== {} ==", shell.name);
    if !shell.scenario.description.is_empty() {
        println!("{}", shell.scenario.description);
    }
    println!(
        "projectile {}: mass {}, radius {}, v_inf = {}, b = {}",
        spec.name,
        u.mass(spec.structure.mass()),
        u.len(spec.structure.radius()),
        u.speed(spec.v_infinity),
        u.len(spec.impact_parameter)
    );
    // The same hyperbola the projectile is put on, so the time is the one
    // the run below will take to its closest approach.
    println!("{}", report::approach_line(&nbody_core::projectile::approach_of(&shell.sim.system, &spec)?, &u));
    let id = shell.sim.inject_projectile(&spec)?;
    {
        let b = shell.sim.system.get(id).unwrap();
        println!(
            "injected at {} with {} (start distance {})",
            u.vec_len(b.position),
            u.vec_speed(b.velocity),
            u.len(shell.sim.trackers.last().unwrap().start_distance)
        );
    }
    let mut csv = output.as_ref().map(CsvWriter::create).transpose()?;
    if let Some(c) = csv.as_mut() {
        c.sample(&shell.sim, &u)?;
    }
    let t0 = shell.sim.system.time;
    let samples = samples.max(1);
    let mut last_label = String::new();
    for k in 1..=samples {
        let t_target = t0 + max_time * k as f64 / samples as f64;
        while shell.sim.step_toward(t_target) > 0.0 {
            if shell.sim.trackers.last().map(|t| t.outcome.is_terminal()).unwrap_or(true) {
                break;
            }
        }
        if let Some(c) = csv.as_mut() {
            c.sample(&shell.sim, &u)?;
        }
        let tracker = shell.sim.trackers.last().unwrap();
        let label = report::outcome_label(&tracker.outcome, &u);
        if label != last_label {
            println!("  t = {:<22} {}", u.time(shell.sim.system.time), label);
            last_label = label;
        }
        if tracker.outcome.is_terminal() {
            break;
        }
    }
    let tracker = shell.sim.trackers.last().unwrap().clone();
    println!();
    println!("{}", report::tracker_summary(&tracker, &shell.sim.system, &u));
    match &tracker.outcome {
        Outcome::Captured { elements, .. } => println!("  orbit: {}", report::elements_line(elements, &u)),
        Outcome::InFlight { .. } | Outcome::Undetermined => {
            println!("  no verdict within {} of simulated time; increase --max-time", u.time(max_time));
            if let Some(el) = tracker.current_elements(&shell.sim.system) {
                println!("  current osculating orbit: {}", report::elements_line(&el, &u));
            }
        }
        _ => {}
    }
    print!("{}", report::collisions(&shell.sim, &u));
    print!("{}", report::status(&mut shell.sim, &u));
    Ok(())
}

fn cmd_sweep(
    scenario: &str,
    b: &str,
    v_inf: &str,
    log_b: bool,
    max_time: Option<f64>,
    kv: HashMap<String, String>,
    json: Option<PathBuf>,
) -> Result<()> {
    let shell = open(scenario)?;
    let u = shell.units.clone();
    let template = shell.projectile_template(&kv).context("on the command line the sweep's projectile is given with --mass or --radius")?;
    let bs: Vec<f64> = repl::parse_range(b, log_b)?.into_iter().map(|x| x * u.sys.length).collect();
    let vs: Vec<f64> = repl::parse_range(v_inf, false)?.into_iter().map(|x| x * u.sys.velocity()).collect();
    let max_time = positive_time(max_time, "--max-time")?
        .map(|t| t * u.sys.time)
        .or(shell.projectile_max_time)
        .unwrap_or_else(|| shell.default_sweep_max_time(&template, &bs, &vs));
    println!("== {} == sweep of {} × {} projectile experiments, max {} each", shell.name, vs.len(), bs.len(), u.time(max_time));
    let result = shell.run_sweep(&template, &bs, &vs, max_time);
    print!("{}", shell.sweep_report(&result));
    if let Some(path) = json {
        std::fs::write(&path, serde_json::to_string_pretty(&SweepJson::new(&result, &u))?)?;
        println!("wrote {}", path.display());
    }
    Ok(())
}

/// What `nbody sweep --json` writes. The sweep itself works in SI; the
/// file carries the axes in the scenario's units, as the console table
/// prints them, and says which units those are.
#[derive(Serialize)]
struct SweepJson<'a> {
    units: &'a UnitSpec,
    /// The columns, in `units.length`.
    impact_parameters: Vec<f64>,
    /// The rows, in `units.length` per `units.time`.
    v_infinities: Vec<f64>,
    /// `grid[iv][ib]`.
    grid: &'a [Vec<OutcomeClass>],
    /// Per row, the share of the swept cross-section (the annulus from the
    /// smallest to the largest `b`, weighted by `2πb db`) that ends
    /// captured, ejected, merged and undetermined.
    cross_section_fractions: Vec<[f64; 4]>,
}

impl<'a> SweepJson<'a> {
    fn new(result: &'a SweepResult, u: &'a Units) -> SweepJson<'a> {
        SweepJson {
            units: &u.spec,
            impact_parameters: result.impact_parameters.iter().map(|b| b / u.sys.length).collect(),
            v_infinities: result.v_infinities.iter().map(|v| v / u.sys.velocity()).collect(),
            grid: &result.grid,
            cross_section_fractions: result.cross_section_fractions(),
        }
    }
}

/// The presets by theme, as `nbody preset` lists them (and as the README
/// and the GUI's menu group them).
fn preset_listing() -> String {
    let mut out = String::new();
    for (group, members) in presets::groups() {
        out.push_str(group);
        out.push('\n');
        for m in members.iter() {
            if let Some((n, d)) = presets::names().iter().find(|(n, _)| n == m) {
                out.push_str(&format!("  {n:<20} {d}\n"));
            }
        }
    }
    out
}

fn cmd_preset(name: Option<String>, output: Option<PathBuf>) -> Result<()> {
    match name {
        None => {
            print!("{}", preset_listing());
            Ok(())
        }
        Some(n) => {
            let sc = presets::preset(&n).ok_or_else(|| anyhow!("unknown preset '{n}'"))?;
            match output {
                Some(path) => {
                    sc.save(&path)?;
                    println!("wrote {}", path.display());
                }
                None => print!("{}", sc.to_toml()?),
            }
            Ok(())
        }
    }
}

fn cmd_info(scenario: &str) -> Result<()> {
    let mut shell = open(scenario)?;
    print!("{}", info_report(&mut shell));
    Ok(())
}

/// What `nbody info` prints for the loaded scenario: its description and
/// units, the body table, the status, the osculating elements about the
/// most massive body, each other body's Hill radius and Roche limits
/// relative to it, the shortest dynamical time and the step it suggests,
/// and the scenario's own projectile.
fn info_report(shell: &mut Shell) -> String {
    let u = shell.units.clone();
    let mut out = String::new();
    let _ = writeln!(out, "== {} ==", shell.name);
    if !shell.scenario.description.is_empty() {
        let _ = writeln!(out, "{}", shell.scenario.description);
    }
    let _ = writeln!(out, "units: {}", u.sys);
    out.push_str(&report::body_table(&shell.sim.system, &u));
    out.push_str(&report::status(&mut shell.sim, &u));
    out.push_str(&report::elements_table(&shell.sim.system, None, &u));
    if let Some(primary) = shell.sim.system.most_massive().cloned() {
        let _ = writeln!(out, "Stability scales relative to {}:", primary.name);
        let l = &u.spec.length;
        let _ = writeln!(
            out,
            "{:<14} {:>16} {:>18} {:>18}  note",
            "name",
            format!("Hill r [{l}]"),
            format!("Roche rigid [{l}]"),
            format!("Roche fluid [{l}]")
        );
        for b in shell.sim.system.bodies() {
            if b.id() == primary.id() {
                continue;
            }
            let mu = shell.sim.system.g * (primary.mass() + b.mass());
            let el = orbit::elements_from_state(mu, b.position - primary.position, b.velocity - primary.velocity);
            let hill = orbit::hill_radius_at(el.periapsis, b.mass(), primary.mass());
            let rr = orbit::roche_limit_rigid(primary.radius(), primary.mean_density(), b.mean_density());
            let rf = orbit::roche_limit_fluid(primary.radius(), primary.mean_density(), b.mean_density());
            let d = (b.position - primary.position).norm();
            let note = if d < rr {
                "inside rigid Roche limit!"
            } else if d < rf {
                "inside fluid Roche limit"
            } else if !el.is_bound() {
                "unbound"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "{:<14} {:>16} {:>18} {:>18}  {}",
                b.name,
                sig(hill / u.sys.length),
                sig(rr / u.sys.length),
                sig(rf / u.sys.length),
                note
            );
        }
    }
    let t_dyn = nbody_core::force::min_dynamical_time(
        &shell.sim.system.positions(),
        &shell.sim.system.masses(),
        shell.sim.system.g,
        shell.sim.system.softening,
    );
    if t_dyn.is_finite() {
        let _ = writeln!(
            out,
            "shortest two-body dynamical time {} (period {}); a fixed step of {} gives 1000 steps per shortest orbit",
            u.time(t_dyn),
            u.time(2.0 * std::f64::consts::PI * t_dyn),
            u.time(2.0 * std::f64::consts::PI * t_dyn / 1000.0)
        );
    }
    if let Some(p) = &shell.projectile {
        let _ = writeln!(
            out,
            "projectile: {} ({}), v_inf = {}, b = {}, direction {}",
            p.name,
            u.mass(p.structure.mass()),
            u.speed(p.v_infinity),
            u.len(p.impact_parameter),
            format_args!("[{}, {}, {}]", sig(p.direction.x), sig(p.direction.y), sig(p.direction.z))
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `nbody preset -o file` without a name used to list the presets and
    /// write nothing, without a word about the ignored flag.
    #[test]
    fn preset_output_needs_a_name() {
        assert!(Cli::try_parse_from(["nbody", "preset", "-o", "out.toml"]).is_err());
        assert!(Cli::try_parse_from(["nbody", "preset", "solar-system", "-o", "out.toml"]).is_ok());
        assert!(Cli::try_parse_from(["nbody", "preset"]).is_ok());
    }

    /// A vector whose first component is negative starts with a hyphen,
    /// and `--direction -1,0,0` (a projectile coming in from the +x side)
    /// was refused as an unexpected argument `-1`, with `--direction=-1,0,0`
    /// the only way to write it. Both forms are read now, for `--offset`
    /// too, and a flag after the vector is still a flag.
    #[test]
    fn a_vector_may_start_with_a_minus_sign() {
        let cli = Cli::try_parse_from(["nbody", "projectile", "capture", "--direction", "-1,0,0", "--offset", "-0.5,1,0", "--b", "2"])
            .expect("parses");
        let Command::Projectile { direction, offset, b, .. } = cli.cmd else { panic!("not a projectile command") };
        assert_eq!((direction.as_deref(), offset.as_deref(), b), (Some("-1,0,0"), Some("-0.5,1,0"), Some(2.0)));
        let cli = Cli::try_parse_from(["nbody", "projectile", "capture", "--direction=-1,0,0"]).expect("parses");
        let Command::Projectile { direction, .. } = cli.cmd else { panic!("not a projectile command") };
        assert_eq!(direction.as_deref(), Some("-1,0,0"));
        // The shell reads the vector the CLI hands it.
        let shell = open("projectile-capture").unwrap();
        let mut kv = HashMap::new();
        kv.insert("dir".to_string(), "-1,0,0".to_string());
        kv.insert("offset".to_string(), "-0.5,1,0".to_string());
        let spec = shell.projectile_from_args(&kv).unwrap();
        assert_eq!(
            (spec.direction, spec.offset_direction),
            (-nbody_core::vector::Vec3::X, Some(nbody_core::vector::Vec3::new(-0.5, 1.0, 0.0)))
        );
    }

    /// `--duration` and `--max-time` must be positive and finite, named in
    /// the error; a flag not given is left to the scenario.
    #[test]
    fn command_line_times_must_be_positive() {
        for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            let e = positive_time(Some(bad), "--duration").unwrap_err().to_string();
            assert!(e.starts_with("--duration must be positive"), "{bad}: {e}");
        }
        assert_eq!(positive_time(Some(2.5), "--max-time").unwrap(), Some(2.5));
        assert_eq!(positive_time(None, "--max-time").unwrap(), None);
    }

    /// `nbody info` reads without a NaN or an infinity in it, for every
    /// preset and for a scenario of `G = 0`: the report gathers the
    /// bodies, the status, the osculating elements and the Hill and Roche
    /// scales, and a degenerate orbit has turned up as NaN in one or
    /// another of them before (a lone body's virial ratio, a fall from
    /// rest's parabola, and under `G = 0` every eccentricity, periapsis
    /// and Hill radius). Under `G = 0` the one infinity is the
    /// eccentricity, the straight line's; its periapsis is the line's
    /// closest point to the primary, 1 au for a body at 1 au moving across
    /// the line of sight, and the Hill radius is taken there.
    #[test]
    fn info_reports_read_without_a_nan() {
        let non_finite = |text: &str| -> Vec<String> {
            text.split(|c: char| c.is_whitespace() || "[](),;:=".contains(c))
                .filter(|w| matches!(*w, "NaN" | "inf" | "-inf" | "+inf"))
                .map(str::to_string)
                .collect()
        };
        for (name, _) in presets::names() {
            let mut shell = open(name).unwrap();
            let report = info_report(&mut shell);
            assert!(non_finite(&report).is_empty(), "{name}: {report}");
            assert!(report.starts_with(&format!("== {} ==\n", shell.name)), "{name}: {report}");
            for heading in ["units: ", "Osculating elements relative to", "Stability scales relative to"] {
                assert!(report.contains(heading), "{name}: no {heading:?} in {report}");
            }
        }
        let text = "[units]\nlength = \"au\"\nmass = \"solar\"\ntime = \"year\"\n[simulation]\ng = 0\n\
                    [[bodies]]\nname = \"Sun\"\nmass = 1\n[[bodies]]\nname = \"Rock\"\nmass = 3e-6\n\
                    position = [1, 0, 0]\nvelocity = [0, 6.28, 0]\n";
        let sc = Scenario::from_toml(text).unwrap();
        let mut shell = Shell::from_built(sc.build().unwrap(), "free".into(), sc).unwrap();
        let report = info_report(&mut shell);
        assert_eq!(non_finite(&report), ["inf"], "{report}");
        let row = report.lines().find(|l| l.starts_with("Rock ") && l.ends_with("NO")).unwrap_or_else(|| panic!("{report}"));
        let fields: Vec<&str> = row.split_whitespace().collect();
        assert_eq!(&fields[..5], ["Rock", "0", "inf", "0.000", "-"], "{row}");
        assert!((fields[5].parse::<f64>().unwrap() - 1.0).abs() < 1e-6, "{row}");
        let scales = report.lines().find(|l| l.starts_with("Rock ") && l.ends_with("unbound")).unwrap_or_else(|| panic!("{report}"));
        let hill: f64 = scales.split_whitespace().nth(1).unwrap().parse().unwrap();
        assert!((hill - (3e-6f64 / 3.0).cbrt()).abs() < 1e-6, "{scales}");
        assert!(!report.contains("shortest two-body dynamical time"), "{report}");
    }

    /// `nbody preset` lists the presets under their theme headings, as the
    /// README says it does, each preset once.
    #[test]
    fn preset_listing_is_grouped() {
        let listing = preset_listing();
        let lines: Vec<&str> = listing.lines().collect();
        for (group, members) in presets::groups() {
            let at = lines.iter().position(|l| l == group).unwrap_or_else(|| panic!("no heading {group}"));
            for (k, m) in members.iter().enumerate() {
                assert!(lines[at + 1 + k].starts_with(&format!("  {m} ")), "{m} under {group}: {:?}", lines[at + 1 + k]);
            }
        }
        for (n, _) in presets::names() {
            assert_eq!(lines.iter().filter(|l| l.split_whitespace().next() == Some(n)).count(), 1, "{n} once");
        }
    }

    /// The trajectory CSV has eight columns, whatever a body is called: a
    /// name with a comma in it (a scenario file or the shell may give one)
    /// was written bare and split its row into nine.
    #[test]
    fn trajectory_csv_keeps_a_name_with_a_comma_in_one_column() {
        assert_eq!(csv_field("Alpha A"), "Alpha A");
        assert_eq!(csv_field("Sun, the"), "\"Sun, the\"");
        assert_eq!(csv_field("the \"Sun\""), "\"the \"\"Sun\"\"\"");
        let mut shell = open("inner-solar-system").unwrap();
        shell.sim.system.find_mut("Sun").unwrap().name = "Sun, the \"star\"".into();
        let path = std::env::temp_dir().join(format!("nbody-trajectory-{}.csv", std::process::id()));
        let mut csv = CsvWriter::create(&path).unwrap();
        csv.sample(&shell.sim, &shell.units).unwrap();
        drop(csv);
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).ok();
        // The fields of one record, read as RFC 4180 reads them.
        fn fields(record: &str) -> Vec<String> {
            let (mut out, mut field, mut quoted) = (Vec::new(), String::new(), false);
            let mut chars = record.chars().peekable();
            while let Some(c) = chars.next() {
                match c {
                    '"' if quoted && chars.peek() == Some(&'"') => {
                        field.push('"');
                        chars.next();
                    }
                    '"' => quoted = !quoted,
                    ',' if !quoted => out.push(std::mem::take(&mut field)),
                    c => field.push(c),
                }
            }
            out.push(field);
            out
        }
        let mut lines = text.lines();
        assert_eq!(fields(lines.next().unwrap()).len(), 8, "the header");
        let sun = fields(lines.next().unwrap());
        assert_eq!(sun.len(), 8, "{sun:?}");
        assert_eq!(sun[1], "Sun, the \"star\"");
        for line in lines {
            assert_eq!(fields(line).len(), 8, "{line}");
        }
    }

    /// `nbody projectile` and `nbody sweep` without `--max-time`, at a
    /// scenario without a `[projectile]`, give the projectile 100 time
    /// units or three flight times to periapsis, whichever is longer. At
    /// the Solar System the default start lies 300 au out, and a hundred
    /// years ended with the projectile still approaching ("no verdict
    /// within 100 year; increase --max-time", 186 au still to go for a
    /// rogue planet at 1 au/yr), every cell of a sweep a `?`; the derived
    /// time sees the flight through to its verdict. A compact system keeps
    /// the hundred units, and a sweep takes the longest its cells need.
    #[test]
    fn projectile_runs_default_to_the_time_their_approach_needs() {
        use nbody_core::projectile::ProjectileSpec;
        use nbody_core::units::{AU, YEAR};
        let shell = open("solar-system").unwrap();
        let kv: HashMap<String, String> =
            [("vinf", "4"), ("b", "5"), ("mass", "1e-6")].into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let spec = shell.projectile_from_args(&kv).unwrap();
        let max_time = shell.default_max_time(&spec, [(&spec.v_infinity, &spec.impact_parameter)]);
        let mu = shell.sim.system.g * (shell.sim.system.total_mass() + spec.structure.mass());
        let d = nbody_core::projectile::default_start_distance(&shell.sim.system, mu, spec.v_infinity, spec.impact_parameter);
        let t_peri = nbody_core::projectile::approach_geometry(mu, spec.v_infinity, spec.impact_parameter, d, spec.direction, None)
            .unwrap()
            .time_to_periapsis;
        assert!(d > 290.0 * AU && 2.0 * t_peri > 100.0 * YEAR, "the old default gave up on the way in: {} yr", t_peri / YEAR);
        assert!((max_time / (3.0 * t_peri) - 1.0).abs() < 1e-12, "{} yr", max_time / YEAR);
        let mut sim = Simulation::new(shell.sim.system.clone(), shell.sim.config().clone());
        sim.inject_projectile(&spec).unwrap();
        let outcome = sim.run_projectile(max_time);
        assert!(outcome.is_terminal(), "{outcome:?} after {} yr", sim.system.time / YEAR);
        assert!(sim.system.time > 100.0 * YEAR && sim.system.time < max_time, "{} yr", sim.system.time / YEAR);
        // A sweep is given what its slowest, widest cell needs.
        let bs = [3.0 * AU, 60.0 * AU];
        let vs = [0.5 * AU / YEAR, 2.0 * AU / YEAR];
        let widest = ProjectileSpec { v_infinity: vs[0], impact_parameter: bs[1], ..spec.clone() };
        let per_cell = shell.default_max_time(&widest, [(&widest.v_infinity, &widest.impact_parameter)]);
        assert!(per_cell > max_time);
        assert_eq!(shell.default_sweep_max_time(&spec, &bs, &vs), per_cell);
        // A compact system: the hundred units stand.
        let inner = open("inner-solar-system").unwrap();
        let quick = inner.projectile_from_args(&kv).unwrap();
        assert_eq!(inner.default_max_time(&quick, [(&quick.v_infinity, &quick.impact_parameter)]), 100.0 * YEAR);
    }

    /// The JSON a sweep writes is in the scenario's units, like the console
    /// table, and says so; the sweep itself works in SI.
    #[test]
    fn sweep_json_is_in_scenario_units() {
        use nbody_core::units::{AU, YEAR};
        let u = Units::new(UnitSpec::astronomical()).unwrap();
        let result = SweepResult {
            impact_parameters: vec![19.0 * AU, 24.0 * AU],
            v_infinities: vec![0.5 * AU / YEAR],
            grid: vec![vec![OutcomeClass::Captured, OutcomeClass::Ejected]],
        };
        let json: serde_json::Value = serde_json::from_str(&serde_json::to_string(&SweepJson::new(&result, &u)).unwrap()).unwrap();
        assert_eq!(json["units"]["length"], "au");
        assert_eq!(json["units"]["time"], "year");
        assert!((json["impact_parameters"][1].as_f64().unwrap() - 24.0).abs() < 1e-12);
        assert!((json["v_infinities"][0].as_f64().unwrap() - 0.5).abs() < 1e-12);
        assert_eq!(json["grid"][0][1], "ejected");
        let fr = &json["cross_section_fractions"][0];
        assert!((fr[0].as_f64().unwrap() + fr[1].as_f64().unwrap() - 1.0).abs() < 1e-12, "captured + ejected: {fr}");
        assert!(fr[1].as_f64().unwrap() > fr[0].as_f64().unwrap(), "the outer annulus weighs more");
    }
}
