//! Interactive shell: edit the system, step it, launch projectiles.

use crate::report::{self, sig, Units};
use anyhow::{anyhow, bail, Context, Result};
use nbody_core::body::{Body, BodyId, BodyKind};
use nbody_core::collision::CollisionMode;
use nbody_core::force::{self, ForceMethod};
use nbody_core::integrator::IntegratorKind;
use nbody_core::material::Material;
use nbody_core::orbit::Elements;
use nbody_core::presets;
use nbody_core::projectile::{self, ProjectileSpec};
use nbody_core::scenario::{self, Built, Scenario};
use nbody_core::simulation::{Simulation, TimestepPolicy};
use nbody_core::structure::{self, SphericalStructure};
use nbody_core::vector::Vec3;
use std::collections::HashMap;
use std::io::{BufRead, Write};

pub const HELP: &str = r#"Commands (quantities in the scenario's units; angles in degrees).
A name with spaces goes in quotes: show "Alpha A", set 'Star 1' name="Star One";
a backslash keeps the character after it: show Kepler-16\ A.
  list | ls                         table of bodies
  show <name>                       structure, orbit, Hill and Roche limits of one body
  elements [primary]                osculating elements of every body
  status | energy                   time, energy drift, integrator settings
  time                              the simulated time
  collisions                        collision log

  add <name> mass=<m> [material=<mat>] [radius=<r>] [core=<mat>] [kind=<k>]
             [pos=x,y,z] [vel=x,y,z] | [orbit=<around>,a[,e[,i[,raan[,argp[,nu]]]]]]
  remove | rm <name>
  set <name> mass=<m> | radius=<r> | material=<mat> | pos=x,y,z | vel=x,y,z | name=<n> | kind=<k>
             (material is applied first, then mass and radius, then the rest, whatever the
             order typed; mass and radius together make a uniform body of exactly those)
  shell <name> add <thickness> <material>     add an outer shell
  shell <name> pop                            remove the outer shell
  circular <name> around <other>              circular orbit at the current distance
  orbit <name> around <other> a=<a> [e=] [i=] [raan=] [argp=] [nu=]
  barycentre | barycenter                     move to the centre-of-mass frame

  step [n]                          advance n steps (default 1)
  run <duration>                    advance by a duration
  dt <value> | adaptive <eta>[,<dt_min>,<dt_max>]
             (until one is given, dt is 1/1000 of the shortest orbit and is chosen again after each edit)
  integrator leapfrog|yoshida4|pefrl|rk4
  collisions none|merge|bounce|physical
  softening <length> | force direct|bh[,theta]

  projectile vinf=<v> b=<b> (mass=<m>|radius=<r>) [material=] [core=] [name=] [dir=x,y,z] [offset=x,y,z] [dist=<d>]
             (what is not given comes from the scenario's [projectile] or the last launch; material=
             alone re-makes that body in the material at its mass; a name already in use gets a number)
  outcome                           status of the latest projectile
  sweep vinf=<lo>:<hi>:<n> b=<lo>:<hi>:<n> [maxtime=<t>] [log] [projectile options]   (log: geometric b)
                                    outcome grid; each run starts from a copy of the current system

  materials | presets
  save <file.toml> | load <file.toml | preset-name>
  units <length> <mass> <time>      change display/input units (e.g. units au solar year)
  help | ?
  quit | exit | q
"#;

/// Overwrite the current stderr line on a terminal; print a new line otherwise.
pub fn progress_line(text: &str) {
    use std::io::IsTerminal;
    if std::io::stderr().is_terminal() {
        eprint!("\r{text}");
    } else {
        eprintln!("{}", text.trim_end());
    }
}

pub fn progress_end() {
    use std::io::IsTerminal;
    if std::io::stderr().is_terminal() {
        eprintln!();
    }
}

pub struct Shell {
    pub sim: Simulation,
    pub units: Units,
    pub name: String,
    /// The scenario the shell was loaded from; its description, duration,
    /// `[projectile]` and `[view]` are carried into `save`d files.
    pub scenario: Scenario,
    pub projectile: Option<ProjectileSpec>,
    pub projectile_max_time: Option<f64>,
    /// The fixed step was chosen from the shortest dynamical time rather
    /// than given, and is chosen again after every edit of the system until
    /// `dt` or `adaptive` fixes one.
    pub auto_dt: bool,
    pub quiet: bool,
}

/// Split a command line into words the way a shell does. Whitespace
/// separates words; double or single quotes keep it inside one (`show
/// "Alpha A"`, `set 'Star 1' name="Star One"`), and a backslash outside
/// quotes keeps the character after it (`show Kepler-16\ A`). The quotes
/// themselves are dropped, so `name="Star One"` reaches [`parse_kv`] as
/// `name=Star One`; inside quotes every character is literal. An unclosed
/// quote or a trailing backslash is an error rather than a silent guess.
pub fn tokenize(line: &str) -> Result<Vec<String>> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut in_word = false;
    let mut quote: Option<char> = None;
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => word.push(c),
            None => match c {
                '"' | '\'' => {
                    quote = Some(c);
                    in_word = true;
                }
                '\\' => {
                    let next = chars.next().ok_or_else(|| anyhow!("a backslash at the end of the line escapes nothing"))?;
                    word.push(next);
                    in_word = true;
                }
                c if c.is_whitespace() => {
                    if in_word {
                        words.push(std::mem::take(&mut word));
                        in_word = false;
                    }
                }
                c => {
                    word.push(c);
                    in_word = true;
                }
            },
        }
    }
    if let Some(q) = quote {
        bail!("unclosed {q} quote");
    }
    if in_word {
        words.push(word);
    }
    Ok(words)
}

fn parse_kv(tokens: &[&str]) -> (Vec<String>, HashMap<String, String>) {
    let mut positional = Vec::new();
    let mut kv = HashMap::new();
    for t in tokens {
        if let Some((k, v)) = t.split_once('=') {
            kv.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        } else {
            positional.push(t.to_string());
        }
    }
    (positional, kv)
}

/// Refuse any `key=value` of `kv` whose key `command` does not read,
/// naming it and the keys that are read. A misspelt key (`materail=ice`,
/// `dirr=0,1,0`) was ignored without a word and the command went ahead
/// without it, the body made of rock and the projectile fired along +x:
/// the silence `set` already refuses an unknown property with, and a
/// scenario file a key it does not know.
fn only_keys(command: &str, kv: &HashMap<String, String>, known: &[&str]) -> Result<()> {
    let mut unknown: Vec<&str> = kv.keys().map(String::as_str).filter(|k| !known.contains(k)).collect();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    bail!(
        "{command}: unknown {} {} (it takes {})",
        if unknown.len() == 1 { "key" } else { "keys" },
        unknown.iter().map(|k| format!("'{k}'")).collect::<Vec<_>>().join(", "),
        known.join(", ")
    )
}

/// The `key=value`s `projectile` reads; `sweep` reads these with `maxtime`,
/// its `vinf` and `b` being ranges.
const PROJECTILE_KEYS: [&str; 11] = ["name", "mass", "radius", "material", "core", "vinf", "v_inf", "b", "dir", "offset", "dist"];

/// A number, with any space around it ignored: the parts of a quoted
/// vector or range (`pos="1, 2, 3"`, `b="19 : 24 : 41"`) arrive with the
/// spaces that follow their commas and colons, and `' 2'` is a number.
fn parse_f64(s: &str, what: &str) -> Result<f64> {
    let s = s.trim();
    s.parse::<f64>().with_context(|| format!("{what}: '{s}' is not a number"))
}

fn parse_positive(s: &str, what: &str) -> Result<f64> {
    let x = parse_f64(s, what)?;
    if !(x > 0.0 && x.is_finite()) {
        bail!("{what} must be positive and finite (got {x})");
    }
    Ok(x)
}

/// A vector, each component a finite number: `pos=inf,0,0` or
/// `vel=0,nan,0` (which `parse` reads as infinity and NaN) put a body at
/// infinity, and the energy and every force with it read NaN from then on.
fn parse_vec3(s: &str, what: &str) -> Result<Vec3> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 3 {
        bail!("{what}: expected x,y,z, got '{s}'");
    }
    let v = Vec3::new(parse_f64(parts[0], what)?, parse_f64(parts[1], what)?, parse_f64(parts[2], what)?);
    if !v.is_finite() {
        bail!("{what}: every component must be a finite number, got '{s}'");
    }
    Ok(v)
}

fn parse_material(s: &str) -> Result<Material> {
    Material::parse(s).ok_or_else(|| {
        anyhow!("unknown material '{s}'; known: {}", Material::BUILTIN.iter().map(|m| m.name()).collect::<Vec<_>>().join(", "))
    })
}

/// `lo:hi:n` → n values, linear or geometric (which needs positive bounds).
pub fn parse_range(s: &str, log: bool) -> Result<Vec<f64>> {
    let parts: Vec<&str> = s.split(':').collect();
    match parts.len() {
        1 => Ok(vec![parse_f64(parts[0], "range")?]),
        3 => {
            let lo = parse_f64(parts[0], "range start")?;
            let hi = parse_f64(parts[1], "range end")?;
            let n: usize = parts[2].trim().parse().context("range count")?;
            if n == 0 {
                bail!("range count must be positive");
            }
            if log && !(lo > 0.0 && hi > 0.0) {
                bail!("geometric spacing needs positive bounds, got {lo}:{hi}");
            }
            if n == 1 {
                return Ok(vec![lo]);
            }
            Ok((0..n)
                .map(|k| {
                    let t = k as f64 / (n - 1) as f64;
                    if log {
                        lo * (hi / lo).powf(t)
                    } else {
                        lo + (hi - lo) * t
                    }
                })
                .collect())
        }
        _ => bail!("expected lo:hi:n, got '{s}'"),
    }
}

impl Shell {
    pub fn from_built(built: Built, name: String, scenario: Scenario) -> Result<Shell> {
        let units = Units::new(built.unit_spec.clone())?;
        Ok(Shell {
            sim: Simulation::new(built.system, built.config),
            units,
            name,
            scenario,
            projectile: built.projectile,
            projectile_max_time: built.projectile_max_time,
            auto_dt: built.auto_dt,
            quiet: false,
        })
    }

    pub fn load_scenario(arg: &str) -> Result<Scenario> {
        let path = std::path::Path::new(arg);
        if path.exists() {
            return Ok(Scenario::load(path)?);
        }
        if let Some(p) = presets::preset(arg) {
            return Ok(p);
        }
        bail!(
            "'{arg}' is neither a file nor a preset; presets: {}",
            presets::names().iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ")
        )
    }

    /// Build a structure from REPL-style arguments (`mass=`, `radius=`,
    /// `material=`, `core=`) exactly as a scenario table would build it,
    /// through [`scenario::build_structure`]; `label` names the body in
    /// errors.
    pub fn structure_from_args(&self, label: &str, kv: &HashMap<String, String>) -> Result<SphericalStructure> {
        let u = &self.units.sys;
        if !kv.contains_key("mass") && !kv.contains_key("radius") {
            bail!("give mass=<m> and/or radius=<r>");
        }
        let mass = kv.get("mass").map(|s| parse_f64(s, "mass")).transpose()?.map(|m| m * u.mass);
        let radius = kv.get("radius").map(|s| parse_f64(s, "radius")).transpose()?.map(|r| r * u.length);
        let material = kv.get("material").map(|s| parse_material(s)).transpose()?;
        let core = kv.get("core").map(|s| parse_material(s)).transpose()?;
        Ok(scenario::build_structure(label, mass, radius, material, core, Vec::new())?)
    }

    pub fn run(&mut self) -> Result<()> {
        println!("N-body shell: '{}' with {} bodies. Type 'help' for commands.", self.name, self.sim.system.len());
        print!("{}", report::body_table(&self.sim.system, &self.units));
        let stdin = std::io::stdin();
        let mut out = std::io::stdout();
        loop {
            print!("nbody> ");
            out.flush()?;
            let mut line = String::new();
            if stdin.lock().read_line(&mut line)? == 0 {
                println!();
                break;
            }
            match self.execute(line.trim()) {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) => println!("error: {e:#}"),
            }
        }
        Ok(())
    }

    fn body_id(&self, name: &str) -> Result<nbody_core::body::BodyId> {
        Ok(self.sim.system.id_of(name)?)
    }

    /// `add`'s `orbit=<around>,a[,e[,i[,raan[,argp[,nu]]]]]` (angles in
    /// degrees) as the primary's id and SI elements.
    fn orbit_from_arg(&self, spec: &str) -> Result<(nbody_core::body::BodyId, Elements)> {
        let u = self.units.sys;
        let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
        let around = self.body_id(parts[0]).map_err(|_| anyhow!("orbit: no body '{}'", parts[0]))?;
        let num = |i: usize, default: f64| -> Result<f64> {
            parts.get(i).map(|s| parse_f64(s, "orbit")).transpose().map(|v| v.unwrap_or(default))
        };
        let el = Elements {
            a: num(1, 1.0)? * u.length,
            e: num(2, 0.0)?,
            inclination: num(3, 0.0)?.to_radians(),
            raan: num(4, 0.0)?.to_radians(),
            arg_periapsis: num(5, 0.0)?.to_radians(),
            true_anomaly: num(6, 0.0)?.to_radians(),
        };
        Ok((around, el))
    }

    pub fn execute(&mut self, line: &str) -> Result<bool> {
        if line.is_empty() || line.starts_with('#') {
            return Ok(true);
        }
        let words = tokenize(line)?;
        let tokens: Vec<&str> = words.iter().map(String::as_str).collect();
        let Some(first) = tokens.first() else { return Ok(true) };
        let cmd = first.to_ascii_lowercase();
        let args = &tokens[1..];
        let u = self.units.sys;
        match cmd.as_str() {
            "help" | "?" => print!("{HELP}"),
            "quit" | "exit" | "q" => return Ok(false),
            "list" | "ls" => print!("{}", report::body_table(&self.sim.system, &self.units)),
            "show" => {
                let name = args.first().ok_or_else(|| anyhow!("show <name>"))?;
                let b = self.sim.system.find(name).ok_or_else(|| anyhow!("no body '{name}'"))?;
                print!("{}", report::body_detail(&self.sim.system, b, &self.units));
            }
            "elements" => {
                if let Some(name) = args.first() {
                    self.sim.system.find(name).ok_or_else(|| anyhow!("no body '{name}'"))?;
                }
                print!("{}", report::elements_table(&self.sim.system, args.first().copied(), &self.units))
            }
            "status" | "energy" => print!("{}", report::status(&mut self.sim, &self.units)),
            "collisions" if args.is_empty() => print!("{}", report::collisions(&self.sim, &self.units)),
            "materials" => {
                for m in Material::BUILTIN.iter() {
                    println!("  {:<9} rho = {:>5.0} kg/m^3  e = {:.2}  {}", m.name(), m.density(), m.restitution(), m.description());
                }
            }
            "presets" => {
                for (n, d) in presets::names() {
                    println!("  {n:<20} {d}");
                }
            }
            "add" => {
                let (pos, kv) = parse_kv(args);
                let name = pos.first().ok_or_else(|| anyhow!("add <name> mass=<m> ..."))?.clone();
                only_keys("add", &kv, &["mass", "radius", "material", "core", "kind", "pos", "vel", "orbit"])?;
                // Alternatives, as in a scenario table: the orbit fixed the
                // state and a `pos=` or `vel=` typed beside it changed nothing.
                if kv.contains_key("orbit") && (kv.contains_key("pos") || kv.contains_key("vel")) {
                    bail!("add: give orbit=, or pos= and vel=, not both: the orbit fixes them");
                }
                if self.sim.system.find(&name).is_some() {
                    bail!("a body named '{name}' already exists");
                }
                let structure = self.structure_from_args(&name, &kv)?;
                let kind = kv
                    .get("kind")
                    .map(|k| BodyKind::parse(k).ok_or_else(|| anyhow!("unknown kind '{k}'")))
                    .transpose()?
                    .unwrap_or_default();
                let position = kv.get("pos").map(|s| parse_vec3(s, "pos")).transpose()?.unwrap_or(Vec3::ZERO) * u.length;
                let velocity = kv.get("vel").map(|s| parse_vec3(s, "vel")).transpose()?.unwrap_or(Vec3::ZERO) * u.velocity();
                // Read `orbit=` before touching the system, and take the body
                // out again if the elements cannot be placed: left behind, it
                // would sit at `pos` (the origin by default, inside the
                // primary) without the energy baseline being reset.
                let orbit = kv.get("orbit").map(|o| self.orbit_from_arg(o)).transpose()?;
                let id = self.sim.system.add(Body::new(name.clone(), structure, position, velocity).with_kind(kind));
                if let Some((around, el)) = orbit {
                    if let Err(e) = self.sim.system.set_orbit(id, around, &el) {
                        self.sim.system.remove(id);
                        return Err(e.into());
                    }
                }
                self.sim.reset_baseline();
                let b = self.sim.system.get(id).unwrap();
                println!("added {} ({}, R = {})", b.name, self.units.mass(b.mass()), self.units.len(b.radius()));
                self.repick_dt();
            }
            "remove" | "rm" => {
                let name = args.first().ok_or_else(|| anyhow!("remove <name>"))?;
                let id = self.body_id(name)?;
                // With any tracker that followed it as a projectile (see
                // Simulation::remove_body): `outcome` would otherwise report
                // the flight of a body that is gone.
                self.sim.remove_body(id);
                println!("removed {name}");
                self.repick_dt();
            }
            "set" => {
                let (pos, kv) = parse_kv(args);
                let name = pos.first().ok_or_else(|| anyhow!("set <name> key=value ..."))?;
                let id = self.body_id(name)?;
                self.set_properties(id, &kv)?;
                let b = self.sim.system.get(id).unwrap();
                print!("{}", report::body_detail(&self.sim.system, b, &self.units));
                self.repick_dt();
            }
            "shell" => {
                let name = args.first().ok_or_else(|| anyhow!("shell <name> add <thickness> <material> | pop"))?;
                let id = self.body_id(name)?;
                let b = self.sim.system.get_mut(id).unwrap();
                let mut s = b.structure().clone();
                match args.get(1).map(|s| s.to_ascii_lowercase()).as_deref() {
                    Some("add") => {
                        let t = parse_f64(args.get(2).ok_or_else(|| anyhow!("thickness missing"))?, "thickness")? * u.length;
                        let m = parse_material(args.get(3).ok_or_else(|| anyhow!("material missing"))?)?;
                        s.push_shell(t, m)?;
                    }
                    Some("pop") => {
                        s.pop_shell().ok_or_else(|| anyhow!("a body must keep at least one layer"))?;
                    }
                    _ => bail!("shell <name> add <thickness> <material> | shell <name> pop"),
                }
                b.set_structure(s);
                self.sim.reset_baseline();
                let b = self.sim.system.get(id).unwrap();
                print!("{}", report::body_detail(&self.sim.system, b, &self.units));
                self.repick_dt();
            }
            "circular" => {
                if args.len() < 3 || !args[1].eq_ignore_ascii_case("around") {
                    bail!("circular <name> around <other>");
                }
                let id = self.body_id(args[0])?;
                let around = self.body_id(args[2])?;
                self.sim.system.set_circular_orbit(id, around, Vec3::Z)?;
                self.sim.reset_baseline();
                println!("{}", report::elements_table(&self.sim.system, Some(args[2]), &self.units));
                self.repick_dt();
            }
            "orbit" => {
                if args.len() < 3 || !args[1].eq_ignore_ascii_case("around") {
                    bail!("orbit <name> around <other> a=<a> [e= i= raan= argp= nu=]");
                }
                let id = self.body_id(args[0])?;
                let around = self.body_id(args[2])?;
                let (_, kv) = parse_kv(&args[3..]);
                only_keys("orbit", &kv, &["a", "e", "i", "raan", "argp", "nu"])?;
                let get = |k: &str, d: f64| -> Result<f64> { kv.get(k).map(|s| parse_f64(s, k)).transpose().map(|v| v.unwrap_or(d)) };
                let el = Elements {
                    a: get("a", 1.0)? * u.length,
                    e: get("e", 0.0)?,
                    inclination: get("i", 0.0)?.to_radians(),
                    raan: get("raan", 0.0)?.to_radians(),
                    arg_periapsis: get("argp", 0.0)?.to_radians(),
                    true_anomaly: get("nu", 0.0)?.to_radians(),
                };
                self.sim.system.set_orbit(id, around, &el)?;
                self.sim.reset_baseline();
                println!("{}", report::elements_table(&self.sim.system, Some(args[2]), &self.units));
                self.repick_dt();
            }
            "barycentre" | "barycenter" => {
                self.sim.system.move_to_barycentre();
                self.sim.reset_baseline();
                println!("moved to the centre-of-mass frame");
            }
            "step" => {
                let n: usize = args.first().map(|s| s.parse()).transpose().context("step count")?.unwrap_or(1);
                let mut taken = 0;
                while taken < n && self.sim.step() > 0.0 {
                    taken += 1;
                }
                print!("{}", report::status(&mut self.sim, &self.units));
                if taken < n {
                    bail!(
                        "{taken} of {n} steps taken: with dt_max infinite and no two bodies pulling on or closing on each \
                         other, nothing bounds the adaptive step; use run <duration>, or adaptive <eta>,<dt_min>,<dt_max>"
                    );
                }
            }
            "run" => {
                let d = parse_positive(args.first().ok_or_else(|| anyhow!("run <duration>"))?, "duration")? * u.time;
                self.advance_with_progress(d);
                print!("{}", report::status(&mut self.sim, &self.units));
            }
            "dt" => {
                let dt = parse_f64(args.first().ok_or_else(|| anyhow!("dt <value>"))?, "dt")? * u.time;
                let policy = TimestepPolicy::Fixed { dt };
                policy.validate().map_err(|e| anyhow!(e))?;
                self.auto_dt = false;
                self.sim.set_timestep(policy);
                println!("fixed step {}", self.units.time(dt));
            }
            "adaptive" => {
                let parts: Vec<&str> = args.first().ok_or_else(|| anyhow!("adaptive <eta>[,<dt_min>,<dt_max>]"))?.split(',').collect();
                let eta = parse_f64(parts[0], "eta")?;
                let dt_min = parts.get(1).map(|s| parse_f64(s, "dt_min")).transpose()?.unwrap_or(0.0) * u.time;
                let dt_max = parts.get(2).map(|s| parse_f64(s, "dt_max")).transpose()?.unwrap_or(f64::INFINITY) * u.time;
                let policy = TimestepPolicy::Adaptive { eta, dt_min, dt_max };
                policy.validate().map_err(|e| anyhow!(e))?;
                self.auto_dt = false;
                self.sim.set_timestep(policy);
                println!("adaptive steps: eta = {eta}");
            }
            "integrator" => {
                let k = IntegratorKind::parse(args.first().ok_or_else(|| anyhow!("integrator <kind>"))?)
                    .ok_or_else(|| anyhow!("unknown integrator"))?;
                self.sim.set_integrator(k);
                println!("{}: {}", k, k.description());
            }
            "collisions" => {
                let m = CollisionMode::parse(args[0]).ok_or_else(|| anyhow!("unknown collision mode"))?;
                self.sim.set_collisions(m);
                println!("collisions: {m}");
            }
            "softening" => {
                let e = parse_f64(args.first().ok_or_else(|| anyhow!("softening <length>"))?, "softening")?;
                // The force law squares it, so a negative length would act
                // as its absolute value while every report carried the sign.
                if !(e >= 0.0 && e.is_finite()) {
                    bail!("softening must be a non-negative finite length (got {e})");
                }
                let e = e * u.length;
                self.sim.system.softening = e;
                self.sim.reset_baseline();
                println!("softening {}", self.units.len(e));
            }
            "force" => {
                let spec = args.first().ok_or_else(|| anyhow!("force direct|bh[,theta]"))?;
                let parts: Vec<&str> = spec.split(',').collect();
                let f = match parts[0].trim().to_ascii_lowercase().as_str() {
                    "direct" => ForceMethod::Direct,
                    "bh" | "barnes_hut" | "tree" => {
                        ForceMethod::BarnesHut { theta: parts.get(1).map(|s| parse_f64(s, "theta")).transpose()?.unwrap_or(0.5) }
                    }
                    _ => bail!("force direct|bh[,theta]"),
                };
                // The acceptance test squares theta, so a negative angle
                // would act as its absolute value with the sign in every
                // report; NaN and infinity would open or accept every node.
                f.validate().map_err(|e| anyhow!(e))?;
                self.sim.set_force(f);
                println!("forces: {f:?}");
            }
            "projectile" => {
                let (_, kv) = parse_kv(args);
                let spec = self.projectile_from_args(&kv)?;
                // Read before the launch, which it describes: how far to
                // `run` to see the encounter.
                let geo = projectile::approach_of(&self.sim.system, &spec)?;
                let id = self.sim.inject_projectile(&spec)?;
                let b = self.sim.system.get(id).unwrap();
                println!(
                    "launched {} ({}) from {} at {}; v_inf = {}, b = {}",
                    b.name,
                    self.units.mass(b.mass()),
                    self.units.vec_len(b.position),
                    self.units.vec_speed(b.velocity),
                    self.units.speed(spec.v_infinity),
                    self.units.len(spec.impact_parameter)
                );
                println!("{}", report::approach_line(&geo, &self.units));
                self.projectile = Some(spec);
            }
            "outcome" => {
                let t = self.sim.trackers.last().ok_or_else(|| anyhow!("no projectile launched yet"))?;
                println!("{}", report::tracker_summary(t, &self.sim.system, &self.units));
                if let Some(el) = t.current_elements(&self.sim.system) {
                    println!("  now: {}", report::elements_line(&el, &self.units));
                }
            }
            "sweep" => {
                let (flags, kv) = parse_kv(args);
                let log = flags.iter().any(|f| f.eq_ignore_ascii_case("log"));
                if let Some(word) = flags.iter().find(|f| !f.eq_ignore_ascii_case("log")) {
                    bail!("sweep: unknown word '{word}' (the only flag is log; options are key=value)");
                }
                let template = self.projectile_template(&kv)?;
                let bs = parse_range(kv.get("b").ok_or_else(|| anyhow!("b=lo:hi:n"))?, log)?
                    .into_iter()
                    .map(|b| b * u.length)
                    .collect::<Vec<_>>();
                let vs = parse_range(kv.get("vinf").ok_or_else(|| anyhow!("vinf=lo:hi:n"))?, false)?
                    .into_iter()
                    .map(|v| v * u.velocity())
                    .collect::<Vec<_>>();
                let max_time = kv
                    .get("maxtime")
                    .map(|s| parse_positive(s, "maxtime"))
                    .transpose()?
                    .map(|t| t * u.time)
                    .or(self.projectile_max_time)
                    .unwrap_or_else(|| self.default_sweep_max_time(&template, &bs, &vs));
                let result = self.run_sweep(&template, &bs, &vs, max_time);
                print!("{}", self.sweep_report(&result));
            }
            "save" => {
                let path = args.first().ok_or_else(|| anyhow!("save <file.toml>"))?;
                let sc = Scenario::snapshot(&self.sim.system, self.sim.config(), &self.units.spec, &self.name, &self.scenario)?;
                sc.save(path)?;
                println!("saved {} bodies to {path}", self.sim.system.len());
            }
            "load" => {
                let arg = args.first().ok_or_else(|| anyhow!("load <file.toml | preset>"))?;
                let sc = Self::load_scenario(arg)?;
                let name = if sc.name.is_empty() { arg.to_string() } else { sc.name.clone() };
                let built = sc.build()?;
                *self = Shell::from_built(built, name, sc)?;
                print!("{}", report::body_table(&self.sim.system, &self.units));
            }
            "units" => {
                if args.len() != 3 {
                    bail!("units <length> <mass> <time>");
                }
                self.units = Units::new(nbody_core::scenario::UnitSpec::new(args[0], args[1], args[2]))?;
                println!("display units: {}", self.units.sys);
            }
            "time" => println!("t = {}", self.units.time(self.sim.system.time)),
            other => bail!("unknown command '{other}' (try 'help')"),
        }
        Ok(true)
    }

    pub fn projectile_from_args(&self, kv: &HashMap<String, String>) -> Result<ProjectileSpec> {
        self.projectile_spec(kv, false)
    }

    /// The projectile a sweep varies: every option `projectile` takes
    /// except `vinf` and `b`, which the sweep's ranges set cell by cell (so
    /// a range given for either is not an error here), and `maxtime`, the
    /// sweep's own. Anything not given falls back to the loaded
    /// `[projectile]`, as it does for `projectile`.
    pub fn projectile_template(&self, kv: &HashMap<String, String>) -> Result<ProjectileSpec> {
        let mut kv = kv.clone();
        for key in ["vinf", "v_inf", "b", "maxtime"] {
            kv.remove(key);
        }
        self.projectile_spec(&kv, true)
    }

    /// How long a projectile run or a sweep's cells get when neither the
    /// command nor the scenario's `[projectile]` says: 100 time units, or
    /// three times the flight time to periapsis of the approach when that
    /// is longer (`projectile::default_max_time`), so that a launch from
    /// far out is given the time to come in, pass and go back out to where
    /// an ejection is declared. A sweep gets the longest time any of its
    /// cells needs: its slowest, widest approach takes the longest.
    pub fn default_max_time<'a>(&self, template: &ProjectileSpec, cells: impl IntoIterator<Item = (&'a f64, &'a f64)>) -> f64 {
        let floor = 100.0 * self.units.sys.time;
        let mut spec = template.clone();
        let mut longest = floor;
        for (&v_inf, &b) in cells {
            spec.v_infinity = v_inf;
            spec.impact_parameter = b;
            longest = longest.max(projectile::default_max_time(&self.sim.system, &spec, floor));
        }
        longest
    }

    /// [`default_max_time`](Self::default_max_time) for a sweep over `vs` and `bs`.
    pub fn default_sweep_max_time(&self, template: &ProjectileSpec, bs: &[f64], vs: &[f64]) -> f64 {
        self.default_max_time(template, vs.iter().flat_map(|v| bs.iter().map(move |b| (v, b))))
    }

    /// For a `template` a missing `vinf` gets a placeholder, since the
    /// sweep overwrites it; otherwise it is an error.
    fn projectile_spec(&self, kv: &HashMap<String, String>, template: bool) -> Result<ProjectileSpec> {
        only_keys(if template { "sweep" } else { "projectile" }, kv, &PROJECTILE_KEYS)?;
        let u = self.units.sys;
        let base = self.projectile.clone();
        let name = kv.get("name").cloned().or_else(|| base.as_ref().map(|b| b.name.clone())).unwrap_or_else(|| "projectile".into());
        let structure = if kv.contains_key("mass") || kv.contains_key("radius") {
            self.structure_from_args(&name, kv)?
        } else if let Some(b) = &base {
            // A material alone re-makes the base body in it at the same
            // mass; with a core, at the same mass and radius.
            let material = kv.get("material").map(|s| parse_material(s)).transpose()?;
            let core = kv.get("core").map(|s| parse_material(s)).transpose()?;
            match (material, core) {
                (None, None) => b.structure.clone(),
                (Some(mantle), None) => b.structure.with_material(mantle)?,
                (Some(mantle), Some(core)) => structure::fit_two_layer(core, mantle, b.structure.mass(), b.structure.radius())?,
                (None, Some(_)) => bail!("core=<mat> needs material=<mat> for the mantle"),
            }
        } else {
            bail!("give mass=<m> or radius=<r> for the projectile");
        };
        let v_inf = match kv.get("vinf").or(kv.get("v_inf")) {
            Some(s) => parse_f64(s, "vinf")? * u.velocity(),
            None => match base.as_ref().map(|b| b.v_infinity) {
                Some(v) => v,
                None if template => u.velocity(),
                None => bail!("give vinf=<speed>"),
            },
        };
        let b = match kv.get("b") {
            Some(s) => parse_f64(s, "b")? * u.length,
            None => base.as_ref().map(|b| b.impact_parameter).unwrap_or(0.0),
        };
        let mut spec = ProjectileSpec::new(name, structure, v_inf, b);
        spec.direction = match kv.get("dir") {
            Some(s) => parse_vec3(s, "dir")?,
            None => base.as_ref().map(|b| b.direction).unwrap_or(Vec3::X),
        };
        spec.offset_direction = match kv.get("offset") {
            Some(s) => Some(parse_vec3(s, "offset")?),
            None => base.as_ref().and_then(|b| b.offset_direction),
        };
        spec.start_distance = match kv.get("dist") {
            Some(s) => Some(parse_f64(s, "dist")? * u.length),
            None => base.as_ref().and_then(|b| b.start_distance),
        };
        Ok(spec)
    }

    /// `set`'s properties, applied in a fixed order whatever order they
    /// were typed in (a `HashMap` hands them over in a different order on
    /// each run, and mass then radius is not radius then mass). Every value
    /// is parsed first, so an unknown key or a bad number (a mass of zero
    /// included) leaves the body untouched; then the material; then mass
    /// and radius, both at once making the body a uniform sphere of exactly
    /// that mass and radius in its material (or the one given), as a
    /// scenario table would, one alone rescaling it homologously; then
    /// position, velocity, name and kind. A new name that another body
    /// already has is refused, as `add` refuses it.
    fn set_properties(&mut self, id: BodyId, kv: &HashMap<String, String>) -> Result<()> {
        let u = self.units.sys;
        let (mut mass, mut radius, mut material) = (None, None, None);
        let (mut position, mut velocity, mut new_name, mut kind) = (None, None, None, None);
        for (k, v) in kv {
            match k.as_str() {
                "mass" => mass = Some(parse_positive(v, "mass")? * u.mass),
                "radius" => radius = Some(parse_positive(v, "radius")? * u.length),
                "material" => material = Some(parse_material(v)?),
                "pos" => position = Some(parse_vec3(v, "pos")? * u.length),
                "vel" => velocity = Some(parse_vec3(v, "vel")? * u.velocity()),
                "name" => new_name = Some(v.clone()),
                "kind" => kind = Some(BodyKind::parse(v).ok_or_else(|| anyhow!("unknown kind '{v}'"))?),
                other => bail!("unknown property '{other}'"),
            }
        }
        if let Some(n) = &new_name {
            if n.is_empty() {
                bail!("a body needs a name");
            }
            if self.sim.system.find(n).is_some_and(|other| other.id() != id) {
                bail!("a body named '{n}' already exists");
            }
        }
        let b = self.sim.system.get_mut(id).unwrap();
        match (mass, radius) {
            (Some(m), Some(r)) => {
                let base = material.unwrap_or_else(|| b.material().clone());
                let uniform = scenario::build_structure(&b.name, Some(m), Some(r), Some(base), None, Vec::new())?;
                b.set_structure(uniform);
            }
            (mass, radius) => {
                if let Some(m) = material {
                    b.set_material(m)?;
                }
                if let Some(m) = mass {
                    b.set_mass(m)?;
                }
                if let Some(r) = radius {
                    b.set_radius(r)?;
                }
            }
        }
        if let Some(p) = position {
            b.position = p;
        }
        if let Some(v) = velocity {
            b.velocity = v;
        }
        if let Some(n) = new_name {
            b.name = n;
        }
        if let Some(k) = kind {
            b.kind = k;
        }
        self.sim.reset_baseline();
        Ok(())
    }

    /// While the step is the automatic one, choose it again from the
    /// shortest two-body dynamical time, as `Scenario::build` does. A shell
    /// that starts empty would otherwise keep a step of one whole time unit
    /// (a year in the default units) whatever is added to it, and `run 1`
    /// would cover an Earth orbit in a single step.
    fn repick_dt(&mut self) {
        if !self.auto_dt {
            return;
        }
        let s = &self.sim.system;
        let t = force::min_dynamical_time(&s.positions(), &s.masses(), s.g, s.softening);
        if !t.is_finite() {
            return;
        }
        let dt = 2.0 * std::f64::consts::PI * t / 1000.0;
        if dt != self.sim.config().timestep.nominal_dt() {
            self.sim.set_timestep(TimestepPolicy::Fixed { dt });
            println!("step: dt = {} (1/1000 of the shortest orbit; `dt` or `adaptive` fixes it)", self.units.time(dt));
        }
    }

    pub fn advance_with_progress(&mut self, duration: f64) {
        let t0 = self.sim.system.time;
        let chunks = 20;
        for k in 1..=chunks {
            self.sim.run_until(t0 + duration * k as f64 / chunks as f64);
            if !self.quiet && duration * self.units.sys.time > 0.0 {
                let d = self.sim.diagnostics();
                let e = self.sim.conservation.record(&d);
                progress_line(&format!(
                    "  t = {:<22} bodies = {:<4} ΔE/E = {:+.2e}   ",
                    self.units.time(self.sim.system.time),
                    d.bodies,
                    e
                ));
            }
        }
        if !self.quiet {
            progress_end();
        }
    }

    pub fn run_sweep(&self, template: &ProjectileSpec, bs: &[f64], vs: &[f64], max_time: f64) -> projectile::SweepResult {
        let total = bs.len() * vs.len();
        let mut progress = |done: usize, _total: usize| {
            if done.is_multiple_of((total / 20).max(1)) || done == total {
                progress_line(&format!("  sweep {done}/{total}   "));
            }
        };
        let r = projectile::sweep(&self.sim.system, self.sim.config(), template, bs, vs, max_time, Some(&mut progress));
        progress_end();
        r
    }

    pub fn sweep_report(&self, r: &projectile::SweepResult) -> String {
        let u = &self.units;
        let mut out = String::new();
        out.push_str(&format!(
            "rows: v_inf [{}/{}], columns: impact parameter b from {} to {} ({} values)\n",
            u.spec.length,
            u.spec.time,
            sig(r.impact_parameters[0] / u.sys.length),
            sig(r.impact_parameters[r.impact_parameters.len() - 1] / u.sys.length),
            r.impact_parameters.len()
        ));
        out.push_str("C = captured   . = ejected   # = merged   ? = undetermined within max time\n");
        let fr = r.cross_section_fractions();
        for (iv, row) in r.grid.iter().enumerate() {
            let line: String = row.iter().map(|c| c.symbol()).collect();
            out.push_str(&format!(
                "{:>12} | {}  | σ-weighted: capture {:>5.1}%  merge {:>5.1}%  eject {:>5.1}%\n",
                sig(r.v_infinities[iv] / u.sys.velocity()),
                line,
                100.0 * fr[iv][0],
                100.0 * fr[iv][2],
                100.0 * fr[iv][1]
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shell(preset: &str) -> Shell {
        let sc = presets::preset(preset).expect("preset");
        let mut shell = Shell::from_built(sc.build().expect("builds"), sc.name.clone(), sc).expect("units");
        shell.quiet = true;
        shell
    }

    /// An `add` whose `orbit=` cannot be placed must leave the system as it
    /// was, not keep the new body at `pos` (the origin by default, inside the Sun).
    #[test]
    fn add_with_a_bad_orbit_adds_nothing() {
        let mut sh = shell("inner-solar-system");
        let n = sh.sim.system.len();
        for bad in ["orbit=Sunn,2.77", "orbit=Sun,2.77,1.0", "orbit=Sun,abc"] {
            assert!(sh.execute(&format!("add Ceres mass=4.7e-10 {bad}")).is_err(), "{bad} was accepted");
            assert_eq!(sh.sim.system.len(), n, "{bad} left a body behind");
        }
        assert!(sh.execute("add Ceres mass=4.7e-10 orbit=Sun,2.77,0.08").unwrap());
        let (sun, ceres) = (sh.sim.system.find("Sun").unwrap(), sh.sim.system.find("Ceres").unwrap());
        let periapsis = 2.77 * (1.0 - 0.08) * nbody_core::units::AU;
        assert!((ceres.position.distance(sun.position) / periapsis - 1.0).abs() < 1e-9);
        assert!(sh.sim.energy_error().abs() < 1e-12);
    }

    /// Quotes and backslashes group a name with spaces into one word and are
    /// dropped; an unclosed quote is refused.
    #[test]
    fn tokenizer_honours_quotes_and_escapes() {
        let t = |s: &str| tokenize(s).unwrap();
        assert_eq!(t(r#"show "Alpha A""#), ["show", "Alpha A"]);
        assert_eq!(t(r#"set 'Star 1' name="Star One" mass=2"#), ["set", "Star 1", "name=Star One", "mass=2"]);
        assert_eq!(t(r"show Kepler-16\ A"), ["show", "Kepler-16 A"]);
        assert_eq!(t(r#"circular "Tadpole A" around Sun"#), ["circular", "Tadpole A", "around", "Sun"]);
        assert_eq!(t(r#"add "Star 6" mass=1 pos="1, 2, 3""#), ["add", "Star 6", "mass=1", "pos=1, 2, 3"]);
        assert_eq!(t("  step \t 3 "), ["step", "3"]);
        assert_eq!(t(r#"show "it's""#), ["show", "it's"]);
        assert!(tokenize(r#"show "Alpha A"#).is_err());
        assert!(tokenize(r"show Alpha\").is_err());
    }

    /// Seven presets name bodies with a space in them; every command that
    /// takes a name must reach them when the name is quoted.
    #[test]
    fn quoted_names_reach_bodies_with_spaces() {
        let mut sh = shell("klemperer");
        assert!(sh.execute("show Star 1").is_err(), "an unquoted 'Star 1' looks up 'Star'");
        assert!(sh.execute("show \"Star 1\"").unwrap());
        assert!(sh.execute("elements 'Star 1'").unwrap());
        assert!(sh.execute("set 'Star 1' name=\"Star One\" mass=1.5").unwrap());
        assert!(sh.sim.system.find("Star 1").is_none());
        assert!((sh.sim.system.find("Star One").unwrap().mass() / (1.5 * sh.units.sys.mass) - 1.0).abs() < 1e-12);
        assert!(sh.execute("remove Star\\ 2").unwrap());
        assert!(sh.sim.system.find("Star 2").is_none());

        let mut sh = shell("binary-planet");
        assert!(sh.execute("circular Planet around \"Alpha A\"").unwrap());
        assert!(sh.execute("orbit Planet around 'Alpha B' a=0.1").unwrap());
        assert!(sh.execute("add \"Alpha C\" mass=0.1 orbit=\"Alpha A\",2").unwrap());
        assert!(sh.sim.system.find("Alpha C").is_some());
        assert!(sh.execute("shell 'Alpha C' add 0.001 ice").unwrap());
    }

    /// A vector or range typed with spaces after its commas or colons, as
    /// a quoted one naturally is (`pos="1, 2, 3"`, `--b "19 : 24 : 41"` on
    /// the command line), is read as its numbers: `' 2'` was refused as
    /// "not a number" wherever a comma-separated value is read, the
    /// `orbit=` of `add`, `adaptive` and `force bh,theta` included. A word
    /// is still no number.
    #[test]
    fn numbers_may_have_spaces_beside_them() {
        use nbody_core::units::AU;
        let mut sh = shell("inner-solar-system");
        let u = sh.units.sys;
        assert!(sh.execute(r#"add Probe mass=1e-12 pos="2, 0, 0" vel="0, 4.4, 0""#).unwrap());
        let probe = sh.sim.system.find("Probe").unwrap();
        assert_eq!(probe.position, Vec3::new(2.0, 0.0, 0.0) * u.length);
        assert_eq!(probe.velocity, Vec3::new(0.0, 4.4, 0.0) * u.velocity());
        assert!(sh.execute(r#"add Ceres mass=4.7e-10 orbit="Sun , 2.77, 0.08""#).unwrap());
        let (sun, ceres) = (sh.sim.system.find("Sun").unwrap(), sh.sim.system.find("Ceres").unwrap());
        assert!((ceres.position.distance(sun.position) / (2.77 * (1.0 - 0.08) * AU) - 1.0).abs() < 1e-9);
        assert_eq!(parse_range("19 : 24 : 3", false).unwrap(), [19.0, 21.5, 24.0]);
        assert!(sh.execute(r#"adaptive "0.01, 0, 0.1""#).unwrap());
        assert_eq!(sh.sim.config().timestep, TimestepPolicy::Adaptive { eta: 0.01, dt_min: 0.0, dt_max: 0.1 * u.time });
        assert!(sh.execute(r#"force "bh, 0.4""#).unwrap());
        assert_eq!(sh.sim.config().force, ForceMethod::BarnesHut { theta: 0.4 });
        let e = sh.execute("add Rock mass=1e-12 pos=1,two,3").unwrap_err();
        assert!(e.to_string().contains("'two' is not a number"), "{e}");
    }

    /// A key a command does not read is refused by name, as `set` refuses
    /// an unknown property and a scenario file a key it does not know,
    /// where `add`, `projectile`, `sweep` and `orbit` went ahead without it:
    /// `materail=ice` made a body of rock, `dirr=0,1,0` fired along +x and
    /// `ecc=0.3` left the orbit circular. An `add` given `orbit=` beside
    /// `pos=` or `vel=` is refused too, as a body table is (the orbit won
    /// and the position typed changed nothing), and a word that is not
    /// `sweep`'s one flag. Nothing is added or moved by a refused command,
    /// and the keys each command does read still work.
    #[test]
    fn a_key_a_command_does_not_read_is_refused_by_name() {
        let mut sh = shell("inner-solar-system");
        let n = sh.sim.system.len();
        let mars = sh.sim.system.find("Mars").unwrap().clone();
        for (line, words) in [
            ("add Ceres mass=4.7e-10 materail=ice orbit=Sun,2.77", vec!["add", "'materail'", "mass, radius"]),
            ("add Ceres mass=4.7e-10 colour=red kind=asteroid", vec!["'colour'"]),
            ("add Vesta mass=1e-10 pos=3,0,0 orbit=Sun,2.36", vec!["add", "orbit", "pos"]),
            ("add Vesta mass=1e-10 vel=0,3.6,0 orbit=Sun,2.36", vec!["orbit", "vel"]),
            ("projectile vinf=2 b=0.4 mass=1e-9 materail=ice", vec!["projectile", "'materail'", "material"]),
            ("projectile vinf=2 b=0.4 mass=1e-9 dirr=0,1,0", vec!["'dirr'", "dir"]),
            ("projectile vinf=2 b=0.4 mass=1e-9 maxtime=5", vec!["'maxtime'"]),
            ("sweep vinf=0.5:2:2 b=1:3:2 mass=1e-9 maxtime=0.01 matreial=ice", vec!["sweep", "'matreial'"]),
            ("sweep vinf=0.5:2:2 b=1:3:2 mass=1e-9 lgo", vec!["sweep", "'lgo'", "log"]),
            ("orbit Mars around Sun a=1.5 ecc=0.3", vec!["orbit", "'ecc'", "a, e, i"]),
        ] {
            let e = sh.execute(line).unwrap_err().to_string();
            for w in words {
                assert!(e.contains(w), "{line}: {e:?} does not mention {w:?}");
            }
            assert_eq!(sh.sim.system.len(), n, "{line}: added a body");
            assert_eq!(sh.sim.system.find("Mars").unwrap(), &mars, "{line}: moved Mars");
            assert!(sh.sim.trackers.is_empty(), "{line}: launched a projectile");
        }
        assert!(sh.execute("add Ceres mass=4.7e-10 material=ice kind=asteroid orbit=Sun,2.77").unwrap());
        assert_eq!(sh.sim.system.find("Ceres").unwrap().material(), &Material::Ice);
        assert!(sh.execute("orbit Mars around Sun a=1.5 e=0.3").unwrap());
        assert!(sh.execute("sweep vinf=0.5:2:2 b=1:3:2 mass=1e-9 maxtime=0.01 log").unwrap());
        assert!(sh.execute("projectile vinf=2 b=0.4 mass=1e-9 material=ice dir=0,1,0 name=Snowball").unwrap());
        let snowball = sh.sim.system.find("Snowball").unwrap();
        assert_eq!(snowball.material(), &Material::Ice);
        assert!(snowball.velocity.y > 0.0 && snowball.velocity.y.abs() > snowball.velocity.x.abs(), "{}", snowball.velocity);
    }

    /// A number typed as `inf`, `nan` or `1e400` (which reads as infinity)
    /// is refused wherever it would put a body at NaN, with nothing
    /// changed: `add X pos=inf,0,0` put a body at infinity, and every
    /// force and the energy read NaN from the next step on, as did `set`
    /// with such a velocity, an `orbit` of infinite inclination and a
    /// `projectile` of infinite speed, impact parameter or start distance,
    /// which was injected at NaN with "periapsis NaN after NaN".
    #[test]
    fn numbers_that_would_put_a_body_at_nan_are_refused() {
        let mut sh = shell("projectile-capture");
        let n = sh.sim.system.len();
        let sun = sh.sim.system.find("Sun").unwrap().clone();
        for (line, words) in [
            ("add X mass=1e-6 pos=inf,0,0", vec!["pos", "finite"]),
            ("add X mass=1e-6 vel=0,nan,0", vec!["vel", "finite"]),
            ("add X mass=1e-6 pos=1e400,0,0", vec!["pos", "finite"]),
            ("set Sun vel=0,nan,0", vec!["vel", "finite"]),
            ("set Sun pos=-inf,0,0", vec!["pos", "finite"]),
            ("orbit Jupiter around Sun a=5.2 i=inf", vec!["inclination must be a finite angle"]),
            ("orbit Jupiter around Sun a=5.2 e=nan", vec!["eccentricity must be non-negative and finite"]),
            ("add X mass=1e-6 orbit=Sun,2,0.1,inf", vec!["inclination must be a finite angle"]),
            ("projectile vinf=inf", vec!["excess speed must be positive and finite"]),
            ("projectile vinf=1e400", vec!["excess speed must be positive and finite"]),
            ("projectile b=inf", vec!["impact parameter must be non-negative and finite"]),
            ("projectile dist=inf", vec!["start distance must be positive and finite"]),
            ("projectile dir=inf,0,0", vec!["dir", "finite"]),
            ("projectile offset=0,nan,0", vec!["offset", "finite"]),
        ] {
            let e = sh.execute(line).unwrap_err().to_string();
            for w in words {
                assert!(e.contains(w), "{line}: {e:?} does not mention {w:?}");
            }
            assert_eq!(sh.sim.system.len(), n, "{line}: changed the bodies");
            assert_eq!(sh.sim.system.find("Sun").unwrap(), &sun, "{line}: moved the Sun");
            assert!(sh.sim.trackers.is_empty(), "{line}: launched a projectile");
        }
        assert!(sh.sim.system.bodies().iter().all(|b| b.position.is_finite() && b.velocity.is_finite()));
        assert!(sh.sim.energy_error().is_finite());
        // Finite numbers still go through, the launch along its direction.
        assert!(sh.execute("add X mass=1e-6 pos=30,0,0 vel=0,1,0").unwrap());
        assert!(sh.execute("projectile dir=0,1,0 offset=1,0,0").unwrap());
        assert_eq!((sh.sim.system.len(), sh.sim.trackers.len()), (n + 2, 1));
    }

    /// A geometric range needs positive bounds; it must not fall back to
    /// linear spacing without a word.
    #[test]
    fn geometric_range_refuses_a_zero_bound() {
        assert!(parse_range("0:5:10", true).is_err());
        assert!(parse_range("-1:5:3", true).is_err());
        assert_eq!(parse_range("0:5:6", false).unwrap(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let r = parse_range("1:100:3", true).unwrap();
        assert!((r[1] - 10.0).abs() < 1e-12, "{r:?}");
    }

    /// `set` applies its properties in a fixed order: mass and radius
    /// together give exactly that mass and radius whichever is typed first,
    /// an unknown key leaves the body untouched, and a rename onto a name
    /// in use is refused.
    #[test]
    fn set_applies_properties_in_a_fixed_order_and_refuses_a_taken_name() {
        for line in ["set Mars mass=1e-6 radius=1e-4", "set Mars radius=1e-4 mass=1e-6", "set Mars radius=1e-4 material=ice mass=1e-6"] {
            let mut sh = shell("inner-solar-system");
            let u = sh.units.sys;
            assert!(sh.execute(line).unwrap(), "{line}");
            let mars = sh.sim.system.find("Mars").unwrap();
            assert!((mars.mass() / (1e-6 * u.mass) - 1.0).abs() < 1e-12, "{line}: mass {}", mars.mass());
            assert!((mars.radius() / (1e-4 * u.length) - 1.0).abs() < 1e-12, "{line}: radius {}", mars.radius());
        }
        let mut sh = shell("inner-solar-system");
        let (mass, radius) = {
            let m = sh.sim.system.find("Mars").unwrap();
            (m.mass(), m.radius())
        };
        assert!(sh.execute("set Mars mass=1e-6 colour=red").is_err(), "an unknown key");
        let mars = sh.sim.system.find("Mars").unwrap();
        assert_eq!((mars.mass(), mars.radius()), (mass, radius), "nothing applied before the unknown key was seen");
        assert!(sh.execute("set Mars name=Earth").is_err(), "a name in use");
        assert!(sh.execute("set Mars name=mars").unwrap(), "a change of case of its own name");
        assert_eq!(sh.sim.system.find("Mars").unwrap().name, "mars");
        assert!(sh.execute("set mars material=ice mass=1e-6").unwrap());
        let mars = sh.sim.system.find("mars").unwrap();
        assert_eq!(mars.structure().surface_material().name(), "ice");
        assert!((mars.mass() / (1e-6 * sh.units.sys.mass) - 1.0).abs() < 1e-12);
    }

    /// A body added at the prompt with `mass=` and `radius=` is the body
    /// the same scenario table would make: a uniform sphere of exactly that
    /// mass and radius in a custom material that keeps the base material's
    /// name, restitution and colour (the shell's own builder lost the
    /// colour, so the body came up grey when the saved file was opened in
    /// the GUI). `set` with both goes the same way, and a mass of zero
    /// leaves the body untouched, material included.
    #[test]
    fn shell_bodies_are_built_like_scenario_bodies() {
        let mut sh = shell("inner-solar-system");
        let u = sh.units.sys;
        assert!(sh.execute("add Snowball mass=1e-9 radius=1e-5 material=ice").unwrap());
        let table =
            scenario::build_structure("Snowball", Some(1e-9 * u.mass), Some(1e-5 * u.length), Some(Material::Ice), None, Vec::new())
                .unwrap();
        let b = sh.sim.system.find("Snowball").unwrap();
        assert_eq!(b.structure().layers(), table.layers());
        let m = b.structure().surface_material();
        assert_eq!((m.name(), m.colour(), m.restitution()), ("ice", Material::Ice.colour(), Material::Ice.restitution()));
        assert!((b.mass() / (1e-9 * u.mass) - 1.0).abs() < 1e-12);
        assert!((b.radius() / (1e-5 * u.length) - 1.0).abs() < 1e-12);

        assert!(sh.execute("set Snowball mass=2e-9 radius=1e-5 material=rock").unwrap());
        let b = sh.sim.system.find("Snowball").unwrap();
        assert_eq!(b.structure().surface_material().colour(), Material::Rock.colour());
        assert!((b.mass() / (2e-9 * u.mass) - 1.0).abs() < 1e-12);
        assert!(sh.execute("set Snowball material=ice mass=0").is_err(), "a mass of zero is refused");
        let b = sh.sim.system.find("Snowball").unwrap();
        assert_eq!(b.structure().surface_material().name(), "rock", "and nothing was applied first");
        assert!(sh.execute("add Nothing material=ice").is_err(), "a body needs a mass or a radius");
    }

    /// A launch is described by the two-body problem it is put on: how
    /// close it comes to the barycentre, when, and by how much it is
    /// turned, so the user knows how far to `run` to see the encounter
    /// (`nbody projectile` prints the same line before its run). The
    /// time is the flight time from the start distance, the preset's 60 au
    /// for the rogue planet, 32 years; the Rutherford angle for the comet.
    #[test]
    fn a_launch_is_described_by_its_two_body_approach() {
        use nbody_core::units::{AU, YEAR};
        let sh = shell("projectile-capture");
        let spec = sh.projectile.clone().unwrap();
        let geo = projectile::approach_of(&sh.sim.system, &spec).unwrap();
        assert_eq!(geo.start_distance, 60.0 * AU);
        assert!((geo.time_to_periapsis / YEAR - 32.0).abs() < 1.0, "{} yr", geo.time_to_periapsis / YEAR);
        let line = report::approach_line(&geo, &sh.units);
        assert_eq!(
            line,
            format!(
                "two-body expectation about the barycentre: periapsis {} after {}, deflection {:.2}°",
                sh.units.len(geo.periapsis_distance),
                sh.units.time(geo.time_to_periapsis),
                geo.deflection.to_degrees()
            )
        );
        assert!(line.contains(" au after ") && line.contains(" year, deflection "), "{line}");
        let sh = shell("projectile-flyby");
        let spec = sh.projectile.clone().unwrap();
        let geo = projectile::approach_of(&sh.sim.system, &spec).unwrap();
        let mu = sh.sim.system.g * (sh.sim.system.total_mass() + spec.structure.mass());
        let rutherford = nbody_core::orbit::hyperbolic_deflection(mu, spec.v_infinity, spec.impact_parameter);
        assert!((geo.deflection / rutherford - 1.0).abs() < 1e-12);
        assert!(report::approach_line(&geo, &sh.units).ends_with(&format!("deflection {:.2}°", rutherford.to_degrees())));
    }

    /// `projectile material=ice` on a scenario with a `[projectile]` fires
    /// an ice body of the loaded projectile's mass instead of silently
    /// firing the loaded one; with a core it is fitted at that mass and
    /// radius; a core alone has no mantle to fit.
    #[test]
    fn projectile_material_alone_remakes_the_loaded_projectile() {
        let sh = shell("projectile-capture");
        let base = sh.projectile.clone().unwrap();
        let kv = |s: &str| parse_kv(&s.split_whitespace().collect::<Vec<_>>()).1;
        let spec = sh.projectile_from_args(&kv("material=ice")).unwrap();
        assert_eq!(spec.structure.surface_material().name(), "ice");
        assert_eq!(spec.structure.layers().len(), 1);
        assert!((spec.structure.mass() / base.structure.mass() - 1.0).abs() < 1e-12);
        assert!(spec.structure.radius() > base.structure.radius(), "ice is lighter than the rock-iron fit");
        let spec = sh.projectile_from_args(&kv("material=ice core=iron")).unwrap();
        assert_eq!(spec.structure.layers().len(), 2);
        assert!((spec.structure.mass() / base.structure.mass() - 1.0).abs() < 1e-12);
        assert!((spec.structure.radius() / base.structure.radius() - 1.0).abs() < 1e-12);
        assert!(sh.projectile_from_args(&kv("core=iron")).is_err());
        let spec = sh.projectile_from_args(&kv("")).unwrap();
        assert_eq!(spec.structure.layers(), base.structure.layers(), "nothing given, nothing changed");
    }

    /// A second projectile launched under the loaded name gets a numbered
    /// one, so a `save` writes a file that reloads (two bodies of one name
    /// are refused when a scenario is built).
    #[test]
    fn a_second_projectile_is_numbered_so_the_save_reloads() {
        let mut sh = shell("projectile-capture");
        assert!(sh.execute("projectile").unwrap());
        assert!(sh.execute("projectile").unwrap());
        assert!(sh.execute("projectile name=Rogue").unwrap());
        let names: Vec<&str> = sh.sim.system.bodies().iter().map(|b| b.name.as_str()).collect();
        assert!(["Rogue", "Rogue 2", "Rogue 3"].iter().all(|n| names.contains(n)), "{names:?}");
        let snap = Scenario::snapshot(&sh.sim.system, sh.sim.config(), &sh.units.spec, &sh.name, &sh.scenario).unwrap();
        let again = Scenario::from_toml(&snap.to_toml().unwrap()).unwrap().build().unwrap();
        assert_eq!(again.system.len(), sh.sim.system.len());
    }

    /// A shell that starts empty picks its step from the bodies added, as a
    /// scenario without `dt` does, until `dt` or `adaptive` fixes one.
    #[test]
    fn an_empty_shell_picks_its_step_from_the_bodies_added() {
        use nbody_core::units::YEAR;
        let sc = Scenario { units: nbody_core::scenario::UnitSpec::astronomical(), ..Default::default() };
        let mut sh = Shell::from_built(sc.build().unwrap(), "empty".into(), sc).unwrap();
        sh.quiet = true;
        let dt = |sh: &Shell| sh.sim.config().timestep.nominal_dt();
        assert!(sh.auto_dt);
        assert_eq!(dt(&sh), YEAR, "one whole time unit with nothing to go on");
        sh.execute("add Sun mass=1").unwrap();
        assert_eq!(dt(&sh), YEAR, "still no pair");
        sh.execute("add Earth mass=3e-6 orbit=Sun,1").unwrap();
        assert!((dt(&sh) / (YEAR / 1000.0) - 1.0).abs() < 1e-3, "a thousandth of the year: {}", dt(&sh));
        sh.execute("add Mercury mass=1.7e-7 orbit=Sun,0.387").unwrap();
        let mercury = 0.387f64.powf(1.5) * YEAR / 1000.0;
        assert!((dt(&sh) / mercury - 1.0).abs() < 1e-3, "follows the shortest orbit: {}", dt(&sh));
        sh.execute("remove Mercury").unwrap();
        assert!((dt(&sh) / (YEAR / 1000.0) - 1.0).abs() < 1e-3, "and back: {}", dt(&sh));
        sh.execute("dt 0.01").unwrap();
        assert!(!sh.auto_dt);
        sh.execute("add Venus mass=2.4e-6 orbit=Sun,0.723").unwrap();
        assert!((dt(&sh) / (0.01 * YEAR) - 1.0).abs() < 1e-12, "a given step stays");
        assert!(!shell("giant-impact").auto_dt, "a scenario with adaptive steps gave its own");
    }

    /// `adaptive <eta>` leaves dt_max infinite, and with one body nothing
    /// bounds the step: `step` took it all the same, which sent the clock
    /// to infinity and the body to NaN. It is refused now, saying why, and
    /// `run` still carries the body along its straight line.
    #[test]
    fn step_refuses_an_unbounded_adaptive_step() {
        use nbody_core::units::{AU, YEAR};
        let sc = Scenario { units: nbody_core::scenario::UnitSpec::astronomical(), ..Default::default() };
        let mut sh = Shell::from_built(sc.build().unwrap(), "empty".into(), sc).unwrap();
        sh.quiet = true;
        sh.execute("adaptive 0.01").unwrap();
        sh.execute("add Sun mass=1 vel=0,1,0").unwrap();
        let e = sh.execute("step 3").unwrap_err();
        assert!(e.to_string().starts_with("0 of 3 steps taken"), "{e}");
        assert_eq!((sh.sim.system.time, sh.sim.system.find("Sun").unwrap().position), (0.0, Vec3::ZERO));
        sh.execute("run 2").unwrap();
        assert!((sh.sim.system.time / (2.0 * YEAR) - 1.0).abs() < 1e-12, "t = {}", sh.sim.system.time);
        let sun = sh.sim.system.find("Sun").unwrap();
        assert!((sun.position - Vec3::new(0.0, 2.0 * AU, 0.0)).norm() < 1e-12 * AU, "{}", sun.position);
    }

    /// The collision log writes its impact and escape speeds in the
    /// scenario's units, as every other line of a report does: Theia's
    /// bounce and merger in km/hour, the Klemperer stars' mergers (G = 1 in
    /// metres and seconds, speeds of order one) in m/s, where the log said
    /// km/s for both and read "impact 0.005 km/s vs escape 0.006 km/s" for
    /// the stars. An event asked without units still reads in km/s.
    #[test]
    fn the_collision_log_speaks_the_scenarios_units() {
        let mut sh = shell("giant-impact");
        assert!(sh.execute("projectile").unwrap());
        assert!(sh.execute("run 12").unwrap());
        assert_eq!(sh.sim.collisions.len(), 2, "{:?}", sh.sim.collisions);
        let log = report::collisions(&sh.sim, &sh.units);
        assert!(log.contains("km/hour") && !log.contains("km/s"), "{log}");
        for e in &sh.sim.collisions {
            let expected = format!("impact {} vs escape {}", sh.units.speed(e.impact_speed), sh.units.speed(e.escape_speed));
            assert!(log.contains(&expected), "{expected:?} not in {log:?}");
        }
        let e = &sh.sim.collisions[0];
        assert!(e.describe().contains(&format!("impact {:.3} km/s", e.impact_speed / 1e3)), "{}", e.describe());
        // G = 1 in metres and seconds, as the Klemperer rosette has it: two
        // unit masses meeting at a speed of order one merge at "1.2 m/s".
        let sc = Scenario { simulation: scenario::SimulationSpec { g: Some(1.0), ..Default::default() }, ..Default::default() };
        let mut sh = Shell::from_built(sc.build().unwrap(), "unit".into(), sc).unwrap();
        sh.quiet = true;
        assert!(sh.execute("add A mass=1 radius=0.1").unwrap());
        assert!(sh.execute("add B mass=1 radius=0.1 pos=0.6,0,0 vel=-1,0,0").unwrap());
        assert!(sh.execute("run 1").unwrap());
        assert_eq!(sh.sim.collisions.len(), 1, "{:?}", sh.sim.collisions);
        let e = &sh.sim.collisions[0];
        assert!(e.impact_speed > 1.0 && e.impact_speed < 10.0, "{}", e.impact_speed);
        let log = report::collisions(&sh.sim, &sh.units);
        assert!(log.contains(&format!("impact {} m/s", sig(e.impact_speed))) && !log.contains("km/s"), "{log}");
    }

    /// `run` needs a positive duration and `softening` a non-negative
    /// length, `sweep` a positive `maxtime`, and `force bh,theta` a
    /// non-negative finite angle: `run -1` ran nothing and printed the
    /// status as if it had, `softening -0.5` was taken as 0.5 (the force
    /// law squares it) while reports and saved files carried the minus
    /// sign, and `force bh,-0.5` ran the tree at 0.5 (the acceptance test
    /// squares theta too), `bh,nan` opened every node and `bh,inf` accepted
    /// every one. Nothing is changed by a refused command.
    #[test]
    fn run_and_softening_refuse_meaningless_numbers() {
        let mut sh = shell("inner-solar-system");
        for line in [
            "run -1",
            "run 0",
            "run inf",
            "run nan",
            "sweep vinf=0.5:2:2 b=1:3:2 mass=1e-9 maxtime=-1",
            "sweep vinf=0.5:2:2 b=1:3:2 mass=1e-9 maxtime=0",
        ] {
            let e = sh.execute(line).unwrap_err().to_string();
            assert!(e.contains("positive"), "{line}: {e}");
            assert_eq!(sh.sim.system.time, 0.0, "{line} moved the clock");
        }
        for line in ["softening -0.5", "softening nan", "softening inf"] {
            let e = sh.execute(line).unwrap_err().to_string();
            assert!(e.contains("softening") && e.contains("non-negative"), "{line}: {e}");
            assert_eq!(sh.sim.system.softening, 0.0, "{line} set the softening");
        }
        assert!(sh.execute("softening 0").unwrap());
        assert!(sh.execute("softening 0.001").unwrap());
        assert!((sh.sim.system.softening / (0.001 * sh.units.sys.length) - 1.0).abs() < 1e-12);
        for line in ["force bh,-0.5", "force bh,nan", "force bh,inf", "force bh,-inf"] {
            let e = sh.execute(line).unwrap_err().to_string();
            assert!(e.contains("theta") && e.contains("non-negative finite"), "{line}: {e}");
            assert_eq!(sh.sim.config().force, ForceMethod::Direct, "{line} changed the force method");
        }
        assert!(sh.execute("force bh,0").unwrap());
        assert_eq!(sh.sim.config().force, ForceMethod::BarnesHut { theta: 0.0 });
        assert!(sh.execute("force bh").unwrap());
        assert_eq!(sh.sim.config().force, ForceMethod::BarnesHut { theta: 0.5 });
        assert!(sh.execute("force direct").unwrap());
        assert!(sh.execute("run 0.01").unwrap());
        assert!(sh.sim.system.time > 0.0);
    }

    /// A lone body has no potential energy and so no virial ratio: `status`
    /// (and `nbody info`) wrote "2K/|U| = NaN" for the giant impact before
    /// Theia is launched; the ratio is left out now, and back once there is
    /// a pair.
    #[test]
    fn status_leaves_the_virial_ratio_out_for_a_lone_body() {
        let mut sh = shell("giant-impact");
        let s = report::status(&mut sh.sim, &sh.units);
        assert!(s.contains("virial 2K/|U| = -\n") && !s.contains("NaN"), "{s}");
        assert!(sh.execute("projectile").unwrap());
        let s = report::status(&mut sh.sim, &sh.units);
        let after = s.split("virial 2K/|U| = ").nth(1).and_then(|rest| rest.split_whitespace().next()).expect("the ratio");
        assert!(after.parse::<f64>().is_ok_and(|v| v > 0.0), "{s}");
    }

    /// `show` gives a body's Hill radius at its periapsis, as `nbody info`
    /// does, for every conic: the flyby preset's comet, on a hyperbola about
    /// the Sun, read a radius taken from `|a|` with `e` clamped to 0.999,
    /// which is off by the factor `1000 (e − 1)` (2.3 for this comet, on
    /// `e ≈ 1.002`; 2000 for a hyperbola of `e = 3`), and a Pythagorean body
    /// falling from rest 1.2 mm, where its orbit goes through the primary.
    #[test]
    fn show_takes_the_hill_radius_at_the_periapsis() {
        let mut sh = shell("projectile-flyby");
        assert!(sh.execute("projectile").unwrap());
        let (sun, comet) = (sh.sim.system.find("Sun").unwrap(), sh.sim.system.find("Comet").unwrap());
        let mu = sh.sim.system.g * (sun.mass() + comet.mass());
        let el = nbody_core::orbit::elements_from_state(mu, comet.position - sun.position, comet.velocity - sun.velocity);
        assert!(!el.is_bound() && el.elements.e > 1.0, "{el:?}");
        let hill = nbody_core::orbit::hill_radius_at(el.periapsis, comet.mass(), sun.mass());
        let clamped = nbody_core::orbit::hill_radius(el.elements.a.abs(), el.elements.e.min(0.999), comet.mass(), sun.mass());
        assert!((hill / clamped - 1.0).abs() > 1.0, "{hill} against {clamped}");
        let detail = report::body_detail(&sh.sim.system, comet, &sh.units);
        let expected = format!("Hill radius   {}", sh.units.len(hill));
        assert!(detail.contains(&expected), "{expected:?} not in {detail}");
        let sh = shell("pythagorean");
        let m3 = sh.sim.system.find("m3").unwrap();
        let detail = report::body_detail(&sh.sim.system, m3, &sh.units);
        assert!(detail.contains("Hill radius   0 m\n"), "{detail}");
    }

    /// `remove` of a launched projectile takes its tracker with it: `outcome`
    /// went on reporting the flight of a body that was gone, "in flight
    /// (approaching)" until the next step and "undetermined" from then on,
    /// beside the closest approach and energy of its last step. Removing
    /// another body leaves the tracker in place.
    #[test]
    fn removing_a_projectile_drops_its_tracker() {
        let mut sh = shell("projectile-capture");
        assert!(sh.execute("projectile").unwrap());
        assert!(sh.execute("step 3").unwrap());
        assert_eq!(sh.sim.trackers.len(), 1);
        assert!(sh.execute("remove Rogue").unwrap());
        assert!(sh.sim.system.find("Rogue").is_none());
        assert!(sh.sim.trackers.is_empty());
        assert_eq!(sh.execute("outcome").unwrap_err().to_string(), "no projectile launched yet");
        assert!(sh.execute("projectile").unwrap());
        assert!(sh.execute("remove Jupiter").unwrap());
        assert_eq!((sh.sim.system.len(), sh.sim.trackers.len()), (2, 1));
        assert!(sh.execute("outcome").unwrap());
    }

    /// `elements` with a name that is no body's printed "no bodies", of a
    /// system of six, and left the prompt on the same line; it is an error
    /// naming the body now, as `show` is. A system that really has no
    /// bodies still says so, on a line of its own.
    #[test]
    fn elements_names_a_missing_primary() {
        let mut sh = shell("inner-solar-system");
        let e = sh.execute("elements Foo").unwrap_err();
        assert_eq!(e.to_string(), "no body 'Foo'");
        assert!(sh.execute("elements sun").unwrap());
        assert_eq!(report::elements_table(&sh.sim.system, Some("Foo"), &sh.units), "no body 'Foo'\n");
        assert_eq!(report::elements_table(&nbody_core::system::NBodySystem::new(1.0), None, &sh.units), "no bodies\n");
    }

    /// `sweep` builds its projectile from every option typed and leaves the
    /// `vinf` and `b` ranges to its own parser: on a scenario without a
    /// `[projectile]` it runs from `mass=` alone (the CLI never passes a
    /// `vinf` at all), and after a `projectile` the options typed override
    /// the launched one instead of being dropped, while the rest still fall
    /// back to it.
    #[test]
    fn sweep_takes_its_projectile_options_with_ranges() {
        let mut sh = shell("inner-solar-system");
        let kv = |s: &str| parse_kv(&s.split_whitespace().collect::<Vec<_>>()).1;
        let t = sh.projectile_template(&kv("vinf=0.5:2:2 b=1:3:2 mass=1e-9")).unwrap();
        assert!((t.structure.mass() / (1e-9 * nbody_core::units::M_SUN) - 1.0).abs() < 1e-12);
        assert!(sh.projectile_template(&kv("mass=1e-6")).is_ok());
        assert!(sh.projectile_template(&kv("vinf=0.5:2:2 b=1:3:2")).is_err(), "nothing to build the projectile from");
        assert!(sh.projectile_from_args(&kv("mass=1e-6")).is_err(), "a launch still needs its vinf");
        assert!(sh.execute("sweep vinf=0.5:2:2 b=1:3:2 mass=1e-9 maxtime=0.01").unwrap());

        assert!(sh.execute("projectile vinf=2 b=0.4 mass=1e-9 material=rock name=Rock").unwrap());
        let t = sh.projectile_template(&kv("vinf=0.5:2:2 b=1:3:2 mass=2e-9 material=ice name=Snowball dir=0,1,0")).unwrap();
        assert_eq!((t.name.as_str(), t.structure.surface_material().name()), ("Snowball", "ice"));
        assert!((t.structure.mass() / (2e-9 * nbody_core::units::M_SUN) - 1.0).abs() < 1e-12);
        assert_eq!(t.direction, Vec3::Y);
        let t = sh.projectile_template(&kv("vinf=0.5:2:2 b=1:3:2")).unwrap();
        assert_eq!((t.name.as_str(), t.structure.surface_material().name()), ("Rock", "rock"));
        assert!((t.v_infinity / (2.0 * sh.units.sys.velocity()) - 1.0).abs() < 1e-12);
    }
}
