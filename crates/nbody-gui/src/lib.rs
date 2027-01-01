//! `nbody-gui`: an interactive front-end for the N-body simulator.
//!
//! The same [`App`] runs in a desktop window (`run_native`, used by the
//! `nbody-desktop` binary) and, compiled to `wasm32-unknown-unknown`, inside a
//! web page (`start` and `stop`, exported through wasm-bindgen; see
//! `scripts/build.mjs`).
//!
//! Left panel: bodies (select, edit mass / radius / material / layers,
//! place on orbits or at Lagrange points, add, delete). Right panel:
//! projectile mode (from infinity, or aimed by clicking on the view) and
//! outcome sweeps. Bottom: conservation diagnostics. Centre: the orbit view
//! (drag to pan, scroll to zoom, right-drag to tilt, click to select), which
//! can draw the Lagrange points of a chosen pair and turn with them.

#![forbid(unsafe_code)]

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Vec2};
use nbody_core::body::{Body, BodyId, BodyKind};
use nbody_core::collision::CollisionMode;
use nbody_core::diagnostics::Diagnostics;
use nbody_core::integrator::IntegratorKind;
use nbody_core::material::Material;
use nbody_core::orbit::{self, Elements};
use nbody_core::presets;
use nbody_core::projectile::{self, Outcome, Phase, ProjectileSpec};
use nbody_core::scenario::{self, Scenario, UnitSpec};
use nbody_core::simulation::{Simulation, TimestepPolicy};
use nbody_core::structure::{self, SphericalStructure};
use nbody_core::units::UnitSystem;
use nbody_core::vector::Vec3;
use std::collections::{HashMap, VecDeque};

/// Run as a native desktop window.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_native() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1500.0, 940.0]).with_title("N-body problem"),
        ..Default::default()
    };
    eframe::run_native(
        "N-body problem",
        options,
        Box::new(|cc| {
            cc.egui_ctx.set_theme(egui::ThemePreference::Dark);
            Ok(Box::new(App::new()))
        }),
    )
}

/// A drag value whose step scales with the magnitude of the value.
fn drag(ui: &mut egui::Ui, v: &mut f64, min_speed: f64) -> egui::Response {
    let speed = v.abs() * 0.02 + min_speed;
    ui.add(egui::DragValue::new(v).speed(speed))
}

/// Drag values for the three components of a vector: side by side, or one
/// under the other where the panel is too narrow for the row. True if any
/// of them changed.
fn vec3_drags(ui: &mut egui::Ui, v: &mut [f64; 3], min_speed: f64) -> bool {
    let mut changed = false;
    let mut drags = |ui: &mut egui::Ui| {
        for c in v.iter_mut() {
            changed |= drag(ui, c, min_speed).changed();
        }
    };
    if ui.available_width() < VEC3_ROW_WIDTH {
        ui.vertical(|ui| drags(ui));
    } else {
        ui.horizontal(|ui| drags(ui));
    }
    changed
}

/// Adds `contents` as one control `width` points wide: a wrapping row takes
/// it whole, on the next row when this one has no room for it. A slider or
/// a combo box is a layout of its own, which egui gives the room left on
/// the row and then fills past its edge (the slider's value box after its
/// rail, the combo's text after its start), so at the end of a narrow row
/// either ran off the screen; measured first, it is placed where it fits.
fn whole(ui: &mut egui::Ui, width: f32, contents: impl FnOnce(&mut egui::Ui)) {
    let height = ui.spacing().interact_size.y;
    ui.allocate_ui_with_layout(Vec2::new(width, height), egui::Layout::left_to_right(egui::Align::Center), contents);
}

/// The width of `text` in the given text style, in points, on one line.
fn text_width(ui: &egui::Ui, text: &str, style: egui::TextStyle) -> f32 {
    ui.fonts(|f| f.layout_no_wrap(text.to_owned(), style.resolve(ui.style()), Color32::PLACEHOLDER).size().x)
}

/// The width a combo box showing `text` takes, as egui lays it out: the
/// text and its arrow, never narrower than `min` (egui's `combo_width`
/// when none is given), inside the button's padding.
fn combo_width(ui: &egui::Ui, text: &str, min: Option<f32>) -> f32 {
    let s = ui.spacing();
    let inner = text_width(ui, text, egui::TextStyle::Button) + s.icon_spacing + s.icon_width;
    inner.max(min.unwrap_or(s.combo_width) - 2.0 * s.button_padding.x) + 2.0 * s.button_padding.x
}

fn c32(c: [u8; 3]) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

const TEAL: Color32 = Color32::from_rgb(90, 200, 220);
const ORANGE: Color32 = Color32::from_rgb(255, 160, 60);

/// Trail points kept for all bodies together: 2500 per body up to sixty
/// bodies and fewer beyond, so that a cluster's trails cost no more to draw
/// than a planetary system's. Each trail still covers the chosen span; it is
/// sampled more coarsely.
const TRAIL_POINT_BUDGET: usize = 150_000;
const TRAIL_LEN_MAX: usize = 2500;
const TRAIL_LEN_MIN: usize = 64;
/// Consecutive trail points closer than this on screen (in points) are drawn
/// as one: the segment they would add is shorter than the stroke is wide.
const TRAIL_MIN_STEP: f32 = 0.5;
/// How far, in points, a drawn trail may stray from the path through its
/// projected samples: a sample is left out when the stroke from the last
/// point kept to a later sample passes within this of it. The stroke is one
/// point wide and feathered, so the difference cannot be seen, and a trail
/// then costs what its shape needs rather than what it holds: a circular
/// orbit of radius R points is drawn with chords of about sqrt(8 R TOL)
/// points, twenty-seven for R = 300, where every sample half a point from
/// the last was a segment of its own, four vertices each, for the
/// tessellator.
const TRAIL_TOLERANCE: f32 = 0.3;

/// Thins a polyline as its points arrive, keeping every point it drops
/// within [`TRAIL_TOLERANCE`] of the segments it keeps (the sleeve, or
/// cone, method). From the last point kept, the anchor, each point dropped
/// narrows the cone of directions in which the next kept segment may leave
/// the anchor to those that pass within the tolerance of it; a point
/// outside the cone, or nearer the anchor than one already dropped (which
/// would then overhang the segment's end), ends the segment at the point
/// before it, which becomes the anchor.
struct TrailSimplifier {
    kept: Vec<Pos2>,
    /// The last point kept.
    anchor: Pos2,
    /// The last point seen: where the segment from the anchor would end.
    end: Pos2,
    /// Bounds of the cone, as vectors from the anchor (of any length: only
    /// their directions count), once a point farther than the tolerance
    /// from the anchor has been dropped.
    cone: Option<(Vec2, Vec2)>,
    /// Squared distance from the anchor of the farthest point dropped since it.
    reach_sq: f32,
}

fn cross(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

impl TrailSimplifier {
    fn new() -> TrailSimplifier {
        TrailSimplifier { kept: Vec::new(), anchor: Pos2::ZERO, end: Pos2::ZERO, cone: None, reach_sq: 0.0 }
    }

    /// The last point given, if any.
    fn last(&self) -> Option<Pos2> {
        (!self.kept.is_empty()).then_some(self.end)
    }

    fn push(&mut self, q: Pos2) {
        if self.kept.is_empty() {
            self.kept.push(q);
            (self.anchor, self.end) = (q, q);
            return;
        }
        // Taking `q` as the segment's end drops `end`: the segment must
        // then pass within the tolerance of `end` too, and reach at least
        // as far from the anchor as it does.
        let dropped = self.end - self.anchor;
        let dist_sq = dropped.length_sq();
        let reach_sq = self.reach_sq.max(dist_sq);
        let mut cone = self.cone;
        if dist_sq > TRAIL_TOLERANCE * TRAIL_TOLERANCE {
            // The directions within asin(TOL / dist) of the dropped point's:
            // its vector turned either way by that angle, whose cosine and
            // sine are sqrt(dist² − TOL²) / dist and TOL / dist. The turned
            // vectors are left `dist` times too long, which changes no
            // direction and spares a square root and the divisions.
            let (c, s) = ((dist_sq - TRAIL_TOLERANCE * TRAIL_TOLERANCE).sqrt(), TRAIL_TOLERANCE);
            let lo = Vec2::new(dropped.x * c + dropped.y * s, dropped.y * c - dropped.x * s);
            let hi = Vec2::new(dropped.x * c - dropped.y * s, dropped.y * c + dropped.x * s);
            cone = Some(match cone {
                None => (lo, hi),
                Some((lo0, hi0)) => (if cross(lo0, lo) >= 0.0 { lo } else { lo0 }, if cross(hi0, hi) >= 0.0 { hi0 } else { hi }),
            });
        }
        let v = q - self.anchor;
        let fits =
            v.length_sq() >= reach_sq && cone.is_none_or(|(lo, hi)| cross(lo, hi) >= 0.0 && cross(lo, v) >= 0.0 && cross(v, hi) >= 0.0);
        if fits {
            self.cone = cone;
            self.reach_sq = reach_sq;
        } else {
            self.kept.push(self.end);
            self.anchor = self.end;
            self.cone = None;
            self.reach_sq = 0.0;
        }
        self.end = q;
    }

    /// The points kept, the last point given among them.
    fn finish(mut self) -> Vec<Pos2> {
        if !self.kept.is_empty() && self.end != self.anchor {
            self.kept.push(self.end);
        }
        self.kept
    }
}

/// Bounds on the zoom, in pixels per metre, far beyond any scenario's scale
/// either way: the view can neither collapse to a point nor turn inside out,
/// however hard the wheel is spun.
const SCALE_MIN: f64 = 1e-30;
const SCALE_MAX: f64 = 1e12;
/// A row of three component drags needs about this much room, in points;
/// a narrower panel stacks them.
const VEC3_ROW_WIDTH: f32 = 200.0;
/// What the pointer and the keys do on the canvas, drawn in its bottom
/// right corner to the right of the scale bar: in full where the canvas
/// has room for it beside the bar, in short where it has room for that,
/// and not at all on one narrower still (a phone's, where none of it
/// applies). The full line is some 440 points wide and ran under the bar
/// on any canvas under 600 points, a 1000-point window with both side
/// panels open, and off the left edge of a phone's.
const CANVAS_HINT: &str = "drag: pan · scroll: zoom · right-drag: tilt · click: select · space: run/pause · F: fit · F11: full screen";
const CANVAS_HINT_SHORT: &str = "drag: pan · scroll: zoom · click: select · space: run/pause";
/// The same in aim mode.
const AIM_HINT: &str = "aim mode · click: place the launch point · drag: aim and fire · shift-drag: pan · scroll: zoom · Esc: clear";
const AIM_HINT_SHORT: &str = "aim mode · click: place · drag: aim and fire · Esc: clear";
/// Clear space kept between the scale bar and the hint, in points.
const HINT_GAP: f32 = 24.0;
/// Wall-clock time the steps of one frame may take, seconds. The speed
/// slider can ask for far more than a frame can do (its top, 1e5 time units
/// a second, is a hundred thousand steps a frame for a fixed-step cluster
/// whose step takes most of a millisecond), and the step cap alone left such
/// a frame running for seconds while the page hung. The display keeps to
/// some twenty frames a second at worst and the clock falls behind instead,
/// which the bottom panel says.
const FRAME_STEP_BUDGET: f64 = 0.03;

/// Seconds on a monotonic clock, for timing a frame's work: the page's
/// `performance.now()` on the web, where std's `Instant` is not available
/// (zero if the page has no `performance`, so the step cap alone applies),
/// and the time since the first call elsewhere.
fn now_seconds() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        web_sys::window().and_then(|w| w.performance()).map_or(0.0, |p| p.now() / 1e3)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64()
    }
}

/// Compact number formatting for labels.
fn sig(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    if !x.is_finite() {
        return format!("{x}");
    }
    let a = x.abs();
    if (1e-3..1e6).contains(&a) {
        let decimals = (4 - a.log10().floor() as i32).max(0) as usize;
        let s = format!("{x:.decimals$}");
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    } else {
        format!("{x:.3e}")
    }
}

/// Orbit normal of a pair (their relative angular momentum), or +z.
fn pair_normal(p: &Body, s: &Body) -> Vec3 {
    let h = (s.position - p.position).cross(s.velocity - p.velocity);
    if h.norm_sq() > 0.0 {
        h
    } else {
        Vec3::Z
    }
}

#[derive(Clone, Copy)]
struct View {
    center: Vec3,
    /// Pixels per metre.
    scale: f64,
    /// The user's turn of the view...
    yaw: f64,
    /// ...plus the turn that keeps a co-rotating frame still.
    frame_yaw: f64,
    pitch: f64,
}

impl View {
    /// The inverse of [`Projector::project`]'s rotation: a vector in the
    /// view's frame back into the world's.
    fn unrotate(&self, v: Vec3) -> Vec3 {
        let (sy, cy) = (self.yaw + self.frame_yaw).sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let y1 = cp * v.y + sp * v.z;
        let z1 = -sp * v.y + cp * v.z;
        let x1 = v.x;
        Vec3::new(cy * x1 + sy * y1, -sy * x1 + cy * y1, z1)
    }

    fn project(&self, p: Vec3, rect: Rect) -> (Pos2, f64) {
        self.projector(rect).project(p)
    }

    /// The projection onto `rect` with its rotation worked out once, for
    /// the many points of one frame.
    fn projector(&self, rect: Rect) -> Projector {
        let (sy, cy) = (self.yaw + self.frame_yaw).sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Projector { center: self.center, scale: self.scale, sy, cy, sp, cp, origin: rect.center() }
    }

    /// The world point in the plane z = 0 that sits under a screen position.
    fn unproject(&self, pos: Pos2, rect: Rect) -> Vec3 {
        let vx = (pos.x - rect.center().x) as f64 / self.scale;
        let vy = -(pos.y - rect.center().y) as f64 / self.scale;
        let (sp, cp) = self.pitch.sin_cos();
        // Depth along the line of sight at which the world z vanishes.
        let t = if cp.abs() > 1e-3 { (sp * vy - self.center.z) / cp } else { 0.0 };
        self.center + self.unrotate(Vec3::new(vx, vy, t))
    }

    fn pan(&mut self, delta: Vec2) {
        let d = Vec3::new(-delta.x as f64 / self.scale, delta.y as f64 / self.scale, 0.0);
        self.center += self.unrotate(d);
    }
}

/// A [`View`]'s projection onto a canvas with the sines and cosines of its
/// turn and tilt taken once, where `View::project` takes them afresh for
/// every point and the trails ask for 150,000 points a frame.
#[derive(Clone, Copy)]
struct Projector {
    center: Vec3,
    scale: f64,
    sy: f64,
    cy: f64,
    sp: f64,
    cp: f64,
    /// Where the view's centre lands on the screen.
    origin: Pos2,
}

impl Projector {
    /// The screen position of a world point and its depth along the line of sight.
    #[inline]
    fn project(&self, p: Vec3) -> (Pos2, f64) {
        let d = p - self.center;
        let x1 = self.cy * d.x - self.sy * d.y;
        let y1 = self.sy * d.x + self.cy * d.y;
        let (x, y, z) = (x1, self.cp * y1 - self.sp * d.z, self.sp * y1 + self.cp * d.z);
        (Pos2::new(self.origin.x + (x * self.scale) as f32, self.origin.y - (y * self.scale) as f32), z)
    }
}

/// The frame co-rotating with a pair of bodies: origin at their barycentre,
/// x-axis from the primary towards the secondary.
#[derive(Clone, Copy)]
struct Frame {
    origin: Vec3,
    theta: f64,
    cos: f64,
    sin: f64,
}

impl Frame {
    fn new(p: &Body, s: &Body) -> Frame {
        let m = p.mass() + s.mass();
        let origin = (p.position * p.mass() + s.position * s.mass()) / m;
        let d = s.position - p.position;
        let theta = d.y.atan2(d.x);
        let (sin, cos) = theta.sin_cos();
        Frame { origin, theta, cos, sin }
    }

    fn to_frame(self, p: Vec3) -> Vec3 {
        let d = p - self.origin;
        Vec3::new(self.cos * d.x + self.sin * d.y, -self.sin * d.x + self.cos * d.y, d.z)
    }

    fn to_world(self, q: Vec3) -> Vec3 {
        self.origin + Vec3::new(self.cos * q.x - self.sin * q.y, self.sin * q.x + self.cos * q.y, q.z)
    }
}

/// What a frame's cached diagnostics were computed for: the step count,
/// the system generation, the clock, `G` and the softening.
type DiagKey = (u64, u64, f64, f64, f64);

/// What one frame of the body editor changed, in the scenario's units:
/// each field the user touched, and nothing else.
#[derive(Debug, Clone, PartialEq, Default)]
struct BodyEdit {
    mass: Option<f64>,
    radius: Option<f64>,
    material: Option<Material>,
    kind: Option<BodyKind>,
    position: Option<[f64; 3]>,
    velocity: Option<[f64; 3]>,
}

pub struct App {
    sim: Simulation,
    scenario: Scenario,
    scenario_name: String,
    units: UnitSystem,
    unit_spec: UnitSpec,
    projectile_template: Option<ProjectileSpec>,

    running: bool,
    /// Display time units of simulated time per real second.
    time_scale: f64,
    max_steps_per_frame: usize,
    /// Simulated time the frames so far have paid for. Steps run until the
    /// clock passes it, so a frame may overshoot by less than one step and
    /// the next frame's budget absorbs the difference: every step is a whole
    /// one, as in the CLI, instead of each frame ending on a fraction.
    sim_target: f64,
    steps_last_frame: usize,
    lagging: bool,

    view: View,
    /// Size of the orbit view on the last frame, points.
    canvas_size: Vec2,
    /// The user has panned, zoomed or tilted the view since it was last
    /// fitted. Until they do, a canvas that changes size (the window, a
    /// side panel, full screen on the web) gets the view fitted again.
    view_touched: bool,
    follow: Option<BodyId>,
    show_labels: bool,
    show_trails: bool,
    /// Simulated time the trails cover, display time units.
    trail_span: f64,
    last_trail_time: f64,
    /// Trail points are stored in the co-rotating frame of this pair (or inertially for `None`).
    trail_frame: Option<(BodyId, BodyId)>,
    trails: HashMap<BodyId, VecDeque<Vec3>>,

    show_lagrange: bool,
    corotate: bool,
    lagrange_primary: Option<BodyId>,
    lagrange_secondary: Option<BodyId>,

    selected: Option<BodyId>,
    edit_loaded_for: Option<BodyId>,
    edit_name: String,
    shell_thickness: f64,
    shell_material: Material,
    orbit_target: Option<BodyId>,

    new_name: String,
    new_mass: f64,
    new_radius: f64,
    new_material: Material,
    new_core: Option<Material>,
    new_kind: BodyKind,
    new_around: Option<BodyId>,
    new_a: f64,
    new_e: f64,
    new_i: f64,
    new_pos: [f64; 3],
    new_vel: [f64; 3],

    p_name: String,
    p_v_inf: f64,
    p_b: f64,
    p_mass: f64,
    p_material: Material,
    p_angle: f64,
    p_side: bool,
    p_start: f64,
    p_max_time: f64,
    sweep_b: [f64; 2],
    sweep_n: usize,
    sweep_v: [f64; 2],
    sweep_nv: usize,
    sweep_result: String,
    /// Place projectiles by clicking on the view.
    aim_mode: bool,
    /// Launch point chosen on the view, metres.
    spawn: Option<Vec3>,
    /// An aiming drag in progress: screen positions of its start and the pointer.
    aim: Option<(Pos2, Pos2)>,

    fixed_dt: f64,
    adaptive: bool,
    eta: f64,
    /// Floor of adaptive steps from the scenario, seconds (kept when dt or η is edited).
    dt_min: f64,

    preset_index: usize,
    show_bodies: bool,
    show_projectile: bool,
    /// The selection the body list was last drawn for. A selection made
    /// elsewhere (a click on the canvas, a launch) is scrolled into view
    /// once, the frame it first appears; the list is then left to the user.
    list_drawn_for: Option<BodyId>,
    layout_initialised: bool,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    file_path: String,
    energy_history: VecDeque<f32>,
    /// The diagnostics of the simulation as it stands, with the step count,
    /// system generation, clock, `G` and softening they were computed for:
    /// the O(N²) potential is taken once per frame while running and not at
    /// all while paused, however many panels read it. The clock is in the
    /// key because an emptied system advances its time without taking a
    /// step.
    last_diag: Option<(DiagKey, Diagnostics)>,
    log: VecDeque<String>,
    error: Option<String>,

    /// The element the simulator was started in; full-screen mode fills it.
    #[cfg(target_arch = "wasm32")]
    host: Option<web_sys::HtmlElement>,
    #[cfg(target_arch = "wasm32")]
    was_fullscreen: bool,
}

impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}

impl App {
    pub fn new() -> App {
        let scenario = presets::preset("solar-system").expect("preset");
        let mut app = App {
            sim: Simulation::new(nbody_core::system::NBodySystem::si(), Default::default()),
            scenario: scenario.clone(),
            scenario_name: String::new(),
            units: UnitSystem::SI,
            unit_spec: UnitSpec::default(),
            projectile_template: None,
            running: false,
            time_scale: 1.0,
            max_steps_per_frame: if cfg!(target_arch = "wasm32") { 6_000 } else { 20_000 },
            sim_target: 0.0,
            steps_last_frame: 0,
            lagging: false,
            view: View { center: Vec3::ZERO, scale: 1.0, yaw: 0.0, frame_yaw: 0.0, pitch: 0.0 },
            canvas_size: Vec2::new(800.0, 800.0),
            view_touched: false,
            follow: None,
            show_labels: true,
            show_trails: true,
            trail_span: 1.0,
            last_trail_time: f64::NEG_INFINITY,
            trail_frame: None,
            trails: HashMap::new(),
            show_lagrange: false,
            corotate: false,
            lagrange_primary: None,
            lagrange_secondary: None,
            selected: None,
            edit_loaded_for: None,
            edit_name: String::new(),
            shell_thickness: 0.0,
            shell_material: Material::Ice,
            orbit_target: None,
            new_name: "New planet".into(),
            new_mass: 1.0,
            new_radius: 0.0,
            new_material: Material::Rock,
            new_core: Some(Material::Iron),
            new_kind: BodyKind::Planet,
            new_around: None,
            new_a: 1.0,
            new_e: 0.0,
            new_i: 0.0,
            new_pos: [0.0; 3],
            new_vel: [0.0; 3],
            p_name: "Projectile".into(),
            p_v_inf: 1.0,
            p_b: 1.0,
            p_mass: 1.0,
            p_material: Material::Ice,
            p_angle: 0.0,
            p_side: true,
            p_start: 0.0,
            p_max_time: 100.0,
            sweep_b: [0.5, 5.0],
            sweep_n: 24,
            sweep_v: [0.5, 2.0],
            sweep_nv: 4,
            sweep_result: String::new(),
            aim_mode: false,
            spawn: None,
            aim: None,
            fixed_dt: 1.0,
            adaptive: false,
            eta: 0.01,
            dt_min: 0.0,
            preset_index: 0,
            show_bodies: true,
            show_projectile: true,
            list_drawn_for: None,
            layout_initialised: false,
            file_path: "scenario.toml".into(),
            energy_history: VecDeque::new(),
            last_diag: None,
            log: VecDeque::new(),
            error: None,
            #[cfg(target_arch = "wasm32")]
            host: None,
            #[cfg(target_arch = "wasm32")]
            was_fullscreen: false,
        };
        app.load_scenario(scenario, "Solar System".into());
        app
    }

    // ---- scenario handling ------------------------------------------------------------

    fn load_scenario(&mut self, scenario: Scenario, name: String) {
        match scenario.build() {
            Ok(built) => {
                self.units = built.units;
                self.unit_spec = built.unit_spec.clone();
                self.projectile_template = built.projectile.clone();
                match built.config.timestep {
                    TimestepPolicy::Fixed { dt } => {
                        self.fixed_dt = dt / self.units.time;
                        self.adaptive = false;
                        self.dt_min = 0.0;
                    }
                    TimestepPolicy::Adaptive { eta, dt_min, dt_max } => {
                        self.fixed_dt = if dt_max.is_finite() { dt_max / self.units.time } else { 1.0 };
                        self.adaptive = true;
                        self.eta = eta;
                        self.dt_min = dt_min;
                    }
                }
                let duration = built.duration.unwrap_or(10.0 * self.units.time);
                self.time_scale = (duration / self.units.time / 30.0).max(1e-6);
                if let Some(p) = &built.projectile {
                    self.p_name = p.name.clone();
                    self.p_v_inf = p.v_infinity / self.units.velocity();
                    self.p_b = p.impact_parameter / self.units.length;
                    self.p_mass = p.structure.mass() / self.units.mass;
                    self.p_material = p.structure.dominant_material().clone();
                    self.p_angle = p.direction.y.atan2(p.direction.x).to_degrees();
                    self.p_side = p.offset_direction.map(|o| Vec3::Z.cross(p.direction).dot(o) >= 0.0).unwrap_or(true);
                    self.p_start = p.start_distance.map(|d| d / self.units.length).unwrap_or(0.0);
                    self.sweep_b = [0.5 * self.p_b, 1.5 * self.p_b];
                    self.sweep_v = [0.5 * self.p_v_inf, 2.0 * self.p_v_inf];
                } else {
                    let ext = built.system.extent() / self.units.length;
                    self.p_b = (0.5 * ext).max(1e-3);
                    self.p_v_inf = 1.0;
                    self.p_mass = built.system.bodies().iter().map(|b| b.mass()).fold(f64::INFINITY, f64::min) / self.units.mass;
                    self.p_start = 0.0;
                    self.sweep_b = [0.1 * ext, 2.0 * ext];
                    self.sweep_v = [0.5, 2.0];
                }
                self.new_mass = built.system.bodies().iter().map(|b| b.mass()).fold(f64::INFINITY, f64::min) / self.units.mass;
                self.new_a = built.system.extent() / self.units.length * 0.5;
                self.new_around = built.system.most_massive().map(|b| b.id());
                self.orbit_target = self.new_around;
                let max_time = built.projectile_max_time;
                self.sim = Simulation::new(built.system, built.config);
                // The sweep's "give up after": the scenario's, or long enough
                // for the slowest, widest approach the panel proposes (see
                // `default_max_time`), which needs the system in place.
                self.p_max_time = max_time.unwrap_or_else(|| self.default_max_time()) / self.units.time;
                self.sim_target = self.sim.system.time;
                // The new scenario's steps may cost far more than the old
                // one's: the first frame reads its clock every step.
                self.steps_last_frame = 0;
                self.lagging = false;
                self.last_diag = None;
                let hints = scenario.view.clone();
                self.scenario = scenario;
                self.scenario_name = name;
                self.running = false;
                self.selected = None;
                self.edit_loaded_for = None;
                self.follow = None;
                self.trails.clear();
                self.trail_frame = None;
                self.trail_span = hints.trail_span.unwrap_or(duration / self.units.time).max(1e-9);
                self.last_trail_time = f64::NEG_INFINITY;
                self.show_lagrange = hints.lagrange_points.is_some();
                self.corotate = hints.corotating;
                self.default_lagrange_pair(hints.lagrange_points.as_ref());
                self.spawn = None;
                self.aim = None;
                self.energy_history.clear();
                self.sweep_result.clear();
                self.error = None;
                self.log_line(format!("loaded '{}' ({} bodies)", self.scenario_name, self.sim.system.len()));
                self.fit_view();
                self.view.yaw = 0.0;
                self.view.pitch = hints.tilt.unwrap_or(0.0).to_radians();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn load_preset(&mut self) {
        let (n, _) = presets::names()[self.preset_index];
        if let Some(sc) = presets::preset(n) {
            let name = sc.name.clone();
            self.load_scenario(sc, name);
        }
    }

    fn reset(&mut self) {
        let sc = self.scenario.clone();
        let name = self.scenario_name.clone();
        self.load_scenario(sc, name);
    }

    fn log_line(&mut self, s: String) {
        self.log.push_back(s);
        while self.log.len() > 200 {
            self.log.pop_front();
        }
    }

    fn fit_view(&mut self) {
        let ext = self.sim.system.extent().max(self.sim.system.bodies().iter().map(|b| b.radius()).fold(0.0, f64::max) * 4.0);
        self.view.center = self.sim.system.center_of_mass();
        let radius_px = 0.46 * self.canvas_size.min_elem().max(200.0) as f64;
        // With nothing to fit (the canvas cleared, an empty file opened)
        // the scale is kept: the pixel per metre it fell back to made the
        // first body added a disc a million pixels across, filling the
        // canvas until Fit view, while at the last scenario's scale it is
        // a dot at the origin, where the next body goes.
        if ext > 0.0 {
            self.view.scale = radius_px / ext;
        }
        self.view_touched = false;
    }

    // ---- Lagrange pair and co-rotating frame --------------------------------------------

    /// Choose the pair whose Lagrange points are shown: by name if the
    /// scenario says so, otherwise the two most massive bodies.
    fn default_lagrange_pair(&mut self, names: Option<&[String; 2]>) {
        let sys = &self.sim.system;
        let by_name = names.and_then(|[p, s]| Some((sys.find(p)?.id(), sys.find(s)?.id())));
        let (p, s) = match by_name {
            Some((p, s)) => (Some(p), Some(s)),
            None => {
                let mut sorted: Vec<&Body> = sys.bodies().iter().collect();
                sorted.sort_by(|a, b| b.mass().partial_cmp(&a.mass()).unwrap_or(std::cmp::Ordering::Equal));
                (sorted.first().map(|b| b.id()), sorted.get(1).map(|b| b.id()))
            }
        };
        self.lagrange_primary = p;
        self.lagrange_secondary = s;
    }

    fn lagrange_pair(&self) -> Option<(&Body, &Body)> {
        let p = self.sim.system.get(self.lagrange_primary?)?;
        let s = self.sim.system.get(self.lagrange_secondary?)?;
        if p.id() == s.id() {
            return None;
        }
        Some((p, s))
    }

    fn frame(&self) -> Option<Frame> {
        if !self.corotate {
            return None;
        }
        self.lagrange_pair().map(|(p, s)| Frame::new(p, s))
    }

    // ---- unit helpers -----------------------------------------------------------------

    fn fmt_len(&self, m: f64) -> String {
        format!("{} {}", sig(m / self.units.length), self.unit_spec.length)
    }
    fn fmt_mass(&self, kg: f64) -> String {
        let n = sig(kg / self.units.mass);
        let unit = self.mass_unit(n != "1");
        format!("{n} {unit}")
    }
    /// The mass unit written out: the scenario's key is an adjective
    /// ("solar", "earth") that reads oddly after a number or in brackets.
    /// A symbol such as "kg" is kept as it is.
    fn mass_unit(&self, plural: bool) -> String {
        let (one, many) = match self.unit_spec.mass.trim().to_ascii_lowercase().as_str() {
            "sun" | "solar" | "m_sun" | "msun" | "solar_mass" => ("solar mass", "solar masses"),
            "earth" | "m_earth" | "mearth" | "earth_mass" => ("Earth mass", "Earth masses"),
            "jupiter" | "m_jupiter" | "mjup" | "jupiter_mass" => ("Jupiter mass", "Jupiter masses"),
            "moon" | "m_moon" | "lunar" | "lunar_mass" => ("lunar mass", "lunar masses"),
            _ => return self.unit_spec.mass.clone(),
        };
        (if plural { many } else { one }).to_string()
    }
    fn fmt_time(&self, s: f64) -> String {
        format!("{} {}", sig(s / self.units.time), self.unit_spec.time)
    }
    fn fmt_speed(&self, v: f64) -> String {
        format!("{} {}/{}", sig(v / self.units.velocity()), self.unit_spec.length, self.unit_spec.time)
    }

    // ---- stepping ---------------------------------------------------------------------

    /// `Simulation::diagnostics`, recomputed only when a step, an edit or a
    /// change of the force law has moved the system on since the last call.
    fn diagnostics(&mut self) -> Diagnostics {
        let s = &self.sim.system;
        let key = (self.sim.steps, s.generation(), s.time, s.g, s.softening);
        match self.last_diag {
            Some((k, d)) if k == key => d,
            _ => {
                let d = self.sim.diagnostics();
                self.last_diag = Some((key, d));
                d
            }
        }
    }

    /// Points each body's trail may hold: the budget shared out over the bodies.
    fn trail_len(&self) -> usize {
        (TRAIL_POINT_BUDGET / self.sim.system.len().max(1)).clamp(TRAIL_LEN_MIN, TRAIL_LEN_MAX)
    }

    fn trail_interval(&self) -> f64 {
        (self.trail_span * self.units.time / self.trail_len() as f64).max(f64::MIN_POSITIVE)
    }

    fn set_running(&mut self, on: bool) {
        if on && !self.running {
            // Time the clock moved while paused (the Step button) is not owed back.
            self.sim_target = self.sim.system.time;
        }
        if !on {
            // The warning that the clock falls behind describes the frames
            // of a run; a paused clock is not falling behind anything.
            self.lagging = false;
        }
        self.running = on;
    }

    /// The Step button: one whole step, from which the running target
    /// carries on. A step the policy leaves unbounded (an adaptive step
    /// with no cap on a system where no pair pulls or closes, from a file
    /// with `[simulation.adaptive]` and no `dt_max`) is declined, as the
    /// shell declines it: nothing moved, so no trail point and no energy
    /// sample are booked, and the error says why.
    fn step_once(&mut self) {
        let n_before = self.sim.collisions.len();
        if self.sim.step() <= 0.0 {
            self.error = Some(
                "nothing bounds the adaptive step: with no cap on dt and no two bodies pulling on or closing on each other it would be infinite; run instead, or give dt a value".into(),
            );
            return;
        }
        self.sim_target = self.sim.system.time;
        self.push_trails();
        self.after_steps(n_before);
    }

    /// The books kept once the clock has moved, by a running frame and the
    /// Step button alike: the collisions logged since the log held
    /// `n_before` entries go to the event log, and the conservation error
    /// is recorded for the sparkline and its maximum.
    fn after_steps(&mut self, n_before: usize) {
        if self.sim.collisions.len() > n_before {
            let lines: Vec<String> = self.sim.collisions[n_before..]
                .iter()
                .map(|e| format!("t = {}: {}", self.fmt_time(e.time), e.describe_with(&|v| self.fmt_speed(v))))
                .collect();
            for line in lines {
                self.log_line(line);
            }
        }
        let d = self.diagnostics();
        let e = self.sim.conservation.record(&d) as f32;
        self.energy_history.push_back(e);
        while self.energy_history.len() > 600 {
            self.energy_history.pop_front();
        }
    }

    /// The steps of one frame, which stop when the frame's simulated time is
    /// covered, at the step cap, or once [`FRAME_STEP_BUDGET`] of wall-clock
    /// time has gone by.
    fn advance_frame(&mut self, real_dt: f64) {
        let started = now_seconds();
        self.advance_frame_until(real_dt, &mut || now_seconds() - started >= FRAME_STEP_BUDGET);
    }

    /// [`advance_frame`](Self::advance_frame) with the frame's deadline
    /// given: `out_of_time` is asked between steps whether the frame's time
    /// is up. It is asked every step while steps are few and dear and every
    /// few dozen while they are many and cheap, judged by the last frame, so
    /// that reading the clock costs little either way; a frame always takes
    /// at least one step, so the clock moves whatever the deadline says.
    fn advance_frame_until(&mut self, real_dt: f64, out_of_time: &mut dyn FnMut() -> bool) {
        let budget = self.time_scale * self.units.time * real_dt.clamp(0.0, 0.1);
        let now = self.sim.system.time;
        // The target carries on from where the last frame left it, so the
        // fraction of a step that frame overshot comes off this frame's
        // budget and no step is ever cut short. A frame that could not keep
        // up (the step cap, or its time) starts afresh from the clock instead
        // of chasing its backlog.
        self.sim_target = (self.sim_target + budget).min(now + budget);
        let target = self.sim_target;
        let trail_interval = self.trail_interval();
        let n_before = self.sim.collisions.len();
        let check_every = (self.steps_last_frame / 128).clamp(1, 64);
        let mut steps = 0;
        let mut timed_out = false;
        while self.sim.system.time < target && steps < self.max_steps_per_frame {
            if steps > 0 && steps % check_every == 0 && out_of_time() {
                timed_out = true;
                break;
            }
            let dt = self.sim.choose_dt();
            // Nothing bounds the step (an adaptive policy without dt_max,
            // and no pair pulling or closing): the motion is free, so the
            // rest of the frame in one step is exact.
            let dt = if dt.is_finite() { dt } else { target - self.sim.system.time };
            if dt <= 0.0 {
                break;
            }
            self.sim.step_with(dt);
            steps += 1;
            if self.sim.system.time - self.last_trail_time >= trail_interval {
                self.push_trails();
            }
        }
        self.lagging = timed_out || steps >= self.max_steps_per_frame;
        self.steps_last_frame = steps;
        // A frame that took no step (the speed set so low that one comes
        // every few frames) has nothing new to log or record: a sample a
        // frame scrolled the sparkline's history on while the clock stood
        // still, and out of sight within ten seconds.
        if steps > 0 {
            self.after_steps(n_before);
        }
    }

    fn push_trails(&mut self) {
        self.last_trail_time = self.sim.system.time;
        if !self.show_trails {
            // Shown again later, the trails start afresh instead of joining
            // each body's last point from before to its new position with a
            // straight line.
            self.trails.clear();
            return;
        }
        let frame = self.frame();
        let key = frame.and_then(|_| Some((self.lagrange_primary?, self.lagrange_secondary?)));
        if key != self.trail_frame {
            self.trails.clear();
            self.trail_frame = key;
        }
        let ids: Vec<BodyId> = self.sim.system.ids();
        self.trails.retain(|id, _| ids.contains(id));
        let cap = self.trail_len();
        for b in self.sim.system.bodies() {
            let t = self.trails.entry(b.id()).or_default();
            t.push_back(frame.map_or(b.position, |f| f.to_frame(b.position)));
            while t.len() > cap {
                t.pop_front();
            }
        }
    }

    /// The Barycentre button: put the centre of mass at rest at the origin,
    /// and move what the app keeps in world coordinates (the view's centre,
    /// the trails, a launch point) by the same amount, so the picture stays
    /// put and no trail gets a chord from where its body was to where it
    /// now is.
    fn move_to_barycentre(&mut self) {
        let r = self.sim.system.center_of_mass();
        self.sim.system.move_to_barycentre();
        self.sim.reset_baseline();
        self.view.center -= r;
        if let Some(spawn) = &mut self.spawn {
            *spawn -= r;
        }
        // Trails in a co-rotating frame are measured from the pair's own
        // barycentre, which moved with everything else.
        if self.trail_frame.is_none() {
            for p in self.trails.values_mut().flatten() {
                *p -= r;
            }
        }
    }

    /// The top bar's step has been edited: dt, the adaptive box or η. The
    /// dt field takes any number and a step must be positive and finite,
    /// so an entry that is not goes back to `before`, the value the frame
    /// started with, with an error saying so; the bar is then applied as it
    /// stands. Until it was, such an entry left the policy untouched while
    /// the bar moved on, so the adaptive box could be ticked over a run
    /// that stayed on fixed steps.
    fn timestep_edited(&mut self, before: f64) {
        if !(self.fixed_dt > 0.0 && self.fixed_dt.is_finite()) {
            self.error = Some(format!("the time step must be positive and finite, not {}", self.fixed_dt));
            self.fixed_dt = before;
        }
        self.apply_timestep();
    }

    /// The trail span has been edited: a span of zero or less is lifted to
    /// the smallest one, as before, and one that is not finite goes back
    /// to `before`, with an error saying so. Typed as infinity, the span
    /// made the interval between trail samples infinite, so the trails
    /// stopped where they were and never grew again.
    fn trail_span_edited(&mut self, before: f64) {
        if self.trail_span.is_finite() {
            self.trail_span = self.trail_span.max(1e-9);
        } else {
            self.error = Some(format!("the trail span must be a finite time, not {}", self.trail_span));
            self.trail_span = before;
        }
    }

    fn apply_timestep(&mut self) {
        let policy = if self.adaptive {
            let dt_max = self.fixed_dt * self.units.time;
            TimestepPolicy::Adaptive { eta: self.eta, dt_min: self.dt_min.min(dt_max), dt_max }
        } else {
            TimestepPolicy::Fixed { dt: self.fixed_dt * self.units.time }
        };
        self.sim.set_timestep(policy);
    }

    // ---- full screen ------------------------------------------------------------------

    fn is_fullscreen(&self, ctx: &egui::Context) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = ctx;
            self.host_fullscreen()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            ctx.input(|i| i.viewport().fullscreen.unwrap_or(false))
        }
    }

    fn set_fullscreen(&mut self, ctx: &egui::Context, on: bool) {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = ctx;
            self.set_host_fullscreen(on);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(on));
        }
    }

    // ---- panels -----------------------------------------------------------------------

    fn top_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            // Each control keeps its text on one line and moves whole to
            // the next row where the row has no room for it. Left to wrap
            // its text, a control at the end of a row was laid out in the
            // room that was left, a word to a line, and ran off the right
            // edge of a phone's screen: the labels and trails boxes, the
            // trail span's label and the "projectile panel" box were
            // clipped away there, with no way to switch them on.
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            let names = presets::names();
            let mut chosen = self.preset_index;
            whole(ui, combo_width(ui, names[self.preset_index].0, Some(190.0)), |ui| {
                egui::ComboBox::from_id_salt("preset").selected_text(names[self.preset_index].0).width(190.0).show_ui(ui, |ui| {
                    for (group, members) in presets::groups() {
                        ui.add_enabled(false, egui::Label::new(egui::RichText::new(*group).small().strong()));
                        for m in members.iter() {
                            if let Some(i) = names.iter().position(|(n, _)| n == m) {
                                ui.selectable_value(&mut chosen, i, *m).on_hover_text(names[i].1);
                            }
                        }
                    }
                });
            });
            if chosen != self.preset_index {
                self.preset_index = chosen;
                self.load_preset();
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                ui.add(egui::TextEdit::singleline(&mut self.file_path).desired_width(160.0));
                if ui.button("Open file").clicked() {
                    match Scenario::load(&self.file_path) {
                        Ok(sc) => {
                            let name = if sc.name.is_empty() { self.file_path.clone() } else { sc.name.clone() };
                            self.load_scenario(sc, name);
                        }
                        Err(e) => self.error = Some(e.to_string()),
                    }
                }
                if ui.button("Save file").clicked() {
                    match Scenario::snapshot(&self.sim.system, self.sim.config(), &self.unit_spec, &self.scenario_name, &self.scenario)
                        .and_then(|s| s.save(&self.file_path))
                    {
                        Ok(()) => self.log_line(format!("saved {}", self.file_path)),
                        Err(e) => self.error = Some(e.to_string()),
                    }
                }
            }
            ui.separator();
            if ui.button(if self.running { "⏸ Pause (space)" } else { "▶ Run (space)" }).clicked() {
                self.set_running(!self.running);
            }
            if ui.button("Step").clicked() {
                self.step_once();
            }
            if ui.button("Reset").on_hover_text("start the scenario again").clicked() {
                self.reset();
            }
            ui.separator();
            // The speed slider and its value box are one control, laid out
            // by egui in whatever room the row has left, the box after the
            // rail: at the end of a narrow row the box ran off the edge.
            // Measured first (the box shows at most four decimals, so the
            // value written with four is at least as wide as the box's
            // text) and allocated whole, the control moves to the next
            // row when the row cannot hold it.
            let suffix = format!(" {}/s", self.unit_spec.time);
            let s = ui.spacing();
            let width = text_width(ui, "speed", egui::TextStyle::Body)
                + s.item_spacing.x
                + s.slider_width
                + s.item_spacing.x
                + text_width(ui, &format!("{:.4}{suffix}", self.time_scale), egui::TextStyle::Button)
                + 2.0 * s.button_padding.x;
            whole(ui, width, |ui| {
                ui.label("speed");
                ui.add(egui::Slider::new(&mut self.time_scale, 1e-4..=1e5).logarithmic(true).max_decimals(4).suffix(suffix));
            });
            ui.separator();
            let mut integ = self.sim.config().integrator;
            whole(ui, combo_width(ui, integ.name(), None), |ui| {
                egui::ComboBox::from_id_salt("integrator").selected_text(integ.name()).show_ui(ui, |ui| {
                    for k in IntegratorKind::ALL {
                        ui.selectable_value(&mut integ, k, k.name()).on_hover_text(k.description());
                    }
                });
            });
            if integ != self.sim.config().integrator {
                self.sim.set_integrator(integ);
            }
            let mut coll = self.sim.config().collisions;
            let shown = format!("collisions: {coll}");
            whole(ui, combo_width(ui, &shown, None), |ui| {
                egui::ComboBox::from_id_salt("collisions").selected_text(shown).show_ui(ui, |ui| {
                    for m in CollisionMode::ALL {
                        ui.selectable_value(&mut coll, m, m.name());
                    }
                });
            });
            if coll != self.sim.config().collisions {
                self.sim.set_collisions(coll);
            }
            ui.separator();
            ui.label(format!("dt [{}]", self.unit_spec.time));
            let before = self.fixed_dt;
            let changed = drag(ui, &mut self.fixed_dt, 1e-12).changed();
            let toggled = ui
                .checkbox(&mut self.adaptive, "adaptive")
                .on_hover_text("dt = η · (shortest two-body dynamical time), capped at the value on the left")
                .changed();
            let eta_changed =
                self.adaptive && ui.add(egui::DragValue::new(&mut self.eta).speed(0.001).range(1e-4..=1.0).prefix("η = ")).changed();
            if changed || toggled || eta_changed {
                self.timestep_edited(before);
            }
            ui.separator();
            if ui
                .button("Barycentre")
                .on_hover_text("put the centre of mass at rest at the origin; the view and trails move with it")
                .clicked()
            {
                self.move_to_barycentre();
            }
            if ui.button("Fit view (F)").clicked() {
                self.fit_view();
            }
            ui.checkbox(&mut self.show_labels, "labels");
            ui.checkbox(&mut self.show_trails, "trails");
            ui.label("spanning");
            let span_before = self.trail_span;
            if drag(ui, &mut self.trail_span, 1e-9).on_hover_text("simulated time the trails cover").changed() {
                self.trail_span_edited(span_before);
            }
            ui.label(&self.unit_spec.time);
            ui.separator();
            let pair_ok = self.lagrange_pair().is_some();
            ui.add_enabled(pair_ok, egui::Checkbox::new(&mut self.show_lagrange, "L points"))
                .on_hover_text("draw the Lagrange points L1-L5 of the chosen pair (set it under Bodies > Lagrange points)");
            ui.add_enabled(pair_ok, egui::Checkbox::new(&mut self.corotate, "co-rotate"))
                .on_hover_text("turn the view with the pair, so bodies that keep station with them stand still");
            ui.separator();
            ui.checkbox(&mut self.show_bodies, "bodies panel");
            ui.checkbox(&mut self.show_projectile, "projectile panel");
            let fs = self.is_fullscreen(ui.ctx());
            let label = if fs { "⛶ Exit full screen (F11)" } else { "⛶ Full screen (F11)" };
            if ui.button(label).on_hover_text("fill the screen with the simulator; Esc or F11 brings the page back").clicked() {
                let ctx = ui.ctx().clone();
                self.set_fullscreen(&ctx, !fs);
            }
        });
        // What the scenario is and what to look for, as the CLI prints it.
        // Reset loads the same scenario again, so the note stays through it.
        if !self.scenario.description.is_empty() {
            egui::CollapsingHeader::new("About this scenario").default_open(true).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.strong(format!("{}:", self.scenario_name));
                    ui.label(&self.scenario.description);
                });
            });
        }
    }

    fn bodies_panel(&mut self, ui: &mut egui::Ui) {
        let n = self.sim.system.len();
        ui.heading(format!("Bodies ({n})"));
        // A body selected since the list was last drawn (on the canvas, or
        // by a launch) is brought into view: in a cluster of hundreds the
        // list shows twenty rows, and the highlighted one lay below them.
        let reveal = self.selected.filter(|s| self.list_drawn_for != Some(*s)).and_then(|s| self.sim.system.index_of(s));
        // Only the rows the list shows are laid out and painted. Every row
        // is one widget high (the label's least height, which the colour
        // dot never exceeds), so which rows are in view follows from the
        // scroll offset alone, and the list costs what it shows rather
        // than what it holds: laid out in full, the galaxy's 243 rows took
        // 0.44 ms a frame and a 1000-body cluster's 2 ms, a name copied
        // and a label formatted for every body each frame.
        let row_height = ui.spacing().interact_size.y;
        let mut clicked = None;
        egui::ScrollArea::vertical().id_salt("bodylist").max_height(200.0).show_rows(ui, row_height, n, |ui, rows| {
            if let Some(i) = reveal {
                // Where the row lies in the list, whether or not it is
                // among the rows laid out this frame; the scroll area moves
                // as little as it must to show it, as for a drawn row.
                let step = row_height + ui.spacing().item_spacing.y;
                let top = ui.max_rect().top() + (i as f32 - rows.start as f32) * step;
                let row = Rect::from_min_size(Pos2::new(ui.max_rect().left(), top), Vec2::new(ui.max_rect().width(), row_height));
                ui.scroll_to_rect(row, None);
            }
            for b in &self.sim.system.bodies()[rows] {
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(12.0), Sense::hover());
                    ui.painter().circle_filled(r.center(), 5.0, c32(b.colour()));
                    let label = format!("{}  ({}, {})", b.name, b.kind.name(), self.fmt_mass(b.mass()));
                    if ui.selectable_label(self.selected == Some(b.id()), label).clicked() {
                        clicked = Some(b.id());
                    }
                });
            }
        });
        if let Some(id) = clicked {
            self.selected = Some(id);
        }
        self.list_drawn_for = self.selected;
        ui.separator();
        if let Some(id) = self.selected {
            if self.sim.system.get(id).is_none() {
                self.selected = None;
            }
        }
        if let Some(id) = self.selected {
            self.body_editor(ui, id);
        } else {
            ui.label("Click a body in the list or on the canvas to edit it.");
        }
        ui.separator();
        ui.collapsing("Add a body", |ui| self.add_body_ui(ui));
        ui.collapsing("Lagrange points", |ui| self.lagrange_ui(ui));
    }

    fn material_combo(ui: &mut egui::Ui, id: impl std::hash::Hash, current: &mut Material) -> bool {
        let before = current.clone();
        egui::ComboBox::from_id_salt(id).selected_text(current.name().to_string()).show_ui(ui, |ui| {
            for m in Material::BUILTIN.iter() {
                ui.selectable_value(current, m.clone(), m.name()).on_hover_text(format!(
                    "{} ({} kg/m³, e = {:.2})",
                    m.description(),
                    m.density(),
                    m.restitution()
                ));
            }
        });
        *current != before
    }

    fn kind_combo(ui: &mut egui::Ui, id: impl std::hash::Hash, current: &mut BodyKind) -> bool {
        let before = *current;
        egui::ComboBox::from_id_salt(id).selected_text(current.name()).show_ui(ui, |ui| {
            for k in [
                BodyKind::Star,
                BodyKind::Planet,
                BodyKind::Moon,
                BodyKind::Asteroid,
                BodyKind::Comet,
                BodyKind::Projectile,
                BodyKind::Remnant,
                BodyKind::Particle,
            ] {
                ui.selectable_value(current, k, k.name());
            }
        });
        *current != before
    }

    /// A drop-down of the bodies (less `exclude`); with `allow_none` it also
    /// offers "(none)". A choice that names a body no longer in the system
    /// is dropped first, so it never points at a deleted body.
    fn body_combo(&self, ui: &mut egui::Ui, id: &str, current: &mut Option<BodyId>, exclude: Option<BodyId>, allow_none: bool) {
        if current.is_some_and(|i| self.sim.system.get(i).is_none()) {
            *current = None;
        }
        let name_of = |b: Option<BodyId>| b.and_then(|i| self.sim.system.get(i)).map(|b| b.name.clone()).unwrap_or_else(|| "(none)".into());
        egui::ComboBox::from_id_salt(id).selected_text(name_of(*current)).show_ui(ui, |ui| {
            if allow_none {
                ui.selectable_value(current, None, "(none)");
            }
            for b in self.sim.system.bodies() {
                if Some(b.id()) == exclude {
                    continue;
                }
                ui.selectable_value(current, Some(b.id()), b.name.clone());
            }
        });
    }

    /// Park a body at one of the pair's Lagrange points with the co-rotating velocity.
    fn park_at_lagrange(&mut self, id: BodyId, k: usize) {
        let Some((p, s)) = self.lagrange_pair().map(|(p, s)| (p.clone(), s.clone())) else { return };
        if p.id() == id || s.id() == id {
            return;
        }
        let pts = orbit::lagrange_points(p.position, p.mass(), s.position, s.mass(), pair_normal(&p, &s));
        let v = orbit::corotating_velocity(p.position, p.velocity, p.mass(), s.position, s.velocity, s.mass(), pts[k]);
        if let Some(b) = self.sim.system.get_mut(id) {
            b.position = pts[k];
            b.velocity = v;
        }
        self.sim.reset_baseline();
        self.trails.remove(&id);
        self.log_line(format!("parked {} at L{}", self.sim.system.get(id).map(|b| b.name.as_str()).unwrap_or("?"), k + 1));
    }

    /// Choose the primary of the Lagrange pair. Choosing the body that is
    /// the secondary swaps the two, so the pair can be turned round in one
    /// step instead of collapsing to one body, which the next frame would
    /// replace with the two heaviest.
    fn set_lagrange_primary(&mut self, p: Option<BodyId>) {
        if p.is_some() && p == self.lagrange_secondary {
            self.lagrange_secondary = self.lagrange_primary;
        }
        self.lagrange_primary = p;
    }

    fn lagrange_ui(&mut self, ui: &mut egui::Ui) {
        ui.small("The five points where a small body keeps station with a pair of bodies on a circular orbit. L1-L3 are saddle points (unstable); L4 and L5 are stable when the secondary carries under 3.85% of the pair's mass.");
        ui.horizontal_wrapped(|ui| {
            ui.label("primary");
            let mut p = self.lagrange_primary;
            self.body_combo(ui, "lag_primary", &mut p, None, false);
            self.set_lagrange_primary(p);
            ui.label("secondary");
            let mut s = self.lagrange_secondary;
            self.body_combo(ui, "lag_secondary", &mut s, self.lagrange_primary, false);
            self.lagrange_secondary = s;
        });
        if let Some((p, s)) = self.lagrange_pair().map(|(p, s)| (p.clone(), s.clone())) {
            let mu = s.mass() / (p.mass() + s.mass());
            let a = s.position.distance(p.position);
            let el =
                orbit::elements_from_state(self.sim.system.g * (p.mass() + s.mass()), s.position - p.position, s.velocity - p.velocity);
            let [l1, l2, l3] = orbit::collinear_lagrange_points(mu);
            ui.small(format!(
                "μ = m₂/(m₁+m₂) = {:.5}: L4/L5 {}; L1 is {} from {} towards {}, L2 {} beyond it, L3 {} beyond {}.",
                mu,
                if mu < orbit::ROUTH_MASS_RATIO { "stable" } else { "unstable (above Routh's 0.0385)" },
                self.fmt_len((1.0 - mu - l1) * a),
                s.name,
                p.name,
                self.fmt_len((l2 - 1.0 + mu) * a),
                self.fmt_len((-l3 - mu) * a),
                p.name
            ));
            // Rates of the circular problem at the current separation, as the points drawn are.
            let n = (self.sim.system.g * (p.mass() + s.mass()) / (a * a * a)).sqrt();
            let doubling = |x: f64| self.fmt_time(std::f64::consts::LN_2 / (orbit::collinear_lagrange_growth_rate(mu, x) * n));
            ui.small(format!(
                "L4 and L5 are hilltops of the effective potential, not hollows: a body nudged off one starts to roll away, and it is the Coriolis force of the turning frame that bends its path into a loop about the point, which works only while μ is small. L1-L3 are saddles: nudged off L1 a probe doubles its displacement every {}, off L2 every {}, off L3 every {}.",
                doubling(l1),
                doubling(l2),
                doubling(l3)
            ));
            ui.small("In the Solar System, SOHO was placed at Sun-Earth L1 to watch the Sun without interruption and JWST circles Sun-Earth L2; more than 16,000 known Trojan asteroids share Jupiter's orbit about its L4 and L5, and Earth has two known so far, 2010 TK7 and 2020 XL5.");
            if el.elements.e > 0.05 {
                ui.small(format!("The pair's orbit has e = {:.3}: the points shown are those of the instantaneous circular problem and drift as it goes round.", el.elements.e));
            }
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.show_lagrange, "draw L1-L5");
                ui.checkbox(&mut self.corotate, "co-rotating view")
                    .on_hover_text("the view turns with the pair; trails are drawn in that frame too");
            });
            if let Some(id) = self.selected {
                if id != p.id() && id != s.id() {
                    let name = self.sim.system.get(id).map(|b| b.name.clone()).unwrap_or_default();
                    ui.horizontal_wrapped(|ui| {
                        ui.label(format!("park {name} at"));
                        for k in 0..5 {
                            if ui.small_button(format!("L{}", k + 1)).clicked() {
                                self.park_at_lagrange(id, k);
                            }
                        }
                    });
                } else {
                    ui.small("Select a body other than the pair to park it at a Lagrange point.");
                }
            } else {
                ui.small("Select a body (or add one) to park it at a Lagrange point.");
            }
        } else {
            ui.small("Choose two different bodies.");
        }
    }

    /// Give the body whose name is being edited the typed name, if that is
    /// new and not blank. True if it was renamed. A name another body has
    /// (in any case) is refused, as the shell's `set name=` refuses it: a
    /// saved scenario with two bodies of one name will not load again. The
    /// field then goes back to the body's name and the error says why.
    fn commit_rename(&mut self) -> bool {
        let Some(id) = self.edit_loaded_for else { return false };
        let name = self.edit_name.trim();
        if name.is_empty() || self.sim.system.get(id).is_none_or(|b| b.name == name) {
            return false;
        }
        if self.sim.system.find(name).is_some_and(|other| other.id() != id) {
            self.error = Some(format!("a body named '{name}' already exists"));
            self.edit_name = self.sim.system.get(id).map(|b| b.name.clone()).unwrap_or_default();
            return false;
        }
        // `get_mut` marks the system as edited, so it is reached only for a real change.
        if let Some(b) = self.sim.system.get_mut(id) {
            b.name = name.to_string();
        }
        true
    }

    fn body_editor(&mut self, ui: &mut egui::Ui, id: BodyId) {
        if self.edit_loaded_for != Some(id) {
            // The selection moved on (a click in the list above) with a name
            // typed for the body before and not yet committed: its text
            // field is not drawn this frame, so it would never report losing
            // focus. Commit that name first, then load this body's.
            self.commit_rename();
            self.edit_name = self.sim.system.get(id).unwrap().name.clone();
            self.edit_loaded_for = Some(id);
        }
        let body = self.sim.system.get(id).unwrap().clone();
        ui.heading(&body.name);
        let (u_len, u_mass, u_vel) = (self.units.length, self.units.mass, self.units.velocity());
        let mut changed = false;
        let mut new_mass = body.mass() / u_mass;
        let mut new_radius = body.radius() / u_len;
        let mut new_material = body.material().clone();
        let mut new_kind = body.kind;
        let mut pos = [body.position.x / u_len, body.position.y / u_len, body.position.z / u_len];
        let mut vel = [body.velocity.x / u_vel, body.velocity.y / u_vel, body.velocity.z / u_vel];
        let (mut mass_changed, mut radius_changed, mut material_changed, mut pos_changed, mut vel_changed, mut rename) =
            (false, false, false, false, false, false);
        egui::Grid::new(("edit", id)).num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
            ui.label("name");
            if ui.text_edit_singleline(&mut self.edit_name).lost_focus() {
                rename = true;
            }
            ui.end_row();
            ui.label(format!("mass [{}]", self.mass_unit(true)));
            mass_changed =
                drag(ui, &mut new_mass, 1e-30).on_hover_text("homologous rescaling: densities fixed, radius scales as M^(1/3)").changed();
            ui.end_row();
            ui.label(format!("radius [{}]", self.unit_spec.length));
            radius_changed =
                drag(ui, &mut new_radius, 1e-30).on_hover_text("homologous rescaling: densities fixed, mass scales as R³").changed();
            ui.end_row();
            ui.label("material");
            material_changed = Self::material_combo(ui, ("mat", id), &mut new_material);
            ui.end_row();
            ui.label("kind");
            if Self::kind_combo(ui, ("kind", id), &mut new_kind) {
                changed = true;
            }
            ui.end_row();
            ui.label(format!("position [{}]", self.unit_spec.length));
            pos_changed = vec3_drags(ui, &mut pos, 1e-6);
            ui.end_row();
            ui.label(format!("velocity [{}/{}]", self.unit_spec.length, self.unit_spec.time));
            vel_changed = vec3_drags(ui, &mut vel, 1e-6);
            ui.end_row();
        });
        if rename && self.commit_rename() {
            changed = true;
        }
        let edit = BodyEdit {
            mass: mass_changed.then_some(new_mass),
            radius: radius_changed.then_some(new_radius),
            material: material_changed.then_some(new_material),
            kind: (new_kind != body.kind).then_some(new_kind),
            position: pos_changed.then_some(pos),
            velocity: vel_changed.then_some(vel),
        };
        if self.apply_body_edit(id, edit) {
            changed = true;
        }
        let body = self.sim.system.get(id).unwrap().clone();
        let s = body.structure();
        ui.label(format!(
            "mean ρ = {:.0} kg/m³   I/MR² = {:.3}   v_esc = {}   g = {:.3} m/s²",
            s.mean_density(),
            s.inertia_factor(),
            self.fmt_speed(body.escape_velocity(self.sim.system.g)),
            body.surface_gravity(self.sim.system.g)
        ));
        // The header is keyed by a name of its own, not by its label: the
        // label counts the layers, and a header keyed by it closed whenever
        // a shell was added or removed, as that made a header egui had not
        // seen before.
        let layers = format!("Internal structure ({} layer{})", s.layers().len(), if s.layers().len() == 1 { "" } else { "s" });
        egui::CollapsingHeader::new(layers).id_salt("structure").show(ui, |ui| {
            let total = s.mass();
            let mut inner = 0.0;
            for l in s.layers() {
                let m = l.material.density() * (structure::sphere_volume(l.outer_radius) - structure::sphere_volume(inner));
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(12.0), Sense::hover());
                    ui.painter().circle_filled(r.center(), 5.0, c32(l.material.colour()));
                    ui.label(format!(
                        "r ≤ {}  {}  {:.0} kg/m³  {:.1}% of mass",
                        self.fmt_len(l.outer_radius),
                        l.material.name(),
                        l.material.density(),
                        100.0 * m / total
                    ));
                });
                inner = l.outer_radius;
            }
            ui.horizontal(|ui| {
                ui.label("add shell: thickness");
                if self.shell_thickness <= 0.0 {
                    self.shell_thickness = 0.1 * body.radius() / u_len;
                }
                drag(ui, &mut self.shell_thickness, 1e-30);
                Self::material_combo(ui, ("shellmat", id), &mut self.shell_material);
                if ui.button("Add").clicked() && self.shell_thickness > 0.0 {
                    let mut ns = s.clone();
                    if ns.push_shell(self.shell_thickness * u_len, self.shell_material.clone()).is_ok() {
                        self.sim.system.get_mut(id).unwrap().set_structure(ns);
                        changed = true;
                    }
                }
                if ui.button("Remove outer shell").clicked() {
                    let mut ns = s.clone();
                    if ns.pop_shell().is_some() {
                        self.sim.system.get_mut(id).unwrap().set_structure(ns);
                        changed = true;
                    }
                }
            });
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("orbit around");
            // A body cannot orbit itself. With the target pointing at the
            // body shown (the Sun, the default target, selected) the combo
            // read the body's own name over a Circularise button that did
            // nothing; it reads "(none)" with no button instead, and the
            // target is kept for the next body selected.
            let shown = self.orbit_target.filter(|t| *t != id);
            let mut target = shown;
            self.body_combo(ui, "orbit_target", &mut target, Some(id), true);
            if target != shown {
                self.orbit_target = target;
            }
            if let Some(t) = target {
                if ui.button("Circularise").on_hover_text("set the velocity for a circular orbit at the current distance").clicked()
                    && self.sim.system.set_circular_orbit(id, t, Vec3::Z).is_ok()
                {
                    changed = true;
                }
            }
            let following = self.follow == Some(id);
            if ui.selectable_label(following, "Follow").clicked() {
                self.follow = if following { None } else { Some(id) };
            }
            if ui.button("Delete").clicked() {
                self.delete_body(id);
            }
        });
        if let Some((p, s)) = self.lagrange_pair().map(|(p, s)| (p.id(), s.id())) {
            if id != p && id != s {
                ui.horizontal_wrapped(|ui| {
                    ui.label("park at");
                    for k in 0..5 {
                        if ui
                            .small_button(format!("L{}", k + 1))
                            .on_hover_text("move to this Lagrange point of the pair chosen under 'Lagrange points', co-rotating with it")
                            .clicked()
                        {
                            self.park_at_lagrange(id, k);
                        }
                    }
                });
            }
        }
        if let Some(t) = self.orbit_target {
            if let (Some(p), Some(b)) = (self.sim.system.get(t), self.sim.system.get(id)) {
                if p.id() != b.id() {
                    let mu = self.sim.system.g * (p.mass() + b.mass());
                    let el = orbit::elements_from_state(mu, b.position - p.position, b.velocity - p.velocity);
                    let hill = orbit::hill_radius_at(el.periapsis, b.mass(), p.mass());
                    let roche = orbit::roche_limit_rigid(p.radius(), p.mean_density(), b.mean_density());
                    let txt = if el.is_bound() {
                        format!(
                            "a = {}, e = {:.4}, i = {:.2}°, T = {}",
                            self.fmt_len(el.elements.a),
                            el.elements.e,
                            el.elements.inclination.to_degrees(),
                            self.fmt_time(el.period.unwrap_or(f64::NAN))
                        )
                    } else {
                        format!("unbound: e = {:.3}, v∞ = {}", el.elements.e, self.fmt_speed(el.v_infinity.unwrap_or(0.0)))
                    };
                    ui.small(format!("relative to {}: {}", p.name, txt));
                    let roche_fluid = orbit::roche_limit_fluid(p.radius(), p.mean_density(), b.mean_density());
                    let soi = orbit::sphere_of_influence(el.elements.a.abs(), b.mass(), p.mass());
                    ui.small(format!(
                        "Hill radius {}, sphere of influence {}, Roche limit rigid {} / fluid {}",
                        self.fmt_len(hill),
                        self.fmt_len(soi),
                        self.fmt_len(roche),
                        self.fmt_len(roche_fluid)
                    ));
                    let d = b.position.distance(p.position);
                    if d < roche {
                        ui.label(
                            egui::RichText::new(format!("inside the rigid Roche limit of {}: tides would pull it apart", p.name))
                                .small()
                                .color(Color32::from_rgb(230, 80, 80)),
                        );
                    } else if d < roche_fluid {
                        ui.label(
                            egui::RichText::new(format!(
                                "inside the fluid Roche limit of {}: only a rigid body holds together here",
                                p.name
                            ))
                            .small()
                            .color(Color32::from_rgb(240, 170, 60)),
                        );
                    }
                }
            }
        }
        if changed {
            self.sim.reset_baseline();
            self.trails.remove(&id);
        }
    }

    /// Apply one frame's edits to body `id`; true if any was. The body is
    /// borrowed mutably only when something was edited: `get_mut` marks
    /// the system as modified, which throws away the integrator's cached
    /// accelerations, so doing it on every frame a body is merely selected
    /// would cost a force evaluation per frame. An entry that is not
    /// finite is refused with an error saying why, and the field shows
    /// the body's own value again on the next frame: a drag value takes
    /// `inf`, `nan` and `1e400` (which reads as infinity) as typed, and a
    /// position or velocity so typed put the body there, every force,
    /// energy and position NaN from the next step on, with nothing to say
    /// why and no way back but Reset, while a mass or radius so typed was
    /// refused by the structure and passed over here in silence. A mass
    /// or radius of zero or less is still passed over without a word: the
    /// drag value applies each keystroke, so "0" is what the field reads
    /// while "0.5" is being typed.
    fn apply_body_edit(&mut self, id: BodyId, edit: BodyEdit) -> bool {
        let (u_len, u_mass, u_vel) = (self.units.length, self.units.mass, self.units.velocity());
        // The state is checked before the body is borrowed, so a refused
        // entry leaves the system unmarked.
        let mut error = None;
        let mut finite = |what: &str, v: Option<[f64; 3]>| {
            let v = Vec3::from(v?);
            if v.is_finite() {
                Some(v)
            } else {
                error = Some(format!("the {what} must be finite, not [{}, {}, {}]", v.x, v.y, v.z));
                None
            }
        };
        let position = finite("position", edit.position);
        let velocity = finite("velocity", edit.velocity);
        if error.is_some() {
            self.error = error;
        }
        if edit.mass.is_none()
            && edit.radius.is_none()
            && edit.material.is_none()
            && edit.kind.is_none()
            && position.is_none()
            && velocity.is_none()
        {
            return false;
        }
        let Some(b) = self.sim.system.get_mut(id) else { return false };
        let mut changed = false;
        let mut outcome = |result: Result<(), structure::StructureError>| match result {
            Ok(()) => changed = true,
            Err(e) => self.error = Some(e.to_string()),
        };
        if let Some(m) = edit.mass.filter(|m| *m > 0.0 || m.is_nan()) {
            outcome(b.set_mass(m * u_mass));
        }
        if let Some(r) = edit.radius.filter(|r| *r > 0.0 || r.is_nan()) {
            outcome(b.set_radius(r * u_len));
        }
        if let Some(m) = edit.material {
            outcome(b.set_material(m));
        }
        if let Some(k) = edit.kind {
            b.kind = k;
            changed = true;
        }
        if let Some(p) = position {
            b.position = p * u_len;
            changed = true;
        }
        if let Some(v) = velocity {
            b.velocity = v * u_vel;
            changed = true;
        }
        changed
    }

    fn add_body_ui(&mut self, ui: &mut egui::Ui) {
        egui::Grid::new("addbody").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
            ui.label("name");
            ui.text_edit_singleline(&mut self.new_name);
            ui.end_row();
            ui.label(format!("mass [{}]", self.mass_unit(true)));
            drag(ui, &mut self.new_mass, 1e-30);
            ui.end_row();
            ui.label(format!("radius [{}] (0 = from density)", self.unit_spec.length));
            drag(ui, &mut self.new_radius, 1e-9);
            ui.end_row();
            ui.label("material");
            Self::material_combo(ui, "newmat", &mut self.new_material);
            ui.end_row();
            ui.label("core (with radius)");
            ui.horizontal(|ui| {
                let mut has_core = self.new_core.is_some();
                if ui.checkbox(&mut has_core, "").changed() {
                    self.new_core = if has_core { Some(Material::Iron) } else { None };
                }
                if let Some(c) = &mut self.new_core {
                    Self::material_combo(ui, "newcore", c);
                }
            });
            ui.end_row();
            ui.label("kind");
            Self::kind_combo(ui, "newkind", &mut self.new_kind);
            ui.end_row();
            ui.label("orbit around");
            let mut around = self.new_around;
            self.body_combo(ui, "newaround", &mut around, None, true);
            self.new_around = around;
            ui.end_row();
            if self.new_around.is_some() {
                ui.label(format!("a [{}]", self.unit_spec.length));
                drag(ui, &mut self.new_a, 1e-9);
                ui.end_row();
                ui.label("e");
                ui.add(egui::DragValue::new(&mut self.new_e).speed(0.005).range(0.0..=0.999));
                ui.end_row();
                ui.label("inclination [°]");
                ui.add(egui::DragValue::new(&mut self.new_i).speed(0.5));
                ui.end_row();
            } else {
                ui.label(format!("position [{}]", self.unit_spec.length));
                vec3_drags(ui, &mut self.new_pos, 1e-6);
                ui.end_row();
                ui.label("velocity");
                vec3_drags(ui, &mut self.new_vel, 1e-6);
                ui.end_row();
            }
        });
        ui.horizontal(|ui| {
            if ui.button("Add body").clicked() {
                match self.build_new_body() {
                    Ok(id) => {
                        self.selected = Some(id);
                        self.sim.reset_baseline();
                        let name = self.sim.system.get(id).map(|b| b.name.clone()).unwrap_or_default();
                        self.log_line(format!("added {name}"));
                    }
                    Err(e) => self.error = Some(e),
                }
            }
            if ui.button("Clear all").clicked() {
                self.clear_all();
            }
        });
        if self.lagrange_pair().is_some() {
            ui.horizontal(|ui| {
                ui.label("or add at");
                for k in 0..5 {
                    if ui
                        .small_button(format!("L{}", k + 1))
                        .on_hover_text("add it parked at this Lagrange point of the chosen pair")
                        .clicked()
                    {
                        match self.build_new_body() {
                            Ok(id) => {
                                self.selected = Some(id);
                                self.park_at_lagrange(id, k);
                            }
                            Err(e) => self.error = Some(e),
                        }
                    }
                }
            });
        }
    }

    /// Delete a body, as the Delete key and the editor's button do: its
    /// trail and the selection go with it, and so does any tracker that
    /// followed it as a projectile (see `Simulation::remove_body`), or the
    /// projectile panel would go on reporting the flight of a body that is
    /// gone, "approaching" until the next step and "undetermined" from
    /// then on, with the figures of its last step beneath.
    fn delete_body(&mut self, id: BodyId) {
        self.sim.remove_body(id);
        self.trails.remove(&id);
        if self.selected == Some(id) {
            self.selected = None;
        }
    }

    /// Empty the system and forget everything that pointed into it: the
    /// selection and trails, the projectile trackers, the orbit targets of
    /// the editor and of "Add a body", and a launch point chosen on the view.
    fn clear_all(&mut self) {
        self.sim.system.clear();
        self.sim.trackers.clear();
        self.trails.clear();
        self.selected = None;
        self.new_around = None;
        self.orbit_target = None;
        self.spawn = None;
        self.sim.reset_baseline();
    }

    fn build_new_body(&mut self) -> Result<BodyId, String> {
        let u = self.units;
        let name =
            if self.new_name.trim().is_empty() { format!("body{}", self.sim.system.len() + 1) } else { self.new_name.trim().to_string() };
        // Pressing "Add body" again adds "New planet 2", not a second body of
        // the same name, which a saved scenario would refuse to reload.
        let name = self.sim.system.unique_name(&name);
        // The explicit state is used when there is no body to orbit; a
        // component typed as infinity or NaN would put the body at NaN.
        if self.new_around.is_none() {
            for (what, v) in [("position", self.new_pos), ("velocity", self.new_vel)] {
                if !Vec3::from(v).is_finite() {
                    return Err(format!("the {what} must be finite, not [{}, {}, {}]", v[0], v[1], v[2]));
                }
            }
        }
        // Built as a scenario table (and the shell's `add`) builds it: a
        // mass alone gives a uniform sphere of the material; with a radius
        // too, a two-layer fit when a core is chosen, else a uniform body of
        // exactly that mass and radius whose material keeps its colour. The
        // core goes with the radius, as its label says ("core (with
        // radius)"): the fit needs both, and the table refuses a core it
        // cannot fit.
        let radius = (self.new_radius > 0.0).then_some(self.new_radius * u.length);
        let structure = scenario::build_structure(
            &name,
            Some(self.new_mass * u.mass),
            radius,
            Some(self.new_material.clone()),
            radius.and(self.new_core.clone()),
            Vec::new(),
        )
        .map_err(|e| e.to_string())?;
        let mut body = Body::new(name, structure, Vec3::from(self.new_pos) * u.length, Vec3::from(self.new_vel) * u.velocity())
            .with_kind(self.new_kind);
        if let Some(around) = self.new_around {
            let primary = self.sim.system.get(around).ok_or("orbit target no longer exists")?.clone();
            let mu = self.sim.system.g * (primary.mass() + body.mass());
            let el = Elements {
                a: self.new_a * u.length,
                e: self.new_e,
                inclination: self.new_i.to_radians(),
                raan: 0.0,
                arg_periapsis: 0.0,
                true_anomaly: 0.0,
            };
            let (r, v) = orbit::state_from_elements(mu, &el).map_err(|e| e.to_string())?;
            body.position = primary.position + r;
            body.velocity = primary.velocity + v;
        }
        Ok(self.sim.system.add(body))
    }

    // ---- projectiles --------------------------------------------------------------------

    /// Mutual escape speed from the barycentre at `p`: the yardstick for aiming drags.
    fn reference_speed(&self, p: Vec3) -> f64 {
        let com = self.sim.system.center_of_mass();
        let r_min = self.sim.system.bodies().iter().map(|b| b.radius()).fold(0.0, f64::max).max(1e-3 * self.units.length);
        let r = (p - com).norm().max(r_min);
        (2.0 * self.sim.system.g * self.sim.system.total_mass() / r).sqrt()
    }

    /// Velocity of a projectile launched from the spawn point with the panel's speed and heading, relative to the barycentre.
    fn aim_velocity(&self) -> Vec3 {
        let (s, c) = self.p_angle.to_radians().sin_cos();
        Vec3::new(c, s, 0.0) * (self.p_v_inf * self.units.velocity())
    }

    /// Turn an aiming drag (screen start → pointer) into the panel's heading and speed.
    fn set_aim_from_drag(&mut self, start: Pos2, end: Pos2, rect: Rect) {
        let origin = self.view.unproject(start, rect);
        let tip = self.view.unproject(end, rect);
        let Some(dir) = (tip - origin).try_normalized() else { return };
        let speed = self.reference_speed(origin) * (start.distance(end) as f64 / 100.0);
        self.p_v_inf = speed / self.units.velocity();
        self.p_angle = dir.y.atan2(dir.x).to_degrees();
    }

    /// The scenario's own projectile, while the panel's material is still
    /// the one the panel was loaded with from it.
    fn own_projectile(&self) -> Option<&ProjectileSpec> {
        self.projectile_template.as_ref().filter(|t| *t.structure.dominant_material() == self.p_material)
    }

    /// The body the panel fires. A scenario's own projectile is fired as the
    /// scenario builds it, layers and radius and all, as `nbody projectile`
    /// and the shell fire it; a new mass rescales it homologously (densities
    /// fixed, so every radius goes as M^(1/3)), as the body editor rescales
    /// a body. Another material, or a scenario without a projectile, gives a
    /// uniform sphere of the chosen material.
    fn projectile_structure(&self) -> Result<SphericalStructure, String> {
        if self.p_mass <= 0.0 {
            return Err("projectile mass must be positive".into());
        }
        let mass = self.p_mass * self.units.mass;
        match self.own_projectile() {
            // The mass shown has been through the display units and back.
            Some(own) if (mass / own.structure.mass() - 1.0).abs() < 1e-12 => Ok(own.structure.clone()),
            Some(own) => own.structure.scaled_to_mass(mass),
            None => SphericalStructure::uniform_with_mass(self.p_material.clone(), mass),
        }
        .map_err(|e| e.to_string())
    }

    fn launch_from_spawn(&mut self) {
        let Some(spawn) = self.spawn else { return };
        let structure = match self.projectile_structure() {
            Ok(s) => s,
            Err(e) => {
                self.error = Some(e);
                return;
            }
        };
        let velocity = self.sim.system.com_velocity() + self.aim_velocity();
        match self.sim.inject_projectile_at(self.p_name.clone(), structure, spawn, velocity) {
            Ok(id) => {
                self.selected = Some(id);
                self.set_running(true);
                let speed = self.fmt_speed(self.aim_velocity().norm());
                let name = self.sim.system.get(id).map(|b| b.name.clone()).unwrap_or_else(|| self.p_name.clone());
                self.log_line(format!("launched {name} from {} at {speed}, heading {:.0}°", self.fmt_point(spawn), self.p_angle));
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    /// The two-body flight time to periapsis of the launch from infinity
    /// the panel proposes, from the start distance it gives or the default
    /// (`projectile::approach_of`); `None` while the panel's numbers make
    /// no launch.
    fn approach_time(&self) -> Option<f64> {
        let spec = self.projectile_spec().ok()?;
        let t = projectile::approach_of(&self.sim.system, &spec).ok()?.time_to_periapsis;
        t.is_finite().then_some(t)
    }

    /// The Launch button for an arrival from infinity: the projectile is
    /// put on its approach hyperbola, the view is fitted to take it in,
    /// and the event log says when the two-body problem has it at
    /// periapsis. The default start lies ten times the system's extent
    /// out, 300 au at the Solar System, a wait of some ten minutes at the
    /// preset's speed with the planets a dot in the middle of the view, so
    /// the log says how long it will be.
    fn launch_from_infinity(&mut self) {
        let spec = match self.projectile_spec() {
            Ok(s) => s,
            Err(e) => {
                self.error = Some(e);
                return;
            }
        };
        let arrival = projectile::approach_of(&self.sim.system, &spec).ok().map(|g| g.time_to_periapsis).filter(|t| t.is_finite());
        match self.sim.inject_projectile(&spec) {
            Ok(id) => {
                self.selected = Some(id);
                self.set_running(true);
                // A name already in use was given a number.
                let name = self.sim.system.get(id).map(|b| b.name.clone()).unwrap_or_else(|| spec.name.clone());
                let when = arrival.map(|t| format!(", periapsis in {}", self.fmt_time(t))).unwrap_or_default();
                self.log_line(format!(
                    "launched {name} (v∞ = {}, b = {}){when}",
                    self.fmt_speed(spec.v_infinity),
                    self.fmt_len(spec.impact_parameter)
                ));
                self.fit_view();
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn fmt_point(&self, p: Vec3) -> String {
        let l = self.units.length;
        format!("({}, {}, {}) {}", sig(p.x / l), sig(p.y / l), sig(p.z / l), self.unit_spec.length)
    }

    fn projectile_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Projectile mode");
        ui.checkbox(&mut self.aim_mode, "🎯 aim by clicking on the view")
            .on_hover_text("click: put the launch point there · drag: aim and fire, the length of the drag sets the speed (100 px = escape speed) · shift-drag: pan");
        if self.aim_mode && self.spawn.is_none() {
            ui.small(
                "Click on the view where the projectile should appear, or drag from there to aim and fire in one go. Hold shift to pan.",
            );
        }
        let from_point = self.spawn.is_some();
        if let Some(sp) = self.spawn {
            ui.horizontal(|ui| {
                ui.small(format!("launch point {}", self.fmt_point(sp)));
                if ui.small_button("clear").on_hover_text("go back to launches from infinity").clicked() {
                    self.spawn = None;
                }
            });
        }
        if from_point {
            ui.small("The projectile starts at the launch point with the speed and heading below, and the tracker reports whether it stays bound, escapes, or hits something.");
        } else {
            ui.small("An interloper arrives from infinity on the exact two-body hyperbola set by v∞ and the impact parameter b. The tracker then decides whether the system captures it, ejects it, or swallows it, and whether it kicked anyone else out.");
        }
        let (ul, ut, um) = (self.unit_spec.length.clone(), self.unit_spec.time.clone(), self.mass_unit(true));
        // What the scenario's own projectile is made of, while it is the one fired.
        let own = self.own_projectile().and_then(|_| self.projectile_structure().ok()).map(|s| {
            let layers: Vec<&str> = s.layers().iter().map(|l| l.material.name()).collect();
            format!("{}, radius {}", layers.join(" under "), self.fmt_len(s.radius()))
        });
        egui::Grid::new("proj").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
            ui.label("name");
            ui.text_edit_singleline(&mut self.p_name);
            ui.end_row();
            ui.label(if from_point { format!("speed [{ul}/{ut}]") } else { format!("v∞ [{ul}/{ut}]") });
            drag(ui, &mut self.p_v_inf, 1e-6);
            ui.end_row();
            if !from_point {
                ui.label(format!("impact parameter b [{ul}]"));
                drag(ui, &mut self.p_b, 1e-9);
                ui.end_row();
            }
            ui.label(format!("mass [{um}]"));
            drag(ui, &mut self.p_mass, 1e-30);
            ui.end_row();
            ui.label("material");
            Self::material_combo(ui, "pmat", &mut self.p_material);
            ui.end_row();
            if let Some(own) = &own {
                ui.label("structure");
                ui.label(own.as_str())
                    .on_hover_text("the scenario's own projectile, as the scenario builds it; another material makes a uniform sphere");
                ui.end_row();
            }
            ui.label(if from_point { "heading [°]" } else { "approach direction [°]" });
            ui.add(egui::DragValue::new(&mut self.p_angle).speed(1.0))
                .on_hover_text("direction of the velocity, in the x-y plane, anticlockwise from +x");
            ui.end_row();
            if !from_point {
                ui.label("pass on the");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.p_side, true, "left (prograde)");
                    ui.selectable_value(&mut self.p_side, false, "right (retrograde)");
                });
                ui.end_row();
                ui.label(format!("start distance [{ul}] (0 = auto)"));
                drag(ui, &mut self.p_start, 1e-6);
                ui.end_row();
            }
            ui.label(format!("give up after [{ut}]"));
            drag(ui, &mut self.p_max_time, 1e-6);
            ui.end_row();
        });
        if !self.sim.system.is_empty() {
            let mu = self.sim.system.g * (self.sim.system.total_mass() + self.p_mass * self.units.mass);
            if let Some(sp) = self.spawn {
                let r = sp - self.sim.system.center_of_mass();
                let v = self.aim_velocity();
                let el = orbit::elements_from_state(mu, r, v);
                let v_esc = self.reference_speed(sp);
                let txt = if el.is_bound() {
                    format!(
                        "bound: a = {}, e = {:.3}, period {}",
                        self.fmt_len(el.elements.a),
                        el.elements.e,
                        self.fmt_time(el.period.unwrap_or(f64::NAN))
                    )
                } else {
                    format!("unbound: v∞ = {}, periapsis {}", self.fmt_speed(el.v_infinity.unwrap_or(0.0)), self.fmt_len(el.periapsis))
                };
                ui.small(format!("two-body prediction about the barycentre: {txt}; escape speed here {}", self.fmt_speed(v_esc)));
            } else {
                let v = self.p_v_inf * self.units.velocity();
                let b = self.p_b * self.units.length;
                // When it gets there from where it will start (the start
                // distance given, or the default): the wait for the
                // encounter, minutes of real time at the Solar System's
                // default speed from its default start 300 au out.
                let after = self.approach_time().map(|t| format!(" after {}", self.fmt_time(t))).unwrap_or_default();
                ui.small(format!(
                    "two-body prediction about the barycentre: periapsis {}{after}, deflection {:.1}°",
                    self.fmt_len(orbit::hyperbolic_periapsis(mu, v, b)),
                    orbit::hyperbolic_deflection(mu, v, b.max(1e-300)).to_degrees()
                ));
            }
        }
        ui.horizontal(|ui| {
            if ui.button("🚀 Launch").clicked() {
                if from_point {
                    self.launch_from_spawn();
                } else {
                    self.launch_from_infinity();
                }
            }
            if ui.button("Remove projectiles").clicked() {
                let ids: Vec<BodyId> = self.sim.trackers.iter().map(|t| t.id).collect();
                for id in ids {
                    self.sim.system.remove(id);
                }
                self.sim.trackers.clear();
                self.sim.reset_baseline();
            }
        });
        // Borrowed, not cloned: the panel is drawn every frame, and a copy
        // of the tracker is two vectors as long as the system and a few
        // strings each time.
        if let Some(t) = self.sim.trackers.last() {
            ui.separator();
            let (label, colour) = match &t.outcome {
                Outcome::Captured { .. } => (if t.launched { "BOUND ORBIT" } else { "CAPTURED" }, Color32::from_rgb(90, 220, 120)),
                Outcome::Ejected { .. } => (if t.launched { "ESCAPED" } else { "EJECTED" }, Color32::from_rgb(240, 170, 60)),
                Outcome::Merged { .. } => ("MERGED", Color32::from_rgb(230, 80, 80)),
                Outcome::InFlight { phase } => (
                    match phase {
                        Phase::Approaching => "approaching",
                        Phase::Receding => "receding, unbound",
                        Phase::Interacting => "falling back in",
                        Phase::Encounter => "close encounter",
                        Phase::Rebounding => "falling back after a bounce",
                    },
                    Color32::LIGHT_GRAY,
                ),
                Outcome::Undetermined => ("undetermined", Color32::GRAY),
            };
            ui.label(egui::RichText::new(format!("{}: {label}", t.name)).strong().color(colour).size(16.0));
            match &t.outcome {
                Outcome::Captured { orbits, elements } => {
                    ui.label(format!(
                        "a = {}, e = {:.4}, period {}, {} full orbits so far",
                        self.fmt_len(elements.elements.a),
                        elements.elements.e,
                        self.fmt_time(elements.period.unwrap_or(f64::NAN)),
                        orbits
                    ));
                }
                Outcome::Ejected { v_infinity_out, deflection, specific_energy_change } => {
                    if t.launched {
                        ui.label(format!(
                            "leaves at v∞ = {}, turned {:.1}° from its launch heading, Δε = {:+.3e} J/kg",
                            self.fmt_speed(*v_infinity_out),
                            deflection.to_degrees(),
                            specific_energy_change
                        ));
                    } else {
                        ui.label(format!(
                            "leaves at v∞ = {} (arrived at {}), deflected {:.1}°, Δε = {:+.3e} J/kg",
                            self.fmt_speed(*v_infinity_out),
                            self.fmt_speed(t.incoming_v_infinity),
                            deflection.to_degrees(),
                            specific_energy_change
                        ));
                    }
                }
                Outcome::Merged { into, time } => {
                    ui.label(format!("absorbed by {into} at t = {}", self.fmt_time(*time)));
                }
                _ => {}
            }
            ui.small(format!(
                "closest approach to barycentre {} at t = {}",
                self.fmt_len(t.closest_approach),
                self.fmt_time(t.closest_approach_time)
            ));
            if let Some((name, gap)) = &t.closest_body {
                ui.small(format!("closest surface gap {} to {name}", self.fmt_len(*gap)));
            }
            ui.small(format!(
                "specific energy {:+.3e} J/kg (was {:+.3e}); periapsis passages {}, apoapsis passages {}",
                t.specific_energy, t.initial_specific_energy, t.periapsis_passages, t.apoapsis_passages
            ));
            let displaced = t.displaced(&self.sim.system);
            if !displaced.is_empty() {
                ui.label(
                    egui::RichText::new(format!("unbound by the encounter: {}", displaced.join(", ")))
                        .color(Color32::from_rgb(240, 120, 120)),
                );
            }
            if !t.absorbed.is_empty() {
                ui.small(format!("absorbed: {}", t.absorbed.join(", ")));
            }
        }
        ui.separator();
        ui.collapsing("Outcome sweep", |ui| {
            ui.small("Runs one experiment per (v∞, b) on a copy of the current system, with arrivals from infinity. C = captured, . = ejected, # = merged, ? = undetermined.");
            egui::Grid::new("sweep").num_columns(2).show(ui, |ui| {
                ui.label(format!("b range [{ul}]"));
                ui.horizontal(|ui| {
                    drag(ui, &mut self.sweep_b[0], 1e-9);
                    drag(ui, &mut self.sweep_b[1], 1e-9);
                    ui.add(egui::DragValue::new(&mut self.sweep_n).range(1..=200));
                });
                ui.end_row();
                ui.label(format!("v∞ range [{ul}/{ut}]"));
                ui.horizontal(|ui| {
                    drag(ui, &mut self.sweep_v[0], 1e-9);
                    drag(ui, &mut self.sweep_v[1], 1e-9);
                    ui.add(egui::DragValue::new(&mut self.sweep_nv).range(1..=20));
                });
                ui.end_row();
            });
            if ui.button("Run sweep (blocks the UI)").clicked() {
                self.run_sweep();
            }
            if !self.sweep_result.is_empty() {
                ui.monospace(&self.sweep_result);
            }
        });
    }

    fn projectile_spec(&self) -> Result<ProjectileSpec, String> {
        let u = self.units;
        let structure = self.projectile_structure()?;
        let (s, c) = self.p_angle.to_radians().sin_cos();
        let dir = Vec3::new(c, s, 0.0);
        let left = Vec3::Z.cross(dir);
        let mut spec = ProjectileSpec::new(self.p_name.clone(), structure, self.p_v_inf * u.velocity(), self.p_b * u.length)
            .with_direction(dir)
            .with_offset_direction(if self.p_side { left } else { -left });
        if self.p_start > 0.0 {
            spec = spec.with_start_distance(self.p_start * u.length);
        }
        Ok(spec)
    }

    /// How long the panel's sweep gives each cell when the scenario does
    /// not say, in seconds: 100 time units, or three flight times to
    /// periapsis of the slowest, widest approach among the panel's launch
    /// and its default sweep grid when that is longer
    /// (`projectile::default_max_time`). An ejection is declared only once
    /// the projectile has gone back out past its start distance, so a sweep
    /// at the Solar System preset, whose start lies 300 au out, was all
    /// question marks after a hundred years a cell.
    fn default_max_time(&self) -> f64 {
        let floor = 100.0 * self.units.time;
        let Ok(template) = self.projectile_spec() else { return floor };
        let u = self.units;
        let cells = [(self.p_v_inf, self.p_b), (self.sweep_v[0].min(self.sweep_v[1]), self.sweep_b[0].max(self.sweep_b[1]))];
        cells.into_iter().fold(floor, |longest, (v, b)| {
            let spec = ProjectileSpec { v_infinity: v * u.velocity(), impact_parameter: b * u.length, ..template.clone() };
            longest.max(projectile::default_max_time(&self.sim.system, &spec, floor))
        })
    }

    fn run_sweep(&mut self) {
        // As the shell's `sweep` requires of `maxtime` and `nbody sweep` of
        // `--max-time`: given no time, every cell ended before its first
        // step and the grid came out all question marks, without a word.
        if !(self.p_max_time > 0.0 && self.p_max_time.is_finite()) {
            self.error = Some(format!("give up after must be a positive finite time, not {}", self.p_max_time));
            return;
        }
        let template = match self.projectile_spec() {
            Ok(s) => s,
            Err(e) => {
                self.error = Some(e);
                return;
            }
        };
        let u = self.units;
        let n = self.sweep_n.max(1);
        let nv = self.sweep_nv.max(1);
        let bs: Vec<f64> =
            (0..n).map(|k| (self.sweep_b[0] + (self.sweep_b[1] - self.sweep_b[0]) * k as f64 / (n.max(2) - 1) as f64) * u.length).collect();
        let vs: Vec<f64> = (0..nv)
            .map(|k| (self.sweep_v[0] + (self.sweep_v[1] - self.sweep_v[0]) * k as f64 / (nv.max(2) - 1) as f64) * u.velocity())
            .collect();
        let r = projectile::sweep(&self.sim.system, self.sim.config(), &template, &bs, &vs, self.p_max_time * u.time, None);
        let fr = r.cross_section_fractions();
        let mut out = format!("b from {} to {} ({} values)\n", sig(bs[0] / u.length), sig(bs[n - 1] / u.length), n);
        for (iv, row) in r.grid.iter().enumerate() {
            let line: String = row.iter().map(|c| c.symbol()).collect();
            out.push_str(&format!(
                "v∞={:>8} | {line} | capture {:>4.0}%  merge {:>4.0}%\n",
                sig(vs[iv] / u.velocity()),
                100.0 * fr[iv][0],
                100.0 * fr[iv][2]
            ));
        }
        self.sweep_result = out;
    }

    fn bottom_panel(&mut self, ui: &mut egui::Ui) {
        let d = self.diagnostics();
        let e = self.sim.conservation.energy_error(&d);
        // The row flows onto further lines where the window is too narrow
        // for it, each item moved whole rather than broken inside a number:
        // on one line it ran to some 1460 points with the lag warning, its
        // last item, which a 1366-point screen clipped away in full, and
        // under 974 points the drifts went with it.
        ui.horizontal_wrapped(|ui| {
            let item = |ui: &mut egui::Ui, text: egui::RichText| ui.add(egui::Label::new(text).wrap_mode(egui::TextWrapMode::Extend));
            item(ui, egui::RichText::new(format!("t = {}", self.fmt_time(d.time))).strong());
            ui.separator();
            item(ui, format!("{} bodies, {} steps, {} force evals", d.bodies, self.sim.steps, self.sim.force_evaluations).into());
            ui.separator();
            item(ui, format!("last dt = {}", self.fmt_time(self.sim.last_dt)).into());
            ui.separator();
            // Undefined without a potential (one body, or none), so a dash
            // rather than NaN: the giant impact starts with the proto-Earth alone.
            let virial = if d.virial_ratio.is_finite() { format!("{:.3}", d.virial_ratio) } else { "-".into() };
            item(ui, format!("E = {:+.4e} J, 2K/|U| = {virial}", d.total).into());
            ui.separator();
            let colour = if e.abs() < 1e-6 {
                Color32::from_rgb(90, 220, 120)
            } else if e.abs() < 1e-3 {
                Color32::from_rgb(240, 200, 60)
            } else {
                Color32::from_rgb(230, 80, 80)
            };
            item(ui, egui::RichText::new(format!("ΔE/E = {e:+.2e} (max {:.1e})", self.sim.conservation.max_energy_error)).color(colour));
            item(
                ui,
                format!(
                    "Δp = {:.1e}, ΔL = {:.1e}",
                    self.sim.conservation.momentum_error(&d),
                    self.sim.conservation.angular_momentum_error(&d)
                )
                .into(),
            );
            if self.lagging {
                let why = if self.steps_last_frame >= self.max_steps_per_frame {
                    format!("capped at {} steps a frame", self.max_steps_per_frame)
                } else {
                    format!("{} steps a frame is all {} ms allows", self.steps_last_frame, (FRAME_STEP_BUDGET * 1e3).round())
                };
                let text = format!("⚠ the clock falls behind: {why}; lower the speed or raise dt");
                // A sentence, so it may flow over the lines of a panel too
                // narrow to hold it on one (a phone's); a wider panel gets
                // it whole on a line of its own, as the items above.
                let font = egui::TextStyle::Body.resolve(ui.style());
                let width = ui.fonts(|f| f.layout_no_wrap(text.clone(), font, Color32::PLACEHOLDER).size().x);
                let mode = if width <= ui.max_rect().width() { egui::TextWrapMode::Extend } else { egui::TextWrapMode::Wrap };
                ui.add(egui::Label::new(egui::RichText::new(text).color(Color32::from_rgb(240, 170, 60))).wrap_mode(mode));
            }
        });
        ui.horizontal(|ui| {
            // The sparkline takes 300 points where the panel has room and
            // two fifths of it where it has not, so that the event log
            // beside it keeps a readable width on a phone, where it was
            // left some 60 points and broke every line into a word a line.
            let width = (0.4 * ui.available_width()).clamp(120.0, 300.0);
            let (rect, painter) = ui.allocate_painter(Vec2::new(width, 46.0), Sense::hover());
            let rect = rect.rect;
            painter.rect_filled(rect, 3.0f32, Color32::from_rgb(25, 25, 30));
            if self.energy_history.len() > 1 {
                let max = self.energy_history.iter().fold(1e-16f32, |m, v| m.max(v.abs()));
                let n = self.energy_history.len();
                let pts: Vec<Pos2> = self
                    .energy_history
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        Pos2::new(rect.left() + rect.width() * i as f32 / (n - 1) as f32, rect.center().y - 0.45 * rect.height() * v / max)
                    })
                    .collect();
                painter.line_segment(
                    [Pos2::new(rect.left(), rect.center().y), Pos2::new(rect.right(), rect.center().y)],
                    Stroke::new(1.0f32, Color32::from_gray(60)),
                );
                painter.add(egui::Shape::line(pts, Stroke::new(1.0f32, Color32::from_rgb(120, 200, 255))));
                painter.text(
                    rect.left_top() + Vec2::new(4.0, 2.0),
                    Align2::LEFT_TOP,
                    format!("ΔE/E, ±{max:.1e}"),
                    FontId::proportional(10.0),
                    Color32::GRAY,
                );
            }
            ui.vertical(|ui| {
                egui::ScrollArea::vertical().id_salt("log").max_height(46.0).stick_to_bottom(true).show(ui, |ui| {
                    for line in self.log.iter().rev().take(6).collect::<Vec<_>>().into_iter().rev() {
                        ui.small(line);
                    }
                });
            });
        });
        if let Some(err) = self.error.clone() {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(format!("error: {err}")).color(Color32::from_rgb(230, 80, 80)));
                if ui.small_button("dismiss").clicked() {
                    self.error = None;
                }
            });
        }
    }

    /// A dotted polyline through world points.
    fn dotted(&self, painter: &egui::Painter, rect: Rect, pts: &[Vec3], colour: Color32) {
        let screen: Vec<Pos2> = pts.iter().map(|p| self.view.project(*p, rect).0).collect();
        for pair in screen.windows(2).step_by(2) {
            painter.line_segment([pair[0], pair[1]], Stroke::new(1.0f32, colour));
        }
    }

    fn canvas(&mut self, ui: &mut egui::Ui) {
        // The turn that keeps the co-rotating pair still, from the positions
        // this frame draws: taken here, after the frame's steps and the Step
        // button, not before them, or the view would lag a frame behind the
        // bodies and snap when the run pauses.
        self.view.frame_yaw = self.frame().map_or(0.0, |f| -f.theta);
        let (response, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
        let rect = response.rect;
        painter.rect_filled(rect, 0.0f32, Color32::from_rgb(8, 9, 14));
        if (rect.size() - self.canvas_size).length() > 1.0 {
            // The first frame (the view was fitted to a default size), or
            // the window, a side panel or full screen changed the canvas's
            // size: a view the user has not shaped since it was fitted is
            // fitted to the new size, so the picture fills what it is
            // given; one they have panned, zoomed or tilted stays as it is.
            self.canvas_size = rect.size();
            if !self.view_touched {
                self.fit_view();
            }
        }
        let shift = ui.input(|i| i.modifiers.shift);
        let aiming = self.aim_mode && !shift;

        // Interaction.
        if response.dragged_by(egui::PointerButton::Primary) && !aiming {
            self.view.pan(response.drag_delta());
            self.follow = None;
            self.view_touched = true;
        }
        if response.dragged_by(egui::PointerButton::Secondary) {
            let d = response.drag_delta();
            self.view.yaw += d.x as f64 * 0.01;
            self.view.pitch = (self.view.pitch + d.y as f64 * 0.01).clamp(-1.55, 1.55);
            self.view_touched = true;
        }
        if response.hovered() {
            let (scroll, zoom) = ui.ctx().input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            // Exponential in the scroll, so a wheel or trackpad fling of any
            // size zooms by a positive factor and the same distance back
            // undoes it; the pinch factor is positive already.
            let factor = zoom as f64 * (scroll as f64 * 0.002).exp();
            if factor != 1.0 {
                if let Some(mouse) = response.hover_pos() {
                    // Zoom about the cursor: keep the world point under the
                    // mouse fixed. Rescaled about the centre of the canvas,
                    // that point lands at `after`; the picture is then moved
                    // by `before - after` (a pan moves it by its argument,
                    // as a drag does) to bring the point back under the mouse.
                    let before = Vec2::new(mouse.x - rect.center().x, mouse.y - rect.center().y);
                    let scale = (self.view.scale * factor).clamp(SCALE_MIN, SCALE_MAX);
                    let factor = scale / self.view.scale;
                    self.view.scale = scale;
                    let after = before * factor as f32;
                    self.view.pan(before - after);
                    self.view_touched = true;
                }
            }
        }
        if let Some(id) = self.follow {
            if let Some(b) = self.sim.system.get(id) {
                self.view.center = b.position;
            } else {
                self.follow = None;
            }
        }

        // Projected bodies, back to front, each with the radius it is drawn
        // at: its physical radius at this zoom, or a few points when that is
        // smaller, so that a small body can still be seen and clicked.
        let mut items: Vec<(usize, Pos2, f64, f32)> = self
            .sim
            .system
            .bodies()
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let (p, z) = self.view.project(b.position, rect);
                let physical = (b.radius() * self.view.scale) as f32;
                (i, p, z, physical.max(if b.kind == BodyKind::Star { 5.0 } else { 3.0 }))
            })
            .collect();
        items.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));

        // The body under the pointer: one whose drawn disc holds it, or one
        // whose centre lies within 14 points of it, the nearest centre
        // winning (a moon in front of its planet's disc over the planet).
        let nearest = |mouse: Pos2| -> Option<usize> {
            let mut best: Option<(f32, usize)> = None;
            for (i, p, _, r) in &items {
                let d = p.distance(mouse);
                if d < r.max(14.0) && best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, *i));
                }
            }
            best.map(|(_, i)| i)
        };
        if response.clicked() {
            if let Some(mouse) = response.interact_pointer_pos() {
                match nearest(mouse) {
                    Some(i) => self.selected = Some(self.sim.system.bodies()[i].id()),
                    None if aiming => {
                        self.spawn = Some(self.view.unproject(mouse, rect));
                        self.aim = None;
                    }
                    None => self.selected = None,
                }
            }
        }
        if aiming {
            if response.drag_started_by(egui::PointerButton::Primary) {
                if let Some(p) = response.interact_pointer_pos() {
                    self.spawn = Some(self.view.unproject(p, rect));
                    self.aim = Some((p, p));
                }
            }
            if response.dragged_by(egui::PointerButton::Primary) {
                if let (Some((start, _)), Some(p)) = (self.aim, response.interact_pointer_pos()) {
                    self.aim = Some((start, p));
                    self.set_aim_from_drag(start, p, rect);
                }
            }
            if response.drag_stopped_by(egui::PointerButton::Primary) {
                if let Some((start, end)) = self.aim.take() {
                    if start.distance(end) >= 6.0 {
                        self.set_aim_from_drag(start, end, rect);
                        self.launch_from_spawn();
                    }
                }
            }
        } else {
            self.aim = None;
        }

        // Trails (stored inertially, or in the co-rotating frame they were
        // recorded in). Use that frame, not the current view's: the two differ
        // between toggling the co-rotating view (or picking another pair) and
        // the next trail sample, which never comes while paused.
        let trail_frame = self.trail_frame.map(|(p, s)| Some(Frame::new(self.sim.system.get(p)?, self.sim.system.get(s)?)));
        if self.show_trails && !matches!(trail_frame, Some(None)) {
            let frame = trail_frame.flatten();
            let proj = self.view.projector(rect);
            for (id, trail) in &self.trails {
                if trail.len() < 2 {
                    continue;
                }
                // A body deleted, merged away or removed as a projectile while
                // paused leaves no trail behind.
                let Some(body) = self.sim.system.get(*id) else { continue };
                let colour = body.colour();
                // Points that land within half a point of the last one add
                // nothing a one-point stroke could show, so they are left
                // out, and of the rest only those that shape the line to
                // within a third of a point are kept: zoomed out, a trail
                // costs what it covers on the screen, not how many samples
                // it holds, and a smooth arc costs a chord every few points
                // rather than a segment per sample.
                let mut pts = TrailSimplifier::new();
                let (mut lo, mut hi) = (Pos2::new(f32::INFINITY, f32::INFINITY), Pos2::new(f32::NEG_INFINITY, f32::NEG_INFINITY));
                for p in trail {
                    let q = proj.project(frame.map_or(*p, |f| f.to_world(*p))).0;
                    lo = lo.min(q);
                    hi = hi.max(q);
                    if pts.last().is_some_and(|last| last.distance_sq(q) < TRAIL_MIN_STEP * TRAIL_MIN_STEP) {
                        continue;
                    }
                    pts.push(q);
                }
                let pts = pts.finish();
                // A trail wholly off the screen, or smaller than a point, shows nothing.
                let bounds = Rect::from_min_max(lo, hi);
                if pts.len() < 2 || !bounds.intersects(rect) || bounds.size().max_elem() < 1.0 {
                    continue;
                }
                let c = c32(colour);
                painter.add(egui::Shape::line(pts, Stroke::new(1.0f32, Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 110))));
            }
        }

        // Lagrange points of the chosen pair, and the circle the secondary rides on.
        if self.show_lagrange {
            if let Some((p, s)) = self.lagrange_pair().map(|(p, s)| (p.clone(), s.clone())) {
                let normal = pair_normal(&p, &s);
                let pts = orbit::lagrange_points(p.position, p.mass(), s.position, s.mass(), normal);
                let m = p.mass() + s.mass();
                let bary = (p.position * p.mass() + s.position * s.mass()) / m;
                let x_hat = (s.position - p.position).normalized();
                let n_hat = normal.reject_from_unit(x_hat).try_normalized().unwrap_or(Vec3::Z);
                let y_hat = n_hat.cross(x_hat);
                let radius = (s.position - bary).norm();
                let circle: Vec<Vec3> = (0..=180)
                    .map(|k| {
                        let phi = 2.0 * std::f64::consts::PI * k as f64 / 180.0;
                        bary + (x_hat * phi.cos() + y_hat * phi.sin()) * radius
                    })
                    .collect();
                self.dotted(&painter, rect, &circle, Color32::from_rgba_unmultiplied(90, 200, 220, 70));
                for (k, q) in pts.iter().enumerate() {
                    let (pos, _) = self.view.project(*q, rect);
                    if !rect.expand(20.0).contains(pos) {
                        continue;
                    }
                    let d = 5.0;
                    let diamond =
                        vec![pos + Vec2::new(0.0, -d), pos + Vec2::new(d, 0.0), pos + Vec2::new(0.0, d), pos + Vec2::new(-d, 0.0)];
                    painter.add(egui::Shape::closed_line(diamond, Stroke::new(1.5f32, TEAL)));
                    painter.text(
                        pos + Vec2::new(d + 3.0, -d),
                        Align2::LEFT_BOTTOM,
                        format!("L{}", k + 1),
                        FontId::proportional(11.0),
                        TEAL,
                    );
                }
            }
        }

        // The selected body's osculating orbit about its reference body.
        if let (Some(id), Some(t)) = (self.selected, self.orbit_target) {
            if let (Some(b), Some(p)) = (self.sim.system.get(id), self.sim.system.get(t)) {
                if b.id() != p.id() {
                    let mu = self.sim.system.g * (p.mass() + b.mass());
                    let r_max = 20.0 * self.sim.system.extent().max(b.position.distance(p.position));
                    let pts: Vec<Vec3> = orbit::conic_points(mu, b.position - p.position, b.velocity - p.velocity, 240, r_max)
                        .into_iter()
                        .map(|q| p.position + q)
                        .collect();
                    let c = c32(b.colour());
                    self.dotted(&painter, rect, &pts, Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 80));
                }
            }
        }

        // Bodies. One is skipped when its disc, with the rings and label
        // about it, lies wholly off the canvas: zoomed in on a body's
        // surface, its centre can be far off the canvas while the disc
        // still covers it.
        let selected = self.selected;
        for (i, p, _, r) in &items {
            let b = &self.sim.system.bodies()[*i];
            if !rect.expand(r + 50.0).contains(*p) {
                continue;
            }
            let r = *r;
            let colour = c32(b.colour());
            painter.circle_filled(*p, r, colour);
            if b.kind == BodyKind::Star {
                painter.circle_stroke(*p, r + 3.0, Stroke::new(1.0f32, Color32::from_rgba_unmultiplied(255, 220, 120, 90)));
            }
            if b.kind == BodyKind::Projectile {
                painter.circle_stroke(*p, r + 4.0, Stroke::new(1.5f32, Color32::from_rgb(255, 90, 90)));
            }
            if selected == Some(b.id()) {
                painter.circle_stroke(*p, r + 6.0, Stroke::new(1.5f32, Color32::WHITE));
            }
            if self.show_labels || selected == Some(b.id()) {
                painter.text(
                    *p + Vec2::new(r + 5.0, 0.0),
                    Align2::LEFT_CENTER,
                    &b.name,
                    FontId::proportional(12.0),
                    Color32::from_gray(210),
                );
            }
        }

        // The launch point, its predicted path, and the aiming arrow.
        if let Some(spawn) = self.spawn {
            let (pos, _) = self.view.project(spawn, rect);
            painter.circle_stroke(pos, 6.0, Stroke::new(1.5f32, ORANGE));
            painter.line_segment([pos + Vec2::new(-10.0, 0.0), pos + Vec2::new(10.0, 0.0)], Stroke::new(1.0f32, ORANGE));
            painter.line_segment([pos + Vec2::new(0.0, -10.0), pos + Vec2::new(0.0, 10.0)], Stroke::new(1.0f32, ORANGE));
            if !self.sim.system.is_empty() && self.p_v_inf > 0.0 {
                let com = self.sim.system.center_of_mass();
                let mu = self.sim.system.g * (self.sim.system.total_mass() + self.p_mass * self.units.mass);
                let r = spawn - com;
                let v = self.aim_velocity();
                let r_max = (10.0 * self.sim.system.extent()).max(3.0 * r.norm());
                let path: Vec<Vec3> = orbit::conic_points(mu, r, v, 240, r_max).into_iter().map(|q| com + q).collect();
                self.dotted(&painter, rect, &path, Color32::from_rgba_unmultiplied(255, 160, 60, 150));
            }
            if let Some((start, end)) = self.aim {
                let tip = end;
                painter.line_segment([start, tip], Stroke::new(2.0f32, ORANGE));
                let dir = (tip - start).normalized();
                let side = Vec2::new(-dir.y, dir.x);
                painter.add(egui::Shape::convex_polygon(
                    vec![tip, tip - dir * 10.0 + side * 5.0, tip - dir * 10.0 - side * 5.0],
                    ORANGE,
                    Stroke::NONE,
                ));
                let v = self.aim_velocity().norm();
                let ratio = v / self.reference_speed(spawn).max(f64::MIN_POSITIVE);
                let verdict = if ratio < 1.0 { "bound" } else { "escapes" };
                painter.text(
                    tip + Vec2::new(12.0, -12.0),
                    Align2::LEFT_BOTTOM,
                    format!("{} = {ratio:.2} v_esc ({verdict})", self.fmt_speed(v)),
                    FontId::proportional(12.0),
                    ORANGE,
                );
            }
        }

        // Scale bar.
        let target_px = 120.0;
        let metres = target_px / self.view.scale;
        let unit_len = metres / self.units.length;
        let nice = 10f64.powf(unit_len.log10().floor());
        let nice = [1.0, 2.0, 5.0].iter().map(|m| m * nice).rfind(|v| *v <= unit_len).unwrap_or(nice);
        let px = (nice * self.units.length * self.view.scale) as f32;
        let p0 = Pos2::new(rect.left() + 16.0, rect.bottom() - 16.0);
        painter.line_segment([p0, p0 + Vec2::new(px, 0.0)], Stroke::new(2.0f32, Color32::GRAY));
        painter.text(
            p0 + Vec2::new(0.0, -6.0),
            Align2::LEFT_BOTTOM,
            format!("{} {}", sig(nice), self.unit_spec.length),
            FontId::proportional(11.0),
            Color32::GRAY,
        );
        if self.corotate && self.frame().is_some() {
            painter.text(
                Pos2::new(rect.left() + 16.0, rect.top() + 10.0),
                Align2::LEFT_TOP,
                "co-rotating frame",
                FontId::proportional(11.0),
                TEAL,
            );
        }
        // The hint, as much of it as the room to the right of the scale
        // bar takes (see CANVAS_HINT), measured rather than assumed.
        let hints = if aiming { [AIM_HINT, AIM_HINT_SHORT] } else { [CANVAS_HINT, CANVAS_HINT_SHORT] };
        let room = rect.right() - 10.0 - (p0.x + px + HINT_GAP);
        let (font, grey) = (FontId::proportional(11.0), Color32::from_gray(90));
        if let Some(galley) =
            hints.into_iter().map(|h| painter.layout_no_wrap(h.to_owned(), font.clone(), grey)).find(|g| g.size().x <= room)
        {
            painter.galley(Pos2::new(rect.right() - 10.0, rect.bottom() - 10.0) - galley.size(), galley, grey);
        }
        if self.sim.system.is_empty() {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "Add bodies on the left or load a preset above",
                FontId::proportional(16.0),
                Color32::GRAY,
            );
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        #[cfg(target_arch = "wasm32")]
        self.poll_fullscreen();
        // A pair that has lost a member (merger, deletion) falls back to the two heaviest bodies.
        if self.lagrange_pair().is_none() && self.sim.system.len() >= 2 {
            self.default_lagrange_pair(None);
        }

        let (space, fit, delete, f11, escape) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::Space),
                i.key_pressed(egui::Key::F),
                i.key_pressed(egui::Key::Delete),
                i.key_pressed(egui::Key::F11),
                i.key_pressed(egui::Key::Escape),
            )
        });
        let typing = ctx.wants_keyboard_input();
        if space && !typing {
            self.set_running(!self.running);
        }
        if fit && !typing {
            self.fit_view();
        }
        if delete && !typing {
            if let Some(id) = self.selected {
                self.delete_body(id);
            }
        }
        if f11 {
            let on = !self.is_fullscreen(ctx);
            self.set_fullscreen(ctx, on);
        }
        if escape && !typing {
            if self.aim.is_some() {
                self.aim = None;
            } else if self.spawn.is_some() {
                self.spawn = None;
            } else if self.is_fullscreen(ctx) {
                self.set_fullscreen(ctx, false);
            }
        }
        if self.running {
            let dt = ctx.input(|i| i.stable_dt) as f64;
            self.advance_frame(dt);
            ctx.request_repaint();
        }

        egui::TopBottomPanel::top("top").show(ctx, |ui| self.top_panel(ui));
        egui::TopBottomPanel::bottom("bottom").show(ctx, |ui| self.bottom_panel(ui));
        // Panels take a share of the window so the orbit view stays visible on
        // small screens; on a narrow one the projectile panel starts hidden.
        let width = ctx.screen_rect().width();
        if !self.layout_initialised && width > 0.0 {
            self.layout_initialised = true;
            if width < 1000.0 {
                self.show_projectile = false;
            }
            if width < 640.0 {
                self.show_bodies = false;
            }
        }
        let panel_width = (width * 0.27).clamp(220.0, 360.0);
        // The panels scroll both ways: text still wraps at the panel's width,
        // and a row that cannot shrink to a phone's panel is scrolled to
        // instead of being cut off.
        if self.show_bodies {
            egui::SidePanel::left("bodies").resizable(true).default_width(panel_width).max_width(width * 0.45).show(ctx, |ui| {
                egui::ScrollArea::both().auto_shrink(false).show(ui, |ui| self.bodies_panel(ui));
            });
        }
        if self.show_projectile {
            egui::SidePanel::right("projectile").resizable(true).default_width(panel_width).max_width(width * 0.45).show(ctx, |ui| {
                egui::ScrollArea::both().auto_shrink(false).show(ui, |ui| self.projectile_panel(ui));
            });
        }
        egui::CentralPanel::default().show(ctx, |ui| self.canvas(ui));
    }
}

#[cfg(target_arch = "wasm32")]
mod web {
    use super::App;
    use eframe::egui;
    use std::cell::{Cell, RefCell};
    use wasm_bindgen::prelude::*;
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::js_sys::Promise;

    /// Class put on the host element while the simulator fills the page.
    const FILL_CLASS: &str = "nbody-fill";
    /// Class put on the host element while the simulator is in it.
    const HOST_CLASS: &str = "nbody-host";

    /// The simulator that is running: its eframe runner (the only handle
    /// that can take its listeners, animation-frame loop and WebGL context
    /// down again), its canvas and the element that holds it.
    struct Running {
        runner: eframe::WebRunner,
        canvas: web_sys::HtmlCanvasElement,
        container: web_sys::HtmlElement,
    }

    thread_local! {
        /// One simulator per page: `start` tears down the one before it, `stop` tears it down on request.
        static RUNNING: RefCell<Option<Running>> = const { RefCell::new(None) };
        /// Counts the calls of `start` and `stop`, as they are made. The
        /// work of a `start` runs later, on a microtask and then across
        /// eframe's start-up, and a start whose number is no longer the
        /// latest by then has been overtaken by a later call and gives way.
        static CALLS: Cell<u64> = const { Cell::new(0) };
    }

    /// Number a call of `start` or `stop`.
    fn next_call() -> u64 {
        CALLS.with(|c| {
            c.set(c.get() + 1);
            c.get()
        })
    }

    fn is_latest(call: u64) -> bool {
        CALLS.with(|c| c.get() == call)
    }

    /// Take the canvas out of the container and the container's classes with it.
    fn detach(canvas: &web_sys::HtmlCanvasElement, container: &web_sys::HtmlElement) {
        canvas.remove();
        let _ = container.class_list().remove_1(HOST_CLASS);
        let _ = container.class_list().remove_1(FILL_CLASS);
    }

    /// Take down the simulator that is running, if there is one.
    fn teardown() {
        if let Some(running) = RUNNING.with(|r| r.borrow_mut().take()) {
            running.runner.destroy();
            detach(&running.canvas, &running.container);
        }
    }

    fn document() -> Option<web_sys::Document> {
        web_sys::window()?.document()
    }

    impl App {
        pub(crate) fn with_host(mut self, host: web_sys::HtmlElement) -> App {
            self.host = Some(host);
            self
        }

        fn real_fullscreen() -> bool {
            document().and_then(|d| d.fullscreen_element()).is_some()
        }

        pub(crate) fn host_fullscreen(&self) -> bool {
            Self::real_fullscreen() || self.host.as_ref().map(|h| h.class_list().contains(FILL_CLASS)).unwrap_or(false)
        }

        /// Fill the screen: pin the host over the page (which works in every
        /// browser, iPhone Safari included) and, where the browser allows it,
        /// take real full screen on top.
        pub(crate) fn set_host_fullscreen(&mut self, on: bool) {
            let Some(host) = self.host.clone() else { return };
            if on {
                let _ = host.class_list().add_1(FILL_CLASS);
                if document().map(|d| d.fullscreen_enabled()).unwrap_or(false) {
                    let _ = host.request_fullscreen();
                }
            } else {
                if let Some(doc) = document() {
                    if doc.fullscreen_element().is_some() {
                        doc.exit_fullscreen();
                    }
                }
                let _ = host.class_list().remove_1(FILL_CLASS);
            }
        }

        /// The browser leaves real full screen on its own (Escape, or the user
        /// switching apps); then drop the page-filling fallback too.
        pub(crate) fn poll_fullscreen(&mut self) {
            let real = Self::real_fullscreen();
            if self.was_fullscreen && !real {
                if let Some(h) = &self.host {
                    let _ = h.class_list().remove_1(FILL_CLASS);
                }
            }
            self.was_fullscreen = real;
        }
    }

    /// Start the simulator inside `container`: a `<canvas class="nbody-canvas">`
    /// is created there and the app is drawn into it with WebGL2. The container
    /// gets the class `nbody-host`, and `nbody-host nbody-fill` while the
    /// simulator fills the page. The returned promise resolves once the app is
    /// running and rejects (with a JS value) if the browser lacks WebGL2, in
    /// which case the container is left as it was found, so the page's own
    /// fallback text can take its place. A simulator already running on the
    /// page (from an earlier `start`) is stopped first.
    ///
    /// The work is done after the call returns, so a `stop()` or another
    /// `start` made before the promise settles (a page left as soon as it
    /// was entered, React's mount, unmount and mount again in development)
    /// cancels this one: its promise resolves, nothing of it is left in the
    /// container, and the later call has its way.
    #[wasm_bindgen]
    pub fn start(container: web_sys::HtmlElement) -> Promise {
        console_error_panic_hook::set_once();
        // Numbered now, while the call is made: the body below waits for a
        // microtask, and a `stop()` right after this call must still count.
        let call = next_call();
        wasm_bindgen_futures::future_to_promise(async move { start_in(container, call).await.map(|()| JsValue::UNDEFINED) })
    }

    async fn start_in(container: web_sys::HtmlElement, call: u64) -> Result<(), JsValue> {
        if !is_latest(call) {
            return Ok(()); // stopped, or started again, before this one began
        }
        teardown();
        let document = web_sys::window().ok_or("no window")?.document().ok_or("no document")?;
        let canvas: web_sys::HtmlCanvasElement = document.create_element("canvas")?.dyn_into()?;
        canvas.set_class_name("nbody-canvas");
        canvas.set_attribute("aria-label", "N-body simulation: orbit view and controls")?;
        container.append_child(&canvas)?;
        let host = container.clone();
        let runner = eframe::WebRunner::new();
        let started = runner
            .start(
                canvas.clone(),
                eframe::WebOptions::default(),
                Box::new(move |cc| {
                    // The page is dark whatever the system theme says.
                    cc.egui_ctx.set_theme(egui::ThemePreference::Dark);
                    Ok(Box::new(App::new().with_host(host)))
                }),
            )
            .await;
        if started.is_err() || !is_latest(call) {
            // No WebGL2 (or no context), or a later call came while eframe
            // started: drop the listeners eframe had already installed and
            // the canvas, and leave the container's classes to whoever has
            // it now. A failure is the caller's to hear of.
            runner.destroy();
            canvas.remove();
            return started;
        }
        container.class_list().add_1(HOST_CLASS)?;
        RUNNING.with(|r| *r.borrow_mut() = Some(Running { runner, canvas, container }));
        // eframe adds an off-screen <input> that relays keyboard input to the
        // canvas; give it a name so accessibility checks do not flag it.
        if let Ok(Some(agent)) = document.query_selector("body > input[autocapitalize=\"off\"]:not([aria-label])") {
            agent.set_attribute("aria-label", "Keyboard input for the N-body simulation")?;
        }
        Ok(())
    }

    /// Stop the simulator `start` started, if one is running: its event
    /// listeners, animation-frame loop, keyboard relay and WebGL context are
    /// released and its canvas leaves the container. A `start` whose promise
    /// has not settled yet is cancelled. Does nothing otherwise.
    #[wasm_bindgen]
    pub fn stop() {
        next_call();
        teardown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Editing dt or η in the top bar rebuilds the adaptive policy; it must
    /// keep the scenario's floor on the step instead of resetting it to zero.
    #[test]
    fn timestep_edits_keep_the_scenario_dt_min() {
        let mut app = App::new();
        app.load_scenario(presets::preset("pythagorean").expect("preset"), "Pythagorean".into());
        let TimestepPolicy::Adaptive { dt_min, .. } = app.sim.config().timestep else { panic!("pythagorean is adaptive") };
        assert!(dt_min > 0.0);
        app.eta *= 0.5;
        app.apply_timestep();
        let TimestepPolicy::Adaptive { dt_min: after, dt_max, .. } = app.sim.config().timestep else { panic!("still adaptive") };
        assert_eq!(after, dt_min);
        assert_eq!(dt_max, app.fixed_dt * app.units.time);
        // A cap below the floor lowers the floor with it, keeping the policy valid.
        app.fixed_dt = 1e-3 * dt_min / app.units.time;
        app.apply_timestep();
        assert!(app.sim.config().timestep.validate().is_ok());
    }

    /// Showing the editor of a selected body must not mark the system as
    /// modified (that would discard the integrator's force cache every frame).
    #[test]
    fn body_editor_leaves_an_unedited_system_alone() {
        let mut app = App::new();
        app.selected = app.sim.system.find("Earth").map(|b| b.id());
        assert!(app.selected.is_some());
        let ctx = egui::Context::default();
        for _ in 0..3 {
            let before = app.sim.system.generation();
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.bodies_panel(ui));
            });
            assert_eq!(app.sim.system.generation(), before);
        }
    }

    /// The cached diagnostics must follow the clock even when nothing else
    /// moves: an emptied system still advances its time each frame without
    /// taking a step or changing generation, and the bottom panel shows the
    /// time the diagnostics carry.
    #[test]
    fn cached_diagnostics_follow_the_clock_of_an_empty_system() {
        let mut app = App::new();
        let frame = 1.0 / 60.0;
        app.advance_frame(frame);
        app.sim.system.clear();
        app.sim.reset_baseline();
        for _ in 0..3 {
            app.advance_frame(frame);
            let d = app.diagnostics();
            assert_eq!(d.bodies, 0);
            assert_eq!(d.time, app.sim.system.time);
        }
        assert!(app.sim.system.time > 0.0);
    }

    /// "Clear all" must forget every id that pointed into the old system,
    /// so that "Add body" works again on the empty canvas: with no orbit
    /// target the new body goes to the explicit position and velocity.
    #[test]
    fn clear_all_forgets_the_old_bodies_and_add_body_works_again() {
        let mut app = App::new();
        assert!(app.new_around.is_some() && app.orbit_target.is_some());
        app.spawn = Some(Vec3::X);
        app.clear_all();
        assert_eq!(app.sim.system.len(), 0);
        assert!(app.new_around.is_none() && app.orbit_target.is_none() && app.spawn.is_none());
        app.new_pos = [1.0, 2.0, 3.0];
        app.new_vel = [0.0, 0.5, 0.0];
        let id = app.build_new_body().expect("a body at an explicit position");
        let b = app.sim.system.get(id).expect("added");
        assert_eq!(b.position, Vec3::new(1.0, 2.0, 3.0) * app.units.length);
        assert_eq!(b.velocity, Vec3::new(0.0, 0.5, 0.0) * app.units.velocity());
    }

    /// A body combo whose choice names a deleted body drops the choice
    /// rather than showing "(none)" over a stale id; a live choice is kept.
    #[test]
    fn body_combo_drops_a_stale_id() {
        let mut app = App::new();
        let earth = app.sim.system.find("Earth").map(|b| b.id()).expect("Earth");
        let sun = app.sim.system.find("Sun").map(|b| b.id()).expect("Sun");
        app.sim.system.remove(earth);
        let ctx = egui::Context::default();
        let (mut around, mut target) = (Some(earth), Some(sun));
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                app.body_combo(ui, "newaround", &mut around, None, true);
                app.body_combo(ui, "orbit_target", &mut target, None, true);
            });
        });
        assert_eq!(around, None);
        assert_eq!(target, Some(sun));
    }

    /// Fixed-step runs in the GUI take whole steps only: the fraction of a
    /// step a frame overshoots comes off the next frame's budget instead of
    /// each frame ending on a cut-down step, so a GUI run is the CLI's run
    /// with the same dt. A frame that hits the step cap drops its backlog.
    #[test]
    fn frames_take_whole_steps_and_carry_the_remainder() {
        let mut app = App::new();
        let TimestepPolicy::Fixed { dt } = app.sim.config().timestep else { panic!("the solar system has a fixed step") };
        let frame = 1.0 / 60.0;
        let budget = app.time_scale * app.units.time * frame;
        // About 13.3 steps per frame: the budget is not a whole number of steps.
        assert!((budget / dt).fract() > 0.1);
        let t0 = app.sim.system.time;
        for _ in 0..60 {
            app.advance_frame(frame);
            assert_eq!(app.sim.last_dt, dt);
            assert!(app.sim.system.time >= app.sim_target && app.sim.system.time < app.sim_target + dt);
        }
        let elapsed = app.sim.system.time - t0;
        assert!((elapsed - app.sim.steps as f64 * dt).abs() < 1e-9 * elapsed);
        assert!((elapsed - 60.0 * budget).abs() < dt);
        // Stepping by hand restarts the target from the clock, and so does running again.
        app.step_once();
        assert_eq!(app.sim_target, app.sim.system.time);
        app.sim.step();
        app.set_running(true);
        assert_eq!(app.sim_target, app.sim.system.time);
        // Capped frames must not build a backlog for later frames to chase.
        app.max_steps_per_frame = 1;
        for _ in 0..5 {
            app.advance_frame(frame);
            assert!(app.lagging);
            assert!(app.sim_target <= app.sim.system.time + budget);
        }
    }

    /// The energy sparkline is a history of the run, not of the clock on
    /// the wall. At a speed that buys a tenth of a step per frame, a step
    /// comes every ten frames; a frame that takes none adds no sample,
    /// where it added one a frame and scrolled the real history out of
    /// the 600 kept within ten seconds. Frames that step still add one each.
    #[test]
    fn frames_without_a_step_add_no_energy_sample() {
        let mut app = App::new();
        let TimestepPolicy::Fixed { dt } = app.sim.config().timestep else { panic!("the solar system has a fixed step") };
        let frame = 1.0 / 60.0;
        app.time_scale = 0.1 * dt / app.units.time / frame;
        let samples = app.energy_history.len();
        let (mut stepped, mut idle) = (0, 0);
        for _ in 0..30 {
            let before = app.sim.steps;
            app.advance_frame(frame);
            if app.sim.steps > before {
                stepped += 1;
            } else {
                idle += 1;
            }
        }
        assert_eq!((stepped, idle), (3, 27));
        assert_eq!(app.energy_history.len(), samples + stepped);
        app.time_scale = 10.0 * dt / app.units.time / frame;
        app.advance_frame(frame);
        assert_eq!(app.energy_history.len(), samples + stepped + 1);
    }

    /// The Step button declines a step nothing bounds (an adaptive policy
    /// without dt_max on a lone body), as the shell does: it booked a trail
    /// point and an energy sample for a step that was not taken, and said
    /// nothing; now nothing is booked and the error says why.
    #[test]
    fn step_button_declines_an_unbounded_step_and_says_why() {
        let mut app = App::new();
        app.clear_all();
        app.sim.set_timestep(TimestepPolicy::Adaptive { eta: 0.01, dt_min: 0.0, dt_max: f64::INFINITY });
        app.sim.system.add(Body::uniform("Drifter", Material::Rock, 1e20, Vec3::ZERO, Vec3::X).expect("body"));
        app.sim.reset_baseline();
        app.trails.clear();
        let (samples, lines) = (app.energy_history.len(), app.log.len());
        app.step_once();
        assert_eq!((app.sim.steps, app.sim.system.time), (0, 0.0));
        assert_eq!((app.energy_history.len(), app.log.len()), (samples, lines));
        assert!(app.trails.values().all(|t| t.is_empty()), "{:?}", app.trails);
        assert!(app.error.as_deref().is_some_and(|e| e.contains("nothing bounds the adaptive step")), "{:?}", app.error);
        // A bounded step is taken and booked as before.
        app.error = None;
        app.sim.set_timestep(TimestepPolicy::Adaptive { eta: 0.01, dt_min: 0.0, dt_max: 3600.0 });
        app.step_once();
        assert!(app.error.is_none());
        assert_eq!((app.sim.steps, app.sim.system.time, app.energy_history.len()), (1, 3600.0, samples + 1));
        assert_eq!(app.trails.values().map(|t| t.len()).sum::<usize>(), 1);
    }

    /// An adaptive policy without dt_max (a scenario file's default) has
    /// nothing to bound its step on a lone body. A frame took that infinite
    /// step, sending the clock to infinity and the body to NaN; it covers
    /// its budget in one step of free flight now.
    #[test]
    fn frames_with_an_unbounded_adaptive_step_stay_finite() {
        let mut app = App::new();
        app.clear_all();
        app.sim.set_timestep(TimestepPolicy::Adaptive { eta: 0.01, dt_min: 0.0, dt_max: f64::INFINITY });
        let v = Vec3::new(0.0, 1.0, 0.0) * app.units.velocity();
        app.sim.system.add(Body::uniform("Drifter", Material::Rock, 1e20, Vec3::ZERO, v).expect("body"));
        app.sim.reset_baseline();
        let frame = 1.0 / 60.0;
        let budget = app.time_scale * app.units.time * frame;
        for k in 1..=3 {
            app.advance_frame(frame);
            let (t, p) = (app.sim.system.time, app.sim.system.bodies()[0].position);
            assert!(t.is_finite() && p.is_finite(), "frame {k}: {p} at t = {t}");
            assert!((t / (k as f64 * budget) - 1.0).abs() < 1e-12, "frame {k}: t = {t}");
            assert!((p - v * t).norm() < 1e-12 * (v * t).norm(), "frame {k}: {p}");
        }
    }

    /// The co-rotating view must turn by the angle of the positions it
    /// draws: the yaw is taken in the canvas, after the frame's steps.
    #[test]
    fn corotating_view_turns_with_the_positions_it_draws() {
        let mut app = App::new();
        app.load_scenario(presets::preset("lagrange-points").expect("preset"), "Lagrange points".into());
        app.corotate = true;
        let (p, s) = app.lagrange_pair().map(|(p, s)| (p.id(), s.id())).expect("a pair");
        let ctx = egui::Context::default();
        for _ in 0..5 {
            app.advance_frame(1.0 / 60.0);
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.canvas(ui));
            });
            let expected = -Frame::new(app.sim.system.get(p).unwrap(), app.sim.system.get(s).unwrap()).theta;
            assert_eq!(app.view.frame_yaw, expected);
        }
        assert_ne!(app.view.frame_yaw, 0.0);
    }

    /// Trails share a budget of points: a planetary system keeps 2500 per
    /// body, a 200-body cluster 750, and however many bodies there are, no
    /// more than the budget is stored or handed to the painter.
    #[test]
    fn trails_share_a_budget_of_points() {
        let mut app = App::new();
        assert_eq!(app.trail_len(), TRAIL_LEN_MAX);
        app.load_scenario(presets::preset("plummer").expect("preset"), "Plummer".into());
        assert_eq!(app.sim.system.len(), 200);
        assert_eq!(app.trail_len(), 750);
        let frame = 1.0 / 60.0;
        for _ in 0..300 {
            app.advance_frame(frame);
        }
        // Fill every trail to its cap: a sample costs a point however still the body is.
        let cap = app.trail_len();
        while app.trails.values().any(|t| t.len() < cap) {
            app.push_trails();
        }
        assert!(app.trails.values().all(|t| t.len() == cap));
        let stored: usize = app.trails.values().map(|t| t.len()).sum();
        assert_eq!(stored, cap * app.sim.system.len());
        assert!(stored <= TRAIL_POINT_BUDGET);
        let ctx = egui::Context::default();
        let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0))), ..Default::default() };
        let out = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| app.canvas(ui));
        });
        let drawn: usize = out.shapes.iter().map(|s| if let egui::Shape::Path(p) = &s.shape { p.points.len() } else { 0 }).sum();
        assert!(drawn > 0 && drawn <= stored, "{drawn} points drawn of {stored} stored");
        // Fitted to the canvas, the cluster's arcs need a chord every few
        // samples: the painter gets a small fraction of the points stored
        // (some 1,200 of 150,000 here) rather than a segment per sample.
        assert!(drawn * 20 < stored, "{drawn} points drawn of {stored} stored");
    }

    /// Every point a simplified trail drops lies within the tolerance of
    /// the polyline kept: the least distance from each point to any kept
    /// segment, by brute force, and the greatest of those.
    fn deviation(points: &[Pos2], kept: &[Pos2]) -> f32 {
        let to_segment = |p: Pos2, a: Pos2, b: Pos2| {
            let (ab, ap) = (b - a, p - a);
            let t = if ab.length_sq() > 0.0 { (ap.dot(ab) / ab.length_sq()).clamp(0.0, 1.0) } else { 0.0 };
            (p - (a + ab * t)).length()
        };
        points.iter().map(|p| kept.windows(2).map(|w| to_segment(*p, w[0], w[1])).fold(f32::INFINITY, f32::min)).fold(0.0, f32::max)
    }

    fn simplified(points: &[Pos2]) -> Vec<Pos2> {
        let mut s = TrailSimplifier::new();
        for p in points {
            s.push(*p);
        }
        s.finish()
    }

    /// A trail is drawn through the few points that shape it, every sample
    /// within the tolerance of what is drawn: most of a circular orbit of
    /// 600 samples in some sixty chords, a straight run as one segment, a
    /// corner as a corner, a Lissajous figure and a random walk to the
    /// tolerance, and an excursion out and back along one line kept to its
    /// far end, where the nearer return points could pass for lying on the
    /// segment's line while overhanging its end. A zig-zag wider than the
    /// tolerance keeps every point, and the first and last points are
    /// always kept.
    #[test]
    fn trail_simplifier_keeps_the_shape_within_tolerance() {
        let tol = TRAIL_TOLERANCE + 1e-3;
        let circle: Vec<Pos2> = (0..600)
            .map(|k| {
                let a = k as f32 / 600.0 * std::f32::consts::TAU * 0.9;
                Pos2::new(600.0 + 300.0 * a.cos(), 400.0 + 300.0 * a.sin())
            })
            .collect();
        let kept = simplified(&circle);
        assert!(kept.len() > 40 && kept.len() < 100, "{} of {} kept", kept.len(), circle.len());
        assert!(deviation(&circle, &kept) <= tol, "{}", deviation(&circle, &kept));
        assert_eq!((kept[0], *kept.last().unwrap()), (circle[0], *circle.last().unwrap()));
        let line: Vec<Pos2> = (0..100).map(|k| Pos2::new(10.0 + 3.0 * k as f32, 20.0 + 1.5 * k as f32)).collect();
        assert_eq!(simplified(&line), [line[0], line[99]]);
        let mut corner = line.clone();
        corner.extend((1..50).map(|k| Pos2::new(line[99].x - 2.0 * k as f32, line[99].y + 2.0 * k as f32)));
        assert_eq!(simplified(&corner), [corner[0], line[99], *corner.last().unwrap()]);
        let lissajous: Vec<Pos2> = (0..3000)
            .map(|k| {
                let t = k as f32 / 3000.0 * std::f32::consts::TAU;
                Pos2::new(600.0 + 500.0 * (3.0 * t).sin(), 400.0 + 350.0 * (4.0 * t + 0.5).sin())
            })
            .collect();
        let kept = simplified(&lissajous);
        assert!(kept.len() < lissajous.len() / 5, "{} of {} kept", kept.len(), lissajous.len());
        assert!(deviation(&lissajous, &kept) <= tol, "{}", deviation(&lissajous, &kept));
        let mut seed = 7u64;
        let mut walk = vec![Pos2::new(500.0, 500.0)];
        for _ in 0..2000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let a = (seed >> 11) as f32 / (1u64 << 53) as f32 * std::f32::consts::TAU;
            let last = *walk.last().unwrap();
            walk.push(last + Vec2::new(a.cos(), a.sin()) * 0.7);
        }
        let kept = simplified(&walk);
        assert!(kept.len() < walk.len(), "{} of {} kept", kept.len(), walk.len());
        assert!(deviation(&walk, &kept) <= tol, "{}", deviation(&walk, &kept));
        // Out to x = 100 and back to x = 5 along the axis.
        let excursion: Vec<Pos2> = (0..=100).chain((5..100).rev()).map(|x| Pos2::new(x as f32, 0.0)).collect();
        let kept = simplified(&excursion);
        assert_eq!(kept, [Pos2::new(0.0, 0.0), Pos2::new(100.0, 0.0), Pos2::new(5.0, 0.0)]);
        let zigzag: Vec<Pos2> = (0..50).map(|k| Pos2::new(2.0 * k as f32, if k % 2 == 0 { 0.0 } else { 1.0 })).collect();
        assert_eq!(simplified(&zigzag), zigzag);
        assert_eq!(simplified(&[Pos2::new(1.0, 1.0)]), [Pos2::new(1.0, 1.0)]);
        assert_eq!(simplified(&[]), []);
    }

    /// Trails hidden while the simulation runs and then shown again must not
    /// join each body's old trail to where it is now with a straight chord.
    #[test]
    fn trails_shown_again_start_afresh() {
        let mut app = App::new();
        let frame = 1.0 / 60.0;
        for _ in 0..30 {
            app.advance_frame(frame);
        }
        assert!(app.trails.values().any(|t| t.len() > 1));
        app.show_trails = false;
        for _ in 0..30 {
            app.advance_frame(frame);
        }
        app.show_trails = true;
        let shown_at: HashMap<BodyId, Vec3> = app.sim.system.bodies().iter().map(|b| (b.id(), b.position)).collect();
        app.advance_frame(frame);
        assert!(app.trails.values().any(|t| !t.is_empty()));
        // Every trail point lies on the stretch travelled since the trails came back.
        for b in app.sim.system.bodies() {
            let start = shown_at[&b.id()];
            let travelled = b.position.distance(start);
            for p in app.trails.get(&b.id()).into_iter().flatten() {
                let au = nbody_core::units::AU;
                assert!(p.distance(start) <= 1.01 * travelled + 1.0, "{}: trail point {} au from the path", b.name, p.distance(start) / au);
            }
        }
    }

    /// A name typed for a body is kept when the selection moves on to
    /// another body before Enter: the old editor is not drawn that frame,
    /// so nothing else would ever commit it. Moving on without typing, or
    /// with a blank name, changes nothing.
    #[test]
    fn typed_name_is_kept_when_the_selection_moves_on() {
        let mut app = App::new();
        let earth = app.sim.system.find("Earth").map(|b| b.id()).expect("Earth");
        let mars = app.sim.system.find("Mars").map(|b| b.id()).expect("Mars");
        let ctx = egui::Context::default();
        let show = |app: &mut App| {
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.bodies_panel(ui));
            });
        };
        app.selected = Some(earth);
        show(&mut app);
        assert_eq!(app.edit_loaded_for, Some(earth));
        app.edit_name = "  Terra ".into();
        app.selected = Some(mars);
        show(&mut app);
        assert_eq!(app.sim.system.get(earth).unwrap().name, "Terra");
        assert_eq!(app.edit_name, "Mars");
        let generation = app.sim.system.generation();
        app.selected = Some(earth);
        show(&mut app);
        assert_eq!(app.sim.system.generation(), generation);
        assert_eq!(app.edit_name, "Terra");
        app.edit_name = "   ".into();
        app.selected = Some(mars);
        show(&mut app);
        assert_eq!(app.sim.system.get(earth).unwrap().name, "Terra");
        assert_eq!(app.sim.system.generation(), generation);
    }

    /// A saved scenario with two bodies of one name will not load again.
    /// "Add body" pressed twice made two "New planet"s, and the name field
    /// let Mars be renamed "earth"; the second body is numbered now, the
    /// save reloads, and a rename onto a name in use (in any case) is
    /// refused with an error while a body's own name may change case.
    #[test]
    fn bodies_keep_names_of_their_own() {
        let mut app = App::new();
        let first = app.build_new_body().expect("added");
        let second = app.build_new_body().expect("added");
        let name = |app: &App, id| app.sim.system.get(id).map(|b: &Body| b.name.clone()).expect("present");
        assert_eq!((name(&app, first), name(&app, second)), ("New planet".to_string(), "New planet 2".to_string()));
        let snap = Scenario::snapshot(&app.sim.system, app.sim.config(), &app.unit_spec, "snap", &app.scenario).expect("snapshot");
        let again = Scenario::from_toml(&snap.to_toml().expect("toml")).expect("parses").build().expect("reloads");
        assert_eq!(again.system.len(), app.sim.system.len());

        let mars = app.sim.system.find("Mars").map(|b| b.id()).expect("Mars");
        let ctx = egui::Context::default();
        app.selected = Some(mars);
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| app.bodies_panel(ui));
        });
        assert_eq!(app.edit_loaded_for, Some(mars));
        let generation = app.sim.system.generation();
        app.edit_name = "earth".into();
        assert!(!app.commit_rename());
        assert_eq!(name(&app, mars), "Mars");
        assert_eq!(app.edit_name, "Mars", "the field goes back to the body's name");
        assert!(app.error.as_deref().is_some_and(|e| e.contains("'earth' already exists")), "{:?}", app.error);
        assert_eq!(app.sim.system.generation(), generation, "a refused rename edits nothing");
        app.edit_name = "MARS".into();
        assert!(app.commit_rename());
        assert_eq!(name(&app, mars), "MARS");
    }

    /// "Add body" builds its body as a scenario table and the shell's `add`
    /// build theirs: given a radius and no core, a uniform body of exactly
    /// that mass and radius whose material keeps its name, restitution and
    /// colour (the panel's own copy of the rule made it a grey custom
    /// material, so an icy body was drawn grey); with a core, the two-layer
    /// fit; with no radius, a uniform sphere of the material, the core box
    /// ("core (with radius)") notwithstanding: a table refuses a core with
    /// no radius to fit it to, so the panel leaves the core out.
    #[test]
    fn added_bodies_are_built_like_scenario_bodies() {
        let mut app = App::new();
        let u = app.units;
        let table = |radius: Option<f64>, core: Option<Material>| {
            scenario::build_structure("x", Some(3e-6 * u.mass), radius.map(|r| r * u.length), Some(Material::Ice), core, Vec::new())
                .expect("structure")
        };
        app.new_material = Material::Ice;
        app.new_mass = 3e-6;
        for (radius, core) in [(1e-4, None), (4.3e-5, Some(Material::Iron)), (0.0, Some(Material::Iron))] {
            app.new_radius = radius;
            app.new_core = core.clone();
            let id = app.build_new_body().expect("added");
            let b = app.sim.system.get(id).expect("present");
            let given = (radius > 0.0).then_some(radius);
            let expected = table(given, given.and(core));
            assert_eq!(b.structure().layers(), expected.layers(), "radius {radius}");
            assert_eq!(b.colour(), Material::Ice.colour(), "radius {radius}: drawn in the material's colour");
            assert_eq!(b.structure().surface_material().name(), "ice");
            assert!((b.mass() / (3e-6 * u.mass) - 1.0).abs() < 1e-12);
        }
        assert_eq!(app.sim.system.find("New planet 2").map(|b| b.structure().layers().len()), Some(2), "the cored fit");
    }

    /// Choosing the pair's secondary as its primary swaps the two, rather
    /// than leaving a pair of one body for the next frame to replace with
    /// the two heaviest.
    #[test]
    fn choosing_the_secondary_as_primary_swaps_the_pair() {
        let mut app = App::new();
        let (p, s) = app.lagrange_pair().map(|(p, s)| (p.id(), s.id())).expect("a pair");
        app.set_lagrange_primary(Some(s));
        assert_eq!((app.lagrange_primary, app.lagrange_secondary), (Some(s), Some(p)));
        assert!(app.lagrange_pair().is_some());
        let other = app.sim.system.bodies().iter().map(|b| b.id()).find(|&id| id != p && id != s).expect("a third body");
        app.set_lagrange_primary(Some(other));
        assert_eq!((app.lagrange_primary, app.lagrange_secondary), (Some(other), Some(p)));
    }

    /// The Step button keeps the same books as a running frame: a merger it
    /// steps into is logged, and the energy history gains a sample a step.
    #[test]
    fn step_button_logs_collisions_and_records_energy() {
        let mut app = App::new();
        app.clear_all();
        app.sim.set_collisions(CollisionMode::Merge);
        let rock = SphericalStructure::uniform_with_radius(Material::Rock, 1.0e6).expect("structure");
        // Two rocks whose surfaces are 2000 km apart, closing at 200 km/s: in contact within the first step.
        app.sim.system.add(Body::new("Castor", rock.clone(), Vec3::new(-2.0e6, 0.0, 0.0), Vec3::new(1.0e5, 0.0, 0.0)));
        app.sim.system.add(Body::new("Pollux", rock, Vec3::new(2.0e6, 0.0, 0.0), Vec3::new(-1.0e5, 0.0, 0.0)));
        app.sim.reset_baseline();
        let (lines, samples) = (app.log.len(), app.energy_history.len());
        let mut steps = 0;
        while app.sim.collisions.is_empty() && steps < 5 {
            app.step_once();
            steps += 1;
        }
        assert_eq!(app.sim.collisions.len(), 1, "{:?}", app.sim.collisions);
        assert_eq!(app.log.len(), lines + 1);
        let last = app.log.back().expect("a log line");
        assert!(last.contains("Castor") && last.contains("Pollux") && last.contains("merged"), "{last}");
        // Its speeds in the scenario's units, as the rest of the display.
        assert!(last.contains("au/year") && !last.contains("km/s"), "{last}");
        assert_eq!(app.energy_history.len(), samples + steps);
    }

    /// The sweep's "give up after" starts at a value its cells can reach a
    /// verdict within: the scenario's own `max_time` where it has one, else
    /// 100 time units or three flight times to periapsis of the slowest,
    /// widest approach of the default grid, whichever is longer. At the
    /// Solar System, whose default start lies 300 au out, a sweep of a
    /// hundred years a cell was all question marks, the projectile of
    /// every cell still on its way in when its time ran out.
    #[test]
    fn the_sweeps_give_up_time_covers_the_default_grids_slowest_approach() {
        use nbody_core::units::{AU, YEAR};
        let mut app = App::new();
        assert_eq!(app.units.time, YEAR);
        let (v, b) = (app.sweep_v[0] * app.units.velocity(), app.sweep_b[1] * app.units.length);
        assert!(v < 0.6 * AU / YEAR && b > 50.0 * AU, "the slowest, widest cell: v∞ = {v}, b = {b}");
        let template = app.projectile_spec().expect("the panel's launch");
        let slowest = ProjectileSpec { v_infinity: v, impact_parameter: b, ..template.clone() };
        let expected = projectile::default_max_time(&app.sim.system, &slowest, 100.0 * YEAR);
        assert!(expected > 500.0 * YEAR, "{} yr", expected / YEAR);
        assert!((app.p_max_time * YEAR / expected - 1.0).abs() < 1e-12, "{} yr against {} yr", app.p_max_time, expected / YEAR);
        // Every cell of the default grid is covered: the fastest, narrowest needs far less.
        let quickest = ProjectileSpec { v_infinity: app.sweep_v[1] * AU / YEAR, impact_parameter: app.sweep_b[0] * AU, ..template };
        assert!(projectile::default_max_time(&app.sim.system, &quickest, 100.0 * YEAR) < expected);
        // A scenario with its own max_time keeps it; a compact system keeps the floor.
        app.load_scenario(presets::preset("giant-impact").expect("preset"), "Giant impact".into());
        assert_eq!(app.p_max_time, 40.0);
        app.load_scenario(presets::preset("inner-solar-system").expect("preset"), "Inner".into());
        assert_eq!(app.p_max_time, 100.0);
    }

    /// The projectile panel says when the launch it proposes reaches
    /// periapsis, and the event log says it of a launch made: the default
    /// start lies ten times the system's extent out (300 au at the Solar
    /// System, where the approach at 1 au/yr takes some 230 years, ten
    /// minutes at the preset's speed), and the panel said only how close
    /// it would come and by how much it would be turned. The time is the
    /// two-body one of the hyperbola the projectile is put on, from the
    /// start distance given or the default.
    #[test]
    fn the_panel_says_when_a_launch_reaches_periapsis() {
        use nbody_core::units::{AU, YEAR};
        let mut app = App::new();
        let spec = app.projectile_spec().expect("the panel's launch");
        let geo = projectile::approach_of(&app.sim.system, &spec).expect("an approach");
        assert!(geo.start_distance > 290.0 * AU && geo.time_to_periapsis > 150.0 * YEAR, "{geo:?}");
        assert_eq!(app.approach_time(), Some(geo.time_to_periapsis));
        let ctx = egui::Context::default();
        let panel = |app: &mut App| {
            let out = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.projectile_panel(ui));
            });
            texts(&out).join("\n")
        };
        let expected =
            format!("periapsis {} after {}, deflection", app.fmt_len(geo.periapsis_distance), app.fmt_time(geo.time_to_periapsis));
        assert!(panel(&mut app).contains(&expected), "{expected:?} not in {}", panel(&mut app));
        app.launch_from_infinity();
        assert!(app.running && app.sim.trackers.len() == 1, "{:?}", app.error);
        let line = app.log.back().expect("a log line");
        assert!(
            line.starts_with("launched Projectile (v∞ = ")
                && line.ends_with(&format!(", periapsis in {}", app.fmt_time(geo.time_to_periapsis))),
            "{line}"
        );
        // An explicit start distance is the one the time is read from.
        app.load_scenario(presets::preset("projectile-capture").expect("preset"), "Rogue".into());
        assert_eq!(app.p_start, 60.0);
        let t = app.approach_time().expect("an approach");
        assert!((t / YEAR - 32.0).abs() < 1.0, "{} yr", t / YEAR);
        assert!(panel(&mut app).contains(&format!(" after {}, deflection", app.fmt_time(t))));
    }

    /// The sweep's "give up after" must be a positive finite time, as the
    /// shell's `sweep` requires of `maxtime` and `nbody sweep` of
    /// `--max-time`: given zero or less, every cell ran for no time at all
    /// and the grid came out all question marks, with nothing to say why.
    /// The entry is refused with an error and no grid; a positive time runs.
    #[test]
    fn the_sweep_refuses_a_give_up_time_that_is_not_positive() {
        let mut app = App::new();
        app.load_scenario(presets::preset("projectile-flyby").expect("preset"), "Comet flyby".into());
        (app.sweep_n, app.sweep_nv) = (2, 1);
        for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            app.p_max_time = bad;
            app.run_sweep();
            assert!(app.sweep_result.is_empty(), "{bad}: {}", app.sweep_result);
            assert!(app.error.as_deref().is_some_and(|e| e.contains("give up after") && e.contains("positive")), "{bad}: {:?}", app.error);
            app.error = None;
        }
        app.p_max_time = 100.0;
        app.run_sweep();
        assert!(app.error.is_none(), "{:?}", app.error);
        assert_eq!(app.sweep_result.lines().count(), 2, "{}", app.sweep_result);
        assert!(app.sweep_result.contains("b from") && app.sweep_result.contains(" | "), "{}", app.sweep_result);
    }

    /// Mass units read as names, not as the scenario file's key.
    #[test]
    fn mass_units_read_as_names() {
        let mut app = App::new();
        assert_eq!(app.unit_spec.mass, "solar");
        assert_eq!(app.mass_unit(true), "solar masses");
        assert_eq!(app.fmt_mass(nbody_core::units::M_SUN), "1 solar mass");
        assert_eq!(app.fmt_mass(2.0 * nbody_core::units::M_SUN), "2 solar masses");
        app.load_scenario(presets::preset("giant-impact").expect("preset"), "Giant impact".into());
        assert_eq!(app.mass_unit(true), "Earth masses");
        app.load_scenario(presets::preset("earth-moon").expect("preset"), "Earth and Moon".into());
        assert_eq!(app.mass_unit(true), "kg");
        assert_eq!(app.fmt_mass(1.0), "1 kg");
    }

    /// The Barycentre button carries the view's centre, the trails and the
    /// launch point along with the bodies: every trail still ends where
    /// its body is, and nothing jumps on the screen.
    #[test]
    fn barycentre_shift_carries_trails_view_and_launch_point() {
        let mut app = App::new();
        // The preset is built barycentric, so push the Sun an au off first.
        let sun = app.sim.system.find("Sun").map(|b| b.id()).expect("Sun");
        app.sim.system.get_mut(sun).unwrap().position += Vec3::X * nbody_core::units::AU;
        app.sim.reset_baseline();
        for _ in 0..30 {
            app.advance_frame(1.0 / 60.0);
        }
        app.push_trails();
        let r = app.sim.system.center_of_mass();
        assert!(r.norm() > 0.9 * nbody_core::units::AU);
        app.spawn = Some(Vec3::ZERO);
        let centre = app.view.center;
        app.move_to_barycentre();
        assert!(app.sim.system.center_of_mass().norm() < 1e-6 * r.norm());
        assert_eq!(app.view.center, centre - r);
        assert_eq!(app.spawn, Some(-r));
        for b in app.sim.system.bodies() {
            let end = *app.trails[&b.id()].back().expect("a trail");
            assert!(end.distance(b.position) < 1.0, "{}: its trail ends {} m away from it", b.name, end.distance(b.position));
        }
    }

    /// A wheel or trackpad fling of any size zooms by a positive factor: the
    /// view can neither collapse to a point nor turn inside out.
    #[test]
    fn scroll_zoom_never_flips_or_collapses_the_view() {
        let mut app = App::new();
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0));
        let frame = |app: &mut App, wheel: f32| {
            let mut events = vec![egui::Event::PointerMoved(rect.center())];
            if wheel != 0.0 {
                events.push(egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: Vec2::new(0.0, wheel),
                    modifiers: Default::default(),
                });
            }
            let input = egui::RawInput { screen_rect: Some(rect), events, ..Default::default() };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.canvas(ui));
            });
        };
        // The first frame lets the canvas learn where the pointer is.
        frame(&mut app, 0.0);
        let before = app.view.scale;
        frame(&mut app, -6000.0);
        let out = app.view.scale;
        assert!(out.is_finite() && out > 0.0 && out < before, "scale {before} -> {out}");
        frame(&mut app, 6000.0);
        assert!(app.view.scale > out, "scale {out} -> {}", app.view.scale);
    }

    /// A view the user has not shaped is fitted again whenever the canvas
    /// changes size: the window is resized, a side panel is toggled, or
    /// the page goes full screen (on the web the canvas then grows to the
    /// screen, and the picture used to stay the size it was, lost in the
    /// middle). A view they have zoomed, panned or tilted keeps its scale
    /// and centre through a resize, until Fit view starts afresh.
    #[test]
    fn an_untouched_view_is_fitted_again_when_the_canvas_changes_size() {
        let mut app = App::new();
        let ctx = egui::Context::default();
        let frame = |app: &mut App, size: Vec2, wheel: f32| {
            let rect = Rect::from_min_size(Pos2::ZERO, size);
            let mut events = vec![egui::Event::PointerMoved(rect.center())];
            if wheel != 0.0 {
                events.push(egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: Vec2::new(0.0, wheel),
                    modifiers: Default::default(),
                });
            }
            let input = egui::RawInput { screen_rect: Some(rect), events, ..Default::default() };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.canvas(ui));
            });
        };
        let fitted = |app: &App| 0.46 * app.canvas_size.min_elem().max(200.0) as f64 / app.view.scale;
        frame(&mut app, Vec2::new(600.0, 400.0), 0.0);
        let extent = fitted(&app);
        let small = app.view.scale;
        frame(&mut app, Vec2::new(1200.0, 800.0), 0.0);
        assert!(app.view.scale > 1.9 * small, "{small} -> {}", app.view.scale);
        assert!((fitted(&app) / extent - 1.0).abs() < 1e-9, "fitted to the same extent");
        // Zoomed in: the view is the user's now, and a resize leaves it alone.
        let before = app.view.scale;
        frame(&mut app, Vec2::new(1200.0, 800.0), 600.0);
        // A wheel turn is smoothed over the next frames; let it run out.
        for _ in 0..30 {
            frame(&mut app, Vec2::new(1200.0, 800.0), 0.0);
        }
        let zoomed = app.view.scale;
        assert!(zoomed > 1.2 * before && app.view_touched, "{before} -> {zoomed}");
        let centre = app.view.center;
        frame(&mut app, Vec2::new(1200.0, 800.0), 0.0);
        assert_eq!((app.view.scale, app.view.center), (zoomed, centre), "settled");
        frame(&mut app, Vec2::new(1800.0, 1200.0), 0.0);
        assert_eq!((app.view.scale, app.view.center), (zoomed, centre));
        frame(&mut app, Vec2::new(600.0, 400.0), 0.0);
        assert_eq!((app.view.scale, app.view.center), (zoomed, centre));
        // Fit view hands it back: fitted to the small canvas, and following the next resize again.
        app.fit_view();
        assert!(!app.view_touched);
        assert!((app.view.scale / small - 1.0).abs() < 1e-9, "{} vs {small}", app.view.scale);
        frame(&mut app, Vec2::new(1200.0, 800.0), 0.0);
        assert!(app.view.scale > 1.9 * small);
    }

    /// Fit view with nothing to fit (the canvas cleared, then F, a side
    /// panel toggled or an empty file opened) set the scale to a pixel per
    /// metre, so the first body added was a disc of a million pixels that
    /// filled the canvas until Fit view was pressed again. The scale is kept
    /// now, the view recentred on the origin and left unshaped, so a resize
    /// still fits it; a body added afterwards is a dot at the centre.
    #[test]
    fn fitting_an_empty_view_keeps_its_scale() {
        let mut app = App::new();
        let ctx = egui::Context::default();
        let frame = |app: &mut App, size: Vec2| {
            let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)), ..Default::default() };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().frame(egui::Frame::NONE).show(ctx, |ui| app.canvas(ui));
            });
        };
        frame(&mut app, Vec2::new(1200.0, 800.0));
        let scale = app.view.scale;
        app.clear_all();
        app.fit_view();
        assert_eq!((app.view.scale, app.view.center, app.view_touched), (scale, Vec3::ZERO, false));
        frame(&mut app, Vec2::new(900.0, 800.0)); // a side panel toggled
        assert_eq!(app.view.scale, scale);
        let id = app.build_new_body().expect("added");
        let radius = app.sim.system.get(id).expect("present").radius();
        assert!(radius > 1e5 && radius * app.view.scale < 3.0, "{radius} m at {} px/m", app.view.scale);
        // With a body to fit, Fit view shows it at a tenth of the canvas as before.
        app.fit_view();
        assert!((radius * app.view.scale / (0.46 * 800.0 / 4.0) - 1.0).abs() < 1e-9, "{}", radius * app.view.scale);
    }

    /// The dt field takes any number, and a step must be positive and
    /// finite: an entry of zero, less, infinity or NaN goes back to the
    /// value before it, with an error, and the bar is still applied, so the
    /// adaptive box and η never get out of step with the policy. A dt of
    /// zero used to leave the policy as it was, however the box was ticked.
    #[test]
    fn a_non_positive_dt_is_refused_and_the_bar_still_applied() {
        let mut app = App::new();
        let step = |app: &App| app.sim.config().timestep.nominal_dt();
        let (before, dt) = (app.fixed_dt, step(&app));
        assert!(matches!(app.sim.config().timestep, TimestepPolicy::Fixed { .. }));
        for bad in [0.0, -0.5, f64::INFINITY, f64::NAN] {
            app.fixed_dt = bad;
            app.timestep_edited(before);
            assert_eq!(app.fixed_dt, before, "{bad}");
            assert!(app.error.as_deref().is_some_and(|e| e.contains("positive")), "{bad}: {:?}", app.error);
            assert!(matches!(app.sim.config().timestep, TimestepPolicy::Fixed { .. }), "{bad}");
            assert!((step(&app) / dt - 1.0).abs() < 1e-12, "{bad}: {} against {dt}", step(&app));
            app.error = None;
        }
        // The adaptive box ticked in the frame a zero was typed: the policy follows the box.
        app.adaptive = true;
        app.fixed_dt = 0.0;
        app.timestep_edited(before);
        assert_eq!(app.fixed_dt, before);
        assert!(matches!(app.sim.config().timestep, TimestepPolicy::Adaptive { .. }));
        assert!((step(&app) / dt - 1.0).abs() < 1e-12, "{} against {dt}", step(&app));
        assert!(app.error.is_some());
        app.error = None;
        // A good entry is applied and raises nothing.
        app.fixed_dt = 2.0 * before;
        app.timestep_edited(before);
        assert!(app.error.is_none());
        assert!((step(&app) / (2.0 * dt) - 1.0).abs() < 1e-12, "{} against {}", step(&app), 2.0 * dt);
    }

    /// Every text a frame's shapes draw, for checking what a panel shows.
    fn texts(out: &egui::FullOutput) -> Vec<String> {
        fn walk(shape: &egui::Shape, into: &mut Vec<String>) {
            match shape {
                egui::Shape::Text(t) => into.push(t.galley.text().to_string()),
                egui::Shape::Vec(v) => v.iter().for_each(|s| walk(s, into)),
                _ => {}
            }
        }
        let mut found = Vec::new();
        for s in &out.shapes {
            walk(&s.shape, &mut found);
        }
        found
    }

    /// Every text a frame's shapes draw, with the rectangle it is drawn in.
    fn text_rects(out: &egui::FullOutput) -> Vec<(String, Rect)> {
        fn walk(shape: &egui::Shape, into: &mut Vec<(String, Rect)>) {
            match shape {
                egui::Shape::Text(t) => into.push((t.galley.text().to_string(), Rect::from_min_size(t.pos, t.galley.size()))),
                egui::Shape::Vec(v) => v.iter().for_each(|s| walk(s, into)),
                _ => {}
            }
        }
        let mut found = Vec::new();
        for s in &out.shapes {
            walk(&s.shape, &mut found);
        }
        found
    }

    /// The bottom panel's diagnostics flow onto a second line where the
    /// window is too narrow for them, instead of running off its right
    /// edge: on one line the row reached 1458 points with the warning that
    /// the clock falls behind, its last item, which a laptop's 1366-point
    /// screen clipped away in full, and under 974 points the momentum and
    /// angular-momentum drifts went with it. Where there is room the row
    /// is one line, as before.
    #[test]
    fn the_bottom_panel_wraps_its_diagnostics_on_a_narrow_screen() {
        let mut app = App::new();
        app.advance_frame(1.0 / 60.0);
        app.lagging = true;
        app.steps_last_frame = 7;
        let ctx = egui::Context::default();
        // A bottom panel is one widget tall until it has measured its
        // content once; the second frame shows it all.
        let drawn = |app: &mut App, width: f32| {
            let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 900.0));
            let mut out = None;
            for _ in 0..2 {
                out = Some(ctx.run(egui::RawInput { screen_rect: Some(rect), ..Default::default() }, |ctx| {
                    egui::TopBottomPanel::bottom("bottom").show(ctx, |ui| app.bottom_panel(ui));
                }));
            }
            text_rects(&out.expect("two frames"))
        };
        let top_of = |texts: &[(String, Rect)], start: &str| {
            texts.iter().find(|(t, _)| t.starts_with(start)).unwrap_or_else(|| panic!("no {start:?} in {texts:?}")).1.top()
        };
        // The items up to the drifts take 974 points: on a narrower panel
        // the drifts, an item of their own, move whole to a later line; on
        // a wider one only the warning does, whole where the panel can hold
        // it on one line, flowing on from the drifts on a phone's.
        for (width, drifts_move) in [(375.0, true), (800.0, true), (1000.0, false), (1366.0, false)] {
            let texts = drawn(&mut app, width);
            for (t, r) in &texts {
                assert!(r.left() >= 0.0 && r.right() <= width, "{width}: {t:?} spans {}..{}", r.left(), r.right());
            }
            assert!(texts.iter().any(|(t, _)| t.contains("the clock falls behind")), "{width}: {texts:?}");
            assert_eq!(top_of(&texts, "Δp = ") > top_of(&texts, "t = "), drifts_move, "{width}: where the drifts sit");
            if width > 600.0 {
                assert!(top_of(&texts, "⚠ the clock") > top_of(&texts, "Δp = "), "{width}: the warning is on a later line");
            }
        }
        let texts = drawn(&mut app, 1920.0);
        assert_eq!(top_of(&texts, "⚠ the clock"), top_of(&texts, "t = "), "one line where there is room: {texts:?}");
        assert!(texts.iter().all(|(_, r)| r.right() <= 1920.0));
    }

    /// The top bar's controls move whole to the next row where the window
    /// is too narrow for them, instead of running off its right edge: on a
    /// phone's 390-point screen the labels and trails boxes, the trail
    /// span's label and the "projectile panel" box were laid out past the
    /// edge and clipped, so a phone had no way to switch the trails or the
    /// side panels on. Every text the bar draws must lie inside the window,
    /// at a phone's width, a tablet's and a laptop's alike, and every
    /// control must be drawn somewhere.
    #[test]
    fn the_top_bar_keeps_every_control_inside_a_narrow_window() {
        let mut app = App::new();
        let ctx = egui::Context::default();
        // A top panel is one widget tall until it has measured its content
        // once; the second frame shows it all.
        let drawn = |app: &mut App, width: f32| {
            let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 900.0));
            let mut out = None;
            for _ in 0..2 {
                out = Some(ctx.run(egui::RawInput { screen_rect: Some(rect), ..Default::default() }, |ctx| {
                    egui::TopBottomPanel::top("top").show(ctx, |ui| app.top_panel(ui));
                }));
            }
            text_rects(&out.expect("two frames"))
        };
        let controls = ["labels", "trails", "spanning", "L points", "co-rotate", "bodies panel", "projectile panel", "⛶ Full screen (F11)"];
        for width in [375.0, 390.0, 800.0, 1366.0] {
            let texts = drawn(&mut app, width);
            for (t, r) in &texts {
                assert!(r.left() >= 0.0 && r.right() <= width, "{width}: {t:?} spans {}..{}", r.left(), r.right());
            }
            for c in controls {
                assert!(texts.iter().any(|(t, _)| t == c), "{width}: no {c:?} in {texts:?}");
            }
        }
        // Where there is room the bar is one row, as before (on the desktop
        // it holds the file field and its buttons too, some 2,300 points).
        let texts = drawn(&mut app, 2600.0);
        let top = texts.iter().find(|(t, _)| t == "Reset").expect("Reset").1.top();
        assert!(controls.iter().all(|c| texts.iter().any(|(t, r)| t == c && r.top() == top)), "one row: {texts:?}");
    }

    /// The canvas hint keeps to the right of the scale bar: in full where
    /// there is room for it, shortened where there is room for that, and
    /// left out on a canvas narrower still. Some 440 points wide, the full
    /// line ran under the bar on any canvas under 600 points (a 1000-point
    /// window with both side panels open) and off the left edge of a
    /// phone's; the choice is measured, so it follows the fonts.
    #[test]
    fn the_canvas_hint_keeps_clear_of_the_scale_bar() {
        let mut app = App::new();
        let ctx = egui::Context::default();
        let drawn = |app: &mut App, width: f32| {
            let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 700.0));
            let out = ctx.run(egui::RawInput { screen_rect: Some(rect), ..Default::default() }, |ctx| {
                egui::CentralPanel::default().frame(egui::Frame::NONE).show(ctx, |ui| app.canvas(ui));
            });
            text_rects(&out)
        };
        let hint_of =
            |texts: &[(String, Rect)]| texts.iter().find(|(t, _)| t.starts_with("drag: pan") || t.starts_with("aim mode")).cloned();
        let unit = format!(" {}", app.unit_spec.length);
        for (width, expected) in [(1200.0, Some(CANVAS_HINT)), (460.0, Some(CANVAS_HINT_SHORT)), (300.0, None)] {
            let texts = drawn(&mut app, width);
            let hint = hint_of(&texts);
            assert_eq!(hint.as_ref().map(|(t, _)| t.as_str()), expected, "{width}: {texts:?}");
            let (_, bar) = texts.iter().find(|(t, _)| t.ends_with(&unit)).unwrap_or_else(|| panic!("{width}: no scale bar in {texts:?}"));
            if let Some((_, r)) = hint {
                assert!(r.left() >= 0.0 && r.right() <= width, "{width}: the hint spans {}..{}", r.left(), r.right());
                // The bar starts under its label's left edge and is at most 120 points long.
                assert!(r.left() >= bar.left() + 120.0 + HINT_GAP, "{width}: the hint starts at {} by a bar from {}", r.left(), bar.left());
            }
        }
        app.aim_mode = true;
        assert_eq!(hint_of(&drawn(&mut app, 1200.0)).map(|(t, _)| t), Some(AIM_HINT.to_string()));
        assert_eq!(hint_of(&drawn(&mut app, 460.0)).map(|(t, _)| t), Some(AIM_HINT_SHORT.to_string()));
        assert_eq!(hint_of(&drawn(&mut app, 300.0)), None);
    }

    /// A projectile deleted by hand, with the Delete key or the editor's
    /// button, takes its tracker with it, and "Clear all" forgets them all:
    /// the projectile panel went on reporting the flight of a body that was
    /// gone, "approaching" until the next step and "undetermined" from then
    /// on, with the closest approach and energy of its last step beneath.
    #[test]
    fn deleting_a_projectile_drops_its_tracker() {
        let mut app = App::new();
        app.load_scenario(presets::preset("projectile-capture").expect("preset"), "Rogue planet".into());
        let spec = app.projectile_spec().expect("the rogue planet");
        let ctx = egui::Context::default();
        let panel = |app: &mut App| {
            let out = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.projectile_panel(ui));
            });
            texts(&out).join("\n")
        };
        // The Delete key's way.
        let rogue = app.sim.inject_projectile(&spec).expect("launched");
        app.advance_frame(1.0 / 60.0);
        assert!(panel(&mut app).contains("Rogue: approaching"));
        app.selected = Some(rogue);
        app.delete_body(rogue);
        assert!(app.sim.system.get(rogue).is_none() && app.sim.trackers.is_empty() && app.selected.is_none());
        assert!(!app.trails.contains_key(&rogue));
        let shown = panel(&mut app);
        assert!(!shown.contains("Rogue:") && !shown.contains("undetermined"), "{shown}");
        // The editor's Delete button.
        let rogue = app.sim.inject_projectile(&spec).expect("launched again");
        app.selected = Some(rogue);
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 1000.0));
        let frame = |app: &mut App, events: Vec<egui::Event>| {
            let input = egui::RawInput { screen_rect: Some(rect), events, ..Default::default() };
            ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.bodies_panel(ui));
            })
        };
        frame(&mut app, vec![]);
        let out = frame(&mut app, vec![]);
        let at = text_rect(&out, "Delete").expect("the Delete button").center();
        let button =
            |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        frame(&mut app, vec![egui::Event::PointerMoved(at), button(true)]);
        frame(&mut app, vec![button(false)]);
        assert!(app.sim.system.get(rogue).is_none() && app.sim.trackers.is_empty(), "{:?}", app.sim.trackers.len());
        assert!(!panel(&mut app).contains("Rogue:"));
        // Deleting another body leaves the tracker; Clear all takes them all.
        let rogue = app.sim.inject_projectile(&spec).expect("launched once more");
        let jupiter = app.sim.system.find("Jupiter").map(|b| b.id()).expect("Jupiter");
        app.delete_body(jupiter);
        assert_eq!((app.sim.system.get(rogue).is_some(), app.sim.trackers.len()), (true, 1));
        app.clear_all();
        assert!(app.sim.trackers.is_empty());
        assert!(!panel(&mut app).contains("Rogue:"));
    }

    /// The energy sparkline shares the bottom panel with the event log:
    /// 300 points wide where the panel has room, two fifths of the panel on
    /// a phone's, where it left the log some 60 points in which "loaded
    /// 'Solar System' (9 bodies)" broke into a word a line.
    #[test]
    fn the_sparkline_leaves_the_event_log_room_on_a_phone() {
        fn sparkline_width(shape: &egui::Shape) -> Option<f32> {
            match shape {
                egui::Shape::Rect(r) if r.fill == Color32::from_rgb(25, 25, 30) => Some(r.rect.width()),
                egui::Shape::Vec(v) => v.iter().find_map(sparkline_width),
                _ => None,
            }
        }
        let mut app = App::new();
        let ctx = egui::Context::default();
        let drawn = |app: &mut App, width: f32| {
            let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 900.0));
            let mut out = None;
            for _ in 0..2 {
                out = Some(ctx.run(egui::RawInput { screen_rect: Some(rect), ..Default::default() }, |ctx| {
                    egui::TopBottomPanel::bottom("bottom").show(ctx, |ui| app.bottom_panel(ui));
                }));
            }
            let out = out.expect("two frames");
            let sparkline = out.shapes.iter().find_map(|s| sparkline_width(&s.shape)).expect("the sparkline");
            let (_, log) = text_rects(&out).into_iter().find(|(t, _)| t.starts_with("loaded 'Solar System'")).expect("the log line");
            (sparkline, log)
        };
        let (wide, log) = drawn(&mut app, 1366.0);
        assert_eq!(wide, 300.0);
        assert!(log.height() < 20.0, "one line: {log:?}");
        let (narrow, log) = drawn(&mut app, 375.0);
        assert!((120.0..=0.4 * 375.0).contains(&narrow), "{narrow}");
        assert!(log.left() > narrow && log.right() <= 375.0 && log.height() < 20.0, "one line still, beside the sparkline: {log:?}");
    }

    /// The loaded scenario's description is on show under the top bar, and
    /// Reset, which loads the same scenario again, keeps it there.
    #[test]
    fn scenario_description_is_shown_and_survives_reset() {
        let mut app = App::new();
        let description = app.scenario.description.clone();
        assert!(!description.is_empty());
        let ctx = egui::Context::default();
        // A top panel is one widget tall until it has measured its content
        // once, and clips what lies below; the second frame shows it all.
        let shown = |app: &mut App| {
            let mut out = None;
            for _ in 0..2 {
                out = Some(ctx.run(egui::RawInput::default(), |ctx| {
                    egui::TopBottomPanel::top("top").show(ctx, |ui| app.top_panel(ui));
                }));
            }
            texts(&out.expect("two frames"))
        };
        let t = shown(&mut app);
        assert!(t.iter().any(|s| s == "About this scenario"), "{t:?}");
        assert!(t.contains(&description), "{t:?}");
        app.reset();
        assert!(shown(&mut app).contains(&description));
    }

    /// The Lagrange panel says how fast a probe leaves each collinear point
    /// of the chosen pair: the doubling times of the circular problem at the
    /// pair's current separation, from the exact growth rates (for the Sun
    /// and Jupiter L1 is quicker than L2, and L3 fifty times slower).
    #[test]
    fn lagrange_panel_quotes_the_saddle_doubling_times() {
        let mut app = App::new();
        app.load_scenario(presets::preset("lagrange-points").expect("preset"), "Lagrange points".into());
        let (p, s) = app.lagrange_pair().map(|(p, s)| (p.clone(), s.clone())).expect("a pair");
        assert_eq!((p.name.as_str(), s.name.as_str()), ("Sun", "Jupiter"));
        let mu = s.mass() / (p.mass() + s.mass());
        let a = s.position.distance(p.position);
        let n = (app.sim.system.g * (p.mass() + s.mass()) / (a * a * a)).sqrt();
        let [t1, t2, t3] = orbit::collinear_lagrange_points(mu)
            .map(|x| std::f64::consts::LN_2 / (orbit::collinear_lagrange_growth_rate(mu, x) * n) / app.units.time);
        assert!(t1 < t2 && 40.0 * t2 < t3, "{t1} {t2} {t3}");
        assert!((t1 - 0.49).abs() < 0.02 && (t3 - 26.2).abs() < 0.5, "{t1} {t3}");
        let ctx = egui::Context::default();
        let out = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| app.lagrange_ui(ui));
        });
        let shown = texts(&out).join("\n");
        let expected = format!(
            "every {}, off L2 every {}, off L3 every {}.",
            app.fmt_time(t1 * app.units.time),
            app.fmt_time(t2 * app.units.time),
            app.fmt_time(t3 * app.units.time)
        );
        assert!(shown.contains(&expected), "{expected:?} not in {shown:?}");
        assert!(shown.contains("Coriolis") && shown.contains("2020 XL5"), "{shown:?}");
    }

    /// A launch from a point slower than the escape speed is a bound orbit
    /// from the start. The projectile panel must go on following it: lobbed
    /// up from a star on an orbit whose periapsis lies inside it, the rock
    /// falls back and is swallowed, where the panel kept saying "BOUND
    /// ORBIT" over a body that no longer existed.
    #[test]
    fn projectile_panel_follows_a_bound_launch_to_its_end() {
        let mut app = App::new();
        app.clear_all();
        let star = Body::uniform("Star", Material::Plasma, nbody_core::units::M_SUN, Vec3::ZERO, Vec3::ZERO).expect("body");
        let r = star.radius();
        app.sim.system.add(star.with_kind(BodyKind::Star));
        app.sim.reset_baseline();
        (app.adaptive, app.eta, app.fixed_dt) = (true, 0.01, 1e-4);
        app.apply_timestep();
        app.spawn = Some(Vec3::new(2.0 * r, 0.0, 0.0));
        app.p_v_inf = 0.5 * app.reference_speed(Vec3::new(2.0 * r, 0.0, 0.0)) / app.units.velocity();
        app.p_angle = 10.0;
        app.launch_from_spawn();
        let ctx = egui::Context::default();
        let panel = |app: &mut App| {
            let out = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.projectile_panel(ui));
            });
            texts(&out).join("\n")
        };
        assert!(panel(&mut app).contains("Projectile: BOUND ORBIT"));
        for _ in 0..10 {
            app.advance_frame(1.0 / 60.0);
        }
        assert_eq!(app.sim.system.len(), 1, "{:?}", app.sim.collisions);
        let shown = panel(&mut app);
        assert!(shown.contains("Projectile: MERGED") && shown.contains("absorbed by Star"), "{shown}");
    }

    /// The panel fires a scenario's own projectile as the scenario builds
    /// it, as `nbody projectile` and the shell do: Theia with its iron core,
    /// 3300 km across, not a uniform ball of rock of its mass, 3622 km,
    /// whose bounce and fall-back came out different, and the rogue planet
    /// as an Earth, not a ball of iron (the material carrying most of its
    /// mass) 5658 km across. A new mass rescales it, layers and all, as the
    /// body editor rescales a body; another material makes a uniform sphere
    /// of that material, and choosing the first one again brings it back.
    #[test]
    fn the_panel_launches_the_scenarios_own_projectile() {
        let mut app = App::new();
        let run = |app: &App, spec: &ProjectileSpec| {
            let mut sim = Simulation::new(app.sim.system.clone(), app.sim.config().clone());
            sim.inject_projectile(spec).expect("launched");
            let outcome = sim.run_projectile(app.p_max_time * app.units.time);
            (outcome.class(), sim.collisions)
        };
        for preset in ["giant-impact", "projectile-capture"] {
            app.load_scenario(presets::preset(preset).expect("preset"), preset.into());
            let template = app.projectile_template.clone().expect("a [projectile]");
            let spec = app.projectile_spec().expect("spec");
            assert_eq!(spec.structure, template.structure, "{preset}");
            let ((ours, our_log), (theirs, their_log)) = (run(&app, &spec), run(&app, &template));
            assert_eq!(ours, theirs, "{preset}");
            assert_eq!(our_log.len(), their_log.len(), "{preset}: {our_log:?}");
            for (a, b) in our_log.iter().zip(&their_log) {
                assert_eq!(a.outcome, b.outcome, "{preset}");
                assert!((a.time / b.time - 1.0).abs() < 1e-9, "{preset}: {} s against {} s", a.time, b.time);
            }
        }
        // Theia, twice the mass: the same layers, each radius 2^(1/3) times larger.
        app.load_scenario(presets::preset("giant-impact").expect("preset"), "giant-impact".into());
        let ctx = egui::Context::default();
        let panel = |app: &mut App| {
            let out = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.projectile_panel(ui));
            });
            texts(&out)
        };
        assert!(panel(&mut app).iter().any(|t| t == "iron under rock, radius 3300 km"), "{:?}", panel(&mut app));
        let theia = app.projectile_structure().expect("structure");
        assert_eq!(theia.layers().len(), 2);
        app.p_mass *= 2.0;
        let heavier = app.projectile_structure().expect("structure");
        assert_eq!(heavier.layers().len(), 2);
        assert!((heavier.mass() / theia.mass() - 2.0).abs() < 1e-12);
        assert!((heavier.radius() / theia.radius() - 2f64.cbrt()).abs() < 1e-12);
        let own = app.p_material.clone();
        app.p_material = Material::Ice;
        let ice = app.projectile_structure().expect("structure");
        assert_eq!((ice.layers().len(), ice.surface_material()), (1, &Material::Ice));
        assert!((ice.mass() / heavier.mass() - 1.0).abs() < 1e-12);
        assert!(!panel(&mut app).iter().any(|t| t == "structure"));
        app.p_material = own;
        assert_eq!(app.projectile_structure().expect("structure"), heavier);
    }

    /// The body editor's stability line gives the fluid Roche limit and the
    /// sphere of influence as well, and flags a body inside a Roche limit:
    /// nothing for the Moon where it is, the fluid flag between the two
    /// limits (2.44 R (ρ_E/ρ_M)^{1/3} ≈ 2.9 Earth radii), the rigid one
    /// within (2 ρ_E/ρ_M)^{1/3} ≈ 1.5 Earth radii.
    #[test]
    fn body_editor_flags_a_body_inside_the_roche_limit() {
        let mut app = App::new();
        app.load_scenario(presets::preset("earth-moon").expect("preset"), "Earth-Moon".into());
        let earth = app.sim.system.find("Earth").cloned().expect("Earth");
        let moon = app.sim.system.find("Moon").cloned().expect("Moon");
        let rigid = orbit::roche_limit_rigid(earth.radius(), earth.mean_density(), moon.mean_density());
        let fluid = orbit::roche_limit_fluid(earth.radius(), earth.mean_density(), moon.mean_density());
        assert!(earth.radius() < rigid && rigid < fluid && fluid < moon.position.distance(earth.position));
        app.selected = Some(moon.id());
        app.orbit_target = Some(earth.id());
        let ctx = egui::Context::default();
        let shown = |app: &mut App| {
            let mut out = None;
            for _ in 0..2 {
                out = Some(ctx.run(egui::RawInput::default(), |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| app.bodies_panel(ui));
                }));
            }
            texts(&out.expect("two frames")).join("\n")
        };
        let t = shown(&mut app);
        let expected = format!("Roche limit rigid {} / fluid {}", app.fmt_len(rigid), app.fmt_len(fluid));
        assert!(t.contains("sphere of influence") && t.contains(&expected), "{expected:?} not in {t:?}");
        assert!(!t.contains("inside the"), "{t:?}");
        for (d, flag) in [
            (0.5 * (rigid + fluid), "inside the fluid Roche limit of Earth"),
            (0.5 * (earth.radius() + rigid), "inside the rigid Roche limit of Earth"),
        ] {
            app.sim.system.get_mut(moon.id()).unwrap().position = earth.position + Vec3::X * d;
            let t = shown(&mut app);
            assert!(t.contains(flag), "{flag:?} not in {t:?}");
        }
    }

    /// The body editor's Hill radius is taken at the body's periapsis, as
    /// `nbody info` and `show` take it, for every conic: the flyby preset's
    /// comet, on a hyperbola about the Sun, read a radius from `|a|` with
    /// `e` clamped to 0.999, which is off by the factor `1000 (e − 1)`: 2.3
    /// for this comet, on `e ≈ 1.002`, and 2000 for a hyperbola of `e = 3`.
    #[test]
    fn body_editor_takes_the_hill_radius_at_the_periapsis() {
        let mut app = App::new();
        app.load_scenario(presets::preset("projectile-flyby").expect("preset"), "Comet flyby".into());
        let spec = app.projectile_spec().expect("the comet");
        let comet = app.sim.inject_projectile(&spec).expect("launched");
        let sun = app.sim.system.find("Sun").cloned().expect("Sun");
        let c = app.sim.system.get(comet).cloned().expect("the comet");
        let mu = app.sim.system.g * (sun.mass() + c.mass());
        let el = orbit::elements_from_state(mu, c.position - sun.position, c.velocity - sun.velocity);
        assert!(!el.is_bound(), "{el:?}");
        app.selected = Some(comet);
        app.orbit_target = Some(sun.id());
        let ctx = egui::Context::default();
        let mut out = None;
        for _ in 0..2 {
            out = Some(ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.bodies_panel(ui));
            }));
        }
        let t = texts(&out.expect("two frames")).join("\n");
        let hill = orbit::hill_radius_at(el.periapsis, c.mass(), sun.mass());
        let expected = format!("Hill radius {}", app.fmt_len(hill));
        assert!(t.contains(&expected), "{expected:?} not in {t:?}");
        let clamped = orbit::hill_radius(el.elements.a.abs(), el.elements.e.min(0.999), c.mass(), sun.mass());
        assert!(!t.contains(&format!("Hill radius {}", app.fmt_len(clamped))), "{t:?}");
        assert!(t.contains("relative to Sun: unbound:"), "{t:?}");
    }

    /// The rectangle of the first text drawn that reads `label`, to click on.
    fn text_rect(out: &egui::FullOutput, label: &str) -> Option<Rect> {
        fn walk(shape: &egui::Shape, label: &str) -> Option<Rect> {
            match shape {
                egui::Shape::Text(t) if t.galley.text() == label => Some(Rect::from_min_size(t.pos, t.galley.size())),
                egui::Shape::Vec(v) => v.iter().find_map(|s| walk(s, label)),
                _ => None,
            }
        }
        out.shapes.iter().find_map(|s| walk(&s.shape, label))
    }

    /// The body editor's "Internal structure" section, opened to add a
    /// shell, stays open when the shell is added. Its label counts the
    /// layers, and a header keyed by its label (egui's default) was a new,
    /// closed one as soon as the count changed, so the section shut itself
    /// after every Add and Remove.
    #[test]
    fn the_structure_section_stays_open_when_a_shell_is_added() {
        let mut app = App::new();
        let earth = app.sim.system.find("Earth").map(|b| b.id()).expect("Earth");
        app.selected = Some(earth);
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 1000.0));
        let frame = |app: &mut App, events: Vec<egui::Event>| {
            let input = egui::RawInput { screen_rect: Some(rect), events, ..Default::default() };
            ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.bodies_panel(ui));
            })
        };
        let layer_rows = |out: &egui::FullOutput| texts(out).iter().filter(|t| t.starts_with("r ≤ ")).count();
        frame(&mut app, vec![]);
        let mut out = frame(&mut app, vec![]);
        assert_eq!(layer_rows(&out), 0, "closed to begin with: {:?}", texts(&out));
        let header = text_rect(&out, "Internal structure (2 layers)").expect("the header is shown");
        let at = header.center();
        let button =
            |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        frame(&mut app, vec![egui::Event::PointerMoved(at), button(true)]);
        frame(&mut app, vec![button(false)]);
        for _ in 0..10 {
            out = frame(&mut app, vec![]); // the opening animation runs its course
        }
        assert_eq!(layer_rows(&out), 2, "opened by the click: {:?}", texts(&out));
        // A shell of ice, as the section's Add button adds one.
        let mut structure = app.sim.system.get(earth).unwrap().structure().clone();
        structure.push_shell(1e5, Material::Ice).expect("a shell");
        app.sim.system.get_mut(earth).unwrap().set_structure(structure);
        for _ in 0..10 {
            out = frame(&mut app, vec![]);
        }
        assert!(text_rect(&out, "Internal structure (3 layers)").is_some(), "{:?}", texts(&out));
        assert_eq!(layer_rows(&out), 3, "still open with the shell added: {:?}", texts(&out));
    }

    /// A body selected on the canvas is scrolled into view in the body
    /// list, which shows some twenty rows of the galaxy's 243: the row of a
    /// star picked from the view lay far below them, highlighted where
    /// nobody could see it. The scroll happens once, when the selection
    /// changes; a list the user then scrolls away stays where they put it,
    /// and a row clicked in the list itself moves nothing.
    #[test]
    fn the_body_list_scrolls_to_a_body_selected_on_the_canvas() {
        let mut app = App::new();
        app.load_scenario(presets::preset("galaxy-collision").expect("preset"), "Galaxy collision".into());
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 1000.0));
        let frame = |app: &mut App| {
            let input = egui::RawInput { screen_rect: Some(rect), ..Default::default() };
            ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.bodies_panel(ui));
            })
        };
        // Rows are painted only where the list shows them, so the texts
        // drawn say which rows are in view.
        let shows = |out: &egui::FullOutput, name: &str| texts(out).iter().any(|t| t.starts_with(&format!("{name}  (")));
        let settle = |app: &mut App| {
            let mut out = frame(app);
            for _ in 0..30 {
                out = frame(app); // the scroll is animated over a few frames
            }
            out
        };
        let out = settle(&mut app);
        assert!(shows(&out, "Nucleus A") && !shows(&out, "b080"), "{:?}", texts(&out));
        // Selected elsewhere (as a click on the canvas selects): the list
        // scrolls to it.
        let star = app.sim.system.find("b080").map(|b| b.id()).expect("b080");
        app.selected = Some(star);
        let out = settle(&mut app);
        assert!(shows(&out, "b080") && !shows(&out, "Nucleus A"), "{:?}", texts(&out));
        // Scrolled back to the top by the user, the list stays there while
        // the selection does not change...
        let scroll = |app: &mut App, delta: f32| {
            let events = vec![
                egui::Event::PointerMoved(Pos2::new(100.0, 60.0)),
                egui::Event::MouseWheel { unit: egui::MouseWheelUnit::Point, delta: Vec2::new(0.0, delta), modifiers: Default::default() },
            ];
            let input = egui::RawInput { screen_rect: Some(rect), events, ..Default::default() };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.bodies_panel(ui));
            });
        };
        scroll(&mut app, 5000.0);
        let out = settle(&mut app);
        assert!(shows(&out, "Nucleus A") && !shows(&out, "b080"), "{:?}", texts(&out));
        // ...and a row clicked in the list moves it no further.
        let row = text_rect(&out, &texts(&out).into_iter().find(|t| t.starts_with("a003  (")).expect("a row")).expect("its rect");
        let at = row.center();
        let button =
            |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        for events in [vec![egui::Event::PointerMoved(at), button(true)], vec![button(false)]] {
            let input = egui::RawInput { screen_rect: Some(rect), events, ..Default::default() };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.bodies_panel(ui));
            });
        }
        assert_eq!(app.selected, app.sim.system.find("a003").map(|b| b.id()));
        let out = settle(&mut app);
        assert!(shows(&out, "Nucleus A") && shows(&out, "a003"), "{:?}", texts(&out));
    }

    /// Zoomed in on a body, its centre can be off the canvas while its disc
    /// still covers part of it (the Sun filling the view from the left). A
    /// body was skipped as off-screen by its centre alone, so the canvas
    /// showed empty space where the disc should be; one whose disc stops
    /// short of the canvas is still skipped.
    #[test]
    fn a_body_whose_disc_reaches_the_canvas_is_drawn_though_its_centre_is_off_it() {
        let mut app = App::new();
        let sun = app.sim.system.find("Sun").cloned().expect("Sun");
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0));
        // The discs drawn in the Sun's colour, as (centre, radius).
        let discs = |app: &mut App| -> Vec<(Pos2, f32)> {
            let input = egui::RawInput { screen_rect: Some(rect), ..Default::default() };
            let out = ctx.run(input, |ctx| {
                egui::CentralPanel::default().frame(egui::Frame::NONE).show(ctx, |ui| app.canvas(ui));
            });
            out.shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    egui::Shape::Circle(c) if c.fill == c32(sun.colour()) => Some((c.center, c.radius)),
                    _ => None,
                })
                .collect()
        };
        // A view the user has shaped, so the canvas does not fit it again:
        // the Sun's centre 300 points left of the canvas and its disc 500
        // points in radius, so 200 points of the disc lie on the canvas.
        app.view_touched = true;
        app.view.scale = 500.0 / sun.radius();
        app.view.center = sun.position + Vec3::X * ((0.5 * rect.width() + 300.0) as f64 / app.view.scale);
        let drawn = discs(&mut app);
        assert_eq!(drawn.len(), 1, "{drawn:?}");
        let (centre, radius) = drawn[0];
        assert!((centre.x + 300.0).abs() < 1.0 && (centre.y - rect.center().y).abs() < 1.0, "{centre:?}");
        assert!((radius - 500.0).abs() < 1.0, "{radius}");
        // The same centre with a disc of 100 points: 200 points short of the canvas, and not drawn.
        app.view.scale = 100.0 / sun.radius();
        app.view.center = sun.position + Vec3::X * ((0.5 * rect.width() + 300.0) as f64 / app.view.scale);
        assert!(discs(&mut app).is_empty());
    }

    /// A click anywhere on a body's drawn disc selects it, not only one
    /// within 14 points of its centre: zoomed in on the Sun, a click on its
    /// disc 60 points from the centre deselected everything (and in aim
    /// mode put the launch point inside the Sun). A body drawn as a dot is
    /// still picked from within 14 points of it.
    #[test]
    fn a_click_anywhere_on_a_drawn_disc_selects_the_body() {
        let mut app = App::new();
        let sun = app.sim.system.find("Sun").cloned().expect("Sun");
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0));
        let frame = |app: &mut App, events: Vec<egui::Event>| {
            let input = egui::RawInput { screen_rect: Some(rect), events, ..Default::default() };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().frame(egui::Frame::NONE).show(ctx, |ui| app.canvas(ui));
            });
        };
        let click = |app: &mut App, pos: Pos2| {
            let button =
                |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
            frame(app, vec![egui::Event::PointerMoved(pos), button(true)]);
            frame(app, vec![button(false)]);
        };
        // The Sun at the centre of the canvas, its disc 100 points in radius.
        app.view_touched = true;
        app.view.scale = 100.0 / sun.radius();
        app.view.center = sun.position;
        frame(&mut app, vec![]); // the canvas learns its rect
        let centre = rect.center();
        click(&mut app, centre + Vec2::new(60.0, 0.0));
        assert_eq!(app.selected, Some(sun.id()), "a click on the disc, 60 points from its centre");
        click(&mut app, centre + Vec2::new(130.0, 0.0));
        assert_eq!(app.selected, None, "a click 30 points outside the disc");
        // Zoomed out, the Sun is a dot of 5 points: the old reach of 14 points applies.
        app.view.scale = 1.0 / sun.radius();
        frame(&mut app, vec![]);
        click(&mut app, centre + Vec2::new(10.0, 0.0));
        assert_eq!(app.selected, Some(sun.id()), "a click 10 points from a dot");
        click(&mut app, centre + Vec2::new(20.0, 0.0));
        assert_eq!(app.selected, None, "a click 20 points from a dot");
    }

    /// A frame's steps stop when its wall-clock time is up, not only at the
    /// step cap: the speed slider can ask a cluster for thousands of steps
    /// a frame at most of a millisecond each, and the display then hung for
    /// seconds at a time. A frame whose clock never runs out takes every
    /// step it is owed; one whose clock runs out stops there, says so and
    /// does not chase the lost time afterwards; and one told its time is up
    /// at once still takes a step, so the clock moves.
    #[test]
    fn a_frame_stops_stepping_when_its_time_is_up() {
        let mut app = App::new();
        let TimestepPolicy::Fixed { dt } = app.sim.config().timestep else { panic!("the solar system has a fixed step") };
        let frame = 1.0 / 60.0;
        // Some 1,300 steps a frame asked for, well under the step cap.
        app.time_scale *= 100.0;
        let budget = app.time_scale * app.units.time * frame;
        assert!(budget / dt > 1000.0 && budget / dt < app.max_steps_per_frame as f64);
        // A first frame reads the clock every step, having no frame to judge
        // the cost of a step by; the next reads it every few dozen steps.
        app.advance_frame_until(frame, &mut || false);
        let mut readings = 0;
        app.advance_frame_until(frame, &mut || {
            readings += 1;
            false
        });
        assert!(!app.lagging);
        // Within a step of the budget: the first frame's overshoot carried over.
        assert!((app.steps_last_frame as f64 - budget / dt).abs() <= 1.0, "{} steps for {}", app.steps_last_frame, budget / dt);
        assert!(readings > 10 && readings < app.steps_last_frame / 4, "{readings} readings over {} steps", app.steps_last_frame);
        let owed = app.steps_last_frame;
        let t = app.sim.system.time;
        readings = 0;
        app.advance_frame_until(frame, &mut || {
            readings += 1;
            readings >= 5
        });
        assert!(app.lagging);
        assert!(app.steps_last_frame >= 5 && app.steps_last_frame < owed / 4, "{} steps", app.steps_last_frame);
        assert!(app.sim.system.time - t < 0.5 * budget);
        assert!(((app.sim.system.time - t) / (app.steps_last_frame as f64 * dt) - 1.0).abs() < 1e-9, "whole steps only");
        // The time lost is not owed: the next frame covers one budget from the clock as it stands.
        let t = app.sim.system.time;
        app.advance_frame_until(frame, &mut || false);
        assert!(!app.lagging);
        assert!(app.sim.system.time - t >= budget && app.sim.system.time - t < budget + dt);
        // After a frame of few steps the clock is read every step, and a frame out of time at once takes one.
        app.steps_last_frame = 3;
        let t = app.sim.system.time;
        app.advance_frame_until(frame, &mut || true);
        assert!(app.lagging);
        assert_eq!(app.steps_last_frame, 1);
        assert!(((app.sim.system.time - t) / dt - 1.0).abs() < 1e-9, "one step of {dt}: {}", app.sim.system.time - t);
    }

    /// A body cannot orbit itself. With the Sun selected, the editor's
    /// "orbit around" combo read "Sun" (the default target, the most massive
    /// body) over a Circularise button that did nothing: it reads "(none)"
    /// with no button now, and the target is kept for the next body, so
    /// Earth selected afterwards still reads "orbit around Sun".
    #[test]
    fn a_body_is_not_offered_as_its_own_orbit_target() {
        let mut app = App::new();
        let sun = app.sim.system.find("Sun").map(|b| b.id()).expect("Sun");
        let earth = app.sim.system.find("Earth").map(|b| b.id()).expect("Earth");
        assert_eq!(app.orbit_target, Some(sun));
        let ctx = egui::Context::default();
        let shown = |app: &mut App| {
            let mut out = None;
            for _ in 0..2 {
                out = Some(ctx.run(egui::RawInput::default(), |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| app.bodies_panel(ui));
                }));
            }
            texts(&out.expect("two frames"))
        };
        app.selected = Some(sun);
        let t = shown(&mut app);
        assert!(t.iter().any(|s| s == "(none)") && !t.iter().any(|s| s == "Circularise"), "{t:?}");
        assert_eq!(app.orbit_target, Some(sun), "kept for the next body");
        app.selected = Some(earth);
        let t = shown(&mut app);
        assert!(t.iter().any(|s| s == "Sun") && t.iter().any(|s| s == "Circularise"), "{t:?}");
        assert!(t.iter().any(|s| s.starts_with("relative to Sun:")), "{t:?}");
        assert!(!t.iter().any(|s| s == "(none)"), "{t:?}");
    }

    /// The bottom panel's warning that the clock falls behind describes the
    /// frames of a run. It stayed on after the run was paused, and after
    /// another scenario was loaded, over a clock that stood still; pausing
    /// and loading clear it, and running again brings it back while the
    /// frames still cannot keep up.
    #[test]
    fn the_lag_warning_goes_when_the_run_pauses_or_a_scenario_loads() {
        let mut app = App::new();
        let ctx = egui::Context::default();
        // A bottom panel is one widget tall until it has measured its
        // content once; the second frame shows it all.
        let warns = |app: &mut App| {
            let mut out = None;
            for _ in 0..2 {
                out = Some(ctx.run(egui::RawInput::default(), |ctx| {
                    egui::TopBottomPanel::bottom("bottom").show(ctx, |ui| app.bottom_panel(ui));
                }));
            }
            texts(&out.expect("two frames")).iter().any(|t| t.contains("the clock falls behind"))
        };
        assert!(!warns(&mut app));
        app.max_steps_per_frame = 1;
        app.set_running(true);
        app.advance_frame(1.0 / 60.0);
        assert!(app.lagging && warns(&mut app));
        app.set_running(false);
        assert!(!app.lagging && !warns(&mut app));
        app.set_running(true);
        app.advance_frame(1.0 / 60.0);
        assert!(app.lagging && warns(&mut app));
        app.load_scenario(presets::preset("earth-moon").expect("preset"), "Earth and Moon".into());
        assert!(!app.running && !app.lagging && !warns(&mut app));
    }

    /// A lone body has no potential energy and so no virial ratio: the
    /// bottom bar read "2K/|U| = NaN" for the giant impact until Theia was
    /// launched. It reads a dash now, and the ratio again once there is a pair.
    #[test]
    fn the_bottom_bar_shows_no_virial_ratio_for_a_lone_body() {
        let mut app = App::new();
        app.load_scenario(presets::preset("giant-impact").expect("preset"), "Giant impact".into());
        assert_eq!(app.sim.system.len(), 1);
        let ctx = egui::Context::default();
        // A bottom panel is one widget tall until it has measured its
        // content once; the second frame shows it all.
        let shown = |app: &mut App| {
            let mut out = None;
            for _ in 0..2 {
                out = Some(ctx.run(egui::RawInput::default(), |ctx| {
                    egui::TopBottomPanel::bottom("bottom").show(ctx, |ui| app.bottom_panel(ui));
                }));
            }
            texts(&out.expect("two frames")).join("\n")
        };
        let t = shown(&mut app);
        assert!(t.contains("2K/|U| = -") && !t.contains("NaN"), "{t}");
        let spec = app.projectile_spec().expect("Theia");
        app.sim.inject_projectile(&spec).expect("launched");
        let t = shown(&mut app);
        let after = t.split("2K/|U| = ").nth(1).and_then(|rest| rest.split_whitespace().next()).expect("the ratio");
        assert!(after.parse::<f64>().is_ok_and(|v| v > 0.0), "{t}");
    }

    /// A wheel turn zooms about the point under the pointer, which stays
    /// where it is on the screen, in a tilted and turned view as much as
    /// in the plain one. The pan meant to hold it there had the opposite
    /// sign, so the view zoomed about that point's mirror image through
    /// the centre of the canvas: a body under the pointer slid away from it
    /// at twice the rate it grew, and zooming in on Mars at the edge of the
    /// view sent Mars off the canvas.
    #[test]
    fn scroll_zoom_keeps_the_point_under_the_pointer_where_it_is() {
        let mut app = App::new();
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0));
        let mouse = rect.center() + Vec2::new(300.0, -150.0);
        let frame = |app: &mut App, wheel: f32| {
            let mut events = vec![egui::Event::PointerMoved(mouse)];
            if wheel != 0.0 {
                events.push(egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: Vec2::new(0.0, wheel),
                    modifiers: Default::default(),
                });
            }
            let input = egui::RawInput { screen_rect: Some(rect), events, ..Default::default() };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().frame(egui::Frame::NONE).show(ctx, |ui| app.canvas(ui));
            });
        };
        for (yaw, pitch) in [(0.0, 0.0), (0.4, 0.6)] {
            app.fit_view();
            frame(&mut app, 0.0); // the canvas learns its size and the pointer's place
            (app.view.yaw, app.view.pitch) = (yaw, pitch);
            let under = app.view.unproject(mouse, rect);
            let at_centre = app.view.unproject(rect.center(), rect);
            let before = app.view.scale;
            frame(&mut app, 600.0);
            for _ in 0..30 {
                frame(&mut app, 0.0); // a wheel turn is smoothed over the next frames
            }
            assert!(app.view.scale > 1.2 * before, "yaw {yaw}: {before} -> {}", app.view.scale);
            let drift = app.view.project(under, rect).0.distance(mouse);
            assert!(drift < 0.5, "yaw {yaw}, pitch {pitch}: the point under the pointer moved {drift} points");
            // Zoomed about the pointer, not the centre: what was at the centre has moved off it.
            let moved = app.view.project(at_centre, rect).0.distance(rect.center());
            assert!(moved > 20.0, "yaw {yaw}, pitch {pitch}: the centre moved {moved} points");
        }
    }

    /// The body editor, "Add a body", the projectile panel and the trail
    /// span refuse a number that is not finite, with an error saying why.
    /// A drag value takes `inf`, `nan` or `1e400` (which reads as
    /// infinity) as typed, and a position, velocity or speed so typed went
    /// into the system as it was: every force, energy and position read
    /// NaN from the next step on, with nothing to say why and no way back
    /// but Reset. A mass or radius so typed, which the structure has
    /// always refused, snapped back without a word; one of zero or less
    /// is still passed over in silence, being what the field reads while
    /// "0.5" is typed. An infinite trail span stopped the trails being
    /// sampled at all. The system is left unmarked by a refused entry,
    /// and a finite entry beside a refused one is still applied.
    #[test]
    fn an_entry_that_is_not_finite_is_refused_with_an_error() {
        let mut app = App::new();
        let u = app.units;
        let earth = app.sim.system.find("Earth").map(|b| b.id()).expect("Earth");
        let before = app.sim.system.get(earth).cloned().expect("Earth");
        let generation = app.sim.system.generation();
        for (position, velocity) in [
            (Some([f64::INFINITY, 0.0, 0.0]), None),
            (None, Some([0.0, f64::NAN, 0.0])),
            (Some([1.0, f64::NEG_INFINITY, 0.0]), Some([f64::NAN; 3])),
        ] {
            app.error = None;
            assert!(!app.apply_body_edit(earth, BodyEdit { position, velocity, ..Default::default() }));
            assert!(app.error.as_deref().is_some_and(|e| e.contains("must be finite")), "{:?}", app.error);
            assert_eq!(app.sim.system.get(earth), Some(&before));
            assert_eq!(app.sim.system.generation(), generation, "a refused entry leaves the system unmarked");
        }
        for (mass, radius) in [(Some(f64::INFINITY), None), (Some(f64::NAN), None), (None, Some(f64::NAN)), (None, Some(f64::INFINITY))] {
            app.error = None;
            assert!(!app.apply_body_edit(earth, BodyEdit { mass, radius, ..Default::default() }));
            assert!(app.error.as_deref().is_some_and(|e| e.contains("positive") && e.contains("finite")), "{:?}", app.error);
            assert_eq!(app.sim.system.get(earth), Some(&before));
        }
        for (mass, radius) in [(Some(0.0), None), (Some(-1.0), None), (None, Some(0.0)), (None, Some(-1.0))] {
            app.error = None;
            assert!(!app.apply_body_edit(earth, BodyEdit { mass, radius, ..Default::default() }));
            assert!(app.error.is_none(), "a keystroke on the way to a number: {:?}", app.error);
            assert_eq!(app.sim.system.get(earth), Some(&before));
        }
        // A finite velocity beside a refused position is applied.
        app.error = None;
        let edit = BodyEdit { position: Some([f64::INFINITY, 0.0, 0.0]), velocity: Some([0.0, 5.0, 0.0]), ..Default::default() };
        assert!(app.apply_body_edit(earth, edit));
        let b = app.sim.system.get(earth).expect("Earth");
        assert_eq!((b.position, b.velocity), (before.position, Vec3::new(0.0, 5.0, 0.0) * u.velocity()));
        assert!(app.error.is_some());
        app.error = None;
        assert!(app.apply_body_edit(earth, BodyEdit { mass: Some(2.0 * before.mass() / u.mass), ..Default::default() }));
        assert!((app.sim.system.get(earth).unwrap().mass() / (2.0 * before.mass()) - 1.0).abs() < 1e-12);
        assert!(app.error.is_none());
        assert!(!app.apply_body_edit(earth, BodyEdit::default()), "nothing edited, nothing applied");
        // "Add a body" at an explicit state, and on an orbit of infinite inclination.
        app.new_around = None;
        let n = app.sim.system.len();
        app.new_pos = [f64::INFINITY, 0.0, 0.0];
        assert!(app.build_new_body().unwrap_err().contains("position must be finite"));
        app.new_pos = [1.0, 2.0, 3.0];
        app.new_vel = [0.0, f64::NAN, 0.0];
        assert!(app.build_new_body().unwrap_err().contains("velocity must be finite"));
        assert_eq!(app.sim.system.len(), n);
        app.new_vel = [0.0, 1.0, 0.0];
        assert!(app.build_new_body().is_ok());
        app.new_around = app.sim.system.find("Sun").map(|b| b.id());
        app.new_i = f64::INFINITY;
        assert!(app.build_new_body().unwrap_err().contains("inclination must be a finite angle"));
        assert_eq!(app.sim.system.len(), n + 1);
        // The panel's launches, from a point and from infinity.
        let trackers = app.sim.trackers.len();
        app.spawn = Some(Vec3::X * u.length);
        app.p_v_inf = f64::INFINITY;
        app.error = None;
        app.launch_from_spawn();
        assert!(app.error.as_deref().is_some_and(|e| e.contains("finite position and velocity")), "{:?}", app.error);
        app.spawn = None;
        app.error = None;
        app.launch_from_infinity();
        assert!(app.error.as_deref().is_some_and(|e| e.contains("excess speed must be positive and finite")), "{:?}", app.error);
        assert_eq!(app.sim.trackers.len(), trackers);
        assert!(!app.running);
        assert!(app.sim.system.bodies().iter().all(|b| b.position.is_finite() && b.velocity.is_finite()));
        // The trail span.
        app.error = None;
        let span = app.trail_span;
        for bad in [f64::INFINITY, f64::NAN] {
            app.trail_span = bad;
            app.trail_span_edited(span);
            assert_eq!(app.trail_span, span, "{bad}");
            assert!(app.error.as_deref().is_some_and(|e| e.contains("trail span must be a finite time")), "{bad}: {:?}", app.error);
            app.error = None;
        }
        app.trail_span = -2.0;
        app.trail_span_edited(span);
        assert_eq!((app.trail_span, app.error.is_none()), (1e-9, true));
        app.trail_span = 3.0;
        app.trail_span_edited(span);
        assert_eq!(app.trail_span, 3.0);
    }
}
