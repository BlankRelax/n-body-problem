//! Barnes–Hut octree (Barnes & Hut, *Nature* 324, 446, 1986).
//!
//! The tree is rebuilt for every force evaluation (building is O(N log N)
//! and cheap next to the traversal), in an arena that the caller keeps from
//! one evaluation to the next ([`Scratch`]) so that nothing is allocated
//! once it has grown to size. Nodes are stored in that flat arena; the eight
//! children of a node occupy consecutive slots so a node only stores the
//! index of its first child, with a bit for each child that holds a body,
//! so that opening a node puts just those on the stack without reading the
//! eight children themselves. Bodies that fall into the same leaf past the
//! maximum depth (coincident or nearly so) are kept in an intrusive linked
//! list and summed directly, so the tree never recurses infinitely.
//!
//! The multipole acceptance criterion is the classic `s / d < θ` with `s`
//! the node width and `d` the distance to the node's centre of mass; only
//! the monopole term is kept. With θ = 0.5 the typical relative force error
//! is ~1e-2, with θ = 0.3 ~1e-3; θ = 0 reproduces direct summation exactly.
//! A node that contains the body itself is always opened, whatever θ: the
//! body and the node's centre of mass both lie inside the cube, whose
//! diagonal is `s √3`, so for θ > 1/√3 the distance test alone could accept
//! it and the body would feel its own mass.
//!
//! Each body's traversal reads the finished tree and writes only its own
//! acceleration, so with the crate's `parallel` feature the traversal of a
//! large system is spread over rayon's thread pool, every thread with its
//! own stack. A body's terms are still summed in the same order on
//! whichever thread, so the result equals the one-thread traversal bit for
//! bit. The tree is built on one thread either way.

use crate::vector::Vec3;

const NONE: u32 = u32::MAX;
const MAX_DEPTH: u32 = 48;

#[derive(Debug, Clone)]
struct Node {
    centre: Vec3,
    half: f64,
    mass: f64,
    /// Mass-weighted position sum during construction, centre of mass after.
    com: Vec3,
    first_child: u32,
    /// Head of the body list for a leaf.
    body: u32,
    count: u32,
    /// Bit `o` is set when child `o` holds a body (internal nodes only).
    occupied: u8,
}

impl Node {
    fn empty(centre: Vec3, half: f64) -> Node {
        Node { centre, half, mass: 0.0, com: Vec3::ZERO, first_child: NONE, body: NONE, count: 0, occupied: 0 }
    }

    #[inline]
    fn is_leaf(&self) -> bool {
        self.first_child == NONE
    }
}

#[derive(Debug, Clone, Default)]
pub struct Octree {
    nodes: Vec<Node>,
    /// `next[b]` links bodies sharing a leaf.
    next: Vec<u32>,
}

/// What a caller keeps between evaluations: the tree's arena and the
/// traversal stack. Both grow to the size the system needs on the first
/// evaluation and are reused unchanged afterwards.
#[derive(Debug, Clone, Default)]
pub struct Scratch {
    tree: Octree,
    stack: Vec<u32>,
}

impl Scratch {
    /// The tree as the last evaluation left it.
    pub fn tree(&self) -> &Octree {
        &self.tree
    }

    /// Every body's acceleration from the tree as it stands, summed on the
    /// calling thread with the kept stack.
    fn traverse(&mut self, pos: &[Vec3], mass: &[f64], g: f64, softening: f64, theta: f64, out: &mut [Vec3]) {
        let walk = self.tree.walk(g, softening, theta);
        for (i, a) in out.iter_mut().enumerate() {
            *a = walk.acceleration_on(i, pos, mass, &mut self.stack);
        }
    }
}

/// With the `parallel` feature, systems with at least this many bodies are
/// traversed on the thread pool; smaller ones stay on the calling thread,
/// whose whole evaluation takes about as long as waking the pool (measured
/// on a four-core machine: the two paths take the same time at 250–300
/// bodies, and at 500 the pool is twice as fast).
#[cfg(feature = "parallel")]
const PARALLEL_MIN_BODIES: usize = 256;

/// Bodies handed to a thread at a time when traversing in parallel.
#[cfg(feature = "parallel")]
const PARALLEL_CHUNK: usize = 64;

#[inline]
fn octant(centre: Vec3, p: Vec3) -> usize {
    (p.x >= centre.x) as usize | ((p.y >= centre.y) as usize) << 1 | ((p.z >= centre.z) as usize) << 2
}

impl Octree {
    /// An empty tree with no arena; [`rebuild`](Self::rebuild) fills it.
    pub fn new() -> Octree {
        Octree::default()
    }

    /// Build the tree over `pos` and `mass` from scratch.
    pub fn build(pos: &[Vec3], mass: &[f64]) -> Octree {
        let mut tree = Octree::new();
        tree.rebuild(pos, mass);
        tree
    }

    /// Rebuild the tree over `pos` and `mass`, reusing the arena of the
    /// previous build (nothing is allocated once it is large enough).
    pub fn rebuild(&mut self, pos: &[Vec3], mass: &[f64]) {
        let n = pos.len();
        let mut lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut hi = -lo;
        for p in pos {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let (centre, half) = if n == 0 {
            (Vec3::ZERO, 1.0)
        } else {
            let c = (lo + hi) * 0.5;
            let extent = (hi - lo).max_abs_component();
            // Slight inflation so that points on the boundary are strictly inside.
            (c, (0.5 * extent * (1.0 + 1e-9)).max(f64::MIN_POSITIVE * 1e10).max(1e-300))
        };
        self.nodes.clear();
        // Every subdivision adds eight nodes and a random point set needs
        // about half a subdivision per body, so the finished tree has about
        // 4N nodes; room for them up front saves growing the arena mid-build.
        self.nodes.reserve(4 * n + 8);
        self.next.clear();
        self.next.resize(n, NONE);
        self.nodes.push(Node::empty(centre, half));
        for b in 0..n {
            self.insert(0, b, 0, pos, mass);
        }
        for node in &mut self.nodes {
            if node.mass > 0.0 {
                node.com /= node.mass;
            } else {
                // Only massless bodies, or none: the node adds nothing to
                // any acceleration wherever it is put, and an internal node
                // has no first body to put it at, so it sits at its centre.
                node.com = node.centre;
            }
        }
    }

    fn subdivide(&mut self, n: usize) -> u32 {
        let first = self.nodes.len() as u32;
        let centre = self.nodes[n].centre;
        let h = self.nodes[n].half * 0.5;
        for o in 0..8 {
            let c = Vec3::new(
                centre.x + if o & 1 != 0 { h } else { -h },
                centre.y + if o & 2 != 0 { h } else { -h },
                centre.z + if o & 4 != 0 { h } else { -h },
            );
            self.nodes.push(Node::empty(c, h));
        }
        self.nodes[n].first_child = first;
        first
    }

    fn insert(&mut self, n: usize, b: usize, depth: u32, pos: &[Vec3], mass: &[f64]) {
        let p = pos[b];
        let m = mass[b];
        {
            let node = &mut self.nodes[n];
            node.mass += m;
            node.com += p * m;
            node.count += 1;
        }
        if self.nodes[n].is_leaf() {
            if self.nodes[n].count == 1 {
                self.nodes[n].body = b as u32;
                self.next[b] = NONE;
                return;
            }
            if depth >= MAX_DEPTH {
                self.next[b] = self.nodes[n].body;
                self.nodes[n].body = b as u32;
                return;
            }
            let first = self.subdivide(n) as usize;
            let centre = self.nodes[n].centre;
            let mut cur = self.nodes[n].body;
            self.nodes[n].body = NONE;
            while cur != NONE {
                let nxt = self.next[cur as usize];
                let o = octant(centre, pos[cur as usize]);
                self.nodes[n].occupied |= 1 << o;
                self.insert(first + o, cur as usize, depth + 1, pos, mass);
                cur = nxt;
            }
            let o = octant(centre, p);
            self.nodes[n].occupied |= 1 << o;
            self.insert(first + o, b, depth + 1, pos, mass);
        } else {
            let centre = self.nodes[n].centre;
            let first = self.nodes[n].first_child as usize;
            let o = octant(centre, p);
            self.nodes[n].occupied |= 1 << o;
            self.insert(first + o, b, depth + 1, pos, mass);
        }
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// The tree with the constants of one evaluation, ready to be walked
    /// for each body in turn.
    pub fn walk(&self, g: f64, softening: f64, theta: f64) -> Walk<'_> {
        Walk { tree: self, g, eps2: softening * softening, theta }
    }
}

/// An [`Octree`] with `G`, the softening and the opening angle of one
/// evaluation, which are the same for every body it is walked for.
#[derive(Debug, Clone, Copy)]
pub struct Walk<'a> {
    tree: &'a Octree,
    g: f64,
    eps2: f64,
    theta: f64,
}

impl Walk<'_> {
    /// Softened acceleration on body `i`, with `stack` as the traversal stack.
    pub fn acceleration_on(&self, i: usize, pos: &[Vec3], mass: &[f64], stack: &mut Vec<u32>) -> Vec3 {
        let Walk { tree, g, eps2, theta } = *self;
        let pi = pos[i];
        let mut acc = Vec3::ZERO;
        stack.clear();
        stack.push(0);
        while let Some(n) = stack.pop() {
            let node = &tree.nodes[n as usize];
            if node.count == 0 {
                continue;
            }
            if node.is_leaf() {
                let mut cur = node.body;
                while cur != NONE {
                    let j = cur as usize;
                    if j != i {
                        let d = pos[j] - pi;
                        let r2 = d.norm_sq() + eps2;
                        if r2 > 0.0 {
                            acc += d * (g * mass[j] / (r2 * r2.sqrt()));
                        }
                    }
                    cur = tree.next[j];
                }
                continue;
            }
            let d = node.com - pi;
            let dist2 = d.norm_sq();
            let s = 2.0 * node.half;
            // Never accept a node the body itself lies in (see the module doc).
            let inside = (pi - node.centre).max_abs_component() <= node.half;
            if !inside && s * s < theta * theta * dist2 {
                let r2 = dist2 + eps2;
                acc += d * (g * node.mass / (r2 * r2.sqrt()));
            } else {
                // The children that hold a body (about half of them, in a
                // random cloud), lowest first, read off the node's own
                // bits: the eight children lie on eight further cache
                // lines, and about half would be read only to be found
                // empty.
                let mut occupied = node.occupied;
                while occupied != 0 {
                    stack.push(node.first_child + occupied.trailing_zeros());
                    occupied &= occupied - 1;
                }
            }
        }
        acc
    }
}

/// Barnes–Hut accelerations of every body, with a tree built for the call.
pub fn accelerations(pos: &[Vec3], mass: &[f64], g: f64, softening: f64, theta: f64, out: &mut Vec<Vec3>) {
    accelerations_with(&mut Scratch::default(), pos, mass, g, softening, theta, out);
}

/// Barnes–Hut accelerations of every body, rebuilding the tree in
/// `scratch`'s arena so that repeated evaluations allocate nothing.
pub fn accelerations_with(scratch: &mut Scratch, pos: &[Vec3], mass: &[f64], g: f64, softening: f64, theta: f64, out: &mut Vec<Vec3>) {
    let n = pos.len();
    out.clear();
    out.resize(n, Vec3::ZERO);
    if n < 2 {
        return;
    }
    scratch.tree.rebuild(pos, mass);
    #[cfg(feature = "parallel")]
    {
        if n >= PARALLEL_MIN_BODIES {
            use rayon::prelude::*;
            let walk = scratch.tree.walk(g, softening, theta);
            out.par_iter_mut()
                .enumerate()
                .with_min_len(PARALLEL_CHUNK)
                .for_each_init(|| Vec::with_capacity(64), |stack, (i, a)| *a = walk.acceleration_on(i, pos, mass, stack));
            return;
        }
    }
    scratch.traverse(pos, mass, g, softening, theta, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::force::direct;
    use rand::{Rng, SeedableRng};

    fn cloud(n: usize, seed: u64) -> (Vec<Vec3>, Vec<f64>) {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let pos = (0..n).map(|_| Vec3::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0))).collect();
        let mass = (0..n).map(|_| rng.gen_range(0.1..1.0)).collect();
        (pos, mass)
    }

    #[test]
    fn theta_zero_matches_direct_summation() {
        let (pos, mass) = cloud(300, 1);
        let (mut a_bh, mut a_d) = (Vec::new(), Vec::new());
        accelerations(&pos, &mass, 1.0, 0.01, 0.0, &mut a_bh);
        direct::accelerations(&pos, &mass, 1.0, 0.01, &mut a_d);
        for (x, y) in a_bh.iter().zip(&a_d) {
            assert!((*x - *y).norm() < 1e-9 * y.norm().max(1.0));
        }
    }

    #[test]
    fn small_theta_is_accurate() {
        let (pos, mass) = cloud(2000, 2);
        let (mut a_bh, mut a_d) = (Vec::new(), Vec::new());
        accelerations(&pos, &mass, 1.0, 0.02, 0.5, &mut a_bh);
        direct::accelerations(&pos, &mass, 1.0, 0.02, &mut a_d);
        let mut worst: f64 = 0.0;
        let mut rms = 0.0;
        for (x, y) in a_bh.iter().zip(&a_d) {
            let rel = (*x - *y).norm() / y.norm();
            worst = worst.max(rel);
            rms += rel * rel;
        }
        rms = (rms / pos.len() as f64).sqrt();
        assert!(rms < 1e-2, "rms relative error {rms}");
        assert!(worst < 0.2, "worst relative error {worst}");
    }

    /// With θ > 1/√3 the distance test alone can accept a node that the body
    /// itself lies in, and the body then feels its own mass. A light body in
    /// one corner of the root cube and one a thousand times heavier in the
    /// opposite corner put the root's centre of mass 0.999 of the diagonal
    /// away from the light body, which passes `s/d < 0.7`; the root must be
    /// opened all the same, giving direct summation exactly.
    #[test]
    fn a_node_containing_the_body_is_never_accepted() {
        let pos = vec![Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0)];
        let mass = vec![1.0, 1000.0];
        let (mut a_bh, mut a_d) = (Vec::new(), Vec::new());
        accelerations(&pos, &mass, 1.0, 0.0, 0.7, &mut a_bh);
        direct::accelerations(&pos, &mass, 1.0, 0.0, &mut a_d);
        for (x, y) in a_bh.iter().zip(&a_d) {
            assert!((*x - *y).norm() <= 1e-12 * y.norm(), "{x:?} vs {y:?}");
        }
    }

    /// A tree rebuilt in a kept arena gives the same accelerations, to the
    /// bit, as one built afresh, and once the arena and the traversal stack
    /// have grown to the size the cloud needs, later evaluations (here one
    /// on a rescaled cloud, whose tree differs, and one back on the
    /// original) allocate nothing: the capacities do not change.
    #[test]
    fn a_reused_tree_matches_a_fresh_one_and_allocates_nothing() {
        let (pos, mass) = cloud(2000, 4);
        let moved: Vec<Vec3> = pos.iter().map(|p| *p * 1.1 + Vec3::new(0.3, -0.2, 0.1)).collect();
        let mut scratch = Scratch::default();
        let (mut fresh, mut reused) = (Vec::new(), Vec::new());
        accelerations_with(&mut scratch, &pos, &mass, 1.0, 0.02, 0.5, &mut fresh);
        assert!(scratch.tree.nodes.len() > 2 * pos.len(), "{} nodes", scratch.tree.nodes.len());
        let capacities = (scratch.tree.nodes.capacity(), scratch.tree.next.capacity(), scratch.stack.capacity());
        accelerations_with(&mut scratch, &moved, &mass, 1.0, 0.02, 0.5, &mut reused);
        accelerations_with(&mut scratch, &pos, &mass, 1.0, 0.02, 0.5, &mut reused);
        assert_eq!(reused, fresh);
        assert_eq!((scratch.tree.nodes.capacity(), scratch.tree.next.capacity(), scratch.stack.capacity()), capacities);
        accelerations(&pos, &mass, 1.0, 0.02, 0.5, &mut reused);
        assert_eq!(reused, fresh);
        assert_eq!(Octree::build(&pos, &mass).node_count(), scratch.tree().node_count());
    }

    /// With the `parallel` feature a 1000-body cloud is traversed on the
    /// thread pool; the sum for each body is still taken in the same order,
    /// so the accelerations must equal the one-thread traversal's bit for
    /// bit (without the feature both calls take the same path).
    #[test]
    fn parallel_traversal_matches_the_serial_one_exactly() {
        let (pos, mass) = cloud(1000, 5);
        #[cfg(feature = "parallel")]
        assert!(pos.len() >= PARALLEL_MIN_BODIES);
        let mut scratch = Scratch::default();
        let mut pooled = Vec::new();
        accelerations_with(&mut scratch, &pos, &mass, 1.0, 0.02, 0.5, &mut pooled);
        let mut serial = vec![Vec3::ZERO; pos.len()];
        scratch.traverse(&pos, &mass, 1.0, 0.02, 0.5, &mut serial);
        assert_eq!(pooled, serial);
        assert!(pooled.iter().all(|a| a.norm() > 0.0));
    }

    /// Bodies of no mass pull on nothing, and a tree over them must still
    /// build. An internal node whose bodies are all massless has no first
    /// body to put its centre of mass at (only a leaf has one), and
    /// indexing that absent body panicked; such a node sits at its own
    /// centre now, which nothing reads, since a node of no mass adds
    /// nothing wherever it is placed. The massless bodies feel the massive
    /// ones as direct summation has it, the massive ones feel nothing from
    /// them, and a cloud of massless bodies alone feels nothing at all.
    #[test]
    fn massless_bodies_build_a_tree_and_pull_on_nothing() {
        let (pos, mut mass) = cloud(60, 8);
        for m in mass.iter_mut().take(50) {
            *m = 0.0;
        }
        let (mut a_bh, mut a_d) = (Vec::new(), Vec::new());
        accelerations(&pos, &mass, 1.0, 0.0, 0.0, &mut a_bh);
        direct::accelerations(&pos, &mass, 1.0, 0.0, &mut a_d);
        for (x, y) in a_bh.iter().zip(&a_d) {
            assert!((*x - *y).norm() <= 1e-9 * y.norm(), "{x:?} vs {y:?}");
        }
        assert!(a_bh[..50].iter().all(|a| a.norm() > 0.0) && a_bh[50..].iter().all(|a| a.norm() > 0.0));
        accelerations(&pos, &mass, 1.0, 0.02, 0.5, &mut a_bh);
        assert!(a_bh.iter().all(|a| a.is_finite()));
        let none = vec![0.0; pos.len()];
        accelerations(&pos, &none, 1.0, 0.0, 0.5, &mut a_bh);
        assert!(a_bh.iter().all(|a| *a == Vec3::ZERO), "{a_bh:?}");
    }

    #[test]
    fn coincident_bodies_terminate() {
        let pos = vec![Vec3::ZERO; 5];
        let mass = vec![1.0; 5];
        let mut a = Vec::new();
        accelerations(&pos, &mass, 1.0, 0.0, 0.5, &mut a);
        assert!(a.iter().all(|v| v.is_finite()));
    }
}
