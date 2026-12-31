//! Fixed graph of the standard 19-hex board: tiles, vertices (intersections), and edges.
//!
//! A vertex is identified by the 3 hex positions (on-board or off-board) that touch it, and an
//! edge by its 2 hex positions. This makes the 12 board symmetries exact index permutations.

use std::collections::HashMap;
use std::sync::OnceLock;

pub const NUM_TILES: usize = 19;
pub const NUM_VERTICES: usize = 54;
pub const NUM_EDGES: usize = 72;

type Cube = [i8; 3];

const DIRS: [Cube; 6] = [[1, -1, 0], [1, 0, -1], [0, 1, -1], [-1, 1, 0], [-1, 0, 1], [0, -1, 1]];

fn add(a: Cube, b: Cube) -> Cube {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn rotate(c: Cube) -> Cube {
    [-c[2], -c[0], -c[1]]
}

fn reflect(c: Cube) -> Cube {
    [c[0], c[2], c[1]]
}

/// Doubled pixel coordinates of a hex centre (pointy-top): x in units of sqrt(3)/2, y in units of 1/2.
fn centre2(c: Cube) -> (i32, i32) {
    (2 * c[0] as i32 + c[2] as i32, 3 * c[2] as i32)
}

fn sorted3(mut k: [Cube; 3]) -> [Cube; 3] {
    k.sort();
    k
}

fn sorted2(mut k: [Cube; 2]) -> [Cube; 2] {
    k.sort();
    k
}

/// Index permutation for one board symmetry: `tile[old] = new`, and so on.
#[derive(Clone, Debug)]
pub struct Symmetry {
    pub tile: [u8; NUM_TILES],
    pub vertex: [u8; NUM_VERTICES],
    pub edge: [u8; NUM_EDGES],
}

#[derive(Debug)]
pub struct Topology {
    pub tile_cube: [Cube; NUM_TILES],
    pub tile_vertices: [[u8; 6]; NUM_TILES],
    pub tile_edges: [[u8; 6]; NUM_TILES],
    pub tile_neighbors: Vec<Vec<u8>>,
    pub vertex_tiles: Vec<Vec<u8>>,
    pub vertex_neighbors: Vec<Vec<u8>>,
    pub vertex_edges: Vec<Vec<u8>>,
    pub edge_vertices: [[u8; 2]; NUM_EDGES],
    pub edge_tiles: Vec<Vec<u8>>,
    /// Coastal edges ordered clockwise from the top, used for harbor positions.
    pub coastal_edges: Vec<u8>,
    pub tile_xy: [[f32; 2]; NUM_TILES],
    pub vertex_xy: [[f32; 2]; NUM_VERTICES],
    pub symmetries: Vec<Symmetry>,
    vertex_keys: Vec<[Cube; 3]>,
    edge_keys: Vec<[Cube; 2]>,
}

static TOPOLOGY: OnceLock<Topology> = OnceLock::new();

pub fn topology() -> &'static Topology {
    TOPOLOGY.get_or_init(build)
}

fn build() -> Topology {
    let mut tiles: Vec<Cube> = Vec::new();
    for x in -2i8..=2 {
        for y in -2i8..=2 {
            let z = -x - y;
            if z.abs() <= 2 {
                tiles.push([x, y, z]);
            }
        }
    }
    tiles.sort_by_key(|&c| {
        let (px, py) = centre2(c);
        (py, px)
    });
    assert_eq!(tiles.len(), NUM_TILES);
    let tile_index: HashMap<Cube, u8> = tiles.iter().enumerate().map(|(i, &c)| (c, i as u8)).collect();

    let mut vkeys: Vec<[Cube; 3]> = Vec::new();
    let mut ekeys: Vec<[Cube; 2]> = Vec::new();
    for &t in &tiles {
        for i in 0..6 {
            let a = add(t, DIRS[i]);
            let b = add(t, DIRS[(i + 1) % 6]);
            let vk = sorted3([t, a, b]);
            if !vkeys.contains(&vk) {
                vkeys.push(vk);
            }
            let ek = sorted2([t, a]);
            if !ekeys.contains(&ek) {
                ekeys.push(ek);
            }
        }
    }
    let vkey_pos = |k: &[Cube; 3]| {
        let mut sx = 0;
        let mut sy = 0;
        for &c in k {
            let (x, y) = centre2(c);
            sx += x;
            sy += y;
        }
        (sy, sx)
    };
    let ekey_pos = |k: &[Cube; 2]| {
        let (x0, y0) = centre2(k[0]);
        let (x1, y1) = centre2(k[1]);
        (y0 + y1, x0 + x1)
    };
    vkeys.sort_by_key(vkey_pos);
    ekeys.sort_by_key(ekey_pos);
    assert_eq!(vkeys.len(), NUM_VERTICES);
    assert_eq!(ekeys.len(), NUM_EDGES);
    let vindex: HashMap<[Cube; 3], u8> = vkeys.iter().enumerate().map(|(i, &k)| (k, i as u8)).collect();
    let eindex: HashMap<[Cube; 2], u8> = ekeys.iter().enumerate().map(|(i, &k)| (k, i as u8)).collect();

    let mut tile_vertices = [[0u8; 6]; NUM_TILES];
    let mut tile_edges = [[0u8; 6]; NUM_TILES];
    let mut tile_neighbors = vec![Vec::new(); NUM_TILES];
    for (ti, &t) in tiles.iter().enumerate() {
        for i in 0..6 {
            let a = add(t, DIRS[i]);
            let b = add(t, DIRS[(i + 1) % 6]);
            tile_vertices[ti][i] = vindex[&sorted3([t, a, b])];
            tile_edges[ti][i] = eindex[&sorted2([t, a])];
            if let Some(&n) = tile_index.get(&a) {
                tile_neighbors[ti].push(n);
            }
        }
    }

    let mut vertex_tiles = vec![Vec::new(); NUM_VERTICES];
    for (vi, k) in vkeys.iter().enumerate() {
        for c in k {
            if let Some(&t) = tile_index.get(c) {
                vertex_tiles[vi].push(t);
            }
        }
    }

    let mut edge_vertices = [[0u8; 2]; NUM_EDGES];
    let mut edge_tiles = vec![Vec::new(); NUM_EDGES];
    let mut vertex_edges = vec![Vec::new(); NUM_VERTICES];
    let mut vertex_neighbors = vec![Vec::new(); NUM_VERTICES];
    for (ei, k) in ekeys.iter().enumerate() {
        // The two vertices of edge {a, b} are {a, b, c} for the 2 hexes c adjacent to both.
        let mut ends = Vec::new();
        for d in DIRS {
            let c = add(k[0], d);
            let diff = [c[0] - k[1][0], c[1] - k[1][1], c[2] - k[1][2]];
            if DIRS.contains(&diff) {
                if let Some(&v) = vindex.get(&sorted3([k[0], k[1], c])) {
                    ends.push(v);
                }
            }
        }
        assert_eq!(ends.len(), 2, "edge {ei} must have 2 vertices");
        ends.sort();
        edge_vertices[ei] = [ends[0], ends[1]];
        for c in k {
            if let Some(&t) = tile_index.get(c) {
                edge_tiles[ei].push(t);
            }
        }
        for &v in &ends {
            vertex_edges[v as usize].push(ei as u8);
        }
        vertex_neighbors[ends[0] as usize].push(ends[1]);
        vertex_neighbors[ends[1] as usize].push(ends[0]);
    }

    let s3 = 3f32.sqrt() / 2.0;
    let mut tile_xy = [[0f32; 2]; NUM_TILES];
    for (i, &t) in tiles.iter().enumerate() {
        let (x, y) = centre2(t);
        tile_xy[i] = [x as f32 * s3, y as f32 * 0.5];
    }
    let mut vertex_xy = [[0f32; 2]; NUM_VERTICES];
    for (i, k) in vkeys.iter().enumerate() {
        let (sy, sx) = vkey_pos(k);
        vertex_xy[i] = [sx as f32 * s3 / 3.0, sy as f32 * 0.5 / 3.0];
    }

    let mut coastal: Vec<u8> = (0..NUM_EDGES as u8).filter(|&e| edge_tiles[e as usize].len() == 1).collect();
    assert_eq!(coastal.len(), 30);
    coastal.sort_by(|&a, &b| {
        let ang = |e: u8| {
            let [v0, v1] = edge_vertices[e as usize];
            let x = vertex_xy[v0 as usize][0] + vertex_xy[v1 as usize][0];
            let y = vertex_xy[v0 as usize][1] + vertex_xy[v1 as usize][1];
            // Clockwise from the top (screen y grows downward).
            let mut a = x.atan2(-y);
            if a < -1e-6 {
                a += std::f32::consts::TAU;
            }
            a
        };
        ang(a).partial_cmp(&ang(b)).unwrap()
    });

    let mut symmetries = Vec::with_capacity(12);
    for refl in [false, true] {
        for rot in 0..6 {
            let f = |c: Cube| {
                let mut c = if refl { reflect(c) } else { c };
                for _ in 0..rot {
                    c = rotate(c);
                }
                c
            };
            let mut sym = Symmetry { tile: [0; NUM_TILES], vertex: [0; NUM_VERTICES], edge: [0; NUM_EDGES] };
            for (i, &t) in tiles.iter().enumerate() {
                sym.tile[i] = tile_index[&f(t)];
            }
            for (i, k) in vkeys.iter().enumerate() {
                sym.vertex[i] = vindex[&sorted3([f(k[0]), f(k[1]), f(k[2])])];
            }
            for (i, k) in ekeys.iter().enumerate() {
                sym.edge[i] = eindex[&sorted2([f(k[0]), f(k[1])])];
            }
            symmetries.push(sym);
        }
    }

    let mut tile_cube = [[0i8; 3]; NUM_TILES];
    tile_cube.copy_from_slice(&tiles);

    Topology {
        tile_cube,
        tile_vertices,
        tile_edges,
        tile_neighbors,
        vertex_tiles,
        vertex_neighbors,
        vertex_edges,
        edge_vertices,
        edge_tiles,
        coastal_edges: coastal,
        tile_xy,
        vertex_xy,
        symmetries,
        vertex_keys: vkeys,
        edge_keys: ekeys,
    }
}

impl Topology {
    pub fn vertex_key(&self, v: usize) -> [[i8; 3]; 3] {
        self.vertex_keys[v]
    }

    pub fn edge_key(&self, e: usize) -> [[i8; 3]; 2] {
        self.edge_keys[e]
    }

    pub fn tile_by_cube(&self, c: [i8; 3]) -> Option<usize> {
        self.tile_cube.iter().position(|&t| t == c)
    }

    pub fn vertex_by_key(&self, k: [[i8; 3]; 3]) -> Option<usize> {
        let k = sorted3(k);
        self.vertex_keys.iter().position(|&x| x == k)
    }

    pub fn edge_by_key(&self, k: [[i8; 3]; 2]) -> Option<usize> {
        let k = sorted2(k);
        self.edge_keys.iter().position(|&x| x == k)
    }

    pub fn edge_between(&self, a: usize, b: usize) -> Option<usize> {
        self.vertex_edges[a].iter().copied().find(|&e| {
            let [x, y] = self.edge_vertices[e as usize];
            (x as usize == a && y as usize == b) || (x as usize == b && y as usize == a)
        }).map(|e| e as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_and_degrees() {
        let t = topology();
        assert!(t.vertex_tiles.iter().all(|v| (1..=3).contains(&v.len())));
        assert!(t.vertex_neighbors.iter().all(|v| (2..=3).contains(&v.len())));
        assert_eq!(t.vertex_tiles.iter().map(|v| v.len()).sum::<usize>(), 19 * 6);
        assert_eq!(t.symmetries.len(), 12);
        let coastal_vertices = t.vertex_tiles.iter().filter(|v| v.len() < 3).count();
        assert_eq!(coastal_vertices, 30);
    }

    #[test]
    fn symmetries_preserve_adjacency() {
        let t = topology();
        for s in &t.symmetries {
            for e in 0..NUM_EDGES {
                let [a, b] = t.edge_vertices[e];
                let ne = s.edge[e] as usize;
                let [na, nb] = t.edge_vertices[ne];
                let mapped = [s.vertex[a as usize], s.vertex[b as usize]];
                assert!(mapped == [na, nb] || mapped == [nb, na]);
            }
            for ti in 0..NUM_TILES {
                let nt = s.tile[ti] as usize;
                let mut a: Vec<u8> = t.tile_vertices[ti].iter().map(|&v| s.vertex[v as usize]).collect();
                let mut b = t.tile_vertices[nt].to_vec();
                a.sort();
                b.sort();
                assert_eq!(a, b);
            }
        }
    }
}
