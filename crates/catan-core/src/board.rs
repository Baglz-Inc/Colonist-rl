use crate::rng::Rng;
use crate::topology::{topology, NUM_TILES, NUM_VERTICES};
use serde::{Deserialize, Serialize};

pub const WOOD: usize = 0;
pub const BRICK: usize = 1;
pub const SHEEP: usize = 2;
pub const WHEAT: usize = 3;
pub const ORE: usize = 4;
pub const DESERT: u8 = 5;
pub const RES_NAMES: [&str; 5] = ["wood", "brick", "sheep", "wheat", "ore"];

/// Harbor kinds 0..5 are 2:1 harbors for that resource; this value is the 3:1 harbor.
pub const PORT_GENERIC: u8 = 5;
pub const NO_PORT: u8 = 255;

/// Coastal edge positions for the 9 harbors (index into `Topology::coastal_edges`).
const PORT_SLOTS: [usize; 9] = [0, 3, 7, 10, 13, 17, 20, 23, 27];

pub fn pips(num: u8) -> u8 {
    match num {
        2 | 12 => 1,
        3 | 11 => 2,
        4 | 10 => 3,
        5 | 9 => 4,
        6 | 8 => 5,
        _ => 0,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Board {
    /// Resource of each tile (0..5), or `DESERT`.
    pub tile_res: [u8; NUM_TILES],
    /// Dice number of each tile, 0 for the desert.
    pub tile_num: [u8; NUM_TILES],
    /// Harbors as (edge, kind).
    pub ports: Vec<(u8, u8)>,
    /// Harbor kind at each vertex, or `NO_PORT`.
    pub vertex_port: Vec<u8>,
}

impl Board {
    pub fn random(rng: &mut Rng) -> Board {
        let topo = topology();
        let mut res: Vec<u8> = Vec::with_capacity(NUM_TILES);
        for (r, n) in [(WOOD, 4), (BRICK, 3), (SHEEP, 4), (WHEAT, 4), (ORE, 3)] {
            res.extend(std::iter::repeat(r as u8).take(n));
        }
        res.push(DESERT);
        rng.shuffle(&mut res);

        let base_nums: [u8; 18] = [2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12];
        let mut tile_num = [0u8; NUM_TILES];
        // Colonist does not put two red numbers (6 and 8) next to each other.
        loop {
            let mut nums = base_nums.to_vec();
            rng.shuffle(&mut nums);
            let mut it = nums.into_iter();
            for t in 0..NUM_TILES {
                tile_num[t] = if res[t] == DESERT { 0 } else { it.next().unwrap() };
            }
            let red = |n: u8| n == 6 || n == 8;
            let ok = (0..NUM_TILES).all(|t| {
                !red(tile_num[t]) || topo.tile_neighbors[t].iter().all(|&n| !red(tile_num[n as usize]))
            });
            if ok {
                break;
            }
        }

        let mut kinds: Vec<u8> = vec![0, 1, 2, 3, 4, PORT_GENERIC, PORT_GENERIC, PORT_GENERIC, PORT_GENERIC];
        rng.shuffle(&mut kinds);
        let ports: Vec<(u8, u8)> = PORT_SLOTS.iter().zip(kinds).map(|(&s, k)| (topo.coastal_edges[s], k)).collect();

        let mut tile_res = [0u8; NUM_TILES];
        tile_res.copy_from_slice(&res);
        Board::from_parts(tile_res, tile_num, ports)
    }

    pub fn from_parts(tile_res: [u8; NUM_TILES], tile_num: [u8; NUM_TILES], ports: Vec<(u8, u8)>) -> Board {
        let topo = topology();
        let mut vertex_port = vec![NO_PORT; NUM_VERTICES];
        for &(e, k) in &ports {
            for v in topo.edge_vertices[e as usize] {
                vertex_port[v as usize] = k;
            }
        }
        Board { tile_res, tile_num, ports, vertex_port }
    }

    pub fn desert(&self) -> usize {
        self.tile_res.iter().position(|&r| r == DESERT).unwrap_or(0)
    }

    /// Production pips per resource at a vertex.
    pub fn vertex_pips(&self, v: usize) -> [u8; 5] {
        let mut out = [0u8; 5];
        for &t in &topology().vertex_tiles[v] {
            let t = t as usize;
            if self.tile_res[t] != DESERT {
                out[self.tile_res[t] as usize] += pips(self.tile_num[t]);
            }
        }
        out
    }

    /// Total pips per resource on the whole board.
    pub fn resource_pips(&self) -> [u32; 5] {
        let mut out = [0u32; 5];
        for t in 0..NUM_TILES {
            if self.tile_res[t] != DESERT {
                out[self.tile_res[t] as usize] += pips(self.tile_num[t]) as u32;
            }
        }
        out
    }
}
