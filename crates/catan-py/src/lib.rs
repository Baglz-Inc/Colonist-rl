#![recursion_limit = "256"]

use catan_bots::insights::{self, InsightConfig};
use catan_bots::params::{self, Params};
use catan_bots::search::{self, SearchConfig};
use catan_bots::Bot;
use catan_core::action::*;
use catan_core::obs::{self, EDGE_LEN, GLOBAL_F, PRIV_F, TILE_LEN, VERTEX_LEN};
use catan_core::topology::{topology, NUM_EDGES, NUM_TILES, NUM_VERTICES};
use catan_core::{Board, Config, Game, Phase, Rng, NUM_ACTIONS, NUM_TOTAL_ACTIONS};
use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

const OBS_LEN: usize = TILE_LEN + VERTEX_LEN + EDGE_LEN + GLOBAL_F + PRIV_F;

fn encode_into(g: &Game, seat: usize, out: &mut [f32]) {
    let (t, rest) = out.split_at_mut(TILE_LEN);
    let (v, rest) = rest.split_at_mut(VERTEX_LEN);
    let (e, rest) = rest.split_at_mut(EDGE_LEN);
    let (gl, p) = rest.split_at_mut(GLOBAL_F);
    obs::encode(g, seat, t, v, e, gl, p);
}

/// Split flat observations into named numpy arrays.
fn obs_dict<'py>(py: Python<'py>, flat: Vec<f32>, masks: Vec<bool>, n: usize) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    let mut t = Vec::with_capacity(n * TILE_LEN);
    let mut v = Vec::with_capacity(n * VERTEX_LEN);
    let mut e = Vec::with_capacity(n * EDGE_LEN);
    let mut gl = Vec::with_capacity(n * GLOBAL_F);
    let mut p = Vec::with_capacity(n * PRIV_F);
    for i in 0..n {
        let o = &flat[i * OBS_LEN..(i + 1) * OBS_LEN];
        let mut k = 0;
        t.extend_from_slice(&o[k..k + TILE_LEN]);
        k += TILE_LEN;
        v.extend_from_slice(&o[k..k + VERTEX_LEN]);
        k += VERTEX_LEN;
        e.extend_from_slice(&o[k..k + EDGE_LEN]);
        k += EDGE_LEN;
        gl.extend_from_slice(&o[k..k + GLOBAL_F]);
        k += GLOBAL_F;
        p.extend_from_slice(&o[k..k + PRIV_F]);
    }
    d.set_item("tiles", t.into_pyarray_bound(py).reshape([n, NUM_TILES, obs::TILE_F])?)?;
    d.set_item("verts", v.into_pyarray_bound(py).reshape([n, NUM_VERTICES, obs::VERTEX_F])?)?;
    d.set_item("edges", e.into_pyarray_bound(py).reshape([n, NUM_EDGES, obs::EDGE_F])?)?;
    d.set_item("glob", gl.into_pyarray_bound(py).reshape([n, GLOBAL_F])?)?;
    d.set_item("priv", p.into_pyarray_bound(py).reshape([n, PRIV_F])?)?;
    d.set_item("mask", masks.into_pyarray_bound(py).reshape([n, NUM_TOTAL_ACTIONS])?)?;
    Ok(d)
}

fn parse_bot(name: &str, tuned_dir: Option<&str>) -> PyResult<Bot> {
    let tuned = |n: &str| -> Option<Params> {
        let dir = tuned_dir?;
        let s = std::fs::read_to_string(std::path::Path::new(dir).join(format!("{n}.json"))).ok()?;
        serde_json::from_str(&s).ok()
    };
    Ok(match name {
        "Random" => Bot::Random,
        "Easy" => Bot::Easy,
        "BoardAdaptive" => Bot::Adaptive(params::fixed_strategies().into_iter().map(|p| tuned(&p.name).unwrap_or(p)).collect()),
        n => Bot::Heuristic(tuned(n).or_else(|| params::by_name(n)).ok_or_else(|| PyValueError::new_err(format!("unknown bot {n}")))?),
    })
}

#[pyfunction]
fn topology_arrays(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let topo = topology();
    let d = PyDict::new_bound(py);
    let pad = |lists: &Vec<Vec<u8>>, w: usize| -> Vec<i64> {
        let mut out = Vec::with_capacity(lists.len() * w);
        for l in lists {
            for k in 0..w {
                out.push(l.get(k).map(|&x| x as i64).unwrap_or(-1));
            }
        }
        out
    };
    let tv: Vec<i64> = topo.tile_vertices.iter().flatten().map(|&x| x as i64).collect();
    let te: Vec<i64> = topo.tile_edges.iter().flatten().map(|&x| x as i64).collect();
    let ev: Vec<i64> = topo.edge_vertices.iter().flatten().map(|&x| x as i64).collect();
    d.set_item("tile_vertices", tv.into_pyarray_bound(py).reshape([NUM_TILES, 6])?)?;
    d.set_item("tile_edges", te.into_pyarray_bound(py).reshape([NUM_TILES, 6])?)?;
    d.set_item("edge_vertices", ev.into_pyarray_bound(py).reshape([NUM_EDGES, 2])?)?;
    d.set_item("vertex_tiles", pad(&topo.vertex_tiles, 3).into_pyarray_bound(py).reshape([NUM_VERTICES, 3])?)?;
    d.set_item("vertex_neighbors", pad(&topo.vertex_neighbors, 3).into_pyarray_bound(py).reshape([NUM_VERTICES, 3])?)?;
    d.set_item("vertex_edges", pad(&topo.vertex_edges, 3).into_pyarray_bound(py).reshape([NUM_VERTICES, 3])?)?;
    d.set_item("edge_tiles", pad(&topo.edge_tiles, 2).into_pyarray_bound(py).reshape([NUM_EDGES, 2])?)?;
    let txy: Vec<f32> = topo.tile_xy.iter().flatten().copied().collect();
    let vxy: Vec<f32> = topo.vertex_xy.iter().flatten().copied().collect();
    d.set_item("tile_xy", txy.into_pyarray_bound(py).reshape([NUM_TILES, 2])?)?;
    d.set_item("vertex_xy", vxy.into_pyarray_bound(py).reshape([NUM_VERTICES, 2])?)?;
    let ns = topo.symmetries.len();
    let st: Vec<i64> = topo.symmetries.iter().flat_map(|s| s.tile.iter().map(|&x| x as i64)).collect();
    let sv: Vec<i64> = topo.symmetries.iter().flat_map(|s| s.vertex.iter().map(|&x| x as i64)).collect();
    let se: Vec<i64> = topo.symmetries.iter().flat_map(|s| s.edge.iter().map(|&x| x as i64)).collect();
    d.set_item("sym_tile", st.into_pyarray_bound(py).reshape([ns, NUM_TILES])?)?;
    d.set_item("sym_vertex", sv.into_pyarray_bound(py).reshape([ns, NUM_VERTICES])?)?;
    d.set_item("sym_edge", se.into_pyarray_bound(py).reshape([ns, NUM_EDGES])?)?;
    Ok(d)
}

#[pyfunction]
fn constants(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new_bound(py);
    for (k, v) in [
        ("NUM_ACTIONS", NUM_ACTIONS),
        ("NUM_TOTAL_ACTIONS", NUM_TOTAL_ACTIONS),
        // Policy / mask width (full action space including domestic trades).
        ("POLICY_ACTIONS", NUM_TOTAL_ACTIONS),
        ("TRADE_F", obs::TRADE_F),
        ("GLOBAL_BASE_F", obs::GLOBAL_BASE_F),
        ("A_SETTLE", A_SETTLE),
        ("A_CITY", A_CITY),
        ("A_ROAD", A_ROAD),
        ("A_ROBBER", A_ROBBER),
        ("A_STEAL", A_STEAL),
        ("A_DISCARD", A_DISCARD),
        ("A_TRADE", A_TRADE),
        ("A_BUY_DEV", A_BUY_DEV),
        ("A_KNIGHT", A_KNIGHT),
        ("A_PLAY_ROAD_BUILDING", A_PLAY_ROAD_BUILDING),
        ("A_PLAY_YEAR_OF_PLENTY", A_PLAY_YEAR_OF_PLENTY),
        ("A_PLAY_MONOPOLY", A_PLAY_MONOPOLY),
        ("A_CHOOSE", A_CHOOSE),
        ("A_ROLL", A_ROLL),
        ("A_END_TURN", A_END_TURN),
        ("A_DOMESTIC", A_DOMESTIC),
        ("A_TRADE_CANCEL", A_TRADE_CANCEL),
        ("A_TRADE_SUBMIT", A_TRADE_SUBMIT),
        ("A_TRADE_ACCEPT", A_TRADE_ACCEPT),
        ("A_TRADE_REJECT", A_TRADE_REJECT),
        ("A_TRADE_CONFIRM", A_TRADE_CONFIRM),
        ("A_TRADE_GIVE_INC", A_TRADE_GIVE_INC),
        ("A_TRADE_GIVE_DEC", A_TRADE_GIVE_DEC),
        ("A_TRADE_WANT_INC", A_TRADE_WANT_INC),
        ("A_TRADE_WANT_DEC", A_TRADE_WANT_DEC),
        ("MAX_TRADE_SIDE", MAX_TRADE_SIDE as usize),
        ("MAX_DOMESTIC_OFFERS", MAX_DOMESTIC_OFFERS as usize),
        ("TILE_F", obs::TILE_F),
        ("VERTEX_F", obs::VERTEX_F),
        ("EDGE_F", obs::EDGE_F),
        ("GLOBAL_F", GLOBAL_F),
        ("PRIV_F", PRIV_F),
        ("NUM_TILES", NUM_TILES),
        ("NUM_VERTICES", NUM_VERTICES),
        ("NUM_EDGES", NUM_EDGES),
    ] {
        d.set_item(k, v)?;
    }
    Ok(d)
}

#[pyfunction]
fn describe_action(a: usize) -> String {
    describe(a)
}

struct Slot {
    game: Game,
    seats: [i32; 4],
    rng: Rng,
    bot_rngs: [Rng; 4],
    rotation: usize,
    base_seed: u64,
    base_seats: [i32; 4],
}

#[derive(Clone)]
struct Ended {
    env: usize,
    seats: [i32; 4],
    winner: i32,
    vp: [u8; 4],
    turns: u32,
}

/// Parallel environments. Seat codes: `c >= 0` is a Python controller id (decisions are
/// returned to Python); `c < 0` is the Rust bot at index `-c - 1`.
#[pyclass]
struct VecEnv {
    slots: Vec<Slot>,
    bots: Vec<Bot>,
    pool: Vec<[i32; 4]>,
    config: Config,
    duplicate: bool,
}

/// In duplicate mode each board and dice stream is played 4 times with the seating rotated.
fn reset_slot(slot: &mut Slot, pool: &[[i32; 4]], config: &Config, duplicate: bool) {
    if duplicate {
        let r = slot.rotation % 4;
        if r == 0 {
            slot.base_seed = slot.rng.next_u64();
            slot.base_seats = pool[slot.rng.below(pool.len())];
        }
        slot.seats = std::array::from_fn(|s| slot.base_seats[(s + 4 - r) % 4]);
        slot.game = Game::new(slot.base_seed, config.clone());
        let mut brng = Rng::new(slot.base_seed ^ 0xB07_5EED);
        for s in 0..4 {
            slot.bot_rngs[s] = brng.fork();
        }
        slot.rotation += 1;
    } else {
        let seed = slot.rng.next_u64();
        slot.game = Game::new(seed, config.clone());
        slot.seats = pool[slot.rng.below(pool.len())];
        for s in 0..4 {
            slot.bot_rngs[s] = slot.rng.fork();
        }
    }
    slot.game.advance_forced();
}

/// Let Rust bots act until a Python seat must decide. Returns finished games.
fn advance(env: usize, slot: &mut Slot, bots: &[Bot], pool: &[[i32; 4]], config: &Config, duplicate: bool) -> Vec<Ended> {
    let mut ended = Vec::new();
    loop {
        if slot.game.is_over() {
            let g = &slot.game;
            ended.push(Ended {
                env,
                seats: slot.seats,
                winner: g.winner.map(|w| w as i32).unwrap_or(-1),
                vp: std::array::from_fn(|s| g.vp(s)),
                turns: g.turn,
            });
            reset_slot(slot, pool, config, duplicate);
            continue;
        }
        let s = slot.game.acting_seat();
        let code = slot.seats[s];
        if code >= 0 {
            return ended;
        }
        let a = bots[(-code - 1) as usize].act(&slot.game, &mut slot.bot_rngs[s]);
        slot.game.step(a).expect("bot action must be legal");
    }
}

impl VecEnv {
    fn collect<'py>(&self, py: Python<'py>, ended: Vec<Ended>) -> PyResult<Bound<'py, PyDict>> {
        let n = self.slots.len();
        let mut flat = vec![0f32; n * OBS_LEN];
        let mut masks = vec![false; n * NUM_TOTAL_ACTIONS];
        flat.par_chunks_mut(OBS_LEN).zip(masks.par_chunks_mut(NUM_TOTAL_ACTIONS)).zip(self.slots.par_iter()).for_each(|((o, m), slot)| {
            let s = slot.game.acting_seat();
            encode_into(&slot.game, s, o);
            slot.game.legal_mask(m);
        });
        let d = obs_dict(py, flat, masks, n)?;
        let seat: Vec<i64> = self.slots.iter().map(|s| s.game.acting_seat() as i64).collect();
        let ctrl: Vec<i64> = self.slots.iter().map(|s| s.seats[s.game.acting_seat()] as i64).collect();
        let vp: Vec<f32> = self.slots.iter().map(|s| s.game.vp(s.game.acting_seat()) as f32).collect();
        d.set_item("seat", seat.into_pyarray_bound(py))?;
        d.set_item("ctrl", ctrl.into_pyarray_bound(py))?;
        d.set_item("vp", vp.into_pyarray_bound(py))?;
        let m = ended.len();
        let e_env: Vec<i64> = ended.iter().map(|e| e.env as i64).collect();
        let e_seats: Vec<i64> = ended.iter().flat_map(|e| e.seats.iter().map(|&x| x as i64)).collect();
        let e_winner: Vec<i64> = ended.iter().map(|e| e.winner as i64).collect();
        let e_vp: Vec<f32> = ended.iter().flat_map(|e| e.vp.iter().map(|&x| x as f32)).collect();
        let e_turns: Vec<i64> = ended.iter().map(|e| e.turns as i64).collect();
        d.set_item("ended_env", e_env.into_pyarray_bound(py))?;
        d.set_item("ended_seats", e_seats.into_pyarray_bound(py).reshape([m, 4])?)?;
        d.set_item("ended_winner", e_winner.into_pyarray_bound(py))?;
        d.set_item("ended_vp", e_vp.into_pyarray_bound(py).reshape([m, 4])?)?;
        d.set_item("ended_turns", e_turns.into_pyarray_bound(py))?;
        Ok(d)
    }
}

#[pymethods]
impl VecEnv {
    #[new]
    #[pyo3(signature = (num_envs, seed, bots, tuned_dir=None, friendly_robber=false, duplicate=false, max_turns=400))]
    fn new(num_envs: usize, seed: u64, bots: Vec<String>, tuned_dir: Option<String>, friendly_robber: bool, duplicate: bool, max_turns: u32) -> PyResult<Self> {
        let bots = bots.iter().map(|b| parse_bot(b, tuned_dir.as_deref())).collect::<PyResult<Vec<_>>>()?;
        // Domestic trades are on so the learner sees trade actions in the full policy mask.
        let config = Config { friendly_robber, max_turns, player_trade: true, ..Config::default() };
        let mut root = Rng::new(seed);
        let slots = (0..num_envs)
            .map(|_| {
                let mut rng = root.fork();
                let game = Game::new(rng.next_u64(), config.clone());
                Slot { game, seats: [0; 4], rng: rng.fork(), bot_rngs: std::array::from_fn(|_| rng.fork()), rotation: 0, base_seed: 0, base_seats: [0; 4] }
            })
            .collect();
        Ok(VecEnv { slots, bots, pool: vec![[0, 0, 0, 0]], config, duplicate })
    }

    /// Seatings to sample from when a game resets. Each row needs at least one Python seat.
    fn set_seating(&mut self, pool: PyReadonlyArray2<i64>) -> PyResult<()> {
        let arr = pool.as_array();
        let mut out = Vec::new();
        for row in arr.rows() {
            let r: [i32; 4] = std::array::from_fn(|i| row[i] as i32);
            if r.iter().all(|&c| c < 0) {
                return Err(PyValueError::new_err("each seating needs at least one Python seat"));
            }
            if r.iter().any(|&c| c < 0 && (-c - 1) as usize >= self.bots.len()) {
                return Err(PyValueError::new_err("unknown bot index in seating"));
            }
            out.push(r);
        }
        if out.is_empty() {
            return Err(PyValueError::new_err("empty seating pool"));
        }
        self.pool = out;
        Ok(())
    }

    fn reset<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let bots = &self.bots;
        let pool = &self.pool;
        let config = &self.config;
        let duplicate = self.duplicate;
        let ended: Vec<Ended> = py.allow_threads(|| {
            self.slots
                .par_iter_mut()
                .enumerate()
                .flat_map_iter(|(i, slot)| {
                    reset_slot(slot, pool, config, duplicate);
                    advance(i, slot, bots, pool, config, duplicate)
                })
                .collect()
        });
        let _ = ended;
        self.collect(py, Vec::new())
    }

    fn step<'py>(&mut self, py: Python<'py>, actions: PyReadonlyArray1<i64>) -> PyResult<Bound<'py, PyDict>> {
        let acts = actions.as_slice()?.to_vec();
        if acts.len() != self.slots.len() {
            return Err(PyValueError::new_err("one action per environment"));
        }
        let bots = &self.bots;
        let pool = &self.pool;
        let config = &self.config;
        let duplicate = self.duplicate;
        let res: Result<Vec<Vec<Ended>>, String> = py.allow_threads(|| {
            self.slots
                .par_iter_mut()
                .enumerate()
                .map(|(i, slot)| {
                    slot.game.step(acts[i] as usize).map_err(|e| format!("env {i}: {e}"))?;
                    Ok(advance(i, slot, bots, pool, config, duplicate))
                })
                .collect()
        });
        let ended: Vec<Ended> = res.map_err(PyValueError::new_err)?.into_iter().flatten().collect();
        self.collect(py, ended)
    }

    fn num_envs(&self) -> usize {
        self.slots.len()
    }
}

/// Play bot-only games and record every real decision (2 or more legal actions) from the acting
/// seat's view. `seatings` rows give bot indices for the 4 seats; one row is drawn per game.
#[pyfunction]
#[pyo3(signature = (num_games, bots, seed, seatings, tuned_dir=None))]
fn generate_bot_games<'py>(
    py: Python<'py>,
    num_games: usize,
    bots: Vec<String>,
    seed: u64,
    seatings: PyReadonlyArray2<i64>,
    tuned_dir: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let bots = bots.iter().map(|b| parse_bot(b, tuned_dir.as_deref())).collect::<PyResult<Vec<_>>>()?;
    let rows: Vec<[usize; 4]> = seatings.as_array().rows().into_iter().map(|r| std::array::from_fn(|i| r[i] as usize)).collect();
    if rows.is_empty() {
        return Err(PyValueError::new_err("empty seatings"));
    }
    struct Sample {
        obs: Vec<f32>,
        mask: Vec<bool>,
        action: i64,
        seat: i64,
        bot: i64,
        game: i64,
        winner_rel: i64,
        /// Engine JSON at TradeRespond (empty otherwise) for value-head trade labels.
        respond_json: String,
    }
    let games: Vec<Vec<Sample>> = py.allow_threads(|| {
        (0..num_games)
            .into_par_iter()
            .map(|gi| {
                let mut rng = Rng::new(seed.wrapping_mul(0x5851_F42D).wrapping_add(gi as u64));
                let seating = rows[rng.below(rows.len())];
                let mut g = Game::new(rng.next_u64(), Config { player_trade: true, ..Config::default() });
                let mut bot_rngs: [Rng; 4] = std::array::from_fn(|_| rng.fork());
                let mut out = Vec::new();
                g.advance_forced();
                let mut steps = 0;
                while !g.is_over() && steps < 20_000 {
                    let s = g.acting_seat();
                    let a = bots[seating[s]].act(&g, &mut bot_rngs[s]);
                    let mut mask = vec![false; NUM_TOTAL_ACTIONS];
                    g.legal_mask(&mut mask);
                    // Skip give/want micro-edits in imitation (too frequent); keep open/submit/accept/reject/confirm.
                    let micro = (A_TRADE_GIVE_INC..NUM_TOTAL_ACTIONS).contains(&a);
                    if !micro && mask.iter().filter(|&&m| m).count() > 1 {
                        let mut o = vec![0f32; OBS_LEN];
                        encode_into(&g, s, &mut o);
                        let respond_json = if g.phase == Phase::TradeRespond {
                            serde_json::to_string(&g).unwrap_or_default()
                        } else {
                            String::new()
                        };
                        out.push(Sample {
                            obs: o,
                            mask,
                            action: a as i64,
                            seat: s as i64,
                            bot: seating[s] as i64,
                            game: gi as i64,
                            winner_rel: -1,
                            respond_json,
                        });
                    }
                    g.step(a).expect("bot action must be legal");
                    steps += 1;
                }
                if let Some(w) = g.winner {
                    for smp in out.iter_mut() {
                        smp.winner_rel = ((w as i64 - smp.seat) + 4) % 4;
                    }
                }
                out
            })
            .collect()
    });
    let samples: Vec<Sample> = games.into_iter().flatten().collect();
    let n = samples.len();
    let mut flat = Vec::with_capacity(n * OBS_LEN);
    let mut masks = Vec::with_capacity(n * NUM_TOTAL_ACTIONS);
    for s in &samples {
        flat.extend_from_slice(&s.obs);
        masks.extend_from_slice(&s.mask);
    }
    let d = obs_dict(py, flat, masks, n)?;
    d.set_item("action", samples.iter().map(|s| s.action).collect::<Vec<_>>().into_pyarray_bound(py))?;
    d.set_item("seat", samples.iter().map(|s| s.seat).collect::<Vec<_>>().into_pyarray_bound(py))?;
    d.set_item("bot", samples.iter().map(|s| s.bot).collect::<Vec<_>>().into_pyarray_bound(py))?;
    d.set_item("game", samples.iter().map(|s| s.game).collect::<Vec<_>>().into_pyarray_bound(py))?;
    d.set_item("winner_rel", samples.iter().map(|s| s.winner_rel).collect::<Vec<_>>().into_pyarray_bound(py))?;
    // Python list of strings (empty when the sample is not TradeRespond).
    d.set_item(
        "respond_json",
        samples.iter().map(|s| s.respond_json.clone()).collect::<Vec<String>>(),
    )?;
    Ok(d)
}

/// One game, for the web server, search, replays, and external adapters.
#[pyclass(name = "Game")]
#[derive(Clone)]
struct PyGame {
    g: Game,
}

#[pymethods]
impl PyGame {
    #[new]
    #[pyo3(signature = (seed, friendly_robber=false, record=true))]
    fn new(seed: u64, friendly_robber: bool, record: bool) -> Self {
        let mut g = Game::new(seed, Config { friendly_robber, ..Config::default() });
        g.record = record;
        g.advance_forced();
        PyGame { g }
    }

    /// Game on a given board: tile resources (5 = desert), numbers, and harbors as (edge, kind).
    #[staticmethod]
    #[pyo3(signature = (tile_res, tile_num, ports, seed, record=true, auto=true))]
    fn from_board(tile_res: Vec<u8>, tile_num: Vec<u8>, ports: Vec<(u8, u8)>, seed: u64, record: bool, auto: bool) -> PyResult<Self> {
        if tile_res.len() != NUM_TILES || tile_num.len() != NUM_TILES {
            return Err(PyValueError::new_err("19 tiles expected"));
        }
        let board = Board::from_parts(std::array::from_fn(|i| tile_res[i]), std::array::from_fn(|i| tile_num[i]), ports);
        let mut g = Game::with_board(board, seed, Config::default());
        g.record = record;
        if auto {
            g.advance_forced();
        }
        Ok(PyGame { g })
    }

    #[staticmethod]
    fn from_json(s: &str) -> PyResult<Self> {
        let mut g: Game = serde_json::from_str(s).map_err(|e| PyValueError::new_err(e.to_string()))?;
        g.recompute_derived();
        Ok(PyGame { g })
    }

    fn to_json(&self) -> String {
        serde_json::to_string(&self.g).unwrap()
    }

    fn clone_game(&self) -> PyGame {
        self.clone()
    }

    fn step(&mut self, action: usize) -> PyResult<()> {
        self.g.step(action).map_err(PyValueError::new_err)
    }

    /// Apply one action without auto-playing forced moves.
    fn apply(&mut self, action: usize) -> PyResult<()> {
        self.g.apply(action, false).map_err(PyValueError::new_err)
    }

    fn advance_forced(&mut self) {
        self.g.advance_forced();
    }

    fn force_dice(&mut self, d1: u8, d2: u8) {
        self.g.forced_dice.push((d1, d2));
    }

    fn force_steal(&mut self, res: u8) {
        self.g.forced_steals.push(res);
    }

    /// Card type the next dev-card purchase draws (taken out of the deck if present).
    fn force_dev(&mut self, card: u8) {
        self.g.forced_devs.push(card);
    }

    /// Set one seat's resource hand (the bank absorbs the difference). The change is public, as
    /// if the cards were shown. For mirroring games from engines with small rule differences.
    fn set_hand(&mut self, seat: usize, hand: [u8; 5]) -> PyResult<()> {
        let old = self.g.hands[seat];
        for r in 0..5 {
            let bank = self.g.bank[r] as i32 + old[r] as i32 - hand[r] as i32;
            if bank < 0 {
                return Err(PyValueError::new_err("bank would go negative"));
            }
        }
        let mut lost = [0u8; 5];
        for r in 0..5 {
            self.g.bank[r] = (self.g.bank[r] as i32 + old[r] as i32 - hand[r] as i32) as u8;
            if hand[r] < old[r] {
                lost[r] = old[r] - hand[r];
            }
        }
        self.g.hands[seat] = hand;
        self.g.tracker.spend(seat, &lost);
        for r in 0..5 {
            if hand[r] > old[r] {
                self.g.tracker.gain(seat, r, hand[r] - old[r]);
            }
        }
        Ok(())
    }

    /// Set the bank's resource counts (for mirroring games from other engines).
    fn set_bank(&mut self, bank: [u8; 5]) {
        self.g.bank = bank;
    }

    /// Main-phase action cap per turn (0 = no cap).
    fn set_max_turn_actions(&mut self, n: u16) {
        self.g.config.max_turn_actions = n;
    }

    /// Enable or disable domestic player-to-player trade actions.
    fn set_player_trade(&mut self, on: bool) {
        self.g.config.player_trade = on;
    }

    fn is_legal(&self, action: usize) -> bool {
        self.g.is_legal(action)
    }

    fn num_legal(&self) -> usize {
        self.g.legal_actions().len()
    }

    /// Per-seat state for checks and the web UI.
    fn state_json(&self) -> String {
        let g = &self.g;
        serde_json::json!({
            "hands": g.hands,
            "dev_hand": g.dev_hand,
            "bank": g.bank,
            "buildings": g.buildings,
            "roads": g.roads,
            "robber": g.robber,
            "turn": g.turn,
            "current": g.current,
            "phase": format!("{:?}", g.phase),
            "vp": (0..4).map(|s| g.vp(s)).collect::<Vec<_>>(),
            "public_vp": (0..4).map(|s| g.public_vp(s)).collect::<Vec<_>>(),
            "knights": g.knights,
            "dev_played": g.dev_played,
            "longest_road": g.longest_road,
            "largest_army": g.largest_army,
            "road_len": g.road_len,
            "discard_left": g.discard_left,
            "free_roads": g.free_roads,
            "yop_left": g.yop_left,
            "last_roll": g.last_roll,
            "winner": g.winner,
            "tile_res": g.board.tile_res,
            "tile_num": g.board.tile_num,
            "ports": g.board.ports,
            "ports_owned": g.ports_owned,
            "dev_bought_this_turn": g.dev_bought_this_turn,
            "dev_deck_left": g.dev_deck.len(),
            "domestic_offers": g.domestic_offers,
            "domestic": g.domestic.as_ref().map(|d| serde_json::json!({
                "proposer": d.proposer,
                "composer": d.composer,
                "give": d.give,
                "want": d.want,
                "offer_give": d.offer_give,
                "offer_want": d.offer_want,
                "is_counter": d.is_counter,
                "replies": d.replies.iter().map(|r| match r {
                    catan_core::TradeReply::None => serde_json::json!({"kind": "none"}),
                    catan_core::TradeReply::Pending => serde_json::json!({"kind": "pending"}),
                    catan_core::TradeReply::Accept => serde_json::json!({"kind": "accept"}),
                    catan_core::TradeReply::Reject => serde_json::json!({"kind": "reject"}),
                    catan_core::TradeReply::Counter { give, want } => serde_json::json!({"kind": "counter", "give": give, "want": want}),
                }).collect::<Vec<_>>(),
            })),
        })
        .to_string()
    }

    /// Hand change for replaying a recorded player-to-player trade (43k dataset). Same card
    /// move as a confirmed domestic trade; not a legal in-game action by itself.
    fn external_trade(&mut self, a: usize, b: usize, give: [u8; 5], get: [u8; 5]) -> PyResult<()> {
        self.g.exchange_player_trade(a, b, &give, &get).map_err(PyValueError::new_err)
    }

    fn legal_actions(&self) -> Vec<usize> {
        self.g.legal_actions()
    }

    fn acting_seat(&self) -> usize {
        self.g.acting_seat()
    }

    fn is_over(&self) -> bool {
        self.g.is_over()
    }

    fn winner(&self) -> Option<u8> {
        self.g.winner
    }

    fn phase(&self) -> String {
        format!("{:?}", self.g.phase)
    }

    fn vp(&self) -> Vec<u8> {
        (0..4).map(|s| self.g.vp(s)).collect()
    }

    fn public_vp(&self) -> Vec<u8> {
        (0..4).map(|s| self.g.public_vp(s)).collect()
    }

    fn history_len(&self) -> usize {
        self.g.history.len()
    }

    fn observe<'py>(&self, py: Python<'py>, seat: usize) -> PyResult<Bound<'py, PyDict>> {
        let mut flat = vec![0f32; OBS_LEN];
        encode_into(&self.g, seat, &mut flat);
        let mut mask = vec![false; NUM_TOTAL_ACTIONS];
        if self.g.acting_seat() == seat {
            self.g.legal_mask(&mut mask);
        }
        obs_dict(py, flat, mask, 1)
    }

    #[pyo3(signature = (bot, seed, tuned_dir=None))]
    fn bot_action(&self, bot: &str, seed: u64, tuned_dir: Option<String>) -> PyResult<usize> {
        let b = parse_bot(bot, tuned_dir.as_deref())?;
        let mut rng = Rng::new(seed);
        Ok(b.act(&self.g, &mut rng))
    }

    /// Determinized look-ahead leaves for `candidates` from the acting seat's view. Returns the
    /// leaf observations (from that seat) plus, per leaf, the candidate index and a terminal
    /// winner (relative seat, or -1 when the game continues).
    #[pyo3(signature = (candidates, determinizations, seed, rollout_bot="Balanced", turns=1, tuned_dir=None))]
    fn search_leaves<'py>(
        &self,
        py: Python<'py>,
        candidates: Vec<usize>,
        determinizations: usize,
        seed: u64,
        rollout_bot: &str,
        turns: u32,
        tuned_dir: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let bot = parse_bot(rollout_bot, tuned_dir.as_deref())?;
        let me = self.g.acting_seat();
        let cfg = SearchConfig { determinizations, opponent_turns: turns, seed };
        let leaves = py.allow_threads(|| search::expand(&self.g, &candidates, &bot, &cfg));
        let n = leaves.len();
        let mut flat = vec![0f32; n * OBS_LEN];
        flat.par_chunks_mut(OBS_LEN).zip(leaves.par_iter()).for_each(|(o, l)| encode_into(&l.game, me, o));
        let masks = vec![false; n * NUM_TOTAL_ACTIONS];
        let d = obs_dict(py, flat, masks, n)?;
        d.set_item("candidate", leaves.iter().map(|l| l.candidate as i64).collect::<Vec<_>>().into_pyarray_bound(py))?;
        d.set_item(
            "terminal_winner",
            leaves.iter().map(|l| l.game.winner.map(|w| ((w as i64 - me as i64) + 4) % 4).unwrap_or(-1)).collect::<Vec<_>>().into_pyarray_bound(py),
        )?;
        d.set_item("over", leaves.iter().map(|l| l.game.is_over()).collect::<Vec<_>>().into_pyarray_bound(py))?;
        Ok(d)
    }

    /// Monte Carlo end-game estimates from `observer`'s determinized view.
    #[pyo3(signature = (observer, samples=48, seed=1, rollout_bot="Balanced", tuned_dir=None))]
    fn insight_rollouts(
        &self,
        py: Python<'_>,
        observer: usize,
        samples: usize,
        seed: u64,
        rollout_bot: &str,
        tuned_dir: Option<String>,
    ) -> PyResult<String> {
        if observer >= 4 {
            return Err(PyValueError::new_err("observer must be 0..3"));
        }
        let bot = parse_bot(rollout_bot, tuned_dir.as_deref())?;
        let cfg = InsightConfig { samples: samples.max(1).min(256), seed };
        let report = py.allow_threads(|| insights::analyze(&self.g, observer, &bot, &cfg));
        serde_json::to_string(&report).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Expected resource income per dice roll for each seat (robber blocks the tile).
    fn expected_production(&self) -> Vec<Vec<f32>> {
        insights::expected_production(&self.g).into_iter().map(|row| row.to_vec()).collect()
    }

    /// Port access flags per seat: indices 0..4 are 2:1 harbors, 5 is the 3:1 harbor.
    fn port_access(&self) -> Vec<Vec<bool>> {
        insights::port_access(&self.g).into_iter().map(|row| row.to_vec()).collect()
    }

    /// Heuristic resource priority scores for `seat`.
    #[pyo3(signature = (seat, bot="Balanced", tuned_dir=None))]
    fn resource_priority(&self, seat: usize, bot: &str, tuned_dir: Option<String>) -> PyResult<Vec<f32>> {
        if seat >= 4 {
            return Err(PyValueError::new_err("seat must be 0..3"));
        }
        let b = parse_bot(bot, tuned_dir.as_deref())?;
        let params = match &b {
            Bot::Heuristic(p) => p.clone(),
            Bot::Easy => params::by_name("Balanced").unwrap_or_else(params::balanced),
            Bot::Adaptive(opts) => opts.first().cloned().unwrap_or_else(params::balanced),
            Bot::Random => params::balanced(),
        };
        Ok(insights::resource_priority(&self.g, seat, &params).to_vec())
    }

    /// Heuristic next-build plan for `seat` as JSON, or None.
    #[pyo3(signature = (seat, bot="Balanced", tuned_dir=None))]
    fn plan_hint(&self, seat: usize, bot: &str, tuned_dir: Option<String>) -> PyResult<Option<String>> {
        if seat >= 4 {
            return Err(PyValueError::new_err("seat must be 0..3"));
        }
        let b = parse_bot(bot, tuned_dir.as_deref())?;
        let params = match &b {
            Bot::Heuristic(p) => p.clone(),
            Bot::Easy => params::by_name("Balanced").unwrap_or_else(params::balanced),
            Bot::Adaptive(opts) => opts.first().cloned().unwrap_or_else(params::balanced),
            Bot::Random => params::balanced(),
        };
        match insights::plan_hint(&self.g, seat, &params) {
            Some(p) => Ok(Some(
                serde_json::json!({
                    "kind": p.kind,
                    "action": p.action,
                    "label": p.label,
                    "value": p.value,
                    "cost": p.cost,
                })
                .to_string(),
            )),
            None => Ok(None),
        }
    }
}

#[pyfunction]
fn bot_names() -> Vec<String> {
    let mut v = vec!["Random".to_string(), "Easy".to_string()];
    v.extend(params::fixed_strategies().into_iter().map(|p| p.name));
    v.push("BoardAdaptive".into());
    v
}

#[pymodule]
fn catan_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(topology_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(constants, m)?)?;
    m.add_function(wrap_pyfunction!(describe_action, m)?)?;
    m.add_function(wrap_pyfunction!(generate_bot_games, m)?)?;
    m.add_function(wrap_pyfunction!(bot_names, m)?)?;
    m.add_class::<VecEnv>()?;
    m.add_class::<PyGame>()?;
    Ok(())
}
