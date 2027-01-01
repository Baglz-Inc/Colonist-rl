use crate::params::Params;
use catan_core::action::*;
use catan_core::board::*;
use catan_core::game::*;
use catan_core::topology::{topology, NUM_EDGES, NUM_VERTICES};
use catan_core::trade::{DomesticTrade, TradeReply};
use catan_core::{Game, Phase, Rng, NUM_ACTIONS};

const NEG: f32 = -1e9;
/// Domestic offers that a heuristic bot makes in one turn. The rules permit more.
const MAX_BOT_OFFERS: u8 = 2;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    City,
    Settlement,
    Road,
    Dev,
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    kind: Kind,
    value: f32,
    cost: [u8; 5],
    action: usize,
}

/// Highest-value build or buy intent from the heuristic.
#[derive(Clone, Debug)]
pub struct PlanHint {
    pub kind: &'static str,
    pub action: usize,
    pub label: String,
    pub value: f32,
    pub cost: [u8; 5],
}

pub struct Ctx<'a> {
    pub g: &'a Game,
    pub me: usize,
    pub p: &'a Params,
    pub my_pips: [f32; 5],
    my_numbers: [bool; 13],
    scarcity: [f32; 5],
    /// Settlement value of every vertex (`NEG` where the distance rule forbids it).
    pub spot: [f32; NUM_VERTICES],
    mask: [bool; NUM_ACTIONS],
}

impl<'a> Ctx<'a> {
    pub fn new(g: &'a Game, me: usize, p: &'a Params) -> Ctx<'a> {
        let topo = topology();
        let mut my_pips = [0f32; 5];
        let mut my_numbers = [false; 13];
        for v in 0..NUM_VERTICES {
            if g.owner(v) == Some(me) {
                let mult = if g.is_city(v) { 2.0 } else { 1.0 };
                let vp = g.board.vertex_pips(v);
                for r in 0..5 {
                    my_pips[r] += vp[r] as f32 * mult;
                }
                for &t in &topo.vertex_tiles[v] {
                    my_numbers[g.board.tile_num[t as usize] as usize] = true;
                }
            }
        }
        let bp = g.board.resource_pips();
        let mean = bp.iter().sum::<u32>() as f32 / 5.0;
        let mut scarcity = [0f32; 5];
        for r in 0..5 {
            scarcity[r] = (mean / (bp[r].max(1) as f32) - 1.0).clamp(0.0, 1.5);
        }
        let mut mask = [false; NUM_ACTIONS];
        g.legal_mask(&mut mask);
        let mut ctx = Ctx { g, me, p, my_pips, my_numbers, scarcity, spot: [NEG; NUM_VERTICES], mask };
        for v in 0..NUM_VERTICES {
            let free = g.buildings[v] == 0 && topo.vertex_neighbors[v].iter().all(|&n| g.buildings[n as usize] == 0);
            if free {
                ctx.spot[v] = ctx.settle_score(v);
            }
        }
        ctx
    }

    fn settle_score(&self, v: usize) -> f32 {
        let g = self.g;
        let p = self.p;
        let topo = topology();
        let vp = g.board.vertex_pips(v);
        let mut s = 0.0;
        for r in 0..5 {
            let pr = vp[r] as f32;
            s += pr * p.res_weight[r] * p.pip_weight;
            if self.my_pips[r] == 0.0 && pr > 0.0 {
                s += p.diversity * p.res_weight[r];
            }
            s += p.scarcity * self.scarcity[r] * pr * 0.5;
        }
        for &t in &topo.vertex_tiles[v] {
            let t = t as usize;
            let n = g.board.tile_num[t] as usize;
            if n != 0 && !self.my_numbers[n] {
                s += p.number_spread;
            }
            if t == g.robber as usize {
                s -= 0.5 * pips(g.board.tile_num[t]) as f32;
            }
        }
        let port = g.board.vertex_port[v];
        if port == PORT_GENERIC {
            s += p.port_generic;
        } else if port != NO_PORT {
            let r = port as usize;
            s += p.port_specific * (self.my_pips[r] + vp[r] as f32) / 5.0;
        }
        s
    }

    fn weighted_pips(&self, v: usize) -> f32 {
        let vp = self.g.board.vertex_pips(v);
        (0..5).map(|r| vp[r] as f32 * self.p.res_weight[r]).sum()
    }

    /// Best settlement target reachable from vertex `x` within `depth` more roads.
    fn reach(&self, x: usize, from_edge: usize, depth: u32) -> f32 {
        let g = self.g;
        let topo = topology();
        if matches!(g.owner(x), Some(o) if o != self.me) {
            return NEG;
        }
        let mut best = if self.spot[x] > NEG { self.spot[x] } else { NEG };
        if depth > 0 {
            for &e2 in &topo.vertex_edges[x] {
                let e2 = e2 as usize;
                if e2 == from_edge || g.roads[e2] != NO_OWNER {
                    continue;
                }
                let [a, b] = topo.edge_vertices[e2];
                let y = if a as usize == x { b as usize } else { a as usize };
                let r = self.reach(y, e2, depth - 1);
                if r > NEG {
                    best = best.max(r * 0.6);
                }
            }
        }
        best
    }

    /// Value of building road `e`: settlement targets it opens, plus Longest Road progress.
    fn road_value(&self, e: usize) -> f32 {
        let g = self.g;
        let topo = topology();
        let [a, b] = topo.edge_vertices[e];
        let mut target = NEG;
        for x in [a as usize, b as usize] {
            // Extend from the endpoint that is not already ours.
            let ours = g.owner(x) == Some(self.me)
                || topo.vertex_edges[x].iter().any(|&e2| e2 as usize != e && g.roads[e2 as usize] == self.me as u8);
            if !ours {
                target = target.max(self.reach(x, e, 2));
            }
        }
        let mut v = if target > NEG { target } else { 0.0 };
        if g.settlements_left[self.me] == 0 {
            v *= 0.2;
        }
        let drive = self.lr_drive();
        if drive > 0.0 && g.roads_left[self.me] > 0 {
            let mut h = g.clone();
            h.roads[e] = self.me as u8;
            let gain = h.longest_road_of(self.me) as f32 - g.road_len[self.me] as f32;
            let best_other = (0..4).filter(|&s| s != self.me).map(|s| g.road_len[s]).max().unwrap_or(0) as f32;
            let mine = g.road_len[self.me] as f32 + gain;
            let mut lr = drive * gain * if mine >= 5.0 && mine > best_other { 3.0 } else { 1.0 };
            if self.p.tactics.late_longest_road && g.longest_road != Some(self.me as u8) && mine >= 5.0 && mine > best_other && g.public_vp(self.me) < 6 {
                lr *= 0.2;
            }
            v += lr;
        }
        v
    }

    fn pursuing_army(&self) -> bool {
        let g = self.g;
        g.largest_army == Some(self.me as u8) || g.knights[self.me] + g.dev_hand[self.me][KNIGHT] >= 2
    }

    fn pursuing_road(&self) -> bool {
        let g = self.g;
        g.longest_road == Some(self.me as u8) || g.road_len[self.me] >= 5
    }

    fn lr_drive(&self) -> f32 {
        let t = &self.p.tactics;
        if t.no_double_play && self.pursuing_army() && !self.pursuing_road() && self.g.vp(self.me) < 8 {
            return 0.0;
        }
        self.p.longest_road_drive
    }

    fn army_drive(&self) -> f32 {
        let t = &self.p.tactics;
        if t.no_double_play && self.pursuing_road() && !self.pursuing_army() && self.g.vp(self.me) < 8 {
            return 0.0;
        }
        self.p.army_drive
    }

    fn knight_gives_army(&self) -> bool {
        let g = self.g;
        let k = g.knights[self.me] + 1;
        k >= 3 && match g.largest_army {
            None => true,
            Some(h) => h as usize != self.me && k > g.knights[h as usize],
        }
    }

    fn robber_on_me(&self) -> bool {
        let g = self.g;
        let t = g.robber as usize;
        g.board.tile_num[t] != 0 && topology().tile_vertices[t].iter().any(|&v| g.owner(v as usize) == Some(self.me))
    }

    fn opp_estimate(&self, r: usize) -> f32 {
        let g = self.g;
        (0..4)
            .filter(|&o| o != self.me)
            .map(|o| g.tracker.known[self.me][o][r] as f32 + g.tracker.unknown[self.me][o] as f32 * 0.2)
            .sum()
    }

    fn candidates(&self) -> Vec<Candidate> {
        let g = self.g;
        let me = self.me;
        let p = self.p;
        let mut out = Vec::new();
        if g.cities_left[me] > 0 {
            let best = (0..NUM_VERTICES).filter(|&v| g.city_legal(me, v)).max_by(|&a, &b| self.weighted_pips(a).total_cmp(&self.weighted_pips(b)));
            if let Some(v) = best {
                out.push(Candidate { kind: Kind::City, value: p.city_pri * (1.0 + self.weighted_pips(v) / 6.0), cost: COST_CITY, action: A_CITY + v });
            }
        }
        if g.settlements_left[me] > 0 {
            let best = (0..NUM_VERTICES).filter(|&v| g.settlement_legal(me, v)).max_by(|&a, &b| self.spot[a].total_cmp(&self.spot[b]));
            if let Some(v) = best {
                out.push(Candidate { kind: Kind::Settlement, value: p.settle_pri * (1.0 + self.spot[v].max(0.0) / 6.0), cost: COST_SETTLEMENT, action: A_SETTLE + v });
            }
        }
        let has_spot = out.iter().any(|c| c.kind == Kind::Settlement);
        if g.roads_left[me] > 0 {
            let mut best: Option<(usize, f32)> = None;
            for e in 0..NUM_EDGES {
                if g.road_legal(me, e) {
                    let rv = self.road_value(e);
                    if best.map_or(true, |(_, b)| rv > b) {
                        best = Some((e, rv));
                    }
                }
            }
            if let Some((e, rv)) = best {
                if rv > 0.0 {
                    let need = if has_spot { 0.3 } else { 1.0 };
                    out.push(Candidate { kind: Kind::Road, value: p.road_pri * need * (0.5 + rv / 6.0), cost: COST_ROAD, action: A_ROAD + e });
                }
            }
        }
        if !g.dev_deck.is_empty() {
            let budget_blocked = p.tactics.dev_budget && g.cities_left[me] == 4 && g.dev_bought[me] >= 2;
            if !budget_blocked {
                let army = if self.pursuing_army() { 1.0 } else { 0.3 };
                out.push(Candidate { kind: Kind::Dev, value: p.dev_pri * (1.2 + self.army_drive() * army), cost: COST_DEV, action: A_BUY_DEV });
            }
        }
        out.sort_by(|a, b| b.value.total_cmp(&a.value));
        out
    }

    fn missing(&self, cost: &[u8; 5]) -> [u8; 5] {
        let h = self.g.hands[self.me];
        let mut m = [0u8; 5];
        for r in 0..5 {
            m[r] = cost[r].saturating_sub(h[r]);
        }
        m
    }

    /// One bank trade toward `cost`, only when the trades can complete it. Cards in `reserve`
    /// are never given away.
    fn trade_toward(&self, cost: &[u8; 5], reserve: &[u8; 5]) -> Option<usize> {
        let g = self.g;
        let h = g.hands[self.me];
        let missing = self.missing(cost);
        let total_missing: u8 = missing.iter().sum();
        if total_missing == 0 {
            return None;
        }
        let mut capacity = 0u8;
        let mut give = None;
        let mut best_excess = -1i32;
        for gr in 0..5 {
            let surplus = h[gr].saturating_sub(cost[gr].max(reserve[gr]));
            let rate = g.trade_rate(self.me, gr);
            capacity += surplus / rate;
            if surplus >= rate {
                let excess = surplus as i32 - rate as i32;
                if excess > best_excess {
                    best_excess = excess;
                    give = Some(gr);
                }
            }
        }
        if capacity < total_missing {
            return None;
        }
        let give = give?;
        let get = (0..5).filter(|&r| missing[r] > 0 && g.bank[r] > 0).max_by_key(|&r| missing[r])?;
        let a = trade_index(give, get);
        if self.mask[a] {
            Some(a)
        } else {
            None
        }
    }

    fn reserved_ok(&self, c: &Candidate, top: &Candidate) -> bool {
        let h = self.g.hands[self.me];
        (0..5).all(|r| h[r] - c.cost[r] >= h[r].min(top.cost[r]))
    }

    fn main_action(&self, rng: &mut Rng) -> usize {
        let g = self.g;
        let me = self.me;
        let t = &self.p.tactics;
        let vp = g.vp(me);
        let cands = self.candidates();

        // A build that wins the game now.
        if vp + 1 >= g.config.vp_to_win {
            for c in &cands {
                if matches!(c.kind, Kind::City | Kind::Settlement) && self.mask[c.action] {
                    return c.action;
                }
            }
        }

        if !g.dev_played_this_turn {
            if self.mask[A_KNIGHT] && self.should_knight() {
                return A_KNIGHT;
            }
            if self.mask[A_PLAY_MONOPOLY] {
                let est = (0..5).map(|r| self.opp_estimate(r)).fold(0.0, f32::max);
                let threshold = if t.monopoly_timing { 6.0 } else { 3.0 };
                let hold = t.save_closing_cards && vp + 2 < g.config.vp_to_win && est < 8.0;
                if est >= threshold && !hold {
                    return A_PLAY_MONOPOLY;
                }
            }
            let saving = t.save_closing_cards && vp + 2 < g.config.vp_to_win;
            if self.mask[A_PLAY_YEAR_OF_PLENTY] && !saving {
                if cands.iter().any(|c| c.value > 0.0 && self.missing(&c.cost).iter().sum::<u8>() <= 2 && self.missing(&c.cost).iter().sum::<u8>() > 0) {
                    return A_PLAY_YEAR_OF_PLENTY;
                }
            }
            if self.mask[A_PLAY_ROAD_BUILDING] && !saving {
                let best = (0..NUM_EDGES).filter(|&e| g.road_legal(me, e)).map(|e| self.road_value(e)).fold(0.0, f32::max);
                if best > 1.0 {
                    return A_PLAY_ROAD_BUILDING;
                }
            }
        }

        if let Some(top) = cands.first().copied() {
            for c in &cands {
                if self.mask[c.action] && (c.kind == top.kind || self.reserved_ok(c, &top)) {
                    return c.action;
                }
            }
            let bank = if self.p.bank_trading {
                cands.iter().take(2).find_map(|c| self.trade_toward(&c.cost, &top.cost))
            } else {
                None
            };
            // A 2:1 harbor trade is cheap and certain. In other cases, ask the players first.
            let bank_is_cheap = bank.is_some_and(|a| g.trade_rate(me, trade_parts(a).0) <= 2);
            if !bank_is_cheap {
                if let Some(a) = self.consider_domestic_open(&cands, rng) {
                    return a;
                }
            }
            if let Some(a) = bank {
                return a;
            }
        }

        if t.avoid_discard && g.hand_total(me) > 7 {
            for c in &cands {
                if self.mask[c.action] {
                    return c.action;
                }
            }
            if let Some(a) = self.dump_trade(&cands) {
                return a;
            }
        }
        A_END_TURN
    }

    pub fn res_value(&self, r: usize) -> f32 {
        self.p.res_weight[r] * (1.0 + 0.35 * self.scarcity[r])
    }

    /// Highest-value build or buy intent in the main phase, if any.
    pub fn top_plan(&self) -> Option<PlanHint> {
        let c = self.candidates().into_iter().next()?;
        let kind = match c.kind {
            Kind::City => "city",
            Kind::Settlement => "settlement",
            Kind::Road => "road",
            Kind::Dev => "dev",
        };
        Some(PlanHint {
            kind,
            action: c.action,
            label: describe(c.action),
            value: c.value,
            cost: c.cost,
        })
    }

    /// Worth of one card of `r` toward a build. The value is near 1.0. It is higher for a resource
    /// that the strategy wants, that is rare on the board, or that this seat seldom produces.
    fn card_worth(&self, r: usize) -> f32 {
        let mean = (self.p.res_weight.iter().sum::<f32>() / 5.0).max(1e-3);
        let taste = 0.5 + 0.5 * self.p.res_weight[r] / mean;
        let replace = 1.0 + 0.25 * (1.0 - self.my_pips[r] / 6.0).max(0.0);
        taste * replace * (1.0 + 0.25 * self.scarcity[r])
    }

    /// Worth of a hand for the next builds. Each card counts one time only: first for the top
    /// build, then for the second build, then as a spare. Spare cards have less value, and a spare
    /// that has a good harbor rate is cheaper to give away.
    fn hand_utility(&self, cands: &[Candidate], hand: &[u8; 5]) -> f32 {
        const PLAN_CARD: [f32; 2] = [1.0, 0.5];
        const PLAN_DONE: [f32; 2] = [0.8, 0.3];
        const SPARE: [f32; 4] = [0.35, 0.25, 0.15, 0.1];
        let mut left = *hand;
        let mut u = 0.0;
        for (i, c) in cands.iter().take(2).enumerate() {
            let mut missing = 0;
            for r in 0..5 {
                let used = left[r].min(c.cost[r]);
                left[r] -= used;
                missing += c.cost[r] - used;
                u += used as f32 * PLAN_CARD[i] * self.card_worth(r);
            }
            u += PLAN_DONE[i]
                * match missing {
                    0 => 1.0,
                    1 => 0.35,
                    _ => 0.0,
                };
        }
        for r in 0..5 {
            let harbor = match self.g.trade_rate(self.me, r) {
                2 => 0.7,
                3 => 0.85,
                _ => 1.0,
            };
            for k in 0..left[r] as usize {
                u += SPARE[k.min(3)] * harbor * self.card_worth(r);
            }
        }
        u
    }

    /// Change in hand utility when this seat receives `gain` and pays `loss`. `None` when the seat
    /// cannot pay.
    fn trade_net(&self, cands: &[Candidate], gain: &[u8; 5], loss: &[u8; 5]) -> Option<f32> {
        let h = self.g.hands[self.me];
        let after = swap_cards(&h, gain, loss)?;
        Some(self.hand_utility(cands, &after) - self.hand_utility(cands, &h))
    }

    /// Net utility that a trade must reach before this seat accepts it. A generous bot has a lower
    /// bar, and a very generous bot (more than about 0.73) accepts a small loss.
    fn accept_bar(&self) -> f32 {
        0.40 - 0.55 * self.p.generosity
    }

    /// Extra net utility that a trade with `other` must give, because the trade also helps `other`.
    /// `None` means that `other` is too near the win for any trade.
    fn leader_cost(&self, other: usize) -> Option<f32> {
        let g = self.g;
        let vp = g.public_vp(other);
        let win = g.config.vp_to_win;
        if vp + 2 >= win {
            return None;
        }
        let lead = vp.saturating_sub(g.public_vp(self.me)) as f32;
        Some(0.05 * lead + if vp + 3 >= win { 0.2 } else { 0.0 })
    }

    /// True when the trade lets this seat complete a winning build in the current turn.
    fn trade_wins_now(&self, cands: &[Candidate], gain: &[u8; 5], loss: &[u8; 5]) -> bool {
        let g = self.g;
        if g.current as usize != self.me || g.vp(self.me) + 1 < g.config.vp_to_win {
            return false;
        }
        let Some(after) = swap_cards(&g.hands[self.me], gain, loss) else {
            return false;
        };
        cands.iter().any(|c| matches!(c.kind, Kind::City | Kind::Settlement) && (0..5).all(|r| after[r] >= c.cost[r]))
    }

    /// Estimate (0..1) that `other` holds `want` and is ready to take `give`. This uses only the
    /// card tracker and the public board, not the hidden hand.
    fn partner_interest(&self, other: usize, other_pips: &[f32; 5], give: &[u8; 5], want: usize) -> f32 {
        let known = &self.g.tracker.known[self.me][other];
        let hold = match known[want] {
            0 if self.g.tracker.unknown[self.me][other] > 0 => 0.3,
            0 => 0.0,
            1 => 0.6,
            _ => 1.0,
        };
        let lack = (0..5)
            .filter(|&r| give[r] > 0)
            .map(|r| if known[r] == 0 { 1.0 } else { 0.5 } * if other_pips[r] < 3.0 { 1.0 } else { 0.7 })
            .fold(0.0, f32::max);
        let sweet = if give.iter().sum::<u8>() > 1 { 1.4 } else { 1.0 };
        (hold * lack * sweet).min(1.0)
    }

    fn pips_of(&self, seat: usize) -> [f32; 5] {
        let g = self.g;
        let mut out = [0f32; 5];
        for v in 0..NUM_VERTICES {
            if g.owner(v) == Some(seat) {
                let mult = if g.is_city(v) { 2.0 } else { 1.0 };
                let vp = g.board.vertex_pips(v);
                for r in 0..5 {
                    out[r] += vp[r] as f32 * mult;
                }
            }
        }
        out
    }

    /// The offer that this seat wants to make now, as `(give, want)`.
    ///
    /// The result depends only on the game state, so each compose step finds the same offer again.
    /// The number of offers already made in this turn selects the rank, so a refused offer is not
    /// repeated in the same turn.
    fn offer_plan(&self, cands: &[Candidate]) -> Option<([u8; 5], [u8; 5])> {
        const MIN_NET: f32 = 0.3;
        const MIN_INTEREST: f32 = 0.5;
        let g = self.g;
        if g.domestic_offers >= MAX_BOT_OFFERS {
            return None;
        }
        let h = g.hands[self.me];
        let partners: Vec<(usize, [f32; 5], bool)> = (0..4)
            .filter(|&o| o != self.me && g.hand_total(o) > 0)
            .map(|o| (o, self.pips_of(o), self.leader_cost(o).is_some()))
            .collect();
        let mut plans: Vec<(f32, [u8; 5], [u8; 5])> = Vec::new();
        for (i, target) in cands.iter().take(2).enumerate() {
            let missing = self.missing(&target.cost);
            let total_missing: u8 = missing.iter().sum();
            // Offer only when one card completes the build. This keeps the number of offers small.
            if total_missing != 1 {
                continue;
            }
            // Cards above the cost of the top build (and of the target) are the true surplus.
            let surplus: [u8; 5] = std::array::from_fn(|r| {
                let reserve = if i == 0 { target.cost[r] } else { target.cost[r].max(cands[0].cost[r]) };
                h[r].saturating_sub(reserve)
            });
            for want in (0..5).filter(|&r| missing[r] > 0) {
                let mut ask = [0u8; 5];
                ask[want] = 1;
                for a in (0..5).filter(|&r| r != want && surplus[r] > 0) {
                    let mut single = [0u8; 5];
                    single[a] = 1;
                    let mut gives = vec![single];
                    for b in (a..5).filter(|&r| r != want) {
                        let mut pair = single;
                        pair[b] += 1;
                        if pair[b] <= surplus[b] {
                            gives.push(pair);
                        }
                    }
                    for give in gives {
                        if plans.iter().any(|p| p.1 == give && p.2 == ask) {
                            continue;
                        }
                        let Some(net) = self.trade_net(cands, &ask, &give) else { continue };
                        if net < MIN_NET {
                            continue;
                        }
                        let wins = self.trade_wins_now(cands, &ask, &give);
                        let interest = partners
                            .iter()
                            .filter(|p| p.2 || wins)
                            .map(|(o, pips, _)| self.partner_interest(*o, pips, &give, want))
                            .fold(0.0, f32::max);
                        if interest >= MIN_INTEREST {
                            plans.push((net * interest, give, ask));
                        }
                    }
                }
            }
        }
        plans.sort_by(|a, b| b.0.total_cmp(&a.0));
        plans.get(g.domestic_offers as usize).map(|p| (p.1, p.2))
    }

    /// Open a domestic trade when a sensible offer exists. The random gate keeps the number of
    /// offers in a game near the human number.
    fn consider_domestic_open(&self, cands: &[Candidate], rng: &mut Rng) -> Option<usize> {
        const OPEN_RATE: f64 = 0.25;
        let g = self.g;
        if !g.is_legal(A_DOMESTIC) || self.offer_plan(cands).is_none() {
            return None;
        }
        // Opponents refuse a seat that is near the win, so such a seat seldom asks.
        let near_win = g.public_vp(self.me) + 2 >= g.config.vp_to_win;
        let rate = if near_win { OPEN_RATE * 0.3 } else { OPEN_RATE };
        (rng.unit() < rate).then_some(A_DOMESTIC)
    }

    /// Counter-offer to the standing offer, as `(give, want)` from this seat's view.
    ///
    /// This seat gives the cards that the proposer asked for, and asks for a different card that
    /// the proposer is known to hold, or for one more card. `None` when the offer is not close or
    /// when no fair counter reaches the accept bar.
    fn counter_plan(&self, cands: &[Candidate], d: &DomesticTrade) -> Option<([u8; 5], [u8; 5])> {
        const CLOSE: f32 = 0.6;
        let bar = self.accept_bar().max(0.0) + self.leader_cost(d.proposer as usize)?;
        let give = d.offer_want;
        let paid: u8 = give.iter().sum();
        if paid > 2 || self.trade_net(cands, &d.offer_give, &give)? < bar - CLOSE {
            return None;
        }
        let known = self.g.tracker.known[self.me][d.proposer as usize];
        let holds = |want: &[u8; 5]| (0..5).all(|r| known[r].max(d.offer_give[r]) >= want[r]);
        let mut best: Option<(f32, [u8; 5])> = None;
        for r in (0..5).filter(|&r| give[r] == 0) {
            let mut swap = [0u8; 5];
            swap[r] = paid;
            let mut extra = d.offer_give;
            extra[r] += 1;
            for want in [swap, extra] {
                let asked: u8 = want.iter().sum();
                if want == d.offer_give || asked > paid + 1 || !holds(&want) {
                    continue;
                }
                let Some(net) = self.trade_net(cands, &want, &give) else { continue };
                // The proposer confirms an equal number of cards more often, so ask for an
                // additional card only when there is no good equal swap.
                let score = net - if asked > paid { 1.0 } else { 0.0 };
                if net >= bar && best.map_or(true, |(s, _)| score > s) {
                    best = Some((score, want));
                }
            }
        }
        best.map(|(_, want)| (give, want))
    }

    /// Edit the draft one card at a time until it matches the planned offer, then submit it. Cancel
    /// when there is no good offer.
    fn domestic_compose(&self) -> usize {
        let g = self.g;
        let d = g.domestic.as_ref().expect("compose");
        let cands = self.candidates();
        let plan = if d.is_counter { self.counter_plan(&cands, d) } else { self.offer_plan(&cands) };
        let Some((give, want)) = plan else {
            return A_TRADE_CANCEL;
        };
        // Remove cards first, because a resource cannot be on the two sides at the same time.
        let edit = (0..5)
            .find_map(|r| {
                if d.give[r] > give[r] {
                    Some(A_TRADE_GIVE_DEC + r)
                } else if d.want[r] > want[r] {
                    Some(A_TRADE_WANT_DEC + r)
                } else {
                    None
                }
            })
            .or_else(|| {
                (0..5).find_map(|r| {
                    if d.give[r] < give[r] {
                        Some(A_TRADE_GIVE_INC + r)
                    } else if d.want[r] < want[r] {
                        Some(A_TRADE_WANT_INC + r)
                    } else {
                        None
                    }
                })
            })
            .unwrap_or(A_TRADE_SUBMIT);
        if g.is_legal(edit) {
            edit
        } else {
            A_TRADE_CANCEL
        }
    }

    fn domestic_respond(&self) -> usize {
        let g = self.g;
        let d = g.domestic.as_ref().expect("respond");
        let Some(leader_cost) = self.leader_cost(d.proposer as usize) else {
            return A_TRADE_REJECT;
        };
        let cands = self.candidates();
        // The hand of this seat includes the cards when `trade_net` gives a value.
        let Some(net) = self.trade_net(&cands, &d.offer_give, &d.offer_want) else {
            return A_TRADE_REJECT;
        };
        if net >= self.accept_bar() + leader_cost {
            return A_TRADE_ACCEPT;
        }
        if g.is_legal(A_DOMESTIC) && self.counter_plan(&cands, d).is_some() {
            return A_DOMESTIC;
        }
        A_TRADE_REJECT
    }

    /// Complete the trade with the partner that gives the best net utility. Cancel when each
    /// partner costs more than the generosity slack.
    fn domestic_confirm(&self) -> usize {
        let g = self.g;
        let d = g.domestic.as_ref().expect("confirm");
        let cands = self.candidates();
        let slack = 0.2 * self.p.generosity;
        let mut best = (f32::NEG_INFINITY, A_TRADE_CANCEL);
        for partner in d.confirmable_partners(&g.hands) {
            let (gain, loss) = match &d.replies[partner] {
                TradeReply::Accept => (d.offer_want, d.offer_give),
                TradeReply::Counter { give, want } => (*give, *want),
                _ => continue,
            };
            let Some(net) = self.trade_net(&cands, &gain, &loss) else { continue };
            let score = match self.leader_cost(partner) {
                _ if self.trade_wins_now(&cands, &gain, &loss) => f32::MAX,
                Some(cost) => net - cost,
                None => continue,
            };
            if score > best.0 {
                best = (score, A_TRADE_CONFIRM + (partner + 4 - d.proposer as usize) % 4 - 1);
            }
        }
        if best.0 >= -slack {
            best.1
        } else {
            A_TRADE_CANCEL
        }
    }

    /// A trade that lowers the hand size, toward the top candidate when possible.
    fn dump_trade(&self, cands: &[Candidate]) -> Option<usize> {
        let g = self.g;
        let h = g.hands[self.me];
        let target = cands.first().map(|c| c.cost).unwrap_or([0; 5]);
        let give = (0..5).filter(|&r| h[r] >= g.trade_rate(self.me, r)).max_by_key(|&r| h[r] as i32 - target[r] as i32)?;
        let missing = self.missing(&target);
        let get = (0..5)
            .filter(|&r| r != give && g.bank[r] > 0)
            .max_by(|&a, &b| (missing[a] as f32 + self.p.res_weight[a] * 0.1).total_cmp(&(missing[b] as f32 + self.p.res_weight[b] * 0.1)))?;
        let a = trade_index(give, get);
        if self.mask[a] {
            Some(a)
        } else {
            None
        }
    }

    fn should_knight(&self) -> bool {
        let t = &self.p.tactics;
        if self.robber_on_me() {
            return true;
        }
        if self.knight_gives_army() && (self.army_drive() > 0.0 || self.g.vp(self.me) + 2 >= self.g.config.vp_to_win) {
            return true;
        }
        t.early_knights && self.army_drive() > 0.0
    }

    fn robber_action(&self) -> usize {
        let g = self.g;
        let topo = topology();
        let t = &self.p.tactics;
        let late = g.public_vp(self.me) >= 6;
        let mut best = (f32::NEG_INFINITY, A_ROBBER);
        for tile in 0..19 {
            if !self.mask[A_ROBBER + tile] {
                continue;
            }
            let mut s = 0.0;
            let pp = pips(g.board.tile_num[tile]) as f32;
            let res = g.board.tile_res[tile];
            let mut resfac = 1.0;
            if t.robber_phase_resource && res != DESERT {
                if (res as usize == WHEAT && !late) || (res as usize == ORE && late) {
                    resfac = 1.6;
                }
            }
            let mut any_opp = false;
            for &v in &topo.tile_vertices[tile] {
                let v = v as usize;
                if let Some(o) = g.owner(v) {
                    let mult = if g.is_city(v) { 2.0 } else { 1.0 };
                    if o == self.me {
                        s -= 10.0 * mult;
                    } else {
                        any_opp = true;
                        let lead = if t.robber_leader { 1.0 + g.public_vp(o) as f32 / 3.0 } else { 1.0 };
                        s += mult * pp * lead * resfac + 0.1 * g.hand_total(o) as f32;
                    }
                }
            }
            if !any_opp {
                s -= 1.0;
            }
            if s > best.0 {
                best = (s, A_ROBBER + tile);
            }
        }
        best.1
    }

    fn steal_action(&self) -> usize {
        let g = self.g;
        let mut best = (f32::NEG_INFINITY, A_STEAL);
        for k in 0..3 {
            if !self.mask[A_STEAL + k] {
                continue;
            }
            let o = (self.me + k + 1) % 4;
            let s = if self.p.tactics.robber_leader { g.public_vp(o) as f32 * 10.0 } else { 0.0 } + g.hand_total(o) as f32;
            if s > best.0 {
                best = (s, A_STEAL + k);
            }
        }
        best.1
    }

    fn discard_action(&self) -> usize {
        let g = self.g;
        let h = g.hands[self.me];
        let target = self.candidates().first().map(|c| c.cost).unwrap_or([0; 5]);
        let mut best = (f32::NEG_INFINITY, A_DISCARD);
        for r in 0..5 {
            if !self.mask[A_DISCARD + r] {
                continue;
            }
            let s = h[r] as f32 - target[r] as f32 * 1.5 - self.p.res_weight[r] * 0.3;
            if s > best.0 {
                best = (s, A_DISCARD + r);
            }
        }
        best.1
    }

    fn choose_resource(&self) -> usize {
        let g = self.g;
        if g.phase == Phase::Monopoly {
            let r = (0..5).max_by(|&a, &b| self.opp_estimate(a).total_cmp(&self.opp_estimate(b))).unwrap();
            return A_CHOOSE + r;
        }
        for c in self.candidates() {
            let m = self.missing(&c.cost);
            if let Some(r) = (0..5).filter(|&r| m[r] > 0 && self.mask[A_CHOOSE + r]).max_by_key(|&r| m[r]) {
                return A_CHOOSE + r;
            }
        }
        let r = (0..5).filter(|&r| self.mask[A_CHOOSE + r]).max_by(|&a, &b| self.p.res_weight[a].total_cmp(&self.p.res_weight[b])).unwrap();
        A_CHOOSE + r
    }

    fn best_road_action(&self) -> usize {
        let mut best = (f32::NEG_INFINITY, usize::MAX);
        for e in 0..NUM_EDGES {
            if self.mask[A_ROAD + e] {
                let v = self.road_value(e);
                if v > best.0 {
                    best = (v, A_ROAD + e);
                }
            }
        }
        best.1
    }

    fn setup_road_action(&self) -> usize {
        let g = self.g;
        let topo = topology();
        let v = g.setup_vertex as usize;
        let mut best = (f32::NEG_INFINITY, usize::MAX);
        for e in 0..NUM_EDGES {
            if !self.mask[A_ROAD + e] {
                continue;
            }
            let [a, b] = topo.edge_vertices[e];
            let f = if a as usize == v { b as usize } else { a as usize };
            let val = self.reach(f, e, 2);
            let port_bonus = if g.board.vertex_port[f] != NO_PORT { 0.3 } else { 0.0 };
            if val + port_bonus > best.0 {
                best = (val + port_bonus, A_ROAD + e);
            }
        }
        best.1
    }
}

/// Hand after it receives `gain` and pays `loss`, or `None` when it cannot pay.
fn swap_cards(hand: &[u8; 5], gain: &[u8; 5], loss: &[u8; 5]) -> Option<[u8; 5]> {
    let mut out = *hand;
    for r in 0..5 {
        out[r] = out[r].checked_sub(loss[r])? + gain[r];
    }
    Some(out)
}

pub fn decide(g: &Game, p: &Params, rng: &mut Rng) -> usize {
    let me = g.acting_seat();
    let ctx = Ctx::new(g, me, p);
    match g.phase {
        Phase::SetupSettlement => {
            let mut best = (f32::NEG_INFINITY, usize::MAX);
            for v in 0..NUM_VERTICES {
                if ctx.mask[A_SETTLE + v] && ctx.spot[v] > best.0 {
                    best = (ctx.spot[v], A_SETTLE + v);
                }
            }
            best.1
        }
        Phase::SetupRoad => ctx.setup_road_action(),
        Phase::PreRoll => {
            if ctx.mask[A_KNIGHT] && ctx.should_knight() {
                A_KNIGHT
            } else {
                A_ROLL
            }
        }
        Phase::Main => ctx.main_action(rng),
        Phase::Discard => ctx.discard_action(),
        Phase::MoveRobber => ctx.robber_action(),
        Phase::Steal => ctx.steal_action(),
        Phase::RoadBuilding => ctx.best_road_action(),
        Phase::YearOfPlenty | Phase::Monopoly => ctx.choose_resource(),
        Phase::TradeCompose => ctx.domestic_compose(),
        Phase::TradeRespond => ctx.domestic_respond(),
        Phase::TradeConfirm => ctx.domestic_confirm(),
        Phase::GameOver => panic!("no action after game over"),
    }
}

/// Chance that the Easy bot takes a trade. It looks only at card counts: a card that it does not
/// hold is good, and a card that it has two or more of is cheap. It does not examine its builds.
fn easy_accept_chance(g: &Game, me: usize, other: usize, gain: &[u8; 5], loss: &[u8; 5]) -> f64 {
    let hand = g.hands[me];
    let fills_gap = (0..5).any(|r| gain[r] > 0 && hand[r] == 0);
    let pays_spare = (0..5).all(|r| loss[r] == 0 || hand[r] > loss[r]);
    let fair = gain.iter().sum::<u8>() >= loss.iter().sum::<u8>();
    let chance = match (fair, fills_gap, pays_spare) {
        (true, true, true) => 0.7,
        (true, true, false) | (true, false, true) => 0.25,
        _ => 0.05,
    };
    let near_win = g.public_vp(other) + 2 >= g.config.vp_to_win;
    if near_win {
        chance * 0.25
    } else {
        chance
    }
}

/// Approximation of the current Colonist NPC: simple, greedy, and noisy.
pub fn decide_easy(g: &Game, rng: &mut Rng) -> usize {
    let me = g.acting_seat();
    let legal = g.legal_actions();
    let pick = |rng: &mut Rng, v: &[usize]| v[rng.below(v.len())];
    let topo = topology();
    let total_pips = |v: usize| g.board.vertex_pips(v).iter().map(|&x| x as f32).sum::<f32>();
    match g.phase {
        Phase::SetupSettlement => {
            let mut best = (NEG, legal[0]);
            for &a in &legal {
                let s = total_pips(a - A_SETTLE) + rng.unit() as f32 * 4.0;
                if s > best.0 {
                    best = (s, a);
                }
            }
            best.1
        }
        Phase::PreRoll => {
            let t = g.robber as usize;
            let on_me = topo.tile_vertices[t].iter().any(|&v| g.owner(v as usize) == Some(me));
            if legal.contains(&A_KNIGHT) && on_me {
                A_KNIGHT
            } else {
                A_ROLL
            }
        }
        Phase::Main => {
            let has = |a: usize| legal.contains(&a);
            let cities: Vec<usize> = legal.iter().copied().filter(|&a| (A_CITY..A_ROAD).contains(&a)).collect();
            if !cities.is_empty() {
                return pick(rng, &cities);
            }
            let settles: Vec<usize> = legal.iter().copied().filter(|&a| a < A_CITY).collect();
            if !settles.is_empty() {
                return *settles.iter().max_by(|&&a, &&b| total_pips(a).total_cmp(&total_pips(b))).unwrap();
            }
            if !g.dev_played_this_turn {
                for a in [A_PLAY_MONOPOLY, A_PLAY_YEAR_OF_PLENTY, A_PLAY_ROAD_BUILDING] {
                    if has(a) {
                        return a;
                    }
                }
            }
            let roads: Vec<usize> = legal.iter().copied().filter(|&a| (A_ROAD..A_ROBBER).contains(&a)).collect();
            if !roads.is_empty() && rng.unit() < 0.5 {
                return pick(rng, &roads);
            }
            if has(A_BUY_DEV) && rng.unit() < 0.5 {
                return A_BUY_DEV;
            }
            if g.hand_total(me) > 7 {
                let trades: Vec<usize> = legal.iter().copied().filter(|&a| (A_TRADE..A_BUY_DEV).contains(&a)).collect();
                if !trades.is_empty() {
                    return pick(rng, &trades);
                }
            }
            if has(A_DOMESTIC) && g.hand_total(me) > 0 && rng.unit() < 0.04 {
                return A_DOMESTIC;
            }
            A_END_TURN
        }
        Phase::TradeCompose => {
            // A short offer: one card that this seat holds most of, for one card that it holds
            // least of.
            if legal.contains(&A_TRADE_SUBMIT) {
                return A_TRADE_SUBMIT;
            }
            let d = g.domestic.as_ref().expect("compose");
            let hand = g.hands[me];
            let give = (0..5).filter(|&r| legal.contains(&(A_TRADE_GIVE_INC + r))).max_by_key(|&r| hand[r]);
            let want = (0..5).filter(|&r| legal.contains(&(A_TRADE_WANT_INC + r))).min_by_key(|&r| hand[r]);
            match (give, want) {
                (Some(r), _) if d.give == [0; 5] => A_TRADE_GIVE_INC + r,
                (_, Some(r)) if d.want == [0; 5] => A_TRADE_WANT_INC + r,
                _ => A_TRADE_CANCEL,
            }
        }
        Phase::TradeRespond => {
            let d = g.domestic.as_ref().expect("respond");
            if legal.contains(&A_TRADE_ACCEPT) && rng.unit() < easy_accept_chance(g, me, d.proposer as usize, &d.offer_give, &d.offer_want) {
                return A_TRADE_ACCEPT;
            }
            // Counters are rare for Easy so games do not stall in compose wars.
            if legal.contains(&A_DOMESTIC) && rng.unit() < 0.05 {
                return A_DOMESTIC;
            }
            A_TRADE_REJECT
        }
        Phase::TradeConfirm => {
            let d = g.domestic.as_ref().expect("confirm");
            for partner in d.confirmable_partners(&g.hands) {
                let chance = match &d.replies[partner] {
                    TradeReply::Accept => 0.8,
                    TradeReply::Counter { give, want } => easy_accept_chance(g, me, partner, give, want),
                    _ => 0.0,
                };
                if rng.unit() < chance {
                    return A_TRADE_CONFIRM + (partner + 4 - me) % 4 - 1;
                }
            }
            A_TRADE_CANCEL
        }
        Phase::MoveRobber => {
            let opp: Vec<usize> = legal
                .iter()
                .copied()
                .filter(|&a| {
                    let t = a - A_ROBBER;
                    topo.tile_vertices[t].iter().any(|&v| matches!(g.owner(v as usize), Some(o) if o != me))
                        && !topo.tile_vertices[t].iter().any(|&v| g.owner(v as usize) == Some(me))
                })
                .collect();
            if opp.is_empty() {
                pick(rng, &legal)
            } else {
                pick(rng, &opp)
            }
        }
        _ => pick(rng, &legal),
    }
}
