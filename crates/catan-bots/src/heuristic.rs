use crate::params::Params;
use catan_core::action::*;
use catan_core::board::*;
use catan_core::game::*;
use catan_core::topology::{topology, NUM_EDGES, NUM_VERTICES};
use catan_core::trade::TradeReply;
use catan_core::{Game, Phase, Rng, NUM_ACTIONS};

const NEG: f32 = -1e9;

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
            if self.p.bank_trading {
                for c in cands.iter().take(2) {
                    if let Some(a) = self.trade_toward(&c.cost, &top.cost) {
                        return a;
                    }
                }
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
        if g.config.player_trade && g.domestic_offers < MAX_DOMESTIC_OFFERS {
            if let Some(a) = self.consider_domestic_open(&cands, rng) {
                return a;
            }
        }
        let _ = rng;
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

    fn bag_value(&self, bag: &[u8; 5]) -> f32 {
        (0..5).map(|r| bag[r] as f32 * self.res_value(r)).sum()
    }

    /// Open a domestic trade when a bank trade cannot finish the top build and a 1:1 swap helps.
    fn consider_domestic_open(&self, cands: &[Candidate], rng: &mut Rng) -> Option<usize> {
        let g = self.g;
        if !g.legal_actions().contains(&A_DOMESTIC) {
            return None;
        }
        let top = cands.first()?;
        let missing = self.missing(&top.cost);
        if missing.iter().sum::<u8>() == 0 {
            return None;
        }
        let h = g.hands[self.me];
        let surplus_r = (0..5)
            .filter(|&r| h[r] > top.cost[r] && missing[r] == 0)
            .max_by(|&a, &b| (h[a] as f32 * self.res_value(a)).total_cmp(&(h[b] as f32 * self.res_value(b))))?;
        let need_r = (0..5).filter(|&r| missing[r] > 0).max_by(|&a, &b| self.res_value(a).total_cmp(&self.res_value(b)))?;
        // Prefer domestic when bank rate is harsh and someone might hold the card.
        let bank_ok = self.trade_toward(&top.cost, &top.cost).is_some();
        if bank_ok && rng.unit() < 0.85 {
            return None;
        }
        if h[surplus_r] == 0 {
            return None;
        }
        // Keep open rate modest so training games stay short.
        if rng.unit() < 0.55 {
            return None;
        }
        let _ = (surplus_r, need_r);
        Some(A_DOMESTIC)
    }

    fn domestic_compose(&self, rng: &mut Rng) -> usize {
        let g = self.g;
        let legal = g.legal_actions();
        let d = g.domestic.as_ref().expect("compose");
        if legal.contains(&A_TRADE_SUBMIT) && d.offer_ok() {
            // Submit a sensible swap, or any legal offer once edits run short.
            let cands = self.candidates();
            let top = cands.first().map(|c| c.cost).unwrap_or([0; 5]);
            let miss = self.missing(&top);
            let helps = (0..5).any(|r| d.want[r] > 0 && miss[r] > 0);
            let gives_surplus = (0..5).any(|r| d.give[r] > 0 && self.g.hands[self.me][r] > top[r]);
            let edits_tight = g.compose_edits + 2 >= g.config.max_compose_edits;
            if (helps && gives_surplus)
                || (d.is_counter && self.bag_value(&d.want) + 0.05 >= self.bag_value(&d.give))
                || edits_tight
            {
                return A_TRADE_SUBMIT;
            }
        }
        // Grow the draft toward missing / surplus.
        let cands = self.candidates();
        let top = cands.first().map(|c| c.cost).unwrap_or([0; 5]);
        let miss = self.missing(&top);
        for r in 0..5 {
            if miss[r] > 0 && legal.contains(&(A_TRADE_WANT_INC + r)) {
                return A_TRADE_WANT_INC + r;
            }
        }
        for r in (0..5).rev() {
            let surplus = self.g.hands[self.me][r].saturating_sub(top[r]);
            if surplus > 0 && legal.contains(&(A_TRADE_GIVE_INC + r)) {
                return A_TRADE_GIVE_INC + r;
            }
        }
        // Counter with a simple high-value ask.
        for r in 0..5 {
            if legal.contains(&(A_TRADE_WANT_INC + r)) {
                return A_TRADE_WANT_INC + r;
            }
        }
        for r in 0..5 {
            if legal.contains(&(A_TRADE_GIVE_INC + r)) {
                return A_TRADE_GIVE_INC + r;
            }
        }
        if legal.contains(&A_TRADE_SUBMIT) {
            return A_TRADE_SUBMIT;
        }
        let _ = rng;
        A_TRADE_CANCEL
    }

    fn domestic_respond(&self) -> usize {
        let g = self.g;
        let legal = g.legal_actions();
        let d = g.domestic.as_ref().expect("respond");
        let recv = self.bag_value(&d.offer_give);
        let pay = self.bag_value(&d.offer_want);
        let cands = self.candidates();
        let top = cands.first().map(|c| c.cost).unwrap_or([0; 5]);
        let miss = self.missing(&top);
        let helps_build = (0..5).any(|r| d.offer_give[r] > 0 && miss[r] > 0);
        let ratio_ok = recv + if helps_build { 0.35 } else { 0.0 } >= pay * 0.95;
        if ratio_ok && legal.contains(&A_TRADE_ACCEPT) {
            return A_TRADE_ACCEPT;
        }
        // Occasional counter when the offer is bad and we still need cards for a build.
        if legal.contains(&A_DOMESTIC) && miss.iter().sum::<u8>() > 0 && recv + 0.2 < pay {
            let they_want_ok = (0..5).any(|r| d.offer_want[r] > 0 && g.hands[self.me][r] > top[r]);
            if they_want_ok {
                return A_DOMESTIC;
            }
        }
        A_TRADE_REJECT
    }

    fn domestic_confirm(&self) -> usize {
        let g = self.g;
        let legal = g.legal_actions();
        let d = g.domestic.as_ref().expect("confirm");
        let mut best = (f32::NEG_INFINITY, A_TRADE_CANCEL);
        for &a in &legal {
            if !(A_TRADE_CONFIRM..A_TRADE_GIVE_INC).contains(&a) {
                continue;
            }
            let rel = a - A_TRADE_CONFIRM + 1;
            let partner = (d.proposer as usize + rel) % 4;
            let (gain, loss) = match &d.replies[partner] {
                TradeReply::Accept => (d.offer_want, d.offer_give),
                TradeReply::Counter { give, want } => (*give, *want),
                _ => continue,
            };
            let score = self.bag_value(&gain) - self.bag_value(&loss);
            if score > best.0 {
                best = (score, a);
            }
        }
        if best.0 >= -0.05 {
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
        Phase::TradeCompose => ctx.domestic_compose(rng),
        Phase::TradeRespond => ctx.domestic_respond(),
        Phase::TradeConfirm => ctx.domestic_confirm(),
        Phase::GameOver => panic!("no action after game over"),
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
            // Prefer a short offer: one give and one want, then submit.
            if legal.contains(&A_TRADE_SUBMIT) {
                return A_TRADE_SUBMIT;
            }
            let incs: Vec<usize> = legal
                .iter()
                .copied()
                .filter(|&a| (A_TRADE_GIVE_INC..A_TRADE_GIVE_DEC).contains(&a) || (A_TRADE_WANT_INC..A_TRADE_WANT_DEC).contains(&a))
                .collect();
            if !incs.is_empty() {
                return pick(rng, &incs);
            }
            A_TRADE_CANCEL
        }
        Phase::TradeRespond => {
            if legal.contains(&A_TRADE_ACCEPT) && rng.unit() < 0.45 {
                return A_TRADE_ACCEPT;
            }
            // Counters are rare for Easy so games do not stall in compose wars.
            if legal.contains(&A_DOMESTIC) && rng.unit() < 0.05 {
                return A_DOMESTIC;
            }
            A_TRADE_REJECT
        }
        Phase::TradeConfirm => {
            let confs: Vec<usize> = legal.iter().copied().filter(|&a| (A_TRADE_CONFIRM..A_TRADE_GIVE_INC).contains(&a)).collect();
            if !confs.is_empty() && rng.unit() < 0.7 {
                return pick(rng, &confs);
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
