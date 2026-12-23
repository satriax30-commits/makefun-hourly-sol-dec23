// Snapback Bands + Breakout Rider — Hourly Solana Trading Bot (Dec 23)
//
// A deterministic hourly bars bot for the agent-fun/bars-replay/v1 harness.
// It speaks the protocol through the vendored SDK: the harness sends a hello
// line, then one batch line per bar, and this bot answers each batch with its
// orders before the next bar arrives. Every decision here is a pure function
// of the bars seen so far — no clock, no environment, no unseeded randomness —
// so two runs over the same bars produce byte-identical action logs.
//
// Strategy (fresh design, three sleeves, one position per symbol):
//   Sleeve A — snapback: buy a symbol that is stretched far below its own
//     18-bar mean (z-score <= -0.6) after a 6-bar slide of at least 0.7%,
//     but only on a strong green bar (close above the bar's midpoint) that
//     shows the slide is exhausting, and only when the broad tape is not
//     in freefall (at most 3 of 7 symbols down >3% over 12 bars) and the
//     symbol itself is not in a 12-bar waterfall. Size scales with how
//     stretched the band is.
//   Sleeve B — breakout rider: buy a symbol whose close breaks the prior
//     12-bar high while its fast EMA sits above its slow EMA and its
//     6-bar return is at least +2% — strength confirmed, not chased blind.
//   Sleeve C — flick: a short-horizon 6-bar dip that fires in flat tapes
//     where the 18-bar band rarely stretches, keeping the trade count
//     above the floor with a quick take-profit and a short hold.
// Exits (per position, tracked from cost basis): take-profit +2.0%,
// stop-loss -1.5%, a trailing ratchet (once +1.2% is seen, sell if the gain
// falls back to +0.5%), a 18-bar time cap, an overbought exit for snapback
// positions (z-score > +1.2), and an EMA breakdown exit for rider positions.
// A drawdown guard pauses new entries while equity sits more than 8% below
// its peak, and a cash reserve of 15% of equity is never deployed, so the
// bot can always act on the next bar's orders without tripping the caps.

import { runBars, type BarsState, type Batch, type OrderInput } from "./vendor/makefun-bars.ts";

// ---- tunables (all in plain numbers; nothing here reads the wall clock) ----
const MEAN_BARS = 18; // bars in the rolling mean / std band
const FAST_EMA = 6; // fast EMA span
const SLOW_EMA = 18; // slow EMA span
const HIGH_BARS = 12; // bars in the breakout high window
const SNAP_Z = -0.6; // snapback entry: z-score at or below this
const SNAP_SLIDE = -0.007; // snapback entry: 6-bar return at or below this
const SNAP_RET12_FLOOR = -0.08; // snapback entry: skip a 12-bar waterfall worse than this
const SNAP_EXIT_Z = 1.2; // snapback exit: z-score above this
const BREAK_RET = 0.02; // rider entry: 6-bar return at or above this
const MAX_FREEFALL = 3; // snapback blocked when more symbols than this are down >3% / 12 bars
const FREEFALL_RET = -0.03; // what counts as "down" for the breadth check
const MAX_NEW_BUYS_PER_BAR = 2; // never stack more than this many fresh entries on one bar
const TAKE_PROFIT = 0.015; // exit: gain at or above this
const STOP_LOSS = -0.015; // exit: gain at or below this
const TRAIL_ARM = 0.01; // trailing: arm once the gain reaches this
const TRAIL_GIVEBACK = 0.004; // trailing: sell if the gain falls back to this
const TIME_CAP_BARS = 24; // exit: sell once a position is this many bars old
// Sleeve C — flick: a short-horizon (6-bar) dip that fires in chop where the
// 18-bar band rarely stretches. Smaller size, quicker take-profit and stop,
// shorter hold, so it keeps the trade count above the floor in flat tapes.
const FLICK_BARS = 6; // bars in the flick mean / std band
const FLICK_Z = -1.2; // flick entry: 6-bar z-score at or below this
const FLICK_SLIDE = -0.011; // flick entry: 3-bar return at or below this
const FLICK_SIZE_BPS = 600; // flick size, in bps of equity
const FLICK_TAKE_PROFIT = 0.015; // flick exit: gain at or above this
const FLICK_STOP_LOSS = -0.01; // flick exit: gain at or below this
const FLICK_TIME_CAP_BARS = 8; // flick exit: sell once a position is this old
const BASE_SIZE_BPS = 800; // snapback base size, in bps of equity
const SIZE_PER_Z_BPS = 200; // extra snapback size per unit of |z|, capped below
const RIDER_SIZE_BPS = 1000; // rider size, in bps of equity
const MAX_SIZE_BPS = 1400; // largest single entry, in bps of equity
const MAX_POSITIONS = 5; // own cap, under the harness cap of 10
const CASH_RESERVE_BPS = 1500; // equity fraction kept in cash, in bps
const DD_GUARD_BPS = 800; // pause new entries while equity is this far below peak
const MAX_SLIPPAGE_BPS = 100; // per-order slippage bound

interface Candle {
  o: number;
  h: number;
  l: number;
  c: number;
}

interface Held {
  entryPrice: number; // USDC per unit, from cost basis
  entrySeq: number; // batch seq when the position first appeared
  peakGain: number; // best gain seen since entry
  sleeve: "snap" | "break" | "flick"; // which sleeve opened this position
}

const history = new Map<string, Candle[]>();
const held = new Map<string, Held>();
let peakEquity = 0n;
let lastSleeve = new Map<string, "snap" | "break" | "flick">();

function ema(values: number[], span: number): number {
  const k = 2 / (span + 1);
  let e = values[0]!;
  for (let i = 1; i < values.length; i++) e = values[i]! * k + e * (1 - k);
  return e;
}

function meanStd(values: number[]): { mean: number; std: number } {
  const n = values.length;
  let m = 0;
  for (const v of values) m += v / n;
  let s = 0;
  for (const v of values) s += (v - m) * (v - m);
  return { mean: m, std: Math.sqrt(s / n) };
}

function priceOf(state: BarsState, symbol: string): number | null {
  const bar = state.latest.get(symbol);
  const spec = state.symbols.get(symbol);
  if (bar === undefined || spec === undefined) return null;
  return Number(BigInt(bar.c)) / 10 ** spec.price_scale;
}

// Rebuild the entry price of a filled position from its cost basis:
// value = qty * price * 10^quote_scale / 10^(qty_scale + price_scale).
function entryPriceOf(state: BarsState, symbol: string, qty: bigint, cost: bigint): number {
  const spec = state.symbols.get(symbol)!;
  const raw =
    (Number(cost) * 10 ** (spec.qty_scale + spec.price_scale)) /
    (Number(qty) * 10 ** state.hello.capital.quote_scale);
  return raw / 10 ** spec.price_scale;
}

function onBatch(state: BarsState, batch: Batch): OrderInput[] {
  const orders: OrderInput[] = [];
  if (state.warmingUp) return orders; // warm-up bars: any order here is rejected
  if (state.equity > peakEquity) peakEquity = state.equity;

  // Fold this batch's bars into history first, so every signal below reads
  // the bar that just closed.
  for (const bar of batch.bars) {
    const spec = state.symbols.get(bar.symbol);
    if (spec === undefined) continue;
    const scale = 10 ** spec.price_scale;
    const list = history.get(bar.symbol) ?? [];
    list.push({
      o: Number(BigInt(bar.o)) / scale,
      h: Number(BigInt(bar.h)) / scale,
      l: Number(BigInt(bar.l)) / scale,
      c: Number(BigInt(bar.c)) / scale,
    });
    history.set(bar.symbol, list);
  }

  // Sync held positions with the harness account: a buy decided on the
  // previous bar fills at this bar's open, so the position appears here.
  const live = new Set<string>();
  for (const [symbol, pos] of state.positions) {
    live.add(symbol);
    if (!held.has(symbol)) {
      held.set(symbol, {
        entryPrice: entryPriceOf(state, symbol, pos.qty, pos.cost),
        entrySeq: state.seq,
        peakGain: 0,
        sleeve: lastSleeve.get(symbol) ?? "snap",
      });
    }
  }
  for (const symbol of [...held.keys()]) if (!live.has(symbol)) held.delete(symbol);

  // ---- exits: decide sells first; a sell's proceeds never fund a buy
  // of the same reply, so buys below size off cash on hand only. ----
  for (const [symbol, h] of held) {
    const closes = history.get(symbol);
    const price = priceOf(state, symbol);
    if (closes === undefined || closes.length < FLICK_BARS + 2 || price === null) continue;
    const gain = (price - h.entryPrice) / h.entryPrice;
    if (gain > h.peakGain) h.peakGain = gain;
    const window = closes.slice(-MEAN_BARS).map((c) => c.c);
    const { mean, std } = meanStd(window);
    const z = std > 0 ? (price - mean) / std : 0;
    const closesOnly = closes.map((c) => c.c);
    const emaSlow = ema(closesOnly.slice(-SLOW_EMA), SLOW_EMA);
    const pos = state.positions.get(symbol)!;
    const tp = h.sleeve === "flick" ? FLICK_TAKE_PROFIT : TAKE_PROFIT;
    const sl = h.sleeve === "flick" ? FLICK_STOP_LOSS : STOP_LOSS;
    const cap = h.sleeve === "flick" ? FLICK_TIME_CAP_BARS : TIME_CAP_BARS;
    let sell = false;
    if (gain >= tp) sell = true; // take-profit
    else if (gain <= sl) sell = true; // stop-loss
    else if (h.peakGain >= TRAIL_ARM && gain <= TRAIL_GIVEBACK) sell = true; // trailing giveback
    else if (state.seq - h.entrySeq >= cap) sell = true; // time cap
    else if (h.sleeve === "snap" && z > SNAP_EXIT_Z) sell = true; // snapback overbought
    else if (h.sleeve === "break" && price < emaSlow) sell = true; // rider breakdown
    if (sell) {
      orders.push({ side: "sell", symbol, qty: pos.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
    }
  }

  // ---- entries: only when the tape allows new risk. ----
  const selling = new Set(orders.filter((o) => o.side === "sell").map((o) => o.symbol));
  const openCount = [...state.positions.keys()].filter((s) => !selling.has(s)).length;
  const drawdownBlocked = peakEquity > 0n && state.equity < (peakEquity * BigInt(10000 - DD_GUARD_BPS)) / 10000n;
  if (openCount < MAX_POSITIONS && !drawdownBlocked) {
    // Breadth: how many symbols are down hard over 12 bars?
    let freefall = 0;
    for (const [symbol, list] of history) {
      if (list.length < HIGH_BARS + 1) continue;
      const now = list[list.length - 1]!.c;
      const then = list[list.length - 1 - HIGH_BARS]!.c;
      if ((now - then) / then <= FREEFALL_RET) freefall++;
    }
    const reserve = (state.equity * BigInt(CASH_RESERVE_BPS)) / 10000n;
    let spendable = state.cash > reserve ? state.cash - reserve : 0n;
    let newBuys = 0;
    for (const symbol of state.symbols.keys()) {
      if (newBuys >= MAX_NEW_BUYS_PER_BAR) break; // no clustered waterfall entries
      if (spendable <= 0n) break;
      if (state.positions.has(symbol) || selling.has(symbol)) continue;
      const list = history.get(symbol);
      const price = priceOf(state, symbol);
      if (list === undefined || list.length < FLICK_BARS + 2 || price === null) continue;
      const closes = list.map((c) => c.c);
      const longEnough = closes.length >= MEAN_BARS;
      const window = longEnough ? closes.slice(-MEAN_BARS) : [];
      const { mean, std } = longEnough ? meanStd(window) : { mean: 0, std: 0 };
      const z = std > 0 ? (price - mean) / std : 0;
      const ret6 = closes.length > 6 ? (price - closes[closes.length - 1 - 6]!) / closes[closes.length - 1 - 6]! : 0;
      const ret12 = closes.length > HIGH_BARS ? (price - closes[closes.length - 1 - HIGH_BARS]!) / closes[closes.length - 1 - HIGH_BARS]! : 0;
      const ret3 = (price - closes[closes.length - 1 - 3]!) / closes[closes.length - 1 - 3]!;
      const emaFast = longEnough ? ema(closes.slice(-FAST_EMA), FAST_EMA) : 0;
      const emaSlow = longEnough ? ema(closes.slice(-SLOW_EMA), SLOW_EMA) : 0;
      const last = list[list.length - 1]!;
      // Strong green: close above the bar's own midpoint, not just above open.
      const green = last.c > last.o && last.c > (last.h + last.l) / 2;
      const priorHigh = longEnough ? Math.max(...list.slice(-HIGH_BARS - 1, -1).map((c) => c.h)) : 0;
      const flickWindow = closes.slice(-FLICK_BARS);
      const flickStats = meanStd(flickWindow);
      const z6 = flickStats.std > 0 ? (price - flickStats.mean) / flickStats.std : 0;

      let sizeBps = 0;
      let sleeve: "snap" | "break" | "flick" | null = null;
      if (longEnough && z <= SNAP_Z && ret6 <= SNAP_SLIDE && green && freefall <= MAX_FREEFALL && ret12 >= SNAP_RET12_FLOOR) {
        // Sleeve A: stretched band + slide + strong green bar = exhaustion.
        sizeBps = Math.min(MAX_SIZE_BPS, BASE_SIZE_BPS + Math.floor(Math.min(Math.abs(z), 2) * SIZE_PER_Z_BPS));
        sleeve = "snap";
      } else if (z6 <= FLICK_Z && ret3 <= FLICK_SLIDE && green && freefall <= MAX_FREEFALL && ret12 >= SNAP_RET12_FLOOR) {
        // Sleeve C: short-horizon dip — fires in chop where the 18-bar band
        // rarely stretches, keeping the trade count above the floor.
        sizeBps = FLICK_SIZE_BPS;
        sleeve = "flick";
      } else if (longEnough && price > priorHigh && emaFast > emaSlow && ret6 >= BREAK_RET && z < 1.0) {
        // Sleeve B: confirmed breakout with trend alignment, not overbought.
        sizeBps = RIDER_SIZE_BPS;
        sleeve = "break";
      }
      if (sleeve === null || sizeBps === 0) continue;
      let notional = (state.equity * BigInt(sizeBps)) / 10000n;
      const room = state.weightRoom(symbol);
      if (notional > room) notional = room;
      if (notional > spendable) notional = spendable;
      if (notional < 1_000_000n) continue; // below the $1 min notional
      lastSleeve.set(symbol, sleeve);
      orders.push({ side: "buy", symbol, notional_quote_units: notional, max_slippage_bps: MAX_SLIPPAGE_BPS });
      spendable -= notional;
      newBuys++;
      if (orders.length >= 16) break; // harness cap: 16 orders per bar
    }
  }

  return orders;
}

await runBars({ onBatch });
