#!/usr/bin/env node
// Victory-Dance damage-calculator sidecar — the official Smogon damage calculator (@smogon/calc, the engine the
// Showdex extension uses) answering batched damage queries for the Champions format (the calculator's generation 0)
// over JSON lines on stdin / stdout. General-strength plan B2 (docs/general_strength_plan_2026-10-04.md); the Python
// side is v_dance/encoders/damage_calc.py.
//
//   startup  -> {"ready": true, "calc": "<version>", "gen": 0}
//   request  <- {"id": 7, "q": [QUERY, ...]}
//   response -> {"id": 7, "r": [[min, max, curHP, maxHP] | null, ...], "err": <count>, "first_err": "<message>"}
//
// QUERY = {"a": MON, "d": MON, "move": "rockslide", "f": FIELD, "crit": false}
// MON   = {"species", "item", "ability", "ability_on", "boosts": {"atk": 1, ...}, "status": "brn",
//          "hp_frac": 0..1 (current HP; default 1),
//          "stats": {"hp", "atk", "def", "spa", "spd", "spe"} (raw, unboosted — the encoder's estimates; omitted ->
//                    computed from "nature" + "evs" = Champions stat points),
//          "nature", "evs", "allies_fainted", "boosted_stat"}
//          Names may be display names or ids ("Sand Stream" / "sandstream").
// FIELD = {"weather", "terrain", "gravity", "magic_room", "wonder_room", "doubles" (default true),
//          "def": {"reflect", "light_screen", "aurora_veil", "friend_guard"},
//          "atk": {"helping_hand", "battery", "power_spot", "steely_spirit", "charge"},
//          "fairy_aura", "dark_aura", "aura_break",
//          "beads_of_ruin", "sword_of_ruin", "tablets_of_ruin", "vessel_of_ruin"}
//
// min / max = the fewest-hits low roll and the most-hits high roll (a 2-5 hit move: 2 hits at the low roll, 5 at the
// high; Skill Link always 5; Loaded Dice 4-5; a multi-accuracy move such as Triple Axel: 1 hit .. all hits).
// A query that fails (an unknown species or move) answers null and is counted; a batch never fails as a whole.
"use strict";
const readline = require("readline");
const calc = require("@smogon/calc");
const { calculate, Generations, Pokemon, Move, Field, toID } = calc;

const GEN = Generations.get(0); // Champions
const GEN9 = Generations.get(9); // the fallback table for names Champions lacks (e.g. the ability Simple)
const VERSION = require("@smogon/calc/package.json").version;

// The encoder's estimated RAW stats ride on the species object: Pokemon.clone() (which calculate() calls) rebuilds a
// Pokemon from its species + spread, but passes `overrides: this.species`, so a value stored on the species survives
// every clone and this patched calcStat returns it instead of the spread-derived stat. The patch goes on the BASE
// class (dist/pokemon): the package's exported Pokemon is a thin subclass, and clone() builds the base class — a
// subclass-only patch is silently lost in the copy every calculation runs on.
const BasePokemon = require("@smogon/calc/dist/pokemon").Pokemon;
const _calcStat = BasePokemon.prototype.calcStat;
BasePokemon.prototype.calcStat = function (gen, stat) {
  const raw = this.species && this.species.vdRawStats;
  if (raw && typeof raw[stat] === "number" && raw[stat] > 0) return raw[stat];
  return _calcStat.call(this, gen, stat);
};

const WEATHER = {
  sand: "Sand", sandstorm: "Sand", rain: "Rain", raindance: "Rain", sun: "Sun", sunnyday: "Sun",
  snow: "Snow", snowscape: "Snow", hail: "Hail", harshsunshine: "Harsh Sunshine", desolateland: "Harsh Sunshine",
  heavyrain: "Heavy Rain", primordialsea: "Heavy Rain", strongwinds: "Strong Winds", deltastream: "Strong Winds",
};
const TERRAIN = {
  electric: "Electric", electricterrain: "Electric", grassy: "Grassy", grassyterrain: "Grassy",
  psychic: "Psychic", psychicterrain: "Psychic", misty: "Misty", mistyterrain: "Misty",
};
const STATS = ["hp", "atk", "def", "spa", "spd", "spe"];
const BOOSTS = ["atk", "def", "spa", "spd", "spe"];
const STATUS = new Set(["brn", "par", "psn", "tox", "slp", "frz"]);

function canon(table, fallback, name) {
  if (!name) return undefined;
  const id = toID(name);
  const hit = table.get(id) || (fallback && fallback.get(id));
  return hit ? hit.name : undefined;
}

function speciesName(name, role) {
  if (!name) throw new Error("no species");
  const id = toID(name);
  // Stance Change: Aegislash attacks in its Blade forme and defends in its Shield forme.
  if (id === "aegislash" || id === "aegislashshield" || id === "aegislashblade") {
    return role === "a" ? "Aegislash-Blade" : "Aegislash-Shield";
  }
  const sp = GEN.species.get(id);
  if (sp) return sp.name;
  const s9 = GEN9.species.get(id);
  if (s9 && s9.baseSpecies && GEN.species.get(toID(s9.baseSpecies))) return GEN.species.get(toID(s9.baseSpecies)).name;
  // cosmetic formes (Vivillon-Marine, Alcremie-Ruby-Swirl, Furfrou-Matron …) → the base species
  const base = String(name).split("-")[0];
  const sb = GEN.species.get(toID(base));
  if (sb) return sb.name;
  throw new Error("unknown species " + name);
}

function makeMon(m, role) {
  if (!m) throw new Error("no " + (role === "a" ? "attacker" : "defender"));
  const name = speciesName(m.species, role);
  const opts = {
    level: 50,
    ability: canon(GEN.abilities, GEN9.abilities, m.ability),
    abilityOn: !!m.ability_on,
    item: canon(GEN.items, GEN9.items, m.item),
    nature: m.nature || undefined,
    evs: m.evs || undefined,
    status: STATUS.has(m.status) ? m.status : "",
    alliesFainted: m.allies_fainted || undefined,
    boostedStat: m.boosted_stat || undefined,
  };
  if (m.boosts) {
    const b = {};
    for (const s of BOOSTS) if (typeof m.boosts[s] === "number") b[s] = Math.max(-6, Math.min(6, m.boosts[s]));
    opts.boosts = b;
  }
  if (m.stats) {
    const raw = {};
    for (const s of STATS) if (typeof m.stats[s] === "number" && m.stats[s] > 0) raw[s] = Math.round(m.stats[s]);
    if (Object.keys(raw).length) opts.overrides = { vdRawStats: raw };
  }
  let mon = new Pokemon(GEN, name, opts);
  // current HP (a 0-HP defender never gets here — answer() short-circuits it, because the calculator reads a curHP
  // of 0 as "not given" and would rebuild the mon at full HP on every clone)
  const frac = typeof m.hp_frac === "number" ? Math.max(0, Math.min(1, m.hp_frac)) : 1;
  const cur = Math.max(1, Math.round(mon.maxHP() * frac));
  if (cur < mon.maxHP()) {
    opts.curHP = cur;
    mon = new Pokemon(GEN, name, opts);
  }
  return mon;
}

function makeField(f) {
  f = f || {};
  const d = f.def || {};
  const a = f.atk || {};
  return new Field({
    gameType: f.doubles === false ? "Singles" : "Doubles",
    weather: f.weather ? WEATHER[toID(f.weather)] : undefined,
    terrain: f.terrain ? TERRAIN[toID(f.terrain)] : undefined,
    isGravity: !!f.gravity, isMagicRoom: !!f.magic_room, isWonderRoom: !!f.wonder_room,
    isFairyAura: !!f.fairy_aura, isDarkAura: !!f.dark_aura, isAuraBreak: !!f.aura_break,
    isBeadsOfRuin: !!f.beads_of_ruin, isSwordOfRuin: !!f.sword_of_ruin,
    isTabletsOfRuin: !!f.tablets_of_ruin, isVesselOfRuin: !!f.vessel_of_ruin,
    attackerSide: {
      isHelpingHand: !!a.helping_hand, isBattery: !!a.battery, isPowerSpot: !!a.power_spot,
      isSteelySpirit: !!a.steely_spirit, isCharge: !!a.charge,
    },
    defenderSide: {
      isReflect: !!d.reflect, isLightScreen: !!d.light_screen, isAuroraVeil: !!d.aurora_veil,
      isFriendGuard: !!d.friend_guard,
    },
  });
}

// (fewest, most) hits for the band — see the header.
function hitSpan(moveId, attacker) {
  const data = GEN.moves.get(moveId);
  if (!data || !data.multihit) return null;
  if (typeof data.multihit === "number") {
    return data.multiaccuracy ? [1, data.multihit] : [data.multihit, data.multihit];
  }
  const [lo, hi] = data.multihit;
  if (attacker.hasAbility("Skill Link")) return [hi, hi];
  if (attacker.hasItem("Loaded Dice")) return [Math.max(lo, 4), hi];
  return [lo, hi];
}

function range(attacker, defender, moveId, field, crit, hits) {
  const opts = { ability: attacker.ability, item: attacker.item, species: attacker.name, isCrit: !!crit };
  if (hits) opts.hits = hits;
  const move = new Move(GEN, moveId, opts);
  const r = calculate(GEN, attacker, defender, move, field);
  return r.range();
}

function answer(q) {
  const attacker = makeMon(q.a, "a");
  const defender = makeMon(q.d, "d");
  if (q.d && typeof q.d.hp_frac === "number" && q.d.hp_frac <= 0) return [0, 0, 0, defender.maxHP()];
  const moveId = toID(q.move);
  if (!moveId || !GEN.moves.get(moveId)) throw new Error("unknown move " + q.move);
  const field = makeField(q.f);
  const span = hitSpan(moveId, attacker);
  let lo, hi;
  if (span && span[0] !== span[1]) {
    lo = range(attacker, defender, moveId, field, q.crit, span[0])[0];
    hi = range(attacker, defender, moveId, field, q.crit, span[1])[1];
  } else {
    [lo, hi] = range(attacker, defender, moveId, field, q.crit, span ? span[0] : undefined);
  }
  return [lo, hi, defender.curHP(), defender.maxHP()];
}

// a bounded cache keyed on the query's JSON text (the Python side sends canonical, sorted-key JSON)
const CACHE_MAX = 200000;
const cache = new Map();
function cached(key, q) {
  if (cache.has(key)) return cache.get(key);
  const v = answer(q);
  cache.set(key, v);
  if (cache.size > CACHE_MAX) {
    let n = Math.floor(CACHE_MAX / 10);
    for (const k of cache.keys()) { cache.delete(k); if (--n <= 0) break; }
  }
  return v;
}

function handle(line) {
  let req;
  try {
    req = JSON.parse(line);
  } catch (e) {
    return { id: null, r: [], err: 1, first_err: "bad request line: " + String(e && e.message) };
  }
  const out = [];
  let err = 0;
  let firstErr = null;
  for (const q of req.q || []) {
    try {
      out.push(cached(JSON.stringify(q), q));
    } catch (e) {
      out.push(null);
      err += 1;
      if (firstErr === null) firstErr = String(e && e.message ? e.message : e);
    }
  }
  return { id: req.id, r: out, err, first_err: firstErr };
}

if (require.main === module) {
  process.stdout.write(JSON.stringify({ ready: true, calc: VERSION, gen: GEN.num }) + "\n");
  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  rl.on("line", (line) => {
    if (!line.trim()) return;
    process.stdout.write(JSON.stringify(handle(line)) + "\n");
  });
  rl.on("close", () => process.exit(0));
} else {
  // required as a module (check_stat_parity.js): the same code paths every query uses
  module.exports = { answer, makeMon, makeField, speciesName, hitSpan, handle, GEN, VERSION };
}
