#!/usr/bin/env node
// Stat parity: the damage-calculator sidecar's level-50 Champions stats (its makeMon — the code path every query
// uses) against the pinned Showdown's for every forme of a team, Megas included. No turn is simulated: the ground
// truth is a Battle built by the local sim (storedStats + maxhp; a Mega forme via the sim's own spreadModify).
//   node tools/damage_calc/check_stat_parity.js [team file] [format id]       exit 0 = every forme matches
"use strict";
const fs = require("fs");
const path = require("path");

const REPO = path.resolve(__dirname, "..", "..");
const PS = path.join(REPO, "pokemon-showdown", "dist", "sim");
const { Teams } = require(PS);
const { Battle } = require(path.join(PS, "battle"));
const { makeMon } = require("./sidecar.js");

const teamPath = process.argv[2] || path.join(REPO, "teams", "Champions", "M-C", "Baltimore_Sand_Psy");
const formatid = process.argv[3] || "gen9championsvgc2026regmc";
const sets = Teams.import(fs.readFileSync(teamPath, "utf8"));
const battle = new Battle({ formatid });
battle.setPlayer("p1", { name: "a", team: Teams.pack(sets) });
battle.setPlayer("p2", { name: "b", team: Teams.pack(sets) });

const STATS = ["atk", "def", "spa", "spd", "spe"];
let bad = 0;
let checked = 0;
sets.forEach((set, i) => {
  const ps = battle.p1.pokemon[i];
  const formes = [[set.species, ps.storedStats]];
  const stone = set.item ? battle.dex.items.get(set.item).megaStone : null;
  if (stone) {
    const megaName = typeof stone === "string" ? stone : Object.values(stone)[0];
    formes.push([megaName, battle.spreadModify(battle.dex.species.get(megaName).baseStats, set)]);
  }
  for (const [name, psStats] of formes) {
    const mon = makeMon({ species: name, item: set.item, ability: set.ability, nature: set.nature, evs: set.evs }, "d");
    const diffs = STATS.filter((s) => mon.rawStats[s] !== psStats[s])
      .map((s) => `${s} calc ${mon.rawStats[s]} vs Showdown ${psStats[s]}`);
    if (mon.maxHP() !== ps.maxhp) diffs.push(`hp calc ${mon.maxHP()} vs Showdown ${ps.maxhp}`);
    checked += 1;
    if (diffs.length) bad += 1;
    console.log(`${name.padEnd(20)} ${diffs.length ? "MISMATCH " + diffs.join("; ") : "match"}  ` +
      `(hp ${ps.maxhp} · ${STATS.map((s) => psStats[s]).join("/")})`);
  }
});
console.log(bad ? `${bad} of ${checked} formes differ` : `all ${checked} formes match`);
process.exit(bad ? 1 : 0);
