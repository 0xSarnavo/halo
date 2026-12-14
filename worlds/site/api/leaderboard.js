// GET /api/leaderboard: Bradley-Terry scores from every head-to-head win, plus win rates and #1 counts per group.
import { GROUPS, redis } from "./_lib.js";

function bradleyTerry(names, wins) {
  // wins[a][b] = times a ranked above b. Minorisation-maximisation updates, then an Elo-like scale around 1000.
  const p = Object.fromEntries(names.map((n) => [n, 1]));
  for (let iter = 0; iter < 300; iter++) {
    for (const a of names) {
      let won = 0, denom = 0;
      for (const b of names) {
        if (a === b) continue;
        const ab = wins[a]?.[b] || 0, ba = wins[b]?.[a] || 0;
        won += ab;
        if (ab + ba) denom += (ab + ba) / (p[a] + p[b]);
      }
      p[a] = denom ? Math.max(won, 0.5) / denom : p[a];
    }
    const mean = Math.exp(names.reduce((s, n) => s + Math.log(p[n]), 0) / names.length);
    for (const n of names) p[n] /= mean;
  }
  return Object.fromEntries(names.map((n) => [n, Math.round(1000 + 400 * Math.log10(p[n]))]));
}

export default async function handler(req, res) {
  const [pairs, firsts, shown, votes, voters] = await Promise.all([
    redis.hgetall("pairs"), redis.hgetall("firsts"), redis.hgetall("shown"), redis.get("vote_count"), redis.scard("voters"),
  ]);
  const names = [...new Set(Object.values(GROUPS))];
  const wins = {}, record = Object.fromEntries(names.map((n) => [n, { won: 0, lost: 0 }]));
  for (const [key, value] of Object.entries(pairs || {})) {
    const [a, b] = key.split(">");
    const n = Number(value);
    (wins[a] ||= {})[b] = n;
    if (record[a]) record[a].won += n;
    if (record[b]) record[b].lost += n;
  }
  const scores = bradleyTerry(names, wins);
  const rows = names.map((name) => ({
    name, model: name.replace(" + guide", ""), guide: name.endsWith("+ guide"), score: scores[name],
    win_rate: record[name].won + record[name].lost ? record[name].won / (record[name].won + record[name].lost) : null,
    firsts: Number(firsts?.[name] || 0), shown: Number(shown?.[name] || 0),
  })).sort((x, y) => y.score - x.score);
  res.setHeader("Cache-Control", "s-maxage=15, stale-while-revalidate=60");
  return res.status(200).json({ votes: Number(votes || 0), voters: Number(voters || 0), rows });
}
