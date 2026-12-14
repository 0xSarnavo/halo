// POST /api/vote: one ranking for one round. Checks the ballot, limits spam, counts head-to-head wins, returns the reveal.
import { GROUPS, ROUNDS, hashIp, readBody, redis } from "./_lib.js";

const VOTES_PER_MINUTE = 20;

export default async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ error: "POST only" });
  let body;
  try { body = readBody(req); } catch { return res.status(400).json({ error: "bad JSON" }); }
  const { voter, round, ranking, answers, note, nickname, started_at } = body;
  const ids = ROUNDS[round];
  if (!/^[a-z0-9-]{8,64}$/.test(voter || "")) return res.status(400).json({ error: "bad voter id" });
  if (!ids) return res.status(400).json({ error: "unknown round" });
  if (!Array.isArray(ranking) || ranking.length !== ids.length || new Set(ranking).size !== ids.length || !ranking.every((id) => ids.includes(id))) {
    return res.status(400).json({ error: "the ranking must list every world of the round once" });
  }
  const reveal = Object.fromEntries(ids.map((id) => [id, GROUPS[id]]));
  const ip = hashIp(req.headers["x-forwarded-for"]);
  const minuteKey = `rl:${ip}:${Math.floor(Date.now() / 60000)}`;
  const count = await redis.incr(minuteKey);
  if (count === 1) await redis.expire(minuteKey, 120);
  if (count > VOTES_PER_MINUTE) return res.status(429).json({ error: "too many votes, wait a minute" });
  const fresh = await redis.set(`voted:${round}:${voter}`, 1, { nx: true });
  if (!fresh) return res.status(409).json({ error: "already voted on this round", reveal });

  const groups = ranking.map((id) => GROUPS[id]);
  const pipe = redis.pipeline();
  for (let i = 0; i < groups.length; i++) {
    for (let j = i + 1; j < groups.length; j++) pipe.hincrby("pairs", `${groups[i]}>${groups[j]}`, 1);
    pipe.hincrby("shown", groups[i], 1);
  }
  pipe.hincrby("firsts", groups[0], 1);
  pipe.lpush("votes", JSON.stringify({
    voter, ip, nickname: String(nickname || "").slice(0, 40), round, ranking: groups,
    answers: answers && typeof answers === "object" ? answers : {}, note: String(note || "").slice(0, 500),
    started_at, submitted_at: new Date().toISOString(),
  }));
  pipe.sadd("voters", voter);
  pipe.incr("vote_count");
  await pipe.exec();
  return res.status(200).json({ ok: true, reveal });
}
