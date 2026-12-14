// Shared by the API routes: the Redis client, the hidden id -> group map, and a salted IP hash for rate limits.
import { createHash } from "node:crypto";
import { Redis } from "@upstash/redis";
import { GROUPS, ROUNDS } from "./_groups.js";

export { GROUPS, ROUNDS };

export const redis = new Redis({
  url: process.env.KV_REST_API_URL || process.env.UPSTASH_REDIS_REST_URL,
  token: process.env.KV_REST_API_TOKEN || process.env.UPSTASH_REDIS_REST_TOKEN,
});

export function hashIp(header) {
  const ip = String(header || "").split(",")[0].trim();
  return createHash("sha256").update(`${process.env.IP_SALT || "worlds"}:${ip}`).digest("hex").slice(0, 16);
}

export function readBody(req) {
  if (typeof req.body === "string") return JSON.parse(req.body || "{}");
  return req.body || {};
}
