#!/usr/bin/env node
/**
 * Sync @fsmutimeer Instagram posts into public/photos/*.json via the
 * official Instagram Graph API (Instagram API with Instagram Login).
 *
 * Env:
 *   INSTAGRAM_ACCESS_TOKEN  long-lived user access token (required; absent = no-op)
 *   INSTAGRAM_USER_ID       optional; defaults to "me"
 *
 * Behaviour:
 *   - No token -> prints a notice and exits 0 (never fails CI/deploy).
 *   - Fetches media (id, caption, media_type, media_url, thumbnail_url,
 *     permalink, timestamp), newest first, paginating to the end.
 *   - Downloads each image, compresses via no deps (stores as-is if small;
 *     the site data file holds data URIs so GitHub Pages needs no binary
 *     asset pipeline), and rewrites public/photos/*.json only if changed.
 *   - Attempts a long-lived token refresh and prints the new token's
 *     expiry; if INSTAGRAM_TOKEN_OUTPUT is set (a file path), writes the
 *     refreshed token there so CI can update the secret via `gh secret set`
 *     when a GH_TOKEN with secrets permission is available. Refresh
 *     failures are warnings, not errors.
 */
import { readFileSync, writeFileSync, existsSync } from "node:fs";

const token = process.env.INSTAGRAM_ACCESS_TOKEN;
if (!token) {
  console.log("INSTAGRAM_ACCESS_TOKEN not set — skipping Instagram sync (no-op).");
  process.exit(0);
}
const userId = process.env.INSTAGRAM_USER_ID || "me";
/* children{...} expands carousel albums so every slide is kept,
   not just the cover (the bug that hid 42 slides from the site). */
const FIELDS = "id,caption,media_type,media_url,thumbnail_url,permalink,timestamp,children{media_type,media_url,thumbnail_url}";

async function refreshToken() {
  try {
    const url = `https://graph.instagram.com/refresh_access_token?grant_type=ig_refresh_token&access_token=${encodeURIComponent(token)}`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`refresh ${res.status}`);
    const data = await res.json();
    const days = Math.round((data.expires_in || 0) / 86400);
    console.log(`Token refreshed; valid ~${days} more days.`);
    if (process.env.INSTAGRAM_TOKEN_OUTPUT && data.access_token) {
      writeFileSync(process.env.INSTAGRAM_TOKEN_OUTPUT, data.access_token);
    }
  } catch (e) {
    console.warn(`Token refresh skipped: ${e.message}`);
  }
}

async function fetchAllMedia() {
  const items = [];
  let url = `https://graph.instagram.com/v21.0/${userId}/media?fields=${FIELDS}&limit=100&access_token=${encodeURIComponent(token)}`;
  while (url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`media fetch ${res.status}: ${await res.text()}`);
    const data = await res.json();
    items.push(...(data.data || []));
    url = data.paging?.next || null;
  }
  return items;
}

const MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
function titleFromCaption(caption, fallback) {
  if (!caption) return fallback;
  const first = caption.split("\n")[0].replace(/#\S+/g, "").trim();
  return (first || fallback).slice(0, 80);
}

async function toDataUri(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`image fetch ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  const type = res.headers.get("content-type") || "image/jpeg";
  return `data:${type};base64,${buf.toString("base64")}`;
}

import { readdirSync, mkdirSync } from "node:fs";
const existing = existsSync("public/photos")
  ? readdirSync("public/photos").filter((f) => /^\d+\.json$/.test(f))
      .flatMap((f) => JSON.parse(readFileSync(`public/photos/${f}`, "utf8")))
  : [];
const byLink = new Map(existing.map((p) => [p.link, p]));

const media = await fetchAllMedia();
const photos = [];
for (const m of media) {
  const prev = byLink.get(m.permalink);
  const d = new Date(m.timestamp);
  const meta = `${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}` +
    (m.media_type === "CAROUSEL_ALBUM" ? " · Carousel" : m.media_type === "VIDEO" ? " · Video" : "");
  if (prev && prev.meta === meta && (m.media_type !== "VIDEO" || prev.video) && (m.media_type !== "CAROUSEL_ALBUM" || prev.slides)) { photos.push(prev); continue; }
  const imgUrl = m.media_type === "VIDEO" ? m.thumbnail_url : m.media_url;
  if (!imgUrl) continue;
  const slides = m.media_type === "CAROUSEL_ALBUM"
    ? (prev?.slides || await Promise.all((m.children?.data || [])
        .filter((c) => c.media_type !== "VIDEO" && (c.media_url || c.thumbnail_url))
        .map(async (c) => ({ img: await toDataUri(c.media_url || c.thumbnail_url), w: 1080, h: 1080 }))))
    : undefined;
  photos.push({
    year: d.getUTCFullYear(),
    ...(slides && slides.length > 1 ? { slides } : {}),
    ...(m.media_type === "VIDEO" && m.media_url ? { type: "video", video: prev?.video || m.media_url } : {}),
    img: prev?.img || await toDataUri(imgUrl),
    alt: titleFromCaption(m.caption, "Instagram photo by Feroz Shah"),
    w: prev?.w || 1080, h: prev?.h || 1080,
    title: prev?.title || titleFromCaption(m.caption, "Untitled"),
    meta, link: m.permalink,
  });
}
photos.sort((a, b) => b.year - a.year);
mkdirSync("public/photos", { recursive: true });
const byYear = new Map();
for (const p of photos) byYear.set(p.year, [...(byYear.get(p.year) || []), p]);
let changed = false;
for (const [year, items] of byYear) {
  const file = `public/photos/${year}.json`;
  const next = JSON.stringify(items);
  if (!existsSync(file) || readFileSync(file, "utf8") !== next) {
    writeFileSync(file, next); changed = true;
  }
}
const indexNext = JSON.stringify([...byYear.keys()].sort((a, b) => b - a));
if (!existsSync("public/photos/index.json") || readFileSync("public/photos/index.json", "utf8") !== indexNext) {
  writeFileSync("public/photos/index.json", indexNext); changed = true;
}
console.log(changed
  ? `Updated public/photos/: ${existing.length} -> ${photos.length} photos.`
  : `No changes (${photos.length} photos).`);
await refreshToken();
