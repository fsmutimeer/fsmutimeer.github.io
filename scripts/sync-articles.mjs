#!/usr/bin/env node
// Sync articles from the Migrax blog RSS feed into src/lib/articles.json.
// Canonical source: https://migrax.org/blog/ (feed: /feed_rss_created.xml).
// New articles published on migrax.org appear here after the next run
// (daily workflow, or automatically at build time via the prebuild hook).
// Graceful: any fetch/parse failure keeps the existing JSON and exits 0,
// so offline builds and CI never break. No-op when nothing changed.
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const FEED = "https://migrax.org/feed_rss_created.xml";
const OUT = join(dirname(fileURLToPath(import.meta.url)), "..", "src", "lib", "articles.json");

const decode = (s) =>
  s
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, "$1")
    .replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"').replace(/&#39;|&apos;/g, "'")
    .replace(/<[^>]+>/g, "").trim();

const pick = (block, tag) => {
  const m = block.match(new RegExp(`<${tag}[^>]*>([\\s\\S]*?)</${tag}>`));
  return m ? decode(m[1]) : "";
};

async function main() {
  let xml;
  try {
    const res = await fetch(FEED, { headers: { "user-agent": "fsmutimeer.github.io article sync" } });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    xml = await res.text();
  } catch (err) {
    console.log(`sync-articles: fetch failed (${err.message}); keeping existing articles.json`);
    return;
  }

  const items = [...xml.matchAll(/<item>([\s\S]*?)<\/item>/g)].map((m) => m[1]);
  const articles = items
    .map((item) => {
      const title = pick(item, "title");
      const url = pick(item, "link");
      const pub = new Date(pick(item, "pubDate"));
      const categories = [...item.matchAll(/<category[^>]*>([\s\S]*?)<\/category>/g)]
        .map((c) => decode(c[1]))
        .filter((c) => c && c !== "Migrax");
      const sub = pick(item, "description");
      if (!title || !url || Number.isNaN(pub.getTime())) return null;
      return {
        title,
        date: pub.toISOString().slice(0, 10),
        displayDate: pub.toLocaleDateString("en-US", {
          month: "short", day: "numeric", year: "numeric", timeZone: "UTC",
        }),
        url,
        tag: ["Migrax", ...categories.slice(0, 2)].join(" · "),
        sub,
      };
    })
    .filter(Boolean)
    .sort((a, b) => b.date.localeCompare(a.date));

  if (articles.length === 0) {
    console.log("sync-articles: feed parsed to 0 articles; keeping existing articles.json");
    return;
  }

  const next = JSON.stringify(articles, null, 2) + "\n";
  const prev = existsSync(OUT) ? readFileSync(OUT, "utf8") : "";
  if (next === prev) {
    console.log(`sync-articles: no change (${articles.length} articles)`);
    return;
  }
  writeFileSync(OUT, next);
  console.log(`sync-articles: updated articles.json (${articles.length} articles, latest: ${articles[0].title})`);
}

main().catch((err) => {
  console.log(`sync-articles: ${err.message}; keeping existing articles.json`);
});
