import data from "./articles.json";

export type Article = {
  title: string;
  date: string; // ISO, from migrax.org RSS feed
  displayDate: string;
  url: string; // canonical: migrax.org
  tag: string;
  sub: string;
};

// Generated from https://migrax.org/feed_rss_created.xml by
// scripts/sync-articles.mjs (runs at build time + daily workflow).
// New migrax.org articles appear automatically after the next deploy.
// Same articles are cross-posted to Hashnode, Medium, DEV and X.
export const articles = data as Article[];

export const platforms = [
  { name: "Migrax blog", url: "https://migrax.org/blog/" },
  { name: "Hashnode", url: "https://fsmutimeer.hashnode.dev" },
  { name: "Medium", url: "https://medium.com/@ferozkalash" },
  { name: "DEV", url: "https://dev.to/fsmutimeer" },
  { name: "X", url: "https://x.com/fsmutimeer" },
];
