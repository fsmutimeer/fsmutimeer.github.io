import { articles } from "@/lib/articles";
import { getLocalPosts } from "@/lib/posts";
import { SITE_URL } from "@/lib/seo";

export const dynamic = "force-static";

/* RSS 2.0 feed for the whole blog: place/photo stories hosted here plus the
   tech articles that live on migrax.org (linked to their canonical URL). */
const x = (s: string) =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&apos;");
const rfc822 = (d: string) => new Date(d.length === 10 ? d + "T00:00:00Z" : d).toUTCString();

export function GET() {
  const items = [
    ...getLocalPosts().map((p) => ({ title: p.title, url: `${SITE_URL}/blog/${p.slug}/`, date: p.date, description: p.excerpt, category: p.category })),
    ...articles.map((a) => ({ title: a.title, url: a.url, date: a.date, description: a.sub, category: "tech" })),
  ].sort((a, b) => b.date.localeCompare(a.date));

  const xml = `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
<channel>
<title>Feroz Shah — Blog</title>
<link>${SITE_URL}/blog/</link>
<atom:link href="${SITE_URL}/blog/feed.xml" rel="self" type="application/rss+xml" />
<description>Database migrations, Quarkus and platform engineering, plus place and photo stories from the Kalash valleys.</description>
<language>en</language>
${items.map((i) => `<item>
<title>${x(i.title)}</title>
<link>${x(i.url)}</link>
<guid isPermaLink="true">${x(i.url)}</guid>
<pubDate>${rfc822(i.date)}</pubDate>
<category>${x(i.category)}</category>
<description>${x(i.description)}</description>
</item>`).join("\n")}
</channel>
</rss>
`;
  return new Response(xml, { headers: { "Content-Type": "application/rss+xml; charset=utf-8" } });
}
