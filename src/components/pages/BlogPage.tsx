import Link from "next/link";
import { articles, platforms } from "@/lib/articles";
import { getLocalPosts } from "@/lib/posts";
import SiteImage from "@/components/site-image";
import BlogIndex, { type BlogItem } from "./BlogIndex";

/* Option C — magazine: featured place/photo story hero, then one merged
   list (Migrax RSS tech + local content/posts) with category filters.
   Until the first local post is published the hero is a clearly labelled
   "coming soon" placeholder — no invented article. */

export default function BlogPage() {
  const local = getLocalPosts();
  const featured = local.find((p) => p.featured) ?? local[0];
  const latest = featured ? undefined : [...articles].sort((a, b) => b.date.localeCompare(a.date))[0];

  const items: BlogItem[] = [
    ...articles.map((a): BlogItem => ({
      key: a.url, title: a.title, sub: a.sub, date: a.date, displayDate: a.displayDate,
      tag: a.tag, category: "tech", url: a.url, external: true,
    })),
    ...local.map((p): BlogItem => ({
      key: p.slug, title: p.title, sub: p.excerpt, date: p.date, displayDate: p.displayDate,
      tag: p.location ? `${p.category} · ${p.location}` : p.category,
      category: p.category, url: `/blog/${p.slug}/`, external: false,
    })),
  ].sort((a, b) => b.date.localeCompare(a.date))
   .filter((i) => !latest || i.key !== latest.url); // the featured article isn't listed twice

  return (
    <>
<section className="page view view-inner on" id="page-blog" aria-label="Blog">
  <div className="hero">
    <div className="hero-meta"><span className="mono">Feroz Shah — <b>02 / Blog</b></span><span className="mono">Tech · Places · Photo notes</span></div>
    <span className="hero-ghost" aria-hidden="true">02</span><h1 className="poster" aria-label="Blog">Bl<span className="poster-chip type" aria-hidden="true">notes</span><span className="serif">og</span><span className="dot">.</span></h1>
    <div className="hero-row">
      <p className="hero-intro">Database migrations and platform tools — and the <span className="serif">valleys and places</span> behind the camera since 2014.</p>
      <div className="hero-side">
        <a href="https://migrax.org/blog/" target="_blank" rel="noopener">migrax.org/blog ↗</a>
        <span className="mono">Tech opens on Migrax · places live here</span>
      </div>
    </div>
  </div>

  {featured ? (
    <Link className="mag-featured" href={`/blog/${featured.slug}/`} data-cursor="Read">
      <span className="mag-media">
        {featured.cover && (featured.cover.startsWith("/") || featured.cover.startsWith("http")
          ? /* eslint-disable-next-line @next/next/no-img-element */ <img src={featured.cover} alt={featured.coverAlt} />
          : <SiteImage asset={featured.cover} alt={featured.coverAlt || featured.title} priority />)}
      </span>
      <span className="mag-text">
        <span className="mono mag-kicker">Featured · {featured.category}{featured.location ? ` · ${featured.location}` : ""}</span>
        <span className="mag-title">{featured.title}</span>
        <span className="mag-excerpt">{featured.excerpt}</span>
        <span className="mono mag-meta"><time dateTime={featured.date}>{featured.displayDate}</time> — Read the story →</span>
      </span>
    </Link>
  ) : latest ? (
    /* No place/photo story yet: lead with the newest tech article instead of a placeholder. */
    <a className="mag-featured mag-solo" href={latest.url} target="_blank" rel="noopener" data-cursor="Read">
      <span className="mag-text">
        <span className="mono mag-kicker">Latest · {latest.tag}</span>
        <span className="mag-title">{latest.title}</span>
        <span className="mag-excerpt">{latest.sub}</span>
        <span className="mono mag-meta"><time dateTime={latest.date}>{latest.displayDate}</time> — Read on the Migrax blog ↗</span>
      </span>
    </a>
  ) : null}

  <div className="filterbar"><span className="mono">All posts, newest first</span><span className="mono" style={{color: "var(--dim)"} as React.CSSProperties}>Tech canonical on migrax.org — also Hashnode, Medium, DEV, X</span></div>
  <BlogIndex items={items} />
  <div className="cta-panel"><span className="ghost-w" aria-hidden="true">W.</span>
    <span className="mono" style={{color: "var(--accent)"} as React.CSSProperties}>More where these came from</span>
    <h2>Follow the <span className="serif">build log</span></h2>
    <p>Every tech article lives on the Migrax blog and is cross-posted to Hashnode, Medium, DEV and X — read it wherever you already are.</p>
    <div className="cta-row">{platforms.map((p) => (<a key={p.url} href={p.url} target="_blank" rel="noopener">{p.name} ↗</a>))}<a href="/blog/feed.xml">RSS feed ↗</a><a className="ghost" href="https://github.com/fsmutimeer" target="_blank" rel="noopener">The code on GitHub ↗</a></div>
  </div>
</section>
    </>
  );
}
