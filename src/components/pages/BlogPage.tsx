import { articles, platforms } from "@/lib/articles";

export default function BlogPage() {
  return (
    <>
<section className="page view view-inner on" id="page-blog" aria-label="Blog">
  <div className="hero">
    <div className="hero-meta"><span className="mono">Feroz Shah — <b>03 / Writing</b></span><span className="mono">Notes from production</span><span className="mono">Migrax blog · Hashnode · Medium · DEV · X</span></div>
    <span className="hero-ghost" aria-hidden="true">03</span><h1 className="poster" aria-label="Writing">Wri<span className="poster-chip type" aria-hidden="true">notes</span><span className="serif">ting</span><span className="dot">.</span></h1>
    <div className="hero-row">
      <p className="hero-intro">Database migrations, Quarkus, and the tools I build around them — <span className="serif">written down</span> so the next person doesn't debug it twice.</p>
      <div className="hero-side">
        <a href="https://migrax.org/blog/" target="_blank" rel="noopener">migrax.org/blog ↗</a>
        <span className="mono">Each title opens the article itself</span>
      </div>
    </div>
    <div className="stats">
      <div className="stat"><b>{String(articles.length).padStart(2, "0")}</b><span className="mono">Posts</span></div>
      <div className="stat"><b>05</b><span className="mono">Platforms — Migrax, Hashnode, Medium, DEV, X</span></div>
      <div className="stat"><b>01</b><span className="mono">Head-to-head — vs Flyway</span></div>
      <div className="stat"><b>∞</b><span className="mono">Migrations, generated not written</span></div>
    </div>
  </div>

<div className="ticker" aria-hidden="true"><div className="ticker-track"><div style={{display: "flex"} as React.CSSProperties}><span>Migrations<i>✳</i></span><span><em>written down</em><i>✳</i></span><span>Spring Boot<i>✳</i></span><span>IntelliJ IDEA<i>✳</i></span><span>Migrax vs Flyway<i>✳</i></span><span><em>debug it once</em><i>✳</i></span><span>Hashnode<i>✳</i></span></div><div style={{display: "flex"} as React.CSSProperties}><span>Migrations<i>✳</i></span><span><em>written down</em><i>✳</i></span><span>Spring Boot<i>✳</i></span><span>IntelliJ IDEA<i>✳</i></span><span>Migrax vs Flyway<i>✳</i></span><span><em>debug it once</em><i>✳</i></span><span>Hashnode<i>✳</i></span></div></div></div><div className="filterbar"><span className="mono">All articles, newest first</span><span className="mono" style={{color: "var(--dim)"} as React.CSSProperties}>Canonical on migrax.org — also on Hashnode, Medium, DEV and X</span></div>
  <div className="index">
    {articles.map((a, i) => (
    <article className="row" key={a.url}>
      <a className="write-head" data-cursor="Read" href={a.url} target="_blank" rel="noopener">
        <span className="row-num">W.{String(i + 1).padStart(2, "0")}</span>
        <span><span className="row-title roll-wrap"><span className="roll"><span>{a.title}</span><span aria-hidden="true">{a.title}</span></span></span>
        <span className="row-sub">{a.sub}</span></span>
        <span className="row-meta"><span className="mono"><time dateTime={a.date}>{a.displayDate}</time></span><span className="mono">{a.tag}</span></span>
        <span className="row-arrow" aria-hidden="true">↗</span>
      </a>
    </article>
    ))}
  </div>
  <div className="cta-panel"><span className="ghost-w" aria-hidden="true">W.</span>
    <span className="mono" style={{color: "var(--accent)"} as React.CSSProperties}>More where these came from</span>
    <h2>Follow the <span className="serif">build log</span></h2>
    <p>Every article lives on the Migrax blog and is cross-posted to Hashnode, Medium, DEV and X — read it wherever you already are.</p>
    <div className="cta-row">{platforms.map((p) => (<a key={p.url} href={p.url} target="_blank" rel="noopener">{p.name} ↗</a>))}<a className="ghost" href="https://github.com/fsmutimeer" target="_blank" rel="noopener">The code on GitHub ↗</a></div>
  </div>
</section>
    </>
  );
}
