export default function BlogPage() {
  return (
    <>
<section className="page view view-inner on" id="page-blog" aria-label="Blog">
  <div className="hero">
    <div className="hero-meta"><span className="mono">Feroz Shah — <b>03 / Writing</b></span><span className="mono">Notes from production</span><span className="mono">Published on Hashnode</span></div>
    <span className="hero-ghost" aria-hidden="true">03</span><h1 className="poster" aria-label="Writing">Wri<span className="poster-chip type" aria-hidden="true">notes</span><span className="serif">ting</span><span className="dot">.</span></h1>
    <div className="hero-row">
      <p className="hero-intro">Database migrations, Quarkus, and the tools I build around them — <span className="serif">written down</span> so the next person doesn't debug it twice.</p>
      <div className="hero-side">
        <a href="https://fsmutimeer.hashnode.dev" target="_blank" rel="noopener">fsmutimeer.hashnode.dev ↗</a>
        <span className="mono">Each title opens the article itself</span>
      </div>
    </div>
    <div className="stats">
      <div className="stat"><b>03</b><span className="mono">Posts</span></div>
      <div className="stat"><b>02</b><span className="mono">Tools covered — Migrax, IntelliJ</span></div>
      <div className="stat"><b>01</b><span className="mono">Head-to-head — vs Flyway</span></div>
      <div className="stat"><b>∞</b><span className="mono">Migrations, generated not written</span></div>
    </div>
  </div>

<div className="ticker" aria-hidden="true"><div className="ticker-track"><div style={{display: "flex"} as React.CSSProperties}><span>Migrations<i>✳</i></span><span><em>written down</em><i>✳</i></span><span>Spring Boot<i>✳</i></span><span>IntelliJ IDEA<i>✳</i></span><span>Migrax vs Flyway<i>✳</i></span><span><em>debug it once</em><i>✳</i></span><span>Hashnode<i>✳</i></span></div><div style={{display: "flex"} as React.CSSProperties}><span>Migrations<i>✳</i></span><span><em>written down</em><i>✳</i></span><span>Spring Boot<i>✳</i></span><span>IntelliJ IDEA<i>✳</i></span><span>Migrax vs Flyway<i>✳</i></span><span><em>debug it once</em><i>✳</i></span><span>Hashnode<i>✳</i></span></div></div></div><div className="filterbar"><span className="mono">Reading path</span><span className="mono" style={{color: "var(--dim)"} as React.CSSProperties}>01 Run it at startup → 02 Generate it in the IDE → 03 Generated vs hand-written</span></div>
  <div className="index">
    <article className="row">
      <a className="write-head" data-cursor="Read" href="https://fsmutimeer.hashnode.dev/spring-boot-migrations-at-startup-health-checks-and-metrics" target="_blank" rel="noopener">
        <span className="row-num">W.01</span>
        <span><span className="row-title roll-wrap"><span className="roll"><span>Spring Boot: migrations at startup, health checks and metrics</span><span aria-hidden="true">Spring Boot: migrations at startup, health checks and metrics</span></span></span>
        <span className="row-sub">Running Migrax migrations when a Spring Boot app starts — and wiring health checks and metrics around them.</span></span>
        <span className="row-meta"><span className="mono">Hashnode</span><span className="mono">Migrax · Spring Boot</span></span>
        <span className="row-arrow" aria-hidden="true">↗</span>
      </a>
    </article>
    <article className="row">
      <a className="write-head" data-cursor="Read" href="https://fsmutimeer.hashnode.dev/generate-and-apply-database-migrations-without-leaving-intellij-idea" target="_blank" rel="noopener">
        <span className="row-num">W.02</span>
        <span><span className="row-title roll-wrap"><span className="roll"><span>Generate and apply database migrations without leaving IntelliJ IDEA</span><span aria-hidden="true">Generate and apply database migrations without leaving IntelliJ IDEA</span></span></span>
        <span className="row-sub">A walkthrough of the Migrax plugin for IntelliJ IDEA: generate, review, apply and roll back migrations without leaving the editor.</span></span>
        <span className="row-meta"><span className="mono">Hashnode</span><span className="mono">Migrax · IntelliJ</span></span>
        <span className="row-arrow" aria-hidden="true">↗</span>
      </a>
    </article>
    <article className="row">
      <a className="write-head" data-cursor="Read" href="https://fsmutimeer.hashnode.dev/migrax-vs-flyway-generated-vs-hand-written-migrations" target="_blank" rel="noopener">
        <span className="row-num">W.03</span>
        <span><span className="row-title roll-wrap"><span className="roll"><span>Migrax vs Flyway: generated vs hand-written migrations</span><span aria-hidden="true">Migrax vs Flyway: generated vs hand-written migrations</span></span></span>
        <span className="row-sub">Generated migrations versus hand-written ones — where each approach fits, and what Migrax does differently.</span></span>
        <span className="row-meta"><span className="mono">Hashnode</span><span className="mono">Migrax · Flyway</span></span>
        <span className="row-arrow" aria-hidden="true">↗</span>
      </a>
    </article>
  </div>
  <div className="cta-panel"><span className="ghost-w" aria-hidden="true">W.</span>
    <span className="mono" style={{color: "var(--accent)"} as React.CSSProperties}>More where these came from</span>
    <h2>Follow the <span className="serif">build log</span></h2>
    <p>New notes land on Hashnode as the tools grow — migrations, Quarkus config, and whatever broke in production that week.</p>
    <div className="cta-row"><a href="https://fsmutimeer.hashnode.dev" target="_blank" rel="noopener">Read on Hashnode ↗</a><a className="ghost" href="https://github.com/fsmutimeer" target="_blank" rel="noopener">The code on GitHub ↗</a></div>
  </div>
</section>
    </>
  );
}
