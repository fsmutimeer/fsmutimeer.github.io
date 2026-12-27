import SiteImage from "@/components/site-image";

export default function ProjectsPage() {
  return (
    <>
<section className="page view view-inner on" id="page-projects" aria-label="Projects">
  <div className="hero">
    <div className="hero-meta"><span className="mono">Feroz Shah — <b>01 / Projects</b></span><span className="mono">Kalash ~2,500m → the cluster ∞</span><span className="mono">Open source · Apache 2.0</span></div>
    <span className="hero-ghost" aria-hidden="true">01</span><h1 className="poster" aria-label="Projects">Pro<span className="poster-chip sq" aria-hidden="true"><svg viewBox="0 0 64 64" preserveAspectRatio="xMidYMid meet"><rect width="64" height="64" fill="#1c1c1c" /><rect x="9" y="41" width="22" height="13" rx="3.5" fill="#ffffff" fillOpacity="0.35" /><rect x="21" y="26" width="22" height="13" rx="3.5" fill="#ffffff" fillOpacity="0.7" /><rect x="33" y="11" width="22" height="13" rx="3.5" fill="#fbbf24" /></svg></span><span className="serif">jects</span><span className="dot">.</span></h1>
    <div className="hero-row">
      <p className="hero-intro">Three open-source tools and one live news platform. Each exists because something kept <span className="serif">breaking quietly</span> — I would rather fail a build than page a person.</p>
      <div className="hero-side">
        <a href="https://github.com/fsmutimeer" target="_blank" rel="noopener">GitHub — @fsmutimeer ↗</a>
        <span className="mono" id="rowHint">Hover a row · click to open the detail</span>
      </div>
    </div>
    <div className="stats">
      <div className="stat"><b>04</b><span className="mono">Projects</span></div>
      <div className="stat"><b>12<i>+</i></b><span className="mono">Databases Migrax supports</span></div>
      <div className="stat"><b>03<i>+</i>1</b><span className="mono">Open source + live platform</span></div>
      <div className="stat"><b>2021<i>→</i></b><span className="mono">Ishpata News, running since</span></div>
    </div>
  </div>

  <div className="ticker" aria-hidden="true"><div className="ticker-track"><div style={{display: "flex"} as React.CSSProperties}><span>Migrax<i>✳</i></span><span><em>migrations, generated</em><i>✳</i></span><span>IntelliJ IDEA<i>✳</i></span><span>quarkus-doctor<i>✳</i></span><span><em>fail the build</em><i>✳</i></span><span>Ishpata News<i>✳</i></span><span>12+ databases<i>✳</i></span><span>Apache 2.0<i>✳</i></span></div><div style={{display: "flex"} as React.CSSProperties}><span>Migrax<i>✳</i></span><span><em>migrations, generated</em><i>✳</i></span><span>IntelliJ IDEA<i>✳</i></span><span>quarkus-doctor<i>✳</i></span><span><em>fail the build</em><i>✳</i></span><span>Ishpata News<i>✳</i></span><span>12+ databases<i>✳</i></span><span>Apache 2.0<i>✳</i></span></div></div></div><div className="filterbar" role="group" aria-label="Filter projects"><span className="mono">Filter</span><button type="button" data-filter="all" aria-pressed="true">All · 4</button><button type="button" data-filter="oss" aria-pressed="false">Open source · 3</button><button type="button" data-filter="live" aria-pressed="false">Live · 1</button><span className="mono count" id="filterCount">Showing 4 / 4</span></div><div className="index" id="projIndex">
    <article className="row" data-kind="oss" data-pv-name="Migrax" data-pv-meta="Open source · 12+ databases">
      <button className="row-head" type="button" aria-expanded="false" data-cursor="Open">
        <span className="row-num">P.01</span>
        <span className="row-icon"><svg viewBox="0 0 64 64" aria-hidden="true" focusable="false"><rect x="0.75" y="0.75" width="62.5" height="62.5" rx="14" fill="#1c1c1c" stroke="#ffffff" strokeOpacity="0.14" strokeWidth="1.5" /><rect x="9" y="41" width="22" height="13" rx="3.5" fill="#ffffff" fillOpacity="0.35" /><rect x="21" y="26" width="22" height="13" rx="3.5" fill="#ffffff" fillOpacity="0.7" /><rect x="33" y="11" width="22" height="13" rx="3.5" fill="#fbbf24" /></svg></span>
        <span><span className="row-title">Migrax</span><span className="row-sub">Automatic SQL migrations for Java and beyond — generated from JPA/Hibernate entities or a SQL schema file, applied safely with numbered files, rollback scripts, locking, checksums and history.</span></span>
        <span className="row-meta"><span className="mono">Open source</span><span className="mono">Aug 2026 — Present</span></span>
        <span className="row-arrow row-toggle" aria-hidden="true"></span>
      </button>
      <div className="row-detail"><div className="detail-in"><span className="spacer"></span><span className="spacer"></span><div className="detail-body">
        <h3>What it does</h3>
        <p>Reads JPA/Hibernate entities — or a plain SQL schema for Go, Node.js, Python and other languages — and writes numbered SQL migrations with matching rollback scripts. Runs as a standalone CLI, Maven and Gradle plugins, or at startup in Spring Boot, Quarkus, Micronaut, Helidon and Jakarta EE.</p>
        <p>Coverage spans 12+ databases — PostgreSQL, CockroachDB, YugabyteDB 2024.2+, MySQL 8, MariaDB, TiDB 7.5+, SQL Server, Oracle 12c+, H2, HSQLDB 2.7+, Derby 10.16+ and SQLite 3.35+, plus hosted Supabase, Neon and Vitess — reading Hibernate 4.0–7.4, EclipseLink, OpenJPA, Spring Data JDBC and Micronaut Data models.</p>
        <h3>Built for safety</h3>
        <p>Zero-downtime generation, data-keeping rollbacks, verification against a throwaway database, drift checks and SQL linting — so a migration is reviewed like code, not trusted like magic. Also ships an MCP server for AI assistants, a container image, a Java API and a JUnit 5 extension. Published on Maven Central (org.migrax), Homebrew and Scoop under Apache License 2.0.</p>
        <div className="tags"><span>Java</span><span>JPA / Hibernate</span><span>Maven</span><span>Gradle</span><span>12+ databases</span></div>
        <div className="detail-links"><a href="https://migrax.org" target="_blank" rel="noopener">migrax.org ↗</a><a className="ghost" href="https://github.com/fsmutimeer/migrax" target="_blank" rel="noopener">GitHub ↗</a></div>
      </div></div></div>
    </article>

    <article className="row" data-kind="oss" data-pv-name="Migrax for IntelliJ" data-pv-meta="JetBrains Marketplace · v0.3.0">
      <button className="row-head" type="button" aria-expanded="false" data-cursor="Open">
        <span className="row-num">P.02</span>
        <span className="row-icon"><svg viewBox="0 0 64 64" aria-hidden="true" focusable="false"><rect x="0.75" y="0.75" width="62.5" height="62.5" rx="14" fill="#1c1c1c" stroke="#ffffff" strokeOpacity="0.14" strokeWidth="1.5" /><rect x="9" y="41" width="22" height="13" rx="3.5" fill="#ffffff" fillOpacity="0.35" /><rect x="21" y="26" width="22" height="13" rx="3.5" fill="#ffffff" fillOpacity="0.7" /><rect x="33" y="11" width="22" height="13" rx="3.5" fill="#fbbf24" /></svg></span>
        <span><span className="row-title">Migrax for IntelliJ IDEA</span><span className="row-sub">Database migrations without leaving the IDE — generate, review, apply and roll back SQL from JPA/Hibernate entities, running the Migrax CLI in the background so the editor, terminal and CI always agree.</span></span>
        <span className="row-meta"><span className="mono">Open source</span><span className="mono">Oct 2026 — Present</span></span>
        <span className="row-arrow row-toggle" aria-hidden="true"></span>
      </button>
      <div className="row-detail"><div className="detail-in"><span className="spacer"></span><span className="spacer"></span><div className="detail-body">
        <h3>In the editor</h3>
        <p>A tool window shows the state of every migration, the SQL of the next one, lint findings and every configured database — with actions to generate, migrate, roll back, repair, check drift, verify and report. A gutter icon marks Java and Kotlin entities with unmigrated changes, and risky SQL is underlined in migration files with quick fixes.</p>
        <h3>Data safety first</h3>
        <p>It asks “Did you rename …?” to keep your data, asks before dropping columns and keeps a backup by default, and shows the target database before Migrate and Roll Back. The CLI downloads itself when needed, verified against its SHA-256.</p>
        <p>v0.3.0 on the JetBrains Marketplace for IntelliJ IDEA Community and Ultimate 2024.2+, Apache License 2.0 — and it also works in PyCharm, WebStorm, GoLand, Rider and other JetBrains IDEs for hand-written SQL.</p>
        <div className="tags"><span>Java</span><span>IntelliJ Platform SDK</span><span>Gradle</span><span>v0.3.0</span></div>
        <div className="detail-links"><a href="https://migrax.org/intellij/" target="_blank" rel="noopener">migrax.org/intellij ↗</a><a className="ghost" href="https://github.com/fsmutimeer/migrax-intellij" target="_blank" rel="noopener">GitHub ↗</a></div>
      </div></div></div>
    </article>

    <article className="row" data-kind="oss" data-pv-name="quarkus-doctor" data-pv-meta="CI checks · Quarkus config">
      <button className="row-head" type="button" aria-expanded="false" data-cursor="Open">
        <span className="row-num">P.03</span>
        <span className="row-icon"><svg viewBox="0 0 32 32" aria-hidden="true" focusable="false"><rect width="32" height="32" rx="6" fill="#1c1917" /><path fill="#faf7f2" d="M15 6h2v5h5v2h-5v13h-2V13h-5V11h5z" /><circle cx="16" cy="16" r="11" fill="none" stroke="#b45309" strokeWidth="2" /></svg></span>
        <span><span className="row-title">quarkus-doctor</span><span className="row-sub">Catches Quarkus config bugs before you deploy — comparing application.properties / YAML against Kubernetes, Helm and Kustomize manifests in CI, before the image ships.</span></span>
        <span className="row-meta"><span className="mono">Open source</span><span className="mono">Jun 2026 — Present</span></span>
        <span className="row-arrow row-toggle" aria-hidden="true"></span>
      </button>
      <div className="row-detail"><div className="detail-in"><span className="spacer"></span><span className="spacer"></span><div className="detail-body">
        <h3>The problem</h3>
        <p>The mismatches that break Quarkus pods — build-time properties with no env default, secrets hidden in {'${VAR:default}'}, loopback JDBC/Mongo/Redis/Kafka URLs, disabled TLS verification, CORS wildcards with credentials, Swagger UI in prod, plaintext DB passwords — are invisible to KubeLinter, Checkov and Trivy, because none of them read Quarkus config. Quarkus itself only reports them at startup.</p>
        <h3>What I built</h3>
        <p>A standalone Java CLI, a Maven plugin bound to verify, and a GitHub Action that check the app config and the manifests together — including missing resource limits and probes, health paths that aren't SmallRye, an unexposed management port, image mismatches and oversized native-image resources — without ever talking to a cluster.</p>
        <p>CI-friendly by design: --fix for a small set of safe manifest edits, JSON reports and per-rule ignores. Early public preview, JDK 11+, Apache License 2.0.</p>
        <div className="tags"><span>Java CLI</span><span>Maven plugin</span><span>GitHub Action</span><span>Helm</span><span>Kustomize</span></div>
        <div className="detail-links"><a href="https://quarkusdoctor.github.io/" target="_blank" rel="noopener">quarkusdoctor.github.io ↗</a><a className="ghost" href="https://github.com/fsmutimeer/quarkus-doctor" target="_blank" rel="noopener">GitHub ↗</a></div>
      </div></div></div>
    </article>

    <article className="row" data-kind="live" data-pv-name="Ishpata News" data-pv-meta="Live · EN / UR / Kalasha">
      <button className="row-head" type="button" aria-expanded="false" data-cursor="Open">
        <span className="row-num">P.04</span>
        <span className="row-icon"><SiteImage asset="project-ishpata.png" alt="" width={253} height={253} /></span>
        <span><span className="row-title">Ishpata News</span><span className="row-sub">A trilingual news site for Chitral and the Kalash valleys — English, Urdu (right-to-left) and Kalasha editions from one newsroom, designed, built and run end to end.</span></span>
        <span className="row-meta"><span className="mono">Live</span><span className="mono">Jan 2021 — Present</span></span>
        <span className="row-arrow row-toggle" aria-hidden="true"></span>
      </button>
      <div className="row-detail"><div className="detail-in"><span className="spacer"></span><span className="spacer"></span><div className="detail-body">
        <h3>Newsroom &amp; readers</h3>
        <p>The admin has a rich-text editor with live preview, story templates, Editor/Reporter roles, two-step verification, a sign-in log and spam filtering. Readers get a phone-first design with dark mode, an installable app with offline reading, push alerts, a breaking-news ticker, search suggestions and listen-to-story.</p>
        <h3>Run like production</h3>
        <p>Sitemaps, Google News and per-story Open Graph share images for reach; Docker, Caddy and PostgreSQL on Oracle Cloud for operations, with nightly backups and newsletters and alerts over SMTP.</p>
        <p>From the Django code to the server it runs on — a home-valley project kept to the same standard as the day job.</p>
        <div className="tags"><span>Django 6</span><span>Bootstrap 5</span><span>PostgreSQL</span><span>Docker</span><span>Caddy</span><span>Oracle Cloud</span></div>
        <div className="detail-links"><a href="https://ishpatanews.tv/" target="_blank" rel="noopener">ishpatanews.tv ↗</a></div>
      </div></div></div>
    </article>
  </div>
</section>
    </>
  );
}
