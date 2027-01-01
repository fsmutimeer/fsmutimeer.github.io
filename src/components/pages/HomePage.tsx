import { articles } from "@/lib/articles";
import { getLocalPosts } from "@/lib/posts";
import Link from "next/link";
import SiteImage from "@/components/site-image";

export default function HomePage() {
  /* Option B: 2 latest tech + 1 pinned slot for the latest place/photo
     post (content/posts). Until the first local place/photo post
     publishes, the third slot falls back to the next tech article. */
  const byDateDesc = <T extends { date: string }>(a: T, b: T) =>
    b.date.localeCompare(a.date);
  const tech = [
    ...articles.map((a) => ({
      key: a.url, title: a.title, date: a.date, displayDate: a.displayDate,
      category: "Tech", meta: a.tag, url: a.url, external: true,
    })),
    ...getLocalPosts()
      .filter((post) => post.category !== "places" && post.category !== "photos")
      .map((post) => ({
        key: post.slug, title: post.title, date: post.date, displayDate: post.displayDate,
        category: "Tech",
        meta: post.location ?? post.excerpt, url: `/blog/${post.slug}/`, external: false,
      })),
  ].sort(byDateDesc);
  const place = getLocalPosts()
    .filter((post) => post.category === "places" || post.category === "photos")
    .map((post) => ({
      key: post.slug, title: post.title, date: post.date, displayDate: post.displayDate,
      category: post.category === "places" ? "Places" : "Photo notes",
      meta: post.location ?? post.excerpt, url: `/blog/${post.slug}/`, external: false,
    }))
    .sort(byDateDesc)[0];
  const latest = place
    ? [...tech.slice(0, 2), place]
    : tech.slice(0, 3);
  return (
    <>
<section className="view view-home on" id="page-home" aria-label="Home">

<div className="wrap">
  <div className="hero">
    <div className="meta-row">
      <span><b>Vibe Coding</b><br />Sometimes — exploring</span>
      <span><b>Backend &amp; Platform</b><br />Java · Kafka · Kubernetes</span>
      <span><b>Software &amp; DevOps</b><br />Quarkus · OpenShift · GitOps</span>
      <span className="r"><b>Agentic AI</b><br />Building AI agents</span>
    </div>
    <h1 className="name" aria-label="Feroz Shah">
      <span className="line"><span className="inner" aria-hidden="true"><span className="ch" style={{"--i": "0"} as React.CSSProperties}>F</span><span className="ch" style={{"--i": "1"} as React.CSSProperties}>e</span><span className="ch" style={{"--i": "2"} as React.CSSProperties}>r</span><span className="ch" style={{"--i": "3"} as React.CSSProperties}>o</span><span className="ch" style={{"--i": "4"} as React.CSSProperties}>z</span><span className="ch stop" style={{"--i": "5"} as React.CSSProperties}>.</span></span></span>
      <span className="line"><span className="inner" aria-hidden="true"><span className="chip" style={{"--i": "6"} as React.CSSProperties}><SiteImage asset="feroz-shah.jpg" alt="" priority /></span><span className="ch out" style={{"--i": "7"} as React.CSSProperties}>S</span><span className="ch out" style={{"--i": "8"} as React.CSSProperties}>h</span><span className="ch out" style={{"--i": "9"} as React.CSSProperties}>a</span><span className="ch out" style={{"--i": "10"} as React.CSSProperties}>h</span></span></span>
    </h1>
    <div className="hero-grid">
      <div>
        <p className="role">Software &amp; DevOps Engineer — building <span className="serif">AI agents</span></p>
        <span className="role-note">born in the valleys, building software since 2021 ↗</span>
      </div>
      <div>
        <p className="intro">I build <span id="rotator">Java microservices</span> — and run the platform they ship to. One engineer across the whole path: code, events, clusters, pipelines.</p>
        <div className="btns">
          <a className="primary magnetic" href="mailto:ishpata@hotmail.com">Get in touch ↗</a>
          <a className="magnetic" href="/feroz_shah_cv.pdf" download="Feroz_Shah_CV.pdf">Download CV ↓</a>
        </div>
        <div className="scroll-cue"><span className="arr">↓</span> Scroll</div>
      </div>
    </div>


    <div className="index-strip" role="navigation" aria-label="Sections">
      <Link href="#work"><span className="n">01</span><span className="t">Work</span><span className="a">↓</span></Link>
      <Link href="#experience"><span className="n">02</span><span className="t">Experience</span><span className="a">↓</span></Link>
      <Link href="#blog"><span className="n">03</span><span className="t">Blog</span><span className="a">↓</span></Link>
      <Link href="#stack"><span className="n">04</span><span className="t">Stack</span><span className="a">↓</span></Link>
      <Link href="#off-duty"><span className="n">05</span><span className="t">Off duty</span><span className="a">↓</span></Link>
    </div>

    <figure className="band" id="band" style={{marginLeft: "0", marginRight: "0"} as React.CSSProperties}>
      <div className="band-frame">
        <SiteImage asset="margalla-hills.jpg" alt="Feroz Shah with arms outstretched on the Margalla Hills" id="band-img" />
        <Link className="band-inset" href="#off-duty" data-cursor="Photos ↓" aria-label="Jump to photography"><SiteImage asset="kalash-children.jpg" alt="Kalash children, the next generation" /><span><span><b>Fig. 02</b> — Kalash</span>{" "}<span>The next generation</span></span></Link>
        <span className="band-cap"><span><b>Fig. 01</b> — Margalla Hills</span>{" "}<span>Islamabad</span></span>
      </div>
      <figcaption className="band-fig"><span><b>Origin</b> — Kalash valleys, ~2,500 m</span>{" "}<span>Photography since 2014</span>{" "}<span>Scroll — colour returns</span></figcaption>
    </figure>
    <div className="journey" id="journey">
      <div className="j-head"><span><b>The route</b> — altitude, roughly</span><span>Origin → production</span></div>
      <div className="j-track" aria-hidden="true">
        <svg viewBox="0 0 1200 118" preserveAspectRatio="none">
          <path className="j-ghost" d="M6,16 C300,16 430,52 660,76 C880,98 1060,102 1194,102" />
          <path className="j-line" d="M6,16 C300,16 430,52 660,76 C880,98 1060,102 1194,102" />
        </svg>
        <span className="j-pt" style={{left: ".5%", top: "14%"} as React.CSSProperties}></span>
        <span className="j-pt" style={{left: "50%", top: "55%"} as React.CSSProperties}></span>
        <span className="j-pt" style={{left: "99.5%", top: "86%"} as React.CSSProperties}></span><span className="j-dot" id="j-dot"></span>
      </div>
      <div className="j-ticks" aria-hidden="true"><span>2,500 m</span><span>2,000</span><span>1,500</span><span>1,000</span><span>∞</span></div><div className="j-labels">
        <div><div className="p">Kalash <small>~2,500 m</small></div><div className="d">Where I come from</div></div>
        <div><div className="p">Chitral</div><div className="d">The road out</div></div>
        <div><div className="p">The cluster <small>∞</small></div><div className="d">Where it ships</div></div>
      </div>
    </div>

    <div className="stats reveal">
      <div><p className="n"><span data-count="5" id="years">5</span><small>+</small><small>yrs</small></p><p className="l">Building software since 2021 — backend &amp; platform</p></div>
      <div><p className="n"><span data-count="12">12</span><small>+</small></p><p className="l">Databases supported by Migrax — PostgreSQL, MySQL 8, Oracle 12c+, SQLite 3.35+ and more</p></div>
      <div><p className="n"><span data-count="6">6</span><small>+</small></p><p className="l">Products shipped at ESOLS — booking, marketplace, classifieds</p></div>
      <div><p className="n"><span data-count="3">3</span></p><p className="l">Languages on Ishpata News — English, Urdu, Kalasha</p></div>
    </div>
  </div>
</div>

<div className="marquee" aria-hidden="true"><div className="mq-track" id="mq"></div></div>

<div className="wrap">
  <section className="idx" id="work" data-index="01">
    <div className="rail reveal"><span className="no">01 / 05</span><h2>Selected work</h2><p>Open source and one newsroom, run like production.</p><div className="rail-bar"><i></i></div></div>
    <div className="rows" id="work-rows">
      <a className="row" data-preview="migrax" data-cursor="Visit ↗" href="https://migrax.org" target="_blank" rel="noopener"><span className="no">01</span><h3><span className="roll"><i>Migrax</i><i aria-hidden="true">Migrax</i></span></h3><p>Automatic SQL migrations for Java — generated from entities, applied safely with rollback, locking and checksums.</p><span className="tag">Open source</span><span className="arr">↗</span></a>
      <a className="row" data-preview="migrax" data-cursor="Visit ↗" href="https://migrax.org/intellij/" target="_blank" rel="noopener"><span className="no">02</span><h3><span className="roll"><i>Migrax for IntelliJ</i><i aria-hidden="true">Migrax for IntelliJ</i></span></h3><p>The same migrations inside the editor: generate, review, apply, roll back — editor, terminal and CI always agree.</p><span className="tag">Plugin</span><span className="arr">↗</span></a>
      <a className="row" data-preview="doctor" data-cursor="Visit ↗" href="https://quarkusdoctor.github.io/" target="_blank" rel="noopener"><span className="no">03</span><h3><span className="roll"><i>quarkus-doctor</i><i aria-hidden="true">quarkus-doctor</i></span></h3><p>Catches Quarkus config bugs before you deploy, not after.</p><span className="tag">Open source</span><span className="arr">↗</span></a>
      <a className="row" data-preview="ishpata" data-cursor="Visit ↗" href="https://ishpatanews.tv/" target="_blank" rel="noopener"><span className="no">04</span><h3><span className="roll"><i>Ishpata News</i><i aria-hidden="true">Ishpata News</i></span></h3><p>A trilingual news site for Chitral and the Kalash valleys — designed, built and run end to end since 2021.</p><span className="tag">Live ●</span><span className="arr">↗</span></a>
    </div>
  </section>

  <section className="idx" id="experience" data-index="02">
    <div className="rail reveal"><span className="no">02 / 05</span><h2>Experience</h2><p>From first dev job to owning the platform. Tap or click a row for detail.</p><div className="rail-bar"><i></i></div></div>
    <div className="rows" id="exp-rows">
      <div className="exp-item">
        <div className="row small" tabIndex={0} role="button" aria-expanded="false" data-cursor="Open +"><span className="when">2026 — Present</span><h3>Customer Support Engineer, Mindtime Data Security</h3><p>Support for Mindtime Backup — backup, restore and account access, in Dutch and English.</p><span className="exp-toggle" aria-hidden="true"></span></div>
        <div className="exp-detail" aria-hidden="true"><div><ul><li>Customer support for Mindtime Backup, the cloud backup service</li><li>Resolve customer tickets on backup, restore and account access</li><li>Diagnose configuration and system problems, and apply hotfixes when issues come up</li><li>Support customers in Dutch and English through the Mindtime Support (EU) helpdesk</li></ul></div></div>
      </div>
      <div className="exp-item">
        <div className="row small" tabIndex={0} role="button" aria-expanded="false" data-cursor="Open +"><span className="when">2025 — Present</span><h3>Software &amp; DevOps Engineer, IT22 B.V.</h3><p>On-premises OpenShift &amp; OKD, Tekton, Argo CD GitOps — alongside Quarkus and Kafka.</p><span className="exp-toggle" aria-hidden="true"></span></div>
        <div className="exp-detail" aria-hidden="true"><div><ul><li>Built on-premises OKD staging and Red Hat OpenShift clusters on KVM</li><li>Tekton pipelines, Argo CD App-of-Apps and Helm — GitOps delivery with Git webhooks</li><li>KEDA autoscaling, Bitbucket Pipelines CI and SonarQube quality gates</li><li>Wazuh security monitoring and SIEM integration; Trivy image scanning in CI/CD</li><li>Kafka-to-WebSocket relay, real-time chat and message routing</li><li>Subscription service with renewals and expiry alerts; payment gateway with webhook status handling</li></ul></div></div>
      </div>
      <div className="exp-item">
        <div className="row small" tabIndex={0} role="button" aria-expanded="false" data-cursor="Open +"><span className="when">2023 — 2025</span><h3>Software Engineer, IT22 B.V.</h3><p>Led the backend team building ERP microservices: Quarkus, MongoDB, Camel, Kafka, Keycloak.</p><span className="exp-toggle" aria-hidden="true"></span></div>
        <div className="exp-detail" aria-hidden="true"><div><ul><li>Led the backend team building scalable Quarkus microservices — MongoDB, Apache Camel, Kafka</li><li>Modular ERP: PIM with price books, OMS, PMS, OKRs, consulting units and document management</li><li>Dynamic Keycloak RBAC for fine-grained permissions across modules</li><li>ITSM ticketing backend with IMAP email-to-ticket ingestion and attachments</li><li>Real-time notification service (Kafka, per-user WebSocket) and email service with Gmail → SendGrid fallback</li></ul></div></div>
      </div>
      <div className="exp-item">
        <div className="row small" tabIndex={0} role="button" aria-expanded="false" data-cursor="Open +"><span className="when">2021 — 2023</span><h3>Software Engineer, ESOLS Technologies</h3><p>Node.js, Express and GraphQL backends for 6+ products — EGASI, Khebra, SmartBookings, Brainbook.</p><span className="exp-toggle" aria-hidden="true"></span></div>
        <div className="exp-detail" aria-hidden="true"><div><ul><li>Backend services for 6+ projects — Node.js, Express.js, GraphQL, MongoDB, Socket.IO, AWS S3 and Lightsail</li><li>EGASI, Khebra, SmartBookings and Brainbook — functionality and performance improved by 35%</li><li>Booking, home-services marketplace and classifieds platforms — payments, real-time chat, Redis, Swagger APIs</li><li>Stripe subscriptions, Twilio OTP, Firebase / Google Cloud Storage integrations</li><li>CI/CD with CircleCI; deployed to Heroku, Vercel and AWS</li></ul></div></div>
      </div>
      <div className="exp-item">
        <div className="row small" tabIndex={0} role="button" aria-expanded="false" data-cursor="Open +"><span className="when">2017 — 2019</span><h3>M.Sc. IT, Quaid-i-Azam University</h3><p>President of the IIT Society; taught myself programming during COVID.</p><span className="exp-toggle" aria-hidden="true"></span></div>
        <div className="exp-detail" aria-hidden="true"><div><ul><li>President of the IIT Society</li><li>Self-taught programming during COVID — then straight into production work</li></ul></div></div>
      </div>
    </div>
  </section>

  <section className="idx" id="blog" data-index="03">
    <div className="rail reveal"><span className="no">03 / 05</span><h2>Blog</h2><p>Latest tech, plus the newest place story. Tech opens on the Migrax blog; place stories live here.</p><div className="rail-bar"><i></i></div></div>
    <div className="rows">
      {latest.map((a, i) => a.external ? (
      <a key={a.key} className="row small" data-cursor="Read ↗" href={a.url} target="_blank" rel="noopener"><span className="when">B.{String(i + 1).padStart(2, "0")}</span><h3>{a.title}</h3><p>{a.category} · {a.meta} · {a.displayDate}</p><span className="tag">Migrax blog ↗</span></a>
      ) : (
      <Link key={a.key} className="row small" data-cursor="Read" href={a.url}><span className="when">B.{String(i + 1).padStart(2, "0")}</span><h3>{a.title}</h3><p>{a.category}{a.meta ? ` · ${a.meta}` : ""} · {a.displayDate}</p><span className="tag">Read here →</span></Link>
      ))}
    </div>
  </section>

  <section className="idx" id="stack" data-index="04">
    <div className="rail reveal"><span className="no">04 / 05</span><h2>Stack</h2><p>What I build with, grouped the way I use it.</p><div className="rail-bar"><i></i></div></div>
    <div className="stack reveal" id="stack-grid">
      <div><span className="mono"><b>S.01</b> — Backend</span><ul><li><b>Java</b></li><li><b>Quarkus</b></li><li>Apache Camel</li><li>Python · Node.js · Express.js</li><li>JavaScript · GraphQL</li></ul></div>
      <div><span className="mono"><b>S.02</b> — Data &amp; events</span><ul><li><b>Apache Kafka</b></li><li>MongoDB</li><li>SQL · MySQL · PostgreSQL</li><li>Redis</li><li>Socket.IO</li></ul></div>
      <div><span className="mono"><b>S.03</b> — Platform</span><ul><li><b>OpenShift · OKD</b></li><li><b>Kubernetes</b></li><li>Docker</li><li>Kong Gateway</li><li>AWS</li></ul></div>
      <div><span className="mono"><b>S.04</b> — Delivery</span><ul><li><b>Tekton · Argo CD</b></li><li><b>Ansible automation</b></li><li>Helm · KEDA</li><li>Keycloak · Wazuh</li><li>SonarQube · Trivy</li><li>Bitbucket Pipelines · CircleCI</li></ul></div>
    </div>
  </section>

  <section className="idx" id="off-duty" data-index="05">
    <div className="rail reveal"><span className="no">05 / 05</span><h2>Off duty</h2><p>A camera in my hands since 2014. Tap or click to open.</p><div className="rail-bar"><i></i></div></div>
    <div className="photos reveal" id="photo-grid">
      <button className="ph-btn" type="button" data-cursor="Zoom +" data-cap="Gabin Jaba, Swat — 35.8° N"><SiteImage asset="ig-gabin-jaba.jpg" alt="Green mountain meadow at Gabin Jaba, Swat" /><span className="cap"><span>Gabin Jaba, Swat</span>{" "}<span>35.8° N</span></span></button>
      <button className="ph-btn" type="button" data-cursor="Zoom +" data-cap="Islamabad from the Margalla Hills"><SiteImage asset="margalla-islamabad.jpg" alt="Islamabad at dusk seen from the Margalla Hills" /><span className="cap"><span>Islamabad from Margalla</span>{" "}<span>Margalla Hills</span></span></button>
      <button className="ph-btn" type="button" data-cursor="Zoom +" data-cap="Back home — Chitral"><SiteImage asset="back-home.jpg" alt="Mountain valley back home in Chitral" /><span className="cap"><span>Back home</span>{" "}<span>Chitral</span></span></button>
      <button className="ph-btn" type="button" data-cursor="Zoom +" data-cap="Chitral in winter — Chitral Valley"><SiteImage asset="ig-chitral-winter.jpg" alt="Chitral Valley in winter, snow peaks behind the town" /><span className="cap"><span>Chitral in winter</span>{" "}<span>Chitral Valley</span></span></button>
      <button className="ph-btn" type="button" data-cursor="Zoom +" data-cap="High in the Hindu Kush — Chitral"><SiteImage asset="ig-hindu-kush.jpg" alt="A lone figure on a ridge in the Hindu Kush, Chitral" /><span className="cap"><span>High in the Hindu Kush</span>{" "}<span>Chitral</span></span></button>
    </div>
  </section>
</div>

</section>
    </>
  );
}
