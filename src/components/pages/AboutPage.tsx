import SiteImage from "@/components/site-image";
import Link from "next/link";

export default function AboutPage() {
  return (
    <>
<section className="page view view-inner on" id="page-about" aria-label="About">
  <div className="hero">
    <div className="hero-meta"><span className="mono">Feroz Shah — <b>04 / About</b></span><span className="mono">Kalash → Chitral → the cluster</span><span className="mono">Est. valleys, ~2,500m</span></div>
    <span className="hero-ghost" aria-hidden="true">04</span><h1 className="poster" aria-label="About me">About <span style={{whiteSpace: "nowrap"} as React.CSSProperties}><span className="poster-chip" aria-hidden="true"><SiteImage asset="portrait.jpg" alt="" priority /></span><span className="serif">me</span></span><span className="dot">.</span></h1>
    <div className="hero-row">
      <p className="hero-intro">A longer note on where I come from, how I found my way into software, and the <span className="serif">mountains</span> I still think of as home.</p>
      <div className="hero-side"><span className="mono">Six chapters · 2014 — present</span><span className="mono">Photos black-and-white · colour on hover</span></div>
    </div>
  </div>

  <div className="ticker" aria-hidden="true"><div className="ticker-track"><div style={{display: "flex"} as React.CSSProperties}><span>Kalash ~2,500m<i>✳</i></span><span><em>home</em><i>✳</i></span><span>Chitral<i>✳</i></span><span>Quaid-i-Azam<i>✳</i></span><span><em>since 2014, a camera</em><i>✳</i></span><span>the cluster ∞<i>✳</i></span><span><em>finding my way back</em><i>✳</i></span></div><div style={{display: "flex"} as React.CSSProperties}><span>Kalash ~2,500m<i>✳</i></span><span><em>home</em><i>✳</i></span><span>Chitral<i>✳</i></span><span>Quaid-i-Azam<i>✳</i></span><span><em>since 2014, a camera</em><i>✳</i></span><span>the cluster ∞<i>✳</i></span><span><em>finding my way back</em><i>✳</i></span></div></div></div><div className="about-grid">
    <aside className="side" aria-label="About Feroz Shah"><div className="side-progress" aria-hidden="true"><i id="sideProgress"></i></div>
      <figure>
        <SiteImage asset="portrait.jpg" alt="Portrait of Feroz Shah" />
        <figcaption className="figcap"><span><b>Fig. 01</b> — Feroz Shah</span><span>Born in the Kalash valleys</span></figcaption>
      </figure>
      <dl>
        <div className="fact"><dt>Role</dt><dd>Software &amp; DevOps Engineer</dd></div>
        <div className="fact"><dt>Focus</dt><dd>Quarkus · Kafka · OpenShift · GitOps</dd></div>
        <div className="fact"><dt>Photography</dt><dd>Since 2014 — <Link href="/photos/" style={{color: "var(--accent)", textDecoration: "underline", textUnderlineOffset: "3px"}}>see Photos</Link></dd></div>
        <div className="fact"><dt>Languages</dt><dd>Kalas'a Mon'dr · English</dd></div>
        <div className="fact"><dt>Shipping since</dt><dd>2021</dd></div>
      </dl>
      <div className="side-links">
        <a href="mailto:ishpata@hotmail.com">ishpata@hotmail.com <span aria-hidden="true">↗</span></a>
        <a href="https://www.linkedin.com/in/fsmutimeer/" target="_blank" rel="noopener">LinkedIn <span aria-hidden="true">↗</span></a>
        <a href="https://github.com/fsmutimeer" target="_blank" rel="noopener">GitHub <span aria-hidden="true">↗</span></a>
        <a href="https://medium.com/@fsmutimeer" target="_blank" rel="noopener">Medium <span aria-hidden="true">↗</span></a>
        <a href="https://dev.to/fsmutimeer" target="_blank" rel="noopener">DEV <span aria-hidden="true">↗</span></a>
        <a href="https://x.com/fsmutimeer" target="_blank" rel="noopener">X <span aria-hidden="true">↗</span></a>
        <a href="https://www.facebook.com/fsmutimeer" target="_blank" rel="noopener">Facebook <span aria-hidden="true">↗</span></a>
        <a href="https://www.instagram.com/fsmutimeer/" target="_blank" rel="noopener">Instagram <span aria-hidden="true">↗</span></a>
        <a href="/feroz_shah_cv.pdf" download="Feroz_Shah_CV.pdf">Download CV <span aria-hidden="true">↓</span></a>
      </div>
    </aside>

    <div>
      <div className="route reveal" id="routeBox" aria-label="Altitude route from Kalash to the cluster">
        <div className="mono" style={{marginBottom: "14px"} as React.CSSProperties}>The route — altitude, not distance</div>
        <svg viewBox="0 0 720 150" role="img" aria-label="Route: Kalash at about 2,500 metres, through Chitral, to the cluster">
          <line x1="20" y1="130" x2="700" y2="130" stroke="var(--line2)" strokeDasharray="3 5" />
          <path className="draw" d="M30 34 C 200 44, 300 84, 420 96 S 620 118, 690 122" fill="none" stroke="var(--accent)" strokeWidth="2.5" /><circle r="4.5" fill="var(--bg)" stroke="var(--accent)" strokeWidth="2.5"><animateMotion dur="7s" repeatCount="indefinite" path="M30 34 C 200 44, 300 84, 420 96 S 620 118, 690 122" /></circle>
          <circle cx="30" cy="34" r="6" fill="var(--accent)" /><circle cx="420" cy="96" r="5" fill="var(--ink)" /><circle cx="690" cy="122" r="6" fill="none" stroke="var(--accent)" strokeWidth="2.5" />
          <text x="30" y="20" fontFamily="Fragment Mono,monospace" fontSize="12" fill="var(--ink)">KALASH ~2,500M</text>
          <text x="386" y="82" fontFamily="Fragment Mono,monospace" fontSize="12" fill="var(--ink)">CHITRAL</text>
          <text x="596" y="108" fontFamily="Fragment Mono,monospace" fontSize="12" fill="var(--ink)">THE CLUSTER ∞</text>
        </svg>
        <div className="rlabels"><span className="mono">Home · ~2,500m</span><span className="mono">Studies</span><span className="mono">Production · ∞</span></div>
      </div>

      <div className="timeline" aria-label="Timeline">
        <div className="tl"><b>2014</b><span>A camera in my hands</span></div>
        <div className="tl"><b>2017–19</b><span>M.Sc. IT at Quaid-i-Azam University</span></div>
        <div className="tl"><b>2021</b><span>First software job, at ESOLS</span></div>
        <div className="tl"><b>2023</b><span>Joined IT22 — Java &amp; Quarkus</span></div>
        <div className="tl"><b>2025</b><span>Software &amp; DevOps Engineer</span></div>
      </div>

      <article className="chapter reveal"><span className="ghost" aria-hidden="true">01</span>
        <span className="mono">01 · Kalash valleys</span>
        <h2>Where I <span className="serif">come from</span></h2>
        <div className="cols"><div>
          <p className="dropcap">I was born and raised in the Kalash valleys, surrounded by mountains, rivers, and a community with its own traditions, festivals, and way of life. I spent my early years and education there before moving to Chitral to continue my studies.</p>
          <p>Growing up in a place like that, you don't always realize how much it shapes you. When you are young, the mountains are simply where you live, the traditions are simply part of everyday life, and the people around you are simply your community. It is only after you leave that you begin to understand how much of yourself came from that place.</p>
          <p>I left home to continue my education and, eventually, to build a career. Since then, I have lived hundreds of kilometers away from my family and usually return only once or twice a year. With distance, I have come to appreciate the things I once took for granted — the festivals, gatherings, familiar faces, and the feeling of being somewhere that has always been home.</p>
          <p>I think a person's idea of home changes as they grow older. For me, it has become less about a particular house or village and more about the people, memories, traditions, and landscape that shaped me.</p>
          <p>And perhaps that is why, despite everything that has happened since I left, I still think of those mountains as somewhere I am trying to find my way back to.</p>
        </div>
        <div>
          <figure><SiteImage asset="childhood.jpg" alt="Childhood in the Kalash valleys" /><figcaption className="figcap"><span><b>Fig. 02</b> — Kalash valleys</span><span>Childhood</span></figcaption></figure>
          <figure style={{marginTop: "22px"} as React.CSSProperties}><SiteImage asset="kalash-children.jpg" alt="Kalash children, the next generation" /><figcaption className="figcap"><span><b>Fig. 03</b> — Kalash</span><span>The next generation</span></figcaption></figure>
        </div></div>
      </article>

      <article className="chapter reveal"><span className="ghost" aria-hidden="true">02</span>
        <span className="mono">02 · Since 2014</span>
        <h2>A camera in <span className="serif">my hands</span></h2>
        <div className="cols"><div>
          <p>In 2014, I became interested in photography. I still do it from time to time and share some of my work on Instagram. Photography was one of the first things that taught me to pay attention to details and look at things differently. It is still something I enjoy, even though I don't have as much time for it now.</p>
          <p>That same year, I started working as a Non-Linear Video Editor at Leyenda Films in Islamabad, where I worked until 2017. It was my first professional experience, and it was also a time when I was still figuring out what I wanted to do with my career.</p>
        </div>
        <figure><SiteImage asset="camera-in-hand.jpg" alt="Feroz Shah holding a camera" /><figcaption className="figcap"><span><b>Fig. 04</b> — Behind the camera</span><span>Since 2014</span></figcaption></figure>
        </div>
      </article>

      <article className="chapter reveal"><span className="ghost" aria-hidden="true">03</span>
        <span className="mono">03 · 2017 — 2019</span>
        <h2>Finding my way <span className="serif">into IT</span></h2>
        <p>In spring 2017, I was admitted to Quaid-i-Azam University for a Master's in Information Technology. IT and software were completely new to me, and moving into the field was not always easy. I moved into the university hostel and completed my Master's in five semesters, finishing in mid-2019.</p>
        <p>During my time at the university, I became involved in the IT society. I ran for president of the IIT Society and was elected by the students. Being part of the society and having the opportunity to lead it became an important part of my university experience. It also gave me the chance to work with people outside the classroom and take on responsibilities that were quite different from studying.</p>
        <p>When the COVID-19 pandemic started shortly after I graduated, I used the time to teach myself programming. I learned Python, PHP, and JavaScript, mostly without reliable internet access. I was learning by experimenting, building things, and trying to understand how software actually worked.</p>
        <p>This was when software development started becoming more than something I had studied at university. I began to see it as something I genuinely wanted to do.</p>
      </article>

      <article className="chapter reveal"><span className="ghost" aria-hidden="true">04</span>
        <span className="mono">04 · 2021 — present</span>
        <h2>Making software <span className="serif">my work</span></h2>
        <div className="cols"><div>
          <p>I started my professional software career in August 2021 as a Software Engineer at ESOLS Technologies, building Node.js backends for 6+ products — booking platforms, marketplaces, classifieds — hosted on AWS.</p>
          <p>In January 2023, I joined IT22 B.V. as a Software Engineer. This was where I moved from Node.js to Java and Quarkus, and went on to lead the backend team building ERP microservices on Kafka, Apache Camel and Keycloak.</p>
          <p>Since June 2025 my role has been Software &amp; DevOps Engineer, splitting my time roughly equally between the two. On the DevOps side I build and run on-premises OpenShift and OKD clusters, Tekton pipelines and Argo CD GitOps delivery.</p>
          <p>Alongside the day job I maintain open-source tools — Migrax, its IntelliJ plugin and quarkus-doctor — and Ishpata News, a trilingual news site for Chitral and the Kalash valleys that I have run since 2021.</p>
        </div>
        <figure><SiteImage asset="suit-portrait.jpg" alt="Feroz Shah suited up" /><figcaption className="figcap"><span><b>Fig. 05</b> — Suited up</span><span>Software &amp; DevOps</span></figcaption></figure>
        </div>
      </article>

      <article className="chapter reveal"><span className="ghost" aria-hidden="true">05</span>
        <span className="mono">05 · Still learning</span>
        <h2>What keeps me <span className="serif">curious</span></h2>
        <div className="cols"><div>
          <p>I enjoy learning new things and figuring out how things work. I have completed several courses through the Red Hat partner program and continue to learn whenever I get the opportunity.</p>
          <p>Java remains one of my main areas of focus, and I particularly enjoy solving technical problems. More recently, I have been exploring artificial intelligence, agents, and agentic systems.</p>
          <p>I am still figuring out where that interest will take me, but I enjoy learning about the field and experimenting with new ideas.</p>
        </div>
        <figure><SiteImage asset="off-duty.jpg" alt="Roadside café, off the clock" /><figcaption className="figcap"><span><b>Fig. 06</b> — Roadside café</span><span>Off the clock</span></figcaption></figure>
        </div>
      </article>

      <article className="chapter reveal"><span className="ghost" aria-hidden="true">06</span>
        <span className="mono">06 · The long-term goal</span>
        <h2>Finding my way <span className="serif">back home</span></h2>
        <div className="cols"><div>
          <p>One of my long-term goals is to be able to work remotely from the mountains where I grew up and eventually spend the rest of my life there.</p>
          <blockquote className="pull">“Technology has taken me far from home, while the same technology is also what I hope will eventually allow me to return.”</blockquote>
          <p>For me, being able to work remotely from Kalash would mean more than simply working from home. It would allow me to be closer to my family and reconnect with the place, people, and traditions I have missed while living away, while still being able to do the work I enjoy.</p>
          <p>Maybe, in the end, that is the direction I am working toward: building things with technology while finding my way back home.</p>
        </div>
        <figure><SiteImage asset="back-home.jpg" alt="Kalash mountains, back home" /><figcaption className="figcap"><span><b>Fig. 07</b> — Kalash mountains</span><span>Back home</span></figcaption></figure>
        </div>
      </article>
    </div>
  </div>
</section>
    </>
  );
}
