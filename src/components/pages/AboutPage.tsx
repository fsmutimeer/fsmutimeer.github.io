import Image from "next/image";
import Link from "next/link";
import SiteImage from "@/components/site-image";
import AboutEffects from "./about-effects";
import s from "./about.module.css";

const logo=(n:string)=>`https://cdn.simpleicons.org/${n}`;
type Cell={title:React.ReactNode;sub:React.ReactNode;wide?:boolean};
const L=({n}:{n:string})=>(<img src={logo(n)} alt="" width={28} height={28} loading="lazy" />);
const cells:Cell[]=[
 {title:<><L n="quarkus"/> Quarkus · <L n="apachekafka"/> Kafka</>,sub:"Backend — Java · Camel"},
 {title:"Microservices",sub:"Architecture — distributed systems"},
 {title:"Event-driven",sub:"Messaging — asynchronous flows"},
 {title:<><L n="hibernate"/> Hibernate / JPA</>,sub:"Persistence — ORM · data access"},
 {title:"Databases",sub:<><L n="postgresql"/> PostgreSQL · <L n="mysql"/> MySQL · <L n="redis"/> Redis</>},
 {title:<><L n="keycloak"/> Keycloak</>,sub:"Identity — RBAC · access control"},
 {title:<>REST · <L n="graphql"/> GraphQL</>,sub:"APIs — service interfaces"},
 {title:"gRPC / RPC",sub:"APIs — fast service-to-service calls"},
 {title:"WebSockets",sub:"Real-time — live two-way communication"},
 {title:<><L n="redhatopenshift"/> OpenShift/OKD</>,sub:<><L n="kubernetes"/> Kubernetes clusters</>},
 {title:<><L n="helm"/> Helm · KEDA</>,sub:"Platform — charts · autoscaling"},
 {title:<><L n="ansible"/> Ansible · GitOps</>,sub:<><L n="argo"/> Argo CD · Tekton</>},
 {title:<><L n="kong"/> Kong · <L n="docker"/> Docker</>,sub:"Gateway & containers — APIs · images"},
 {title:<><L n="apachemaven"/> Maven / <L n="gradle"/> Gradle</>,sub:"Build — Java tooling · dependencies"},
 {title:<><L n="trivy"/> Trivy · <L n="sonarqube"/> SonarQube</>,sub:"Security & quality — vulnerability & code scanning"},
 {title:<><L n="git"/> Git</>,sub:"Version control — source of truth"},
 {title:<><img src="https://migrax.org/assets/logo.svg" alt="" width={33} height={33} loading="lazy"/> Migrax</>,sub:"Project I maintain — also Migrax for IntelliJ",wide:true},
 {title:"AI agents",sub:"Also building — quarkus-doctor · Ishpata News",wide:true},
];
const chapters=["Where I come from","A camera in my hands","Finding my way into IT","Making software my work","What keeps me curious","Finding my way back home"];
function Chapter({i,id,kicker,title,children,surface}:{i:number;id:string;kicker?:string;title:React.ReactNode;children:React.ReactNode;surface?:boolean}){
 return <article id={id} data-chapter={chapters[i]} className={`${s.chapter} ${surface?s.surface:""}`}><div className={s.inner}>{kicker&&<p className={s.kicker}>{kicker}</p>}<h2 data-reveal>{title}</h2>{children}</div></article>;
}
function Quote({children}:{children:string}){return <blockquote className={s.quote} data-reveal>“{children}”</blockquote>}
function Photo({src,alt,pos}:{src:string;alt:string;pos:string}){return <figure className={s.photo} data-parallax><Image src={src} alt={alt} width={2048} height={1365} style={{objectPosition:pos}} /></figure>}

export default function AboutPage(){
 return <section id="about-h" className={s.root} aria-label="About Feroz Shah">
  <AboutEffects/>
  <div className={s.bar}><span className={s.barBrand}>FEROZ</span><span className={s.readout} data-readout>Cover — The long way home</span>
   <nav className={s.barNav} aria-label="About chapters"><a href="#about-origin">01 Origin</a><a href="#about-work">04 Work</a><a href="#about-return">06 Return ↩</a></nav>
   <div className={s.progress}>{chapters.map((c,i)=><a key={c} href={`#about-ch-${i+1}`} className={s.seg} data-seg aria-label={`Chapter ${i+1}: ${c}`}><i/></a>)}</div>
  </div>

  <header className={s.cover} id="about-cover">
   <div className={s.coverImg}><SiteImage asset="margalla-hills.jpg" alt="Feroz Shah with arms outstretched on the Margalla Hills, Islamabad" priority width={1600} height={1200}/></div>
   <div className={s.ghost} aria-hidden="true">HOME ↩</div>
   <h1 className={s.masthead} aria-label="Feroz"><span>F</span><span>E</span><span>R</span><span>O</span><span>Z</span></h1>
   <div className={s.opening}>
    <p className={s.lead}>No one leaves <em>home</em><span className={s.indent}>all at once.</span></p>
    <div className={s.move}><b>01</b><span>We leave <strong>by degrees</strong> — a road taken, a city learned, a river remembered, a life slowly answering to another name.</span></div>
    <div className={s.move}><b>02</b><span>I learned to build systems that endure failure, and for a while <strong>mistook distance for becoming</strong>. But achievement can measure how far we have travelled; it cannot tell us <strong>where we belong</strong>.</span></div>
    <div className={s.move}><b>03 ↩</b><span>So I am building my way back to the <strong>Kalash valleys</strong> — not to recover the boy who left, but to become the man the mountains are still calling into being.</span></div>
   </div>
   <div className={s.coverFoot}><div className={s.barcode} aria-hidden="true"/><p className={s.role}>Software &amp; DevOps, <em>AI agents</em></p></div>
  </header>

  <section className={s.timeline} aria-label="Timeline">
   <h2 data-reveal>Kalash <em>to Kalash ↩</em></h2><p className={s.tlSub}>The whole route, one line</p>
   <div className={s.tlTrack}><div className={s.tlFill} data-tl-fill/>
    {([["Home","Kalash valleys — where it starts",0],["2014","A camera, and a first job editing film",1],["2017–19","M.Sc. IT at Quaid-i-Azam University",2],["2021","Software becomes the work",3],["2025","Software & DevOps — clusters, GitOps",3],["Now","Building AI agents, still curious",4],["↩ Home","Work from the mountains — the goal",5]] as const).map(([y,t,n])=>(
     <a key={y} className={s.node} data-node={n} href={`#about-ch-${n+1}`}><b>{y}</b>{t}</a>))}
   </div>
  </section>

  <span id="about-origin"/>
  <Chapter i={0} id="about-ch-1" kicker="The cover story begins at home" title={<>Where I <em>come from</em></>}>
   <div className={s.grid}><div className={s.copy} data-reveal>
    <p>I was born and raised in the Kalash valleys, surrounded by mountains, rivers, and a community with its own traditions, festivals, and way of life. I spent my early years and education there before moving to Chitral to continue my studies.</p>
    <p>Growing up in a place like that, you don&apos;t always realize how much it shapes you. When you are young, the mountains are simply where you live. I have lived hundreds of kilometers away from my family since, and usually return only once or twice a year.</p></div>
   <Quote>It is only after you leave that you begin to understand how much of yourself came from that place.</Quote></div>
   <Photo src="/about/where-i-come-from.jpg" alt="Feroz Shah with Kalash children in traditional dress" pos="52% 34%"/>
  </Chapter>

  <Chapter i={1} id="about-ch-2" surface title={<><span className={s.outline}>A camera</span> <em>in my hands</em></>}>
   <div className={s.grid}><div className={s.copy} data-reveal>
    <p>In 2014, I became interested in photography. I still do it from time to time and share some of my work on Instagram.</p>
    <p>That same year, I started working as a Non-Linear Video Editor at Leyenda Films in Islamabad, where I worked until 2017. It was my first professional experience, and a time when I was still figuring out what I wanted to do with my career.</p></div>
   <Quote>Photography was one of the first things that taught me to pay attention to details and look at things differently.</Quote></div>
   <Photo src="/about/camera-in-my-hands.jpg" alt="Feroz Shah holding a camera up to his face" pos="center 32%"/>
  </Chapter>

  <Chapter i={2} id="about-ch-3" kicker="A new field, from zero" title={<>Finding my way <em>into IT</em></>}>
   <div className={s.grid}><div className={s.copy} data-reveal>
    <p>In spring 2017, I was admitted to Quaid-i-Azam University for a Master&apos;s in Information Technology. IT and software were completely new to me, and moving into the field was not always easy. I completed my Master&apos;s in five semesters, finishing in mid-2019.</p>
    <p>During my time at the university, I ran for president of the IIT Society and was elected by the students. When COVID-19 started shortly after I graduated, I used the time to teach myself programming — Python, PHP, and JavaScript, mostly without reliable internet access.</p></div>
   <Quote>Software development started becoming more than something I had studied. I began to see it as something I genuinely wanted to do.</Quote></div>
   <Photo src="/about/finding-it.jpg" alt="Feroz Shah at Quaid-i-Azam University, 2017–2019" pos="center 22%"/>
  </Chapter>

  <span id="about-work"/>
  <Chapter i={3} id="about-ch-4" surface kicker="Software & DevOps · building AI agents" title={<>Making software <em>my work</em></>}>
   <div className={s.grid}><div className={s.copy} data-reveal>
    <p>I started my professional software career in August 2021 as a Software Engineer at ESOLS Technologies, building Node.js backends for 6+ products — booking platforms, marketplaces, classifieds — hosted on AWS.</p>
    <p>In January 2023, I joined IT22 B.V. as a Software Engineer. This was where I moved from Node.js to Java and Quarkus, and went on to lead the backend team building ERP microservices on Kafka, Apache Camel and Keycloak.</p>
    <p>Since June 2025 my role has been Software &amp; DevOps Engineer — on-premises OpenShift and OKD clusters, Tekton pipelines and Argo CD GitOps delivery. Alongside the day job I maintain Migrax, its IntelliJ plugin and quarkus-doctor, and Ishpata News, a trilingual news site for Chitral and the Kalash valleys that I have run since 2021.</p>
    <p>Since September 2026 I have also been a Customer Support Engineer at Mindtime Data Security, supporting Mindtime Backup customers in Dutch and English — backup, restore and account-access tickets, diagnosing configuration and system problems, and applying hotfixes when issues come up.</p></div>
   <figure className={s.suit} data-reveal><div data-parallax><SiteImage asset="suit-portrait.jpg" alt="Feroz Shah in a suit" width={900} height={1100}/></div></figure></div>
   <div className={s.stack}>{cells.map((c,i)=><div key={i} className={`${s.cell} ${c.wide?s.wide:""}`} data-reveal style={{transitionDelay:`${(i%4)*70}ms`}}><h3>{c.title}</h3><p>{c.sub}</p></div>)}</div>
  </Chapter>

  <Chapter i={4} id="about-ch-5" kicker="Off the clock, still curious" title={<>What keeps me <em>curious</em></>}>
   <div className={s.grid}><div className={s.copy} data-reveal>
    <p>I enjoy learning new things and figuring out how things work. I have completed several courses through the Red Hat partner program and continue to learn whenever I get the opportunity.</p>
    <p>Java remains one of my main areas of focus, and I particularly enjoy solving technical problems. More recently, I have been exploring artificial intelligence, agents, and agentic systems — building AI agents, and sometimes vibe coding.</p></div>
   <Quote>I am still figuring out where that interest will take me.</Quote></div>
   <Photo src="/images/off-duty.jpg" alt="Feroz Shah smiling at a roadside café table" pos="center 28%"/>
  </Chapter>

  <span id="about-return"/>
  <Chapter i={5} id="about-ch-6" surface kicker="The last page points home" title={<>Finding my way <em>back home ↩</em></>}>
   <div className={s.grid}><div className={s.copy} data-reveal>
    <p>One of my long-term goals is to be able to work remotely from the mountains where I grew up and eventually spend the rest of my life there. It would mean being closer to my family and reconnecting with the place, people, and traditions I have missed while living away — while still doing the work I enjoy.</p>
    <p>Islamabad → Chitral → Kalash valleys ↩ — building things with technology, finding my way back home.</p></div>
   <Quote>Technology has taken me far from home, while the same technology is also what I hope will eventually allow me to return.</Quote></div>
   <Photo src="/about/way-back-home.jpg" alt="Feroz Shah in the Kalash mountains" pos="center 42%"/>
   <div className={s.finale}>
    <h3 data-reveal>The story continues <em>in the work.</em></h3>
    <p>You came from the valleys with me — now see what the road built, what I write about it, and how it looked through the camera.</p>
    <div className={s.cards}>
     <Link className={s.card} href="/projects/"><b>01</b><span>↗</span><h4>See the work</h4><p>Backend systems, clusters and the tools I maintain — Migrax, quarkus-doctor, Ishpata News.</p></Link>
     <Link className={s.card} href="/blog/"><b>02</b><span>↗</span><h4>Read the Blog</h4><p>Migrax articles on the tech, mixed with places and photo notes from the road home.</p></Link>
     <Link className={s.card} href="/photos/"><b>03</b><span>↗</span><h4>Photos</h4><p>Mountains, valleys and everything between — shot since 2014.</p></Link>
    </div>
    <a className={s.back} href="#about-cover">↩ Back to the cover</a>
    <div className={s.bigName} aria-hidden="true">Feroz</div>
   </div>
  </Chapter>
 </section>;
}
