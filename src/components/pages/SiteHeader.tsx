import Link from "next/link";

export default function SiteHeader() {
  return (
    <>
<header><div className="head-in">
  <Link className="brand" href="/" aria-label="Feroz Shah — home">Feroz<span className="brand-shah"> Shah</span><sup>®</sup></Link>
  <nav aria-label="Primary">
    <Link href="/" data-nav="home">Home</Link><Link href="/projects/" data-nav="projects">Projects</Link><Link href="/blog/" data-nav="blog">Blog</Link><Link href="/photos/" data-nav="photos">Photos</Link><Link href="/about/" data-nav="about">About</Link>
  </nav>
  <div className="head-meta">
    <span className="mono" id="section-ind">00 / 05</span>
    <button className="theme" id="theme" type="button" aria-pressed="false" aria-label="Switch to dark theme">☾</button>
  </div>
</div></header>
    </>
  );
}
