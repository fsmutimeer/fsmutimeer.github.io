"use client";
import Link from "next/link";
import type React from "react";
import { usePathname } from "next/navigation";

const NEXT: Record<string, { href: string; label: string }> = {
  "/": { href: "/projects/", label: "Projects" },
  "/projects/": { href: "/blog/", label: "Blog" },
  "/blog/": { href: "/photos/", label: "Photos" },
  "/photos/": { href: "/about/", label: "About" },
  "/about/": { href: "/", label: "Home" },
};

export default function SiteFooter() {
  const pathname = usePathname() || "/";
  const next = NEXT[pathname] ?? NEXT["/"];
  return (
    <>
<footer id="contact">
  <div className="next-page-wrap">
    <Link className="next-page" id="nextPage" data-cursor="Next" href={next.href}>
      <span className="mono">Next page</span>
      <span className="np-title" id="nextTitle">{next.label}</span>
      <span className="np-arrow" aria-hidden="true">→</span>
    </Link>
  </div>
  <div className="foot-in">
    <p className="foot-hello">from the valleys, <b>say hello</b> —</p>
    <a className="mail" data-cursor="Hello" href="mailto:ishpata@hotmail.com">ishpata@hotmail.com</a>
    <div className="btns foot-links">
      <button className="magnetic" id="copy-mail" type="button">Copy email</button>
      <a className="magnetic" href="tel:+923337022773">+92 333 7022773</a>
      <a className="magnetic" href="/feroz_shah_cv.pdf" download="Feroz_Shah_CV.pdf">Download CV ↓</a>
      <a className="magnetic" href="https://github.com/fsmutimeer" target="_blank" rel="noopener">GitHub ↗</a>
      <a className="magnetic" href="https://www.linkedin.com/in/fsmutimeer/" target="_blank" rel="noopener">LinkedIn ↗</a>
      <a className="magnetic" href="https://fsmutimeer.hashnode.dev" target="_blank" rel="noopener">Hashnode ↗</a>
      <a className="magnetic" href="https://medium.com/@fsmutimeer" target="_blank" rel="noopener">Medium ↗</a>
      <a className="magnetic" href="https://dev.to/fsmutimeer" target="_blank" rel="noopener">DEV ↗</a>
      <a className="magnetic" href="https://x.com/fsmutimeer" target="_blank" rel="noopener">X ↗</a>
      <a className="magnetic" href="https://www.facebook.com/fsmutimeer" target="_blank" rel="noopener">Facebook ↗</a>
      <a className="magnetic" href="https://www.instagram.com/fsmutimeer/" target="_blank" rel="noopener">Instagram ↗</a>
    </div>
    <div className="giant" id="giant" aria-hidden="true">{"Feroz Shah".split("").map((c,i)=>(<span key={i} style={{"--i":i} as React.CSSProperties}>{c===" "?"\u00a0":c}</span>))}</div>
  </div>
  <div className="foot-meta">
    <span>© <span id="year">2026</span> Feroz Shah</span>
    <span>Kalash valleys — 35.70° N, 71.70° E</span>
    <span>Local time <span className="clock">--:--:--</span> PKT</span>
    <button className="top" id="top-btn" type="button">Back to top ↑</button>
  </div>
</footer>
    </>
  );
}
