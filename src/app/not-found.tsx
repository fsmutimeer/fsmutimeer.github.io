import type { Metadata } from "next";
import Link from "next/link";
import Interactions from "@/components/interactions";
import SiteImage from "@/components/site-image";
import styles from "./not-found.module.css";

export const metadata: Metadata = {
  title: "404 — Feroz Shah",
  description: "This page could not be found on Feroz Shah's portfolio.",
  robots: { index: false, follow: true },
};

export default function NotFound() {
  return (
    <section className={`notfound ${styles.wrap}`}>
      <div>
        <p className="mono notfound-kicker">404 · Page not found</p>
        <h1 className="notfound-code" aria-label="404">4<span>0</span>4</h1>
        <p className="notfound-title">
          This trail doesn’t exist — <em>yet.</em>
        </p>
        <p className="notfound-copy">
          The page you asked for isn’t here. Head back home, or take one of
          these routes instead.
        </p>
        <div className="btns notfound-btns">
          <Link className="primary" href="/">Home →</Link>
          <Link href="/blog/">Blog</Link>
          <Link href="/projects/">Projects</Link>
          <Link href="/photos/">Photos</Link>
          <Link href="/about/">About</Link>
        </div>
      </div>
      <figure className={styles.photo} tabIndex={0}>
        <SiteImage
          asset="kalash-forest-viewpoint.jpg"
          alt="Feroz Shah standing before Terichmir, seen from the Kalash Forest viewpoint"
          width={1080}
          height={719}
          priority
        />
        <figcaption className={styles.caption}>
          <span><b>Fig. 01</b> — Kalash Forest viewpoint</span>
          <span>Terichmir · Chitral · Kalasha valleys</span>
        </figcaption>
      </figure>
      <Interactions page="not-found" />
    </section>
  );
}
