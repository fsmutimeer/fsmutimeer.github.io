import type { Metadata } from "next";
import type { ReactNode } from "react";
import SiteHeader from "@/components/pages/SiteHeader";
import SiteFooter from "@/components/pages/SiteFooter";
import SiteTail from "@/components/pages/SiteTail";
import { personJsonLd } from "@/lib/seo";
import "./globals.css";

export const metadata: Metadata = {
  metadataBase: new URL("https://fsmutimeer.github.io"),
  title: "Feroz Shah — Software & DevOps Engineer",
  description:
    "Feroz Shah is a backend and platform engineer from the Kalash valleys, building Java and Quarkus services, Kafka event flows, and Kubernetes / OpenShift platforms with GitOps delivery.",
  authors: [{ name: "Feroz Shah", url: "https://fsmutimeer.github.io/" }],
  creator: "Feroz Shah",
  publisher: "Feroz Shah",
  robots: { index: true, follow: true, googleBot: { index: true, follow: true, "max-image-preview": "large", "max-snippet": -1 } },
  openGraph: {
    title: "Feroz Shah — Software & DevOps Engineer",
    description:
      "Backend & platform engineer from the Kalash valleys. Java, Quarkus, Kafka, Kubernetes, OpenShift, GitOps.",
    type: "website",
    url: "/",
    siteName: "Feroz Shah",
    images: [{ url: "/og.png", width: 1200, height: 630, alt: "Feroz Shah" }],
  },
  twitter: { card: "summary_large_image", creator: "@fsmutimeer", images: ["/og.png"] },
  icons: { icon: "/favicon.svg" },
};

const chunkRecovery = `(function(){function stale(m){return /ChunkLoadError|Loading chunk|dynamically imported/i.test(m||"")}function go(m){if(!stale(m))return;try{var l=+sessionStorage.getItem("fs-chunk-reload")||0;if(Date.now()-l>30000){sessionStorage.setItem("fs-chunk-reload",String(Date.now()));location.reload()}}catch(e){}}window.addEventListener("error",function(e){go(e.message)},true);window.addEventListener("unhandledrejection",function(e){go(e.reason&&e.reason.message)})})();`;
const themeInit = `try{var t=localStorage.getItem("fs-theme");document.documentElement.dataset.theme=(t==="light"?"light":"dark");}catch(e){document.documentElement.dataset.theme="dark";}`;
/* GitHub Pages serves this app for paths like // or /blog//, but the Next
   router can't match a doubled slash and lands on the error boundary.
   Collapse repeated slashes before hydration; search/hash are preserved.
   Runs on the 404 page too (same root layout), so //blog/ recovers. */
const normalizePath = `(function(){try{var p=location.pathname;if(p.indexOf("//")>-1){location.replace(p.replace(/\\/{2,}/g,"/")+location.search+location.hash);}}catch(e){}})();`;

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <meta name="theme-color" id="themeColor" content="#101010" />
        <link rel="preconnect" href="https://api.fontshare.com" />
        <link rel="preconnect" href="https://cdn.fontshare.com" crossOrigin="anonymous" />
        <link
          href="https://api.fontshare.com/v2/css?f[]=chillax@400,500,600,700&f[]=satoshi@400,500,700&f[]=zodiak@401,701&display=swap"
          rel="stylesheet"
        />
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Fragment+Mono:ital@0;1&display=swap"
          rel="stylesheet"
        />
        <script dangerouslySetInnerHTML={{ __html: normalizePath }} />
        <script dangerouslySetInnerHTML={{ __html: chunkRecovery }} />
        <script dangerouslySetInnerHTML={{ __html: themeInit }} />
      </head>
      <body id="top">
        <div id="loader" aria-hidden="true"><div className="l-top"><span>Feroz Shah<sup>®</sup> — Portfolio</span><span>35.70° N, 71.70° E</span></div><div className="l-mid">from <b>Kalash</b> to the cluster</div><div className="l-bot"><span>Backend &amp; Platform<br />Kalash valleys, PK</span>{" "}<span id="load-count">0<small>%</small></span></div></div>
        <div id="progress" aria-hidden="true"></div>
        <div id="cursor" aria-hidden="true"><span id="cursor-label"></span></div>
        <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(personJsonLd) }} />
        <SiteHeader />
        <main>{children}</main>
        <SiteFooter />
        <SiteTail />
      </body>
    </html>
  );
}
