import type { Metadata } from "next";
import type { ReactNode } from "react";
import { readFileSync } from "node:fs";
import path from "node:path";
import "./globals.css";

const frag = (name: string) =>
  readFileSync(path.join(process.cwd(), "src/content", name), "utf8");

export const metadata: Metadata = {
  metadataBase: new URL("https://fsmutimeer.github.io"),
  title: "Feroz Shah — Software & DevOps Engineer",
  description:
    "Feroz Shah is a backend and platform engineer from the Kalash valleys, building Java and Quarkus services, Kafka event flows, and Kubernetes / OpenShift platforms with GitOps delivery.",
  robots: { index: true, follow: true },
  openGraph: {
    title: "Feroz Shah — Software & DevOps Engineer",
    description:
      "Backend & platform engineer from the Kalash valleys. Java, Quarkus, Kafka, Kubernetes, OpenShift, GitOps.",
    type: "website",
    url: "/",
    siteName: "Feroz Shah",
    images: [{ url: "/og.png", width: 1200, height: 630, alt: "Feroz Shah" }],
  },
  twitter: { card: "summary_large_image", images: ["/og.png"] },
  icons: { icon: "/favicon.svg" },
};

const themeInit = `try{var t=localStorage.getItem("fs-theme");if(t==="dark"||t==="light"){document.documentElement.dataset.theme=t;}}catch(e){}`;

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <meta name="theme-color" id="themeColor" content="#f2f2ef" />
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
        <script dangerouslySetInnerHTML={{ __html: themeInit }} />
      </head>
      <body id="top">
        <div
          dangerouslySetInnerHTML={{
            __html:
              '<div id="loader" aria-hidden="true"><div class="l-top"><span>Feroz Shah<sup>®</sup> — Portfolio</span><span>35.70° N, 71.70° E</span></div><div class="l-mid">from <b>Kalash</b> to the cluster</div><div class="l-bot"><span>Backend &amp; Platform<br>Kalash valleys, PK</span><span id="load-count">0<small>%</small></span></div></div><div id="progress" aria-hidden="true"></div><div id="cursor" aria-hidden="true"><span id="cursor-label"></span></div>',
          }}
        />
        <div dangerouslySetInnerHTML={{ __html: frag("header.html") }} />
        <main>{children}</main>
        <div dangerouslySetInnerHTML={{ __html: frag("footer.html") + frag("tail.html") }} />
      </body>
    </html>
  );
}
