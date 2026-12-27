import type { Metadata } from "next";

export const SITE_URL = "https://fsmutimeer.github.io";
export const OG_IMAGE = { url: "/og.png", width: 1200, height: 630, alt: "Feroz Shah — Software & DevOps Engineer" };

/* Per-page metadata: without explicit openGraph/twitter here, Next inherits
   the root layout's, so every shared page previewed as the home page. */
export function pageMetadata(title: string, description: string, path: string): Metadata {
  return {
    title,
    description,
    alternates: { canonical: path },
    openGraph: { title, description, type: "website", url: path, siteName: "Feroz Shah", locale: "en_US", images: [OG_IMAGE] },
    twitter: { card: "summary_large_image", title, description, creator: "@fsmutimeer", images: ["/og.png"] },
  };
}

export const personJsonLd = {
  "@context": "https://schema.org",
  "@graph": [
    {
      "@type": "Person",
      "@id": `${SITE_URL}/#person`,
      name: "Feroz Shah",
      url: `${SITE_URL}/`,
      image: `${SITE_URL}/og.png`,
      jobTitle: "Software & DevOps Engineer",
      description: "Backend and platform engineer from the Kalash valleys building Java and Quarkus services, Kafka event flows, and Kubernetes / OpenShift platforms with GitOps delivery. Building AI agents.",
      email: "mailto:ishpata@hotmail.com",
      alumniOf: { "@type": "CollegeOrUniversity", name: "Quaid-i-Azam University" },
      knowsAbout: ["Java", "Quarkus", "Apache Kafka", "Kubernetes", "OpenShift", "GitOps", "Argo CD", "Tekton", "Ansible", "AI agents", "Database migrations"],
      sameAs: [
        "https://github.com/fsmutimeer",
        "https://www.linkedin.com/in/fsmutimeer/",
        "https://fsmutimeer.hashnode.dev",
        "https://medium.com/@fsmutimeer",
        "https://dev.to/fsmutimeer",
        "https://x.com/fsmutimeer",
        "https://www.facebook.com/fsmutimeer",
        "https://www.instagram.com/fsmutimeer/",
      ],
    },
    {
      "@type": "WebSite",
      "@id": `${SITE_URL}/#website`,
      url: `${SITE_URL}/`,
      name: "Feroz Shah",
      inLanguage: "en",
      author: { "@id": `${SITE_URL}/#person` },
    },
    {
      "@type": "ProfilePage",
      "@id": `${SITE_URL}/about/#profile`,
      url: `${SITE_URL}/about/`,
      name: "About — Feroz Shah",
      mainEntity: { "@id": `${SITE_URL}/#person` },
    },
  ],
};
