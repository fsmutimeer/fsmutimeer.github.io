import type { MetadataRoute } from "next";

export const dynamic = "force-static";

export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "Feroz Shah — Software & DevOps Engineer",
    short_name: "Feroz Shah",
    description: "Backend and platform engineer from the Kalash valleys. Java, Quarkus, Kafka, Kubernetes, OpenShift, GitOps.",
    start_url: "/",
    display: "standalone",
    background_color: "#101010",
    theme_color: "#101010",
    icons: [{ src: "/favicon.svg", sizes: "any", type: "image/svg+xml" }],
  };
}
