import type { Metadata } from "next";
import Interactions from "@/components/interactions";
import { fragment } from "@/lib/fragment";

export const metadata: Metadata = {
  title: "Projects — Feroz Shah",
  description: "Migrax, Migrax for IntelliJ, quarkus-doctor and Ishpata News.",
  alternates: { canonical: "/projects/" },
};

export default function Page() {
  return (
    <>
      <div dangerouslySetInnerHTML={{ __html: fragment("projects.html") }} />
      <Interactions page="projects" />
    </>
  );
}
