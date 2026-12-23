import type { Metadata } from "next";
import Interactions from "@/components/interactions";
import ProjectsPage from "@/components/pages/ProjectsPage";

export const metadata: Metadata = {
  title: "Projects — Feroz Shah",
  description: "Migrax, Migrax for IntelliJ, quarkus-doctor and Ishpata News.",
  alternates: { canonical: "/projects/" },
};

export default function Page() {
  return (
    <>
      <ProjectsPage />
      <Interactions page="projects" />
    </>
  );
}
