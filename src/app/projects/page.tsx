import { pageMetadata } from "@/lib/seo";
import Interactions from "@/components/interactions";
import ProjectsPage from "@/components/pages/ProjectsPage";

export const metadata = pageMetadata(
  "Projects — Feroz Shah | Migrax, quarkus-doctor, Ishpata News",
  "Open-source and live projects by Feroz Shah: Migrax SQL migrations for 12+ databases, Migrax for IntelliJ IDEA, quarkus-doctor, and Ishpata News.",
  "/projects/",
);

export default function Page() {
  return (
    <>
      <ProjectsPage />
      <Interactions page="projects" />
    </>
  );
}
