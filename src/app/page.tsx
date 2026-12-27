import { pageMetadata } from "@/lib/seo";
import Interactions from "@/components/interactions";
import HomePage from "@/components/pages/HomePage";

export const metadata = pageMetadata(
  "Feroz Shah — Software & DevOps Engineer",
  "Feroz Shah is a backend and platform engineer from the Kalash valleys, building Java and Quarkus services, Kafka event flows, Kubernetes/OpenShift platforms and AI agents.",
  "/",
);

export default function Page() {
  return (
    <>
      <HomePage />
      <Interactions page="home" />
    </>
  );
}
