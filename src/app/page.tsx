import type { Metadata } from "next";
import Interactions from "@/components/interactions";
import HomePage from "@/components/pages/HomePage";

export const metadata: Metadata = {
  title: "Feroz Shah — Software & DevOps Engineer",
  description: "Backend and platform engineer from the Kalash valleys. Java, Quarkus, Kafka, Kubernetes, OpenShift, GitOps.",
  alternates: { canonical: "/" },
};

export default function Page() {
  return (
    <>
      <HomePage />
      <Interactions page="home" />
    </>
  );
}
