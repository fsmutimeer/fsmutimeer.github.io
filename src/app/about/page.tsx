import type { Metadata } from "next";
import Interactions from "@/components/interactions";
import AboutPage from "@/components/pages/AboutPage";

export const metadata: Metadata = {
  title: "About — Feroz Shah",
  description: "From the Kalash valleys to the cluster: the longer story.",
  alternates: { canonical: "/about/" },
};

export default function Page() {
  return (
    <>
      <AboutPage />
      <Interactions page="about" />
    </>
  );
}
