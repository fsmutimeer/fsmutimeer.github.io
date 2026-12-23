import type { Metadata } from "next";
import Interactions from "@/components/interactions";
import { fragment } from "@/lib/fragment";

export const metadata: Metadata = {
  title: "About — Feroz Shah",
  description: "From the Kalash valleys to the cluster: the longer story.",
  alternates: { canonical: "/about/" },
};

export default function Page() {
  return (
    <>
      <div dangerouslySetInnerHTML={{ __html: fragment("about.html") }} />
      <Interactions page="about" />
    </>
  );
}
