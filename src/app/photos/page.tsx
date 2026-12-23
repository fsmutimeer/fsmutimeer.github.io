import type { Metadata } from "next";
import Interactions from "@/components/interactions";
import { fragment } from "@/lib/fragment";

export const metadata: Metadata = {
  title: "Photos — Feroz Shah",
  description: "Photography since 2014, from the Kalash valleys outward.",
  alternates: { canonical: "/photos/" },
};

export default function Page() {
  return (
    <>
      <div dangerouslySetInnerHTML={{ __html: fragment("photos.html") }} />
      <Interactions page="photos" />
    </>
  );
}
