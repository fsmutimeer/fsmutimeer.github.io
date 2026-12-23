import type { Metadata } from "next";
import Interactions from "@/components/interactions";
import PhotosPage from "@/components/pages/PhotosPage";

export const metadata: Metadata = {
  title: "Photos — Feroz Shah",
  description: "Photography since 2014, from the Kalash valleys outward.",
  alternates: { canonical: "/photos/" },
};

export default function Page() {
  return (
    <>
      <PhotosPage />
      <Interactions page="photos" />
    </>
  );
}
