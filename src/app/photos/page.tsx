import { pageMetadata } from "@/lib/seo";
import Interactions from "@/components/interactions";
import PhotosPage from "@/components/pages/PhotosPage";

export const metadata = pageMetadata(
  "Photos by Feroz Shah — Kalash Valleys & Beyond",
  "Photography by Feroz Shah since 2014: 135 frames from 93 Instagram posts from the Kalash valleys, Chitral and beyond, newest first.",
  "/photos/",
);

export default function Page() {
  return (
    <>
      <PhotosPage />
      <Interactions page="photos" />
    </>
  );
}
