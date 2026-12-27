import { pageMetadata } from "@/lib/seo";
import Interactions from "@/components/interactions";
import AboutPage from "@/components/pages/AboutPage";

export const metadata = pageMetadata(
  "About Feroz Shah — Kalash Valleys to the Cluster",
  "About Feroz Shah: from the Kalash valleys to Quaid-i-Azam University, software engineering since 2021, OpenShift platforms, open source, and photography since 2014.",
  "/about/",
);

export default function Page() {
  return (
    <>
      <AboutPage />
      <Interactions page="about" />
    </>
  );
}
