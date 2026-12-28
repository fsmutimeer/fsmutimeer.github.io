import { pageMetadata } from "@/lib/seo";
import Interactions from "@/components/interactions";
import BlogPage from "@/components/pages/BlogPage";

const base = pageMetadata(
  "Blog — Feroz Shah | Quarkus, Migrations, Places",
  "Feroz Shah on database migrations, Quarkus and platform engineering, plus place and photo stories from the Kalash valleys, Chitral and Terichmir.",
  "/blog/",
);
export const metadata = {
  ...base,
  alternates: { ...base.alternates, types: { "application/rss+xml": [{ url: "/blog/feed.xml", title: "Feroz Shah — Blog" }] } },
};

export default function Page() {
  return (
    <>
      <BlogPage />
      <Interactions page="blog" />
    </>
  );
}
