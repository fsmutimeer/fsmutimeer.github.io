import type { Metadata } from "next";
import Interactions from "@/components/interactions";
import BlogPage from "@/components/pages/BlogPage";

export const metadata: Metadata = {
  title: "Writing — Feroz Shah",
  description: "Notes on Quarkus, migrations and platform engineering.",
  alternates: { canonical: "/blog/" },
};

export default function Page() {
  return (
    <>
      <BlogPage />
      <Interactions page="blog" />
    </>
  );
}
