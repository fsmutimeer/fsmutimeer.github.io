import type { Metadata } from "next";
import Interactions from "@/components/interactions";
import { fragment } from "@/lib/fragment";

export const metadata: Metadata = {
  title: "Writing — Feroz Shah",
  description: "Notes on Quarkus, migrations and platform engineering.",
  alternates: { canonical: "/blog/" },
};

export default function Page() {
  return (
    <>
      <div dangerouslySetInnerHTML={{ __html: fragment("blog.html") }} />
      <Interactions page="blog" />
    </>
  );
}
