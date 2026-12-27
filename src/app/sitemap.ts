import type { MetadataRoute } from "next";
import { getLocalPosts } from "@/lib/posts";
import { SITE_URL } from "@/lib/seo";

export const dynamic = "force-static";

/* Generated so local place/photo posts join the sitemap automatically
   (the old static public/sitemap.xml only ever listed the 5 main pages). */
export default function sitemap(): MetadataRoute.Sitemap {
  const main: MetadataRoute.Sitemap = [
    { url: `${SITE_URL}/`, changeFrequency: "monthly", priority: 1 },
    { url: `${SITE_URL}/projects/`, changeFrequency: "monthly", priority: 0.9 },
    { url: `${SITE_URL}/blog/`, changeFrequency: "weekly", priority: 0.8 },
    { url: `${SITE_URL}/photos/`, changeFrequency: "monthly", priority: 0.8 },
    { url: `${SITE_URL}/about/`, changeFrequency: "monthly", priority: 0.8 },
  ];
  const posts = getLocalPosts().map((post) => ({
    url: `${SITE_URL}/blog/${post.slug}/`,
    lastModified: post.date,
    changeFrequency: "yearly" as const,
    priority: 0.7,
  }));
  return [...main, ...posts];
}
