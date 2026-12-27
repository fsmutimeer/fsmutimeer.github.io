import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import Interactions from "@/components/interactions";
import SiteImage from "@/components/site-image";
import { getLocalPost, getLocalPosts, renderMarkdown } from "@/lib/posts";
import { OG_IMAGE, SITE_URL } from "@/lib/seo";

export function generateStaticParams() {
  const posts = getLocalPosts();
  // output:"export" requires ≥1 param; placeholder 404s until first post.
  return posts.length ? posts.map((p) => ({ slug: p.slug })) : [{ slug: "_coming-soon" }];
}

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
  const post = getLocalPost((await params).slug);
  if (!post) return {};
  const title = `${post.title} — Feroz Shah`;
  const image = post.cover?.startsWith("/") ? post.cover : OG_IMAGE.url;
  return {
    title,
    description: post.excerpt,
    alternates: { canonical: `/blog/${post.slug}/` },
    openGraph: { title, description: post.excerpt, type: "article", url: `/blog/${post.slug}/`, siteName: "Feroz Shah", publishedTime: post.date, authors: ["Feroz Shah"], images: [{ url: image, alt: post.coverAlt || post.title }] },
    twitter: { card: "summary_large_image", title, description: post.excerpt, creator: "@fsmutimeer", images: [image] },
  };
}

export default async function Page({ params }: { params: Promise<{ slug: string }> }) {
  const post = getLocalPost((await params).slug);
  if (!post) notFound();
  return (
    <>
      <section className="page view view-inner on post-page" aria-label={post.title}>
        <p className="mono post-kicker">
          <Link href="/blog/">← Blog</Link> · {post.category}{post.location ? ` · ${post.location}` : ""} ·{" "}
          <time dateTime={post.date}>{post.displayDate}</time>
        </p>
        <h1 className="post-title">{post.title}</h1>
        {post.excerpt && <p className="post-excerpt">{post.excerpt}</p>}
        {post.cover && (
          <figure className="post-cover">
            {post.cover.startsWith("/") || post.cover.startsWith("http")
              ? /* eslint-disable-next-line @next/next/no-img-element */ <img src={post.cover} alt={post.coverAlt} />
              : <SiteImage asset={post.cover} alt={post.coverAlt || post.title} priority />}
          </figure>
        )}
        <div className="post-body" dangerouslySetInnerHTML={{ __html: renderMarkdown(post.body) }} />
        <p className="mono post-back"><Link href="/blog/">← All posts</Link></p>
      </section>
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify({ "@context": "https://schema.org", "@type": "BlogPosting", headline: post.title, description: post.excerpt, datePublished: post.date, author: { "@id": `${SITE_URL}/#person` }, mainEntityOfPage: `${SITE_URL}/blog/${post.slug}/` }) }} />
      <Interactions page="blog" />
    </>
  );
}
