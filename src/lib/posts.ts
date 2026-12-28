import fs from "fs";
import path from "path";

/* Local place / photo posts live in content/posts/*.mdx (see README there).
   Tech articles keep coming from the Migrax RSS sync (articles.ts);
   BlogPage merges both, newest first. No MDX dependency: frontmatter +
   a small Markdown subset (headings, paragraphs, images, lists, quotes,
   links, bold/italic/code) rendered by renderMarkdown below. */

export type PostCategory = "places" | "photos" | "tech";

export type LocalPost = {
  slug: string;
  title: string;
  date: string;
  displayDate: string;
  category: PostCategory;
  excerpt: string;
  location?: string;
  cover?: string; // asset name in public/images, or /path, or https URL
  coverAlt?: string;
  featured: boolean;
  draft: boolean;
  body: string;
};

const DIR = path.join(process.cwd(), "content", "posts");

function parse(file: string): LocalPost | null {
  const raw = fs.readFileSync(path.join(DIR, file), "utf8");
  const m = raw.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  if (!m) return null;
  const meta: Record<string, string> = {};
  for (const line of m[1].split("\n")) {
    const i = line.indexOf(":");
    if (i > 0) meta[line.slice(0, i).trim()] = line.slice(i + 1).trim().replace(/^"|"$/g, "");
  }
  if (!meta.title || !meta.date) return null;
  const d = new Date(meta.date + "T00:00:00Z");
  return {
    slug: file.replace(/\.mdx$/, ""),
    title: meta.title,
    date: meta.date,
    displayDate: d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" }),
    category: (["places", "photos", "tech"].includes(meta.category) ? meta.category : "places") as PostCategory,
    excerpt: meta.excerpt || "",
    location: meta.location || undefined,
    cover: meta.cover || undefined,
    coverAlt: meta.coverAlt || meta.title,
    featured: meta.featured === "true",
    draft: meta.draft === "true",
    body: m[2].trim(),
  };
}

export function getLocalPosts(): LocalPost[] {
  if (!fs.existsSync(DIR)) return [];
  return fs.readdirSync(DIR)
    .filter((f) => f.endsWith(".mdx"))
    .map(parse)
    .filter((p): p is LocalPost => !!p && !p.draft)
    .sort((a, b) => b.date.localeCompare(a.date));
}

export function getLocalPost(slug: string): LocalPost | undefined {
  return getLocalPosts().find((p) => p.slug === slug);
}

const esc = (s: string) =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
/* Only http(s), site-relative, in-page and mailto links; anything else (javascript:, data:) becomes "#". */
const safeUrl = (u: string) => (/^(https?:\/\/|\/|#|mailto:)/i.test(u) ? u : "#");
function inline(s: string): string {
  return esc(s)
    .replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (_, alt: string, src: string) => `<img src="${safeUrl(src)}" alt="${alt}" loading="lazy" />`)
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, text: string, href: string) => `<a href="${safeUrl(href)}">${text}</a>`)
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*]+)\*/g, "<em>$1</em>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
}

/* Fenced code blocks are lifted out first so blank lines inside them
   don't split the block; they come back as escaped <pre><code>. */
export function renderMarkdown(md: string): string {
  const code: string[] = [];
  const src = md.replace(/^```([\w+-]*)[^\n]*\n([\s\S]*?)\n```[ \t]*$/gm, (_, lang: string, body: string) => {
    code.push(`<pre><code${lang ? ` class="language-${esc(lang)}"` : ""}>${esc(body)}</code></pre>`);
    return `\u0000CODE${code.length - 1}\u0000`;
  });
  const out: string[] = [];
  let list: string[] = [];
  let ordered = false;
  const flush = () => {
    if (list.length) {
      const tag = ordered ? "ol" : "ul";
      out.push(`<${tag}>` + list.map((i) => `<li>${inline(i)}</li>`).join("") + `</${tag}>`);
      list = [];
    }
  };
  for (const block of src.split(/\n{2,}/)) {
    const t = block.trim();
    if (!t) continue;
    const codeRef = t.match(/^\u0000CODE(\d+)\u0000$/);
    const fig = t.match(/^!\[([^\]]*)\]\((\S+?)(?:\s+"([^"]*)")?\)$/);
    if (codeRef) { flush(); out.push(code[Number(codeRef[1])]); }
    else if (/^#{1,3} /.test(t)) { flush(); const lvl = t.match(/^#+/)![0].length + 1; out.push(`<h${lvl}>${inline(t.replace(/^#+ /, ""))}</h${lvl}>`); }
    else if (t.startsWith("> ")) { flush(); out.push(`<blockquote>${inline(t.replace(/^> ?/gm, ""))}</blockquote>`); }
    else if (/^- /.test(t)) { if (ordered) flush(); ordered = false; list.push(...t.split("\n").map((l) => l.replace(/^- /, ""))); }
    else if (/^\d+\. /.test(t)) { if (!ordered) flush(); ordered = true; list.push(...t.split("\n").map((l) => l.replace(/^\d+\. /, ""))); }
    else if (fig) {
      /* ![alt](/images/x.jpg "Caption") → figure with a caption under the photo. */
      flush();
      const [, alt, url, caption] = fig;
      out.push(`<figure><img src="${esc(safeUrl(url))}" alt="${esc(alt)}" loading="lazy" />${caption ? `<figcaption>${inline(caption)}</figcaption>` : ""}</figure>`);
    }
    else { flush(); out.push(`<p>${inline(t.replace(/\n/g, " "))}</p>`); }
  }
  flush();
  return out.join("\n");
}
