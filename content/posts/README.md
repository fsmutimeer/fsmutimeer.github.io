# Adding a place / photo post

1. Copy `_template.mdx.example` to `content/posts/<slug>.mdx`
   (slug = URL, e.g. `gabin-jaba-swat.mdx` → `/blog/gabin-jaba-swat/`).
2. Fill the frontmatter. `category: places` or `photos` (tech articles
   still come automatically from the Migrax RSS feed — don't add them here).
3. Put photos in `public/images/` and reference the file name in `cover:`
   and in the body as `![alt](/images/your-photo.jpg)`.
4. Set `featured: true` on ONE post to make it the big magazine hero on
   /blog (otherwise the newest local post is featured).
5. Keep `draft: true` while writing; flip to `false` (or delete the line)
   to publish. Commit + push — it appears in the merged list, newest first,
   and under its filter chip.
6. Body Markdown supports headings, paragraphs, **bold**, *italic*,
   links, quotes, `- ` lists, `1. ` numbered lists, fenced code blocks,
   and photos with captions: `![alt](/images/x.jpg "Caption")`.
   Every post also appears in the RSS feed at `/blog/feed.xml`.
