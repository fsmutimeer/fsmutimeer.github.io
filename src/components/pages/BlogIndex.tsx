"use client";
import Link from "next/link";
import { useState } from "react";

export type BlogItem = {
  key: string; title: string; sub: string; date: string; displayDate: string;
  tag: string; category: "tech" | "places" | "photos"; url: string; external: boolean;
};

const FILTERS = [
  { id: "all", label: "All" },
  { id: "tech", label: "Tech" },
  { id: "places", label: "Places" },
  { id: "photos", label: "Photo notes" },
] as const;

export default function BlogIndex({ items }: { items: BlogItem[] }) {
  const [filter, setFilter] = useState<string>("all");
  const shown = filter === "all" ? items : items.filter((i) => i.category === filter);
  return (
    <>
      <div className="blog-filters" role="group" aria-label="Filter posts">
        {FILTERS.map((f) => {
          const n = f.id === "all" ? items.length : items.filter((i) => i.category === f.id).length;
          if (n === 0 && f.id !== "all") return null; // shows again once a post exists
          return (
            <button key={f.id} type="button" className={filter === f.id ? "on" : ""}
              aria-pressed={filter === f.id} onClick={() => setFilter(f.id)}>
              {f.label} <span>({n})</span>
            </button>
          );
        })}
      </div>
      <div className="index">
        {shown.length === 0 && (
          <p className="blog-empty mono">No {filter === "photos" ? "photo notes" : filter} yet — first one is on its way.</p>
        )}
        {shown.map((a, i) => {
          const inner = (
            <>
              <span className="row-num">{a.category === "tech" ? "T" : a.category === "places" ? "P" : "F"}.{String(i + 1).padStart(2, "0")}</span>
              <span><span className="row-title roll-wrap"><span className="roll"><span>{a.title}</span><span aria-hidden="true">{a.title}</span></span></span>
              <span className="row-sub">{a.sub}</span></span>
              <span className="row-meta"><span className="mono"><time dateTime={a.date}>{a.displayDate}</time></span><span className="mono">{a.tag}</span></span>
              <span className="row-arrow" aria-hidden="true">{a.external ? "↗" : "→"}</span>
            </>
          );
          return (
            <article className="row" key={a.key}>
              {a.external
                ? <a className="write-head" data-cursor="Read" href={a.url} target="_blank" rel="noopener">{inner}</a>
                : <Link className="write-head" data-cursor="Read" href={a.url}>{inner}</Link>}
            </article>
          );
        })}
      </div>
    </>
  );
}
