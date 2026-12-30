"use client";
import Image from "next/image";
import { useCallback, useEffect, useRef, useState } from "react";

type Slide = { img: string; w: number; h: number };
type Photo = { year: number; img: string; slides?: Slide[]; slideJson?: string; slideNo?: number; slideTotal?: number; type?: string; video?: string; title: string; alt: string; meta: string; link: string; w: number; h: number };

/* Carousel slides ship as per-slide base64 JSON; grid tiles fetch
   theirs only when near the viewport, placeholder keeps the aspect. */
function SlideImage({ p }: { p: Photo }) {
  const ref = useRef<HTMLSpanElement>(null);
  const [src, setSrc] = useState<string | null>(null);
  useEffect(() => {
    if (!p.slideJson) return;
    const el = ref.current; if (!el) return;
    let live = true;
    const io = new IntersectionObserver((es) => {
      if (!es.some((e) => e.isIntersecting)) return;
      io.disconnect();
      fetch(p.slideJson!).then((r) => r.json()).then((d) => { if (live) setSrc(d.src); }).catch(() => {});
    }, { rootMargin: "600px" });
    io.observe(el);
    return () => { live = false; io.disconnect(); };
  }, [p.slideJson]);
  if (!p.slideJson) return <Image src={p.img} alt={p.alt} width={p.w} height={p.h} loading="lazy" sizes="(max-width: 640px) 50vw, (max-width: 980px) 50vw, 33vw" />;
  return <span ref={ref} style={{ display: "block", aspectRatio: `${p.w} / ${p.h}`, background: "rgba(128,128,128,.15)" }}>
    {src && <Image src={src} alt={p.alt} width={p.w} height={p.h} loading="lazy" sizes="(max-width: 640px) 50vw, (max-width: 980px) 50vw, 33vw" />}
  </span>;
}

/* Every carousel slide is its own grid tile: 93 posts become 135
   pictures (81 single/video posts + 54 slides). */
function expand(items: Photo[]): Photo[] {
  return items.flatMap((p) => {
    if (!p.slides?.length) return [p];
    const meta = p.meta.replace(/ · Carousel$/, "");
    return p.slides.map((sl, i) => ({
      ...p, slides: undefined, w: sl.w, h: sl.h,
      img: p.img, /* cover shows while slide loads */
      slideJson: sl.img, slideNo: i + 1, slideTotal: p.slides!.length,
      meta: `${meta} · ${i + 1}/${p.slides!.length}`,
      alt: i === 0 ? p.alt : `${p.title} — photo ${i + 1} of ${p.slides!.length}`,
    }));
  });
}

/* Photos load progressively, newest year first. Previously all nine
   per-year JSON files (~6 MB of data URIs) were awaited with Promise.all
   and any single failure was swallowed by a silent catch, leaving an
   empty page. Now each year renders as soon as it arrives and failures
   surface with a retry. */
export default function PhotosGallery() {
  const [byYear, setByYear] = useState<Record<number, Photo[]>>({});
  const [years, setYears] = useState<number[]>([]);
  const [error, setError] = useState(false);
  const [activeYear, setActiveYear] = useState<number | null>(null);
  const [lb, setLb] = useState<number | null>(null);
    const [videoSrc, setVideoSrc] = useState<string | null>(null);
  const [slideSrc, setSlideSrc] = useState<{ for: string; src: string } | null>(null);
  const slideCache = useRef<Record<string, string>>({});
  const slideLoading = useRef<Set<string>>(new Set());
  const [filter, setFilter] = useState<"all" | "videos">("all");
  const dragStart = useRef<{ x: number; y: number; id: number } | null>(null);
  const swipeClickUntil = useRef(0);
  const all = years.flatMap((y) => byYear[y] ?? []);
  const videoCount = all.filter((p) => p.video).length;
  /* Videos are only 3 of 135, buried in 2021/2022 — the Videos filter
     surfaces them without scrolling through years of photos. */
  const visible = filter === "videos" ? all.filter((p) => p.video) : all;

  const load = useCallback(() => {
    setError(false);
    fetch("/photos/index.json")
      .then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); })
      .then((ys: number[]) => {
        setYears(ys);
        ys.forEach((y) => {
          fetch(`/photos/${y}.json`)
            .then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); })
            .then((items: Photo[]) => setByYear((prev) => ({ ...prev, [y]: expand(items) })))
            .catch(() => setError(true));
        });
      })
      .catch(() => setError(true));
  }, []);
  useEffect(load, [load]);

  useEffect(() => {
    const io = new IntersectionObserver(
      (es) => es.forEach((e) => { if (e.isIntersecting) setActiveYear(Number((e.target as HTMLElement).dataset.year)); }),
      { rootMargin: "-30% 0px -55% 0px" },
    );
    document.querySelectorAll(".year-block").forEach((el) => io.observe(el));
    return () => io.disconnect();
  }, [byYear]);

  const step = useCallback((dir: 1 | -1) => {
    if (lb === null || visible.length === 0) return;
    setLb((lb + dir + visible.length) % visible.length);
  }, [lb, visible]);

  useEffect(() => {
    if (lb === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLb(null);
      if (e.key === "ArrowRight") step(1);
      if (e.key === "ArrowLeft") step(-1);
    };
    document.addEventListener("keydown", onKey);
    document.body.style.overflow = "hidden";
    return () => { document.removeEventListener("keydown", onKey); document.body.style.overflow = ""; };
  }, [lb, step]);

  useEffect(() => {
    setVideoSrc(null);
    const cur = lb !== null ? visible[lb] : null;
    if (!cur?.video) return;
    if (!cur.video.endsWith(".json")) { setVideoSrc(cur.video); return; }
    let live = true;
    fetch(cur.video).then((r) => r.json()).then((d) => { if (live) setVideoSrc(d.src); }).catch(() => {});
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lb]);

  /* Full slide image (base64 JSON) fetched when its tile opens in
     the lightbox; cover shows while loading. Next picture preloads. */
  useEffect(() => {
    const cur = lb !== null ? visible[lb] : null;
    const loadSlide = (img: string | undefined, show: boolean) => {
      if (!img) { if (show) setSlideSrc(null); return; }
      const cached = slideCache.current[img];
      if (cached) { if (show) setSlideSrc({ for: img, src: cached }); return; }
      if (slideLoading.current.has(img)) return;
      slideLoading.current.add(img);
      fetch(img).then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); })
        .then((d) => { slideCache.current[img] = d.src; if (show) setSlideSrc({ for: img, src: d.src }); })
        .catch(() => {})
        .finally(() => slideLoading.current.delete(img));
    };
    loadSlide(cur?.slideJson, true);
    if (lb !== null) loadSlide(visible[(lb + 1) % visible.length]?.slideJson, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lb]);

  let fig = 0;
  const current = lb !== null ? visible[lb] : null;

  /* Swipe/drag: left = next, right = previous. Pointer Events cover
     phone touch, desktop mouse drag and pen in one path (touch-only
     handlers left desktop drag dead). Only a clearly horizontal
     primary-pointer drag counts, and drags starting on the video
     (its controls/seek bar), buttons or links are left alone, so
     playback, taps and clicks keep working. */
  const onLbPointerDown = (e: React.PointerEvent) => {
    const t = e.target as HTMLElement;
    if (!e.isPrimary || (e.pointerType === "mouse" && e.button !== 0) ||
        t.closest("video,button,a,input,select,textarea")) {
      dragStart.current = null;
      return;
    }
    dragStart.current = { x: e.clientX, y: e.clientY, id: e.pointerId };
  };
  const onLbPointerUp = (e: React.PointerEvent) => {
    const start = dragStart.current;
    dragStart.current = null;
    if (!start || start.id !== e.pointerId || lb === null || visible.length < 2) return;
    const dx = e.clientX - start.x;
    const dy = e.clientY - start.y;
    if (Math.abs(dx) < 48 || Math.abs(dx) < Math.abs(dy) * 1.5) return;
    /* The drag ends with a click: swallow it so a backdrop drag
       does not also close the viewer. */
    swipeClickUntil.current = Date.now() + 400;
    step(dx < 0 ? 1 : -1);
  };
  return (
    <>
      <nav className="year-jump" aria-label="Filter photos and jump to year">
        <button type="button" className={filter === "all" ? "on" : ""} aria-pressed={filter === "all"}
          onClick={() => { setFilter("all"); setLb(null); }}>All{all.length ? ` (${all.length})` : ""}</button>
        <button type="button" className={filter === "videos" ? "on" : ""} aria-pressed={filter === "videos"}
          onClick={() => { setFilter("videos"); setLb(null); }}>▶ Videos{videoCount ? ` (${videoCount})` : ""}</button>
        {filter === "all" && years.map((y) => (
          <button key={y} type="button" className={activeYear === y ? "on" : ""} data-year={y}
            onClick={() => document.getElementById(`year-${y}`)?.scrollIntoView({ behavior: "smooth", block: "start" })}>
            {y}
          </button>
        ))}
      </nav>
      {error && all.length === 0 && (
        <p className="mono" role="alert">Photos could not load.{" "}
          <button type="button" onClick={load} style={{ textDecoration: "underline" }}>Retry</button>
        </p>
      )}
      {all.length === 0 && !error && <p className="mono">Loading photos…</p>}
      <div id="photoYears">
        {years.map((year) => {
          const items = filter === "videos" ? byYear[year]?.filter((p) => p.video) : byYear[year];
          if (!items || items.length === 0) return null;
          const startFig = fig; fig += items.length;
          return (
            <div key={year} className={`year-block${activeYear === year ? " active" : ""}`} id={`year-${year}`} data-year={year}>
              <div className="year-rail">
                <div className="yr">{year}<i>.</i></div>
                <span className="mono">{items.length}{items.length === 1 ? " photo" : " photos"}</span>
                <div className="bar"><i style={{ width: `${Math.min(100, Math.round((items.length / 49) * 100))}%` }} /></div>
              </div>
              <div className="photo-grid">
                {items.map((p, pi) => {
                  const idx = visible.indexOf(p);
                  const label = `P.${String(startFig + pi + 1).padStart(2, "0")}`;
                  return (
                    <figure key={idx} className="photo">
                      <button className="photo-btn" type="button" data-cursor={p.video ? "Play" : "Zoom"} data-fig={label}
                        aria-label={p.video ? `Play video: ${p.title}` : `View larger photo: ${p.title}`} onClick={() => setLb(idx)}>
                        <SlideImage p={p} />
                        {p.video && <span className="play-badge" aria-hidden="true">▶ Video</span>}<span className="cap-overlay">{p.title}</span>
                      </button>
                      <figcaption>
                        <span className="pt">{p.title}</span>
                        <span className="pm">{p.meta}{p.link && <> · <a className="ig-link" href={p.link} target="_blank" rel="noopener" aria-label="Open on Instagram" title="Open on Instagram"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="2.5" y="2.5" width="19" height="19" rx="5.5" fill="none" stroke="currentColor" strokeWidth="2"/><circle cx="12" cy="12" r="4.2" fill="none" stroke="currentColor" strokeWidth="2"/><circle cx="17.4" cy="6.6" r="1.3" fill="currentColor"/></svg></a></>}</span>
                      </figcaption>
                    </figure>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
      {current && lb !== null && (
        <div className="lightbox on" onPointerDown={onLbPointerDown} onPointerUp={onLbPointerUp} onPointerCancel={() => { dragStart.current = null; }} onDragStart={(e) => e.preventDefault()} onClick={(e)=>{if(e.target===e.currentTarget && Date.now() > swipeClickUntil.current)setLb(null)}} role="dialog" aria-modal="true" aria-label="Photo viewer">
          <div className="lb-progress" style={{ width: `${((lb + 1) / visible.length) * 100}%` }} />
          <div className="lb-top">
            <span className="mono">P.{String(lb + 1).padStart(2, "0")} / {visible.length} · {current.year}</span>
            <button className="lb-btn" type="button" aria-label="Close photo viewer" onClick={() => setLb(null)}>✕</button>
          </div>
          <div className="lb-stage">
            <button className="lb-btn lb-prev" type="button" aria-label="Previous photo" onClick={() => step(-1)}>←</button>
            {current.video ? <video key={current.video} id="lbVideo" src={videoSrc ?? undefined} poster={current.img.startsWith("data:") ? undefined : current.img} controls autoPlay playsInline preload="metadata" aria-label={current.alt} /> : <Image key={current.slideJson ?? current.img} className="lb-img" src={current.slideJson && slideSrc?.for === current.slideJson ? slideSrc.src : current.img} alt={current.alt} width={current.w} height={current.h} priority draggable={false} />}
            <button className="lb-btn lb-next" type="button" aria-label="Next photo" onClick={() => step(1)}>→</button>
          </div>
          <div className="lb-cap">
            <span><span className="t">{current.title}</span> <span className="mono">· {current.meta}</span></span>
            {current.link && <a className="ig-link" href={current.link} target="_blank" rel="noopener" aria-label="Open on Instagram" title="Open on Instagram"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="2.5" y="2.5" width="19" height="19" rx="5.5" fill="none" stroke="currentColor" strokeWidth="2"/><circle cx="12" cy="12" r="4.2" fill="none" stroke="currentColor" strokeWidth="2"/><circle cx="17.4" cy="6.6" r="1.3" fill="currentColor"/></svg></a>}
          </div>
        </div>
      )}
    </>
  );
}
