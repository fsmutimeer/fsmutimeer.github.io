"use client";
import Image from "next/image";
import { useCallback, useEffect, useRef, useState } from "react";

type Slide = { img: string; w: number; h: number };
type Photo = { year: number; img: string; slides?: Slide[]; type?: string; video?: string; title: string; alt: string; meta: string; link: string; w: number; h: number };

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
  const [slide, setSlide] = useState(0);
  const [videoSrc, setVideoSrc] = useState<string | null>(null);
  const [slideSrc, setSlideSrc] = useState<{ for: string; src: string } | null>(null);
  const slideCache = useRef<Record<string, string>>({});
  const slideLoading = useRef<Set<string>>(new Set());
  const [filter, setFilter] = useState<"all" | "videos">("all");
  const touchStart = useRef<{ x: number; y: number; id: number } | null>(null);
  const swipeClickUntil = useRef(0);
  const all = years.flatMap((y) => byYear[y] ?? []);
  const videoCount = all.filter((p) => p.video).length;
  /* Videos are only 3 of 93, buried in 2021/2022 — the Videos filter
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
            .then((items: Photo[]) => setByYear((prev) => ({ ...prev, [y]: items })))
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

  /* Carousel posts carry every slide: arrows, keys and swipe step
     through the slides first, then move to the next post (landing on
     its last slide when going backwards). Grid keeps the cover. */
  const step = useCallback((dir: 1 | -1) => {
    if (lb === null || visible.length === 0) return;
    const cur = visible[lb];
    const count = cur.slides?.length ?? 0;
    if (dir === 1 && slide < count - 1) { setSlide(slide + 1); return; }
    if (dir === -1 && slide > 0) { setSlide(slide - 1); return; }
    const next = (lb + dir + visible.length) % visible.length;
    setLb(next);
    setSlide(dir === -1 ? Math.max((visible[next].slides?.length ?? 1) - 1, 0) : 0);
  }, [lb, slide, visible]);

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

  /* Slide images ship as per-slide base64 JSON (the GitHub connector
     cannot push binaries), fetched lazily when a carousel opens and
     cached; the next slide preloads so swipe feels instant. While a
     slide loads the cover shows instead of a broken image. */
  useEffect(() => {
    const cur = lb !== null ? visible[lb] : null;
    const sl = cur?.slides?.[Math.min(slide, cur.slides.length - 1)];
    if (!sl) { setSlideSrc(null); return; }
    const loadSlide = (img: string, show: boolean) => {
      if (!img.endsWith(".json")) { if (show) setSlideSrc({ for: img, src: img }); return; }
      const cached = slideCache.current[img];
      if (cached) { if (show) setSlideSrc({ for: img, src: cached }); return; }
      if (slideLoading.current.has(img)) return;
      slideLoading.current.add(img);
      fetch(img).then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); })
        .then((d) => { slideCache.current[img] = d.src; if (show) setSlideSrc({ for: img, src: d.src }); })
        .catch(() => {})
        .finally(() => slideLoading.current.delete(img));
    };
    loadSlide(sl.img, true);
    const nxt = cur?.slides?.[slide + 1];
    if (nxt) loadSlide(nxt.img, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lb, slide]);

  let fig = 0;
  const current = lb !== null ? visible[lb] : null;
  const curSlide = current?.slides?.[Math.min(slide, current.slides.length - 1)] ?? null;

  /* Phone swipe: left = next, right = previous. Only a clearly
     horizontal single-finger swipe counts, and touches that start on
     the video (its controls/seek bar), buttons or links are left
     alone, so playback and taps keep working. */
  const onLbTouchStart = (e: React.TouchEvent) => {
    const t = e.target as HTMLElement;
    if (e.touches.length !== 1 || t.closest("video,button,a,input,select,textarea")) {
      touchStart.current = null;
      return;
    }
    const touch = e.touches[0];
    touchStart.current = { x: touch.clientX, y: touch.clientY, id: touch.identifier };
  };
  const onLbTouchEnd = (e: React.TouchEvent) => {
    const start = touchStart.current;
    touchStart.current = null;
    if (!start || lb === null || visible.length < 2) return;
    const touch = Array.from(e.changedTouches).find((t) => t.identifier === start.id);
    if (!touch) return;
    const dx = touch.clientX - start.x;
    const dy = touch.clientY - start.y;
    if (Math.abs(dx) < 56 || Math.abs(dx) < Math.abs(dy) * 1.5) return;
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
                <div className="bar"><i style={{ width: `${Math.round((items.length / 42) * 100)}%` }} /></div>
              </div>
              <div className="photo-grid">
                {items.map((p, pi) => {
                  const idx = visible.indexOf(p);
                  const label = `P.${String(startFig + pi + 1).padStart(2, "0")}`;
                  return (
                    <figure key={idx} className="photo">
                      <button className="photo-btn" type="button" data-cursor={p.video ? "Play" : "Zoom"} data-fig={label}
                        aria-label={p.video ? `Play video: ${p.title}` : p.slides ? `View ${p.slides.length} photos: ${p.title}` : `View larger photo: ${p.title}`} onClick={() => { setLb(idx); setSlide(0); }}>
                        <Image src={p.img} alt={p.alt} width={p.w} height={p.h} loading="lazy"
                          sizes="(max-width: 640px) 50vw, (max-width: 980px) 50vw, 33vw" />
                        {p.video && <span className="play-badge" aria-hidden="true">▶ Video</span>}{p.slides && p.slides.length > 1 && <span className="slide-badge" aria-hidden="true">▦ {p.slides.length}</span>}<span className="cap-overlay">{p.title}</span>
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
        <div className="lightbox on" onTouchStart={onLbTouchStart} onTouchEnd={onLbTouchEnd} onTouchCancel={() => { touchStart.current = null; }} onClick={(e)=>{if(e.target===e.currentTarget && Date.now() > swipeClickUntil.current)setLb(null)}} role="dialog" aria-modal="true" aria-label="Photo viewer">
          <div className="lb-progress" style={{ width: `${((lb + 1) / visible.length) * 100}%` }} />
          <div className="lb-top">
            <span className="mono">P.{String(lb + 1).padStart(2, "0")} / {visible.length} · {current.year}{current.slides && current.slides.length > 1 ? ` · Slide ${Math.min(slide, current.slides.length - 1) + 1} / ${current.slides.length}` : ""}</span>
            <button className="lb-btn" type="button" aria-label="Close photo viewer" onClick={() => setLb(null)}>✕</button>
          </div>
          <div className="lb-stage">
            <button className="lb-btn lb-prev" type="button" aria-label="Previous photo or slide" onClick={() => step(-1)}>←</button>
            {current.video ? <video key={current.video} id="lbVideo" src={videoSrc ?? undefined} poster={current.img.startsWith("data:") ? undefined : current.img} controls autoPlay playsInline preload="metadata" aria-label={current.alt} /> : <Image key={curSlide?.img ?? current.img} className="lb-img" src={curSlide && slideSrc?.for === curSlide.img ? slideSrc.src : current.img} alt={curSlide && slide > 0 ? `${current.title} — slide ${slide + 1} of ${current.slides?.length}` : current.alt} width={curSlide?.w ?? current.w} height={curSlide?.h ?? current.h} priority />}
            <button className="lb-btn lb-next" type="button" aria-label="Next photo or slide" onClick={() => step(1)}>→</button>
          </div>
          {current.slides && current.slides.length > 1 && (
            <div className="lb-dots" role="tablist" aria-label="Carousel slides">
              {current.slides.map((sl, si) => (
                <button key={sl.img} type="button" role="tab" aria-selected={si === slide} aria-label={`Slide ${si + 1} of ${current.slides?.length}`}
                  className={si === slide ? "on" : ""} onClick={() => setSlide(si)} />
              ))}
            </div>
          )}
          <div className="lb-cap">
            <span><span className="t">{current.title}</span> <span className="mono">· {current.meta}</span></span>
            {current.link && <a className="ig-link" href={current.link} target="_blank" rel="noopener" aria-label="Open on Instagram" title="Open on Instagram"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="2.5" y="2.5" width="19" height="19" rx="5.5" fill="none" stroke="currentColor" strokeWidth="2"/><circle cx="12" cy="12" r="4.2" fill="none" stroke="currentColor" strokeWidth="2"/><circle cx="17.4" cy="6.6" r="1.3" fill="currentColor"/></svg></a>}
          </div>
        </div>
      )}
    </>
  );
}
