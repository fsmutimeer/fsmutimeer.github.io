"use client";
import { useEffect } from "react";

export default function AboutEffects() {
  useEffect(() => {
    const root = document.getElementById("about-h");
    if (!root) return;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    root.dataset.js = "1";
    const chapters = Array.from(root.querySelectorAll<HTMLElement>("[data-chapter]"));
    const segs = Array.from(root.querySelectorAll<HTMLElement>("[data-seg]"));
    const readout = root.querySelector<HTMLElement>("[data-readout]");
    const fill = root.querySelector<HTMLElement>("[data-progress-fill]");
    const tlFill = root.querySelector<HTMLElement>("[data-tl-fill]");
    const nodes = Array.from(root.querySelectorAll<HTMLElement>("[data-node]"));
    const photos = Array.from(root.querySelectorAll<HTMLElement>("[data-parallax] img")).map((img) => ({ img, frame: img.closest<HTMLElement>("[data-parallax]")!, cur: 0, target: 0, scale: img.closest("header") ? 1.15 : 1.22 }));
    let raf = 0, praF = 0;
    const paintParallax = () => {
      let moving = false;
      photos.forEach((ph) => {
        ph.cur += (ph.target - ph.cur) * 0.085;
        if (Math.abs(ph.target - ph.cur) > 0.05) moving = true; else ph.cur = ph.target;
        ph.img.style.transform = `scale(${ph.scale}) translate3d(0, ${ph.cur.toFixed(1)}px, 0)`;
      });
      praF = moving ? requestAnimationFrame(paintParallax) : 0;
    };
    const onScroll = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        const mark = window.innerHeight * 0.42;
        let idx = 0, frac = 0;
        chapters.forEach((c, i) => {
          const r = c.getBoundingClientRect();
          if (r.top <= mark) { idx = i; frac = Math.min(1, Math.max(0, (mark - r.top) / Math.max(1, r.height))); }
        });
        const total = chapters.length ? (idx + frac) / chapters.length : 0;
        if (fill) fill.style.transform = `scaleX(${total})`;
        if (tlFill) tlFill.style.transform = `scaleX(${total})`;
        segs.forEach((s, i) => { s.dataset.state = i < idx ? "done" : i === idx ? "current" : ""; });
        nodes.forEach((n) => { n.dataset.state = Number(n.dataset.node) === idx ? "current" : Number(n.dataset.node) < idx ? "done" : ""; });
        if (readout && chapters[idx]) readout.textContent = `0${idx + 1} / 06 — ${chapters[idx].dataset.chapter}`;
        if (reduced) photos.forEach((ph) => { ph.img.style.transform = "none"; });
        else {
          photos.forEach((ph) => {
            const r = ph.frame.getBoundingClientRect();
            if (r.bottom < -80 || r.top > window.innerHeight + 80) return;
            const p = Math.max(-1, Math.min(1, (r.top + r.height / 2 - window.innerHeight / 2) / (window.innerHeight / 2 + r.height / 2)));
            const amp = Math.min(ph.scale > 1.2 ? 48 : 36, r.height * 0.11);
            ph.target = -p * amp;
          });
          if (!praF) praF = requestAnimationFrame(paintParallax);
        }
      });
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    let io: IntersectionObserver | null = null;
    const revealEls = Array.from(root.querySelectorAll<HTMLElement>("[data-reveal]"));
    if (reduced || !("IntersectionObserver" in window)) {
      revealEls.forEach((el) => { el.dataset.in = "1"; });
    } else {
      io = new IntersectionObserver((es) => es.forEach((e) => {
        if (e.isIntersecting) { (e.target as HTMLElement).dataset.in = "1"; io?.unobserve(e.target); }
      }), { threshold: 0.12 });
      revealEls.forEach((el) => io!.observe(el));
    }
    const safety = window.setTimeout(() => revealEls.forEach((el) => { el.dataset.in = "1"; }), 4000);
    return () => { window.removeEventListener("scroll", onScroll); window.removeEventListener("resize", onScroll); cancelAnimationFrame(raf); cancelAnimationFrame(praF); io?.disconnect(); window.clearTimeout(safety); };
  }, []);
  return null;
}
