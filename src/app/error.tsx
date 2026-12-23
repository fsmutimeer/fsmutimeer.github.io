"use client";
import { useEffect } from "react";

/* Intermittent "This page couldn't load" after deploys: a cached HTML/RSC
   payload references chunk files from the previous build, which GitHub
   Pages no longer serves (ChunkLoadError / failed dynamic import).
   Recover by reloading once to fetch the fresh build; guard against loops. */
export default function ErrorPage({ error, reset }: { error: Error & { digest?: string }; reset: () => void }) {
  useEffect(() => {
    const msg = `${error?.name ?? ""} ${error?.message ?? ""}`;
    const stale = /ChunkLoadError|Loading chunk|dynamically imported|Failed to fetch|Load failed|NotFoundError|removeChild|insertBefore/i.test(msg);
    if (!stale) return;
    try {
      const last = Number(sessionStorage.getItem("fs-chunk-reload") || 0);
      if (Date.now() - last > 30000) {
        sessionStorage.setItem("fs-chunk-reload", String(Date.now()));
        window.location.reload();
      }
    } catch { /* storage unavailable: fall through to manual reset */ }
  }, [error]);
  return (
    <section style={{ padding: "18vh 6vw", fontFamily: "var(--sans, sans-serif)" }}>
      <p className="mono">Something interrupted this page.</p>
      <h1 style={{ fontSize: "clamp(32px,6vw,64px)", margin: "12px 0 24px" }}>This page couldn’t load</h1>
      <button type="button" onClick={() => window.location.reload()}
        style={{ background: "var(--accent-fill,#ffd60a)", color: "#121211", border: 0, padding: "14px 22px", cursor: "pointer", fontWeight: 600 }}>
        Reload
      </button>{" "}
      <button type="button" onClick={reset}
        style={{ background: "transparent", color: "inherit", border: "1px solid currentColor", padding: "13px 22px", cursor: "pointer" }}>
        Try again
      </button>
    </section>
  );
}
