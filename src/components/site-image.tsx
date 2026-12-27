"use client";
import Image from "next/image";
import { useEffect, useRef, useState } from "react";

/* Personal images: real files in /public/images when present (see
   scripts/extract-images.mjs); falls back to the data-URI map in
   /personal.json so the site works before binaries are committed. */
let personalPromise: Promise<Record<string, string>> | null = null;
function loadPersonal() {
  if (!personalPromise)
    personalPromise = fetch("/personal.json").then((r) => r.json()).catch(() => ({}));
  return personalPromise;
}

export default function SiteImage({
  asset, alt, id, className, width = 1200, height = 900, priority = false,
}: {
  asset: string; alt: string; id?: string; className?: string;
  width?: number; height?: number; priority?: boolean;
}) {
  const [src, setSrc] = useState(`/images/${asset}`);
  const ref = useRef<HTMLImageElement>(null);
  const fallback = () => {
    if (src.startsWith("data:")) return;
    loadPersonal().then((map) => { if (map[asset]) setSrc(map[asset]); });
  };
  /* The SSR <img> can 404 before hydration attaches onError (priority
     hero images especially), leaving broken alt text. On mount, an
     already-complete image with naturalWidth 0 has failed — fall back. */
  useEffect(() => {
    const img = ref.current;
    if (img && img.complete && img.naturalWidth === 0) fallback();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  return (
    <Image
      ref={ref}
      id={id}
      className={className}
      data-asset={asset}
      src={src}
      alt={alt}
      width={width}
      height={height}
      priority={priority}
      loading={priority ? undefined : "lazy"}
      onError={fallback}
    />
  );
}
