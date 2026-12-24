"use client";
import { useEffect } from "react";
import { initSite } from "@/lib/site-effects";

export default function Interactions({ page }: { page: string }) {
  useEffect(() => {
    if ("scrollRestoration" in history) history.scrollRestoration = "auto";
    try {
      initSite(page);
    } catch (err) {
      console.warn("site effects failed", err);
    }
    const onPop = () => {
      document.querySelectorAll(".view-home .name .ch,.view-home .name .chip").forEach((el) => {
        const h = el as HTMLElement;
        h.style.animation = "none";
        void h.offsetWidth;
        h.style.animation = "";
      });
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [page]);
  return null;
}
