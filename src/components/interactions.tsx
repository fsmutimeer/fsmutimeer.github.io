"use client";
import { useEffect } from "react";
import { initSite } from "@/lib/site-effects";

export default function Interactions({ page }: { page: string }) {
  useEffect(() => {
    try {
      initSite(page);
    } catch (err) {
      // Decorative effects must never take down the page (error boundary).
      console.warn("site effects failed", err);
    }
  }, [page]);
  return null;
}
