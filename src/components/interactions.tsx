"use client";
import { useEffect } from "react";
import { initSite } from "@/lib/site-effects";

export default function Interactions({ page }: { page: string }) {
  useEffect(() => {
    initSite(page);
  }, [page]);
  return null;
}
