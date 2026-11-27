"use client";

import React, { useEffect } from "react";

export default function ScrollRevealWatcher() {
  useEffect(() => {
    const els = Array.from(document.querySelectorAll(".reveal-item"));
    if (!els.length) return;
    const revealAllVisible = () => {
      const limit = window.innerHeight + 400;
      for (const el of els) {
        if (!el.classList.contains("is-visible") && el.getBoundingClientRect().top < limit) {
          el.classList.add("is-visible");
        }
      }
    };
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      els.forEach((el) => el.classList.add("is-visible"));
      return;
    }
    revealAllVisible();
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (e.isIntersecting) {
            e.target.classList.add("is-visible");
            io.unobserve(e.target);
          }
        }
      },
      { threshold: 0.01, rootMargin: "200px 0px 200px 0px" }
    );
    els.forEach((el) => io.observe(el));
    window.addEventListener("scroll", revealAllVisible, { passive: true });
    return () => {
      io.disconnect();
      window.removeEventListener("scroll", revealAllVisible);
    };
  }, []);

  return null;
}
