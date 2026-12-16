"use strict";

document.addEventListener("DOMContentLoaded", () => {

  // ── Navbar: add 'scrolled' class on scroll ──────────────────────────────────
  const nav = document.getElementById("mainNav");
  if (nav) {
    const onScroll = () => nav.classList.toggle("scrolled", window.scrollY > 20);
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  // ── Animate confidence/mini bars (start at 0, animate to target) ────────────
  setTimeout(() => {
    document.querySelectorAll(".conf-bar-fill, .mini-bar-fill").forEach(bar => {
      const w = bar.style.width;
      bar.style.width = "0%";
      requestAnimationFrame(() => requestAnimationFrame(() => { bar.style.width = w; }));
    });
  }, 150);

  // ── Fade-in observer ────────────────────────────────────────────────────────
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach(e => {
        if (e.isIntersecting) {
          e.target.style.opacity = "1";
          e.target.style.transform = "translateY(0)";
          io.unobserve(e.target);
        }
      });
    }, { threshold: 0.12 });

    // Elements with .fade-in that aren't in the first viewport
    document.querySelectorAll(".fade-in").forEach(el => {
      // Let CSS handle the first paint; observer handles scroll-triggered ones
      io.observe(el);
    });
  }

  // ── Auto-dismiss flash alerts after 6s ─────────────────────────────────────
  setTimeout(() => {
    document.querySelectorAll(".alert.fade.show").forEach(el => {
      bootstrap.Alert.getOrCreateInstance(el)?.close();
    });
  }, 6000);

  // ── File input display update ───────────────────────────────────────────────
  const fileInput = document.getElementById("fileInput");
  const display   = document.getElementById("fileNameDisplay");
  if (fileInput && display) {
    fileInput.addEventListener("change", () => {
      display.textContent = fileInput.files[0]?.name || "No file selected";
    });
  }

  // ── Table row hover: add subtle left accent on fraud rows ──────────────────
  document.querySelectorAll(".row-fraud").forEach(row => {
    row.style.boxShadow = "inset 3px 0 0 rgba(220,53,69,0.6)";
  });

  // ── Smooth scroll for anchor links ──────────────────────────────────────────
  document.querySelectorAll('a[href^="#"]').forEach(a => {
    a.addEventListener("click", e => {
      const target = document.querySelector(a.getAttribute("href"));
      if (target) { e.preventDefault(); target.scrollIntoView({ behavior: "smooth" }); }
    });
  });

});
