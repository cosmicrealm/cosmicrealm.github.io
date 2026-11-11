// Each lecture owns its outline, active chapter, and reading progress.
// Coordinate its existing toggle with the site's menu on small screens.
(() => {
  const outline = document.getElementById("lectureToc");
  const chapters = document.getElementById("tocToggle");
  const menu = document.querySelector("[data-nav-toggle]");
  const closeOutline = () => {
    outline.classList.remove("open");
    chapters.setAttribute("aria-expanded", "false");
  };

  document.addEventListener("click", (event) => {
    if (chapters.contains(event.target) && outline.classList.contains("open")) {
      if (menu.getAttribute("aria-expanded") === "true") menu.click();
      const selected = outline.querySelector("a.active") || outline.querySelector("a");
      selected?.focus({ preventScroll: true });
    } else if (menu.contains(event.target)) {
      if (menu.getAttribute("aria-expanded") === "true") closeOutline();
    } else if (outline.contains(event.target)) {
      const link = event.target.closest('a[href^="#"]');
      if (!link || !chapters.getClientRects().length) return;
      closeOutline();
      const section = document.getElementById(decodeURIComponent(link.hash.slice(1)));
      if (section) {
        if (!section.hasAttribute("tabindex")) section.setAttribute("tabindex", "-1");
        section.focus({ preventScroll: true });
      }
    } else if (!chapters.contains(event.target) && outline.classList.contains("open")) {
      closeOutline();
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && outline.classList.contains("open")) {
      closeOutline();
      chapters.focus();
    }
  });
  window.matchMedia("(min-width: 72rem)").addEventListener("change", closeOutline);
})();
