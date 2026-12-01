function mountJourney(root) {
  const one = (selector) => root.querySelector(selector);
  const media = one("#heroFilm"),
    toggle = one("#filmToggle");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const rail = one(".photo-rail"),
    track = one(".orbit-track");
  const tabs = [...root.querySelectorAll(".orbit-controls button")];
  const chapters = [...root.querySelectorAll(".orbit-copy article")];
  const arc = one(".arc-line");
  let visible = false,
    userPaused = false,
    inOrbit = false,
    frame = 0;

  function playback() {
    if (!visible || reduced.matches || userPaused || document.hidden) {
      media.pause();
      if (reduced.matches) media.classList.remove("started");
      return;
    }
    if (!media.hasAttribute("src"))
      media.src = "app/static/neurovox/voice-film.mp4";
    media.play().catch(() => {
      toggle.textContent = "Play film";
    });
  }
  function controls() {
    toggle.hidden =
      reduced.matches || !media.hasAttribute("src") || !!media.error;
    toggle.textContent = media.paused ? "Play film" : "Pause film";
  }
  toggle.onclick = () => {
    userPaused = !media.paused;
    playback();
  };
  media.onplaying = () => {
    media.classList.add("started");
    controls();
  };
  media.onpause = controls;
  media.onerror = () => {
    media.classList.remove("started");
    controls();
  };
  function preference() {
    playback();
    controls();
  }
  const mediaObserver = new IntersectionObserver(
    ([entry]) => {
      visible = entry.isIntersecting && entry.intersectionRatio >= 0.25;
      preference();
    },
    { threshold: [0, 0.25] },
  );
  mediaObserver.observe(media);
  reduced.addEventListener("change", preference);
  document.addEventListener("visibilitychange", playback);

  // Let the entrance move the photo strip until the visitor takes control.
  let railInView = false,
    manualRail = false;
  const takeControl = () => {
    manualRail = true;
  };
  rail.onpointerdown = rail.onkeydown = takeControl;
  rail.addEventListener(
    "wheel",
    (e) => {
      if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) takeControl();
    },
    { passive: true },
  );
  function moveRail(direction) {
    takeControl();
    rail.scrollBy({
      left: direction * (rail.firstElementChild.offsetWidth + 8),
      behavior: reduced.matches ? "instant" : "smooth",
    });
  }
  function railControls() {
    one("#railPrev").disabled = rail.scrollLeft <= 1;
    one("#railNext").disabled =
      rail.scrollLeft + rail.clientWidth >= rail.scrollWidth - 1;
  }
  one("#railPrev").onclick = () => moveRail(-1);
  one("#railNext").onclick = () => moveRail(1);
  rail.onscroll = railControls;
  const resize = new ResizeObserver(railControls);
  resize.observe(rail);

  function stage(index, progress) {
    tabs.forEach((button, i) => {
      button.setAttribute("aria-pressed", String(i === index));
      chapters[i].hidden = i !== index;
    });
    arc.style.transform = "rotate(" + (progress * 64 - 32) + "deg)";
  }
  function position() {
    frame = 0;
    if (railInView && !manualRail && !reduced.matches) {
      const progress = Math.max(
        0,
        Math.min(
          1,
          (innerHeight - rail.getBoundingClientRect().top) /
            (innerHeight + rail.offsetHeight),
        ),
      );
      rail.scrollLeft =
        progress *
        Math.min(rail.scrollWidth - rail.clientWidth, rail.clientWidth * 0.38);
    }
    if (!inOrbit || reduced.matches) return;
    const distance = track.offsetHeight - one(".orbit-stage").offsetHeight;
    const progress = Math.max(
      0,
      Math.min(1, -track.getBoundingClientRect().top / Math.max(1, distance)),
    );
    stage(Math.round(progress * (tabs.length - 1)), progress);
  }
  function scroll() {
    if (!document.hidden && (inOrbit || railInView) && !frame)
      frame = requestAnimationFrame(position);
  }
  const orbitObserver = new IntersectionObserver(([entry]) => {
    inOrbit = entry.isIntersecting;
    scroll();
  });
  orbitObserver.observe(track);
  const railObserver = new IntersectionObserver(([entry]) => {
    railInView = entry.isIntersecting;
    scroll();
  });
  railObserver.observe(rail);
  document.addEventListener("scroll", scroll, true);
  function scrollParent(el) {
    while (el) {
      if (
        /(auto|scroll)/.test(getComputedStyle(el).overflowY) &&
        el.scrollHeight > el.clientHeight
      )
        return el;
      el = el.parentElement || el.getRootNode().host;
    }
    return document.scrollingElement;
  }
  tabs.forEach(
    (button, i) =>
      (button.onclick = () => {
        const progress = i / (tabs.length - 1);
        stage(i, progress);
        if (!reduced.matches) {
          const distance =
            track.offsetHeight - one(".orbit-stage").offsetHeight;
          scrollParent(track).scrollBy({
            top: track.getBoundingClientRect().top + progress * distance,
            behavior: "instant",
          });
        }
      }),
  );
  stage(0, 0);
  const reveal = new IntersectionObserver((entries) => {
    for (const entry of entries)
      if (entry.isIntersecting) {
        if (!reduced.matches)
          entry.target.animate(
            [
              { opacity: 0.25, transform: "translateY(22px)" },
              { opacity: 1, transform: "none" },
            ],
            { duration: parseFloat(getComputedStyle(root).getPropertyValue("--dur-slow")), easing: getComputedStyle(root).getPropertyValue("--ease-out").trim() },
          );
        reveal.unobserve(entry.target);
      }
  });
  root
    .querySelectorAll(".editorial-title,.lab-reveal img")
    .forEach((el) => reveal.observe(el));
  return () => {
    media.pause();
    mediaObserver.disconnect();
    orbitObserver.disconnect();
    railObserver.disconnect();
    resize.disconnect();
    reveal.disconnect();
    reduced.removeEventListener("change", preference);
    document.removeEventListener("visibilitychange", playback);
    document.removeEventListener("scroll", scroll, true);
    cancelAnimationFrame(frame);
  };
}
