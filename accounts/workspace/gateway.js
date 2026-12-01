export default function mount(c) {
  const root = c.parentElement.querySelector(".gateway");
  root.closest(".nv").querySelector(".skip").onclick = () => root.closest("main").focus();
  const google = root.querySelector(".google"),
    demo = root.querySelector(".demo");
  const message = root.querySelector(".message"),
    label = google.querySelector("span");
  let redirectTimer;
  function failed() {
    clearTimeout(redirectTimer);
    google.disabled = false;
    google.removeAttribute("aria-busy");
    label.textContent = "Sign in with Google";
    message.textContent =
      "Google sign-in isn't available right now. You can continue in demo mode.";
    demo.classList.add("fallback");
  }
  if (c.data.failures) failed();
  google.onclick = function handleGoogleSignIn() {
    if (!c.data.ready) {
      failed();
      return;
    }
    google.disabled = true;
    google.setAttribute("aria-busy", "true");
    label.textContent = "Connecting...";
    message.textContent = "";
    redirectTimer = setTimeout(failed, 15000);
    c.setTriggerValue("login", true);
  };
  demo.onclick = () => c.setTriggerValue("demo", true);

  const coil = root.querySelector(".coil"),
    tilt = root.querySelector(".tilt");
  // Sample a folded circular ribbon once. Animation moves the complete SVG layer.
  if (!coil.childElementCount) {
    for (let line = 0; line < 50; line++) {
      const u = line / 49,
        points = [];
      for (let i = 0; i <= 200; i++) {
        const a = (i * Math.PI) / 100,
          fold = Math.sin(3 * a + 0.7);
        const r =
          115 + 17 * Math.sin(2 * a - 0.6) + (u - 0.5) * (64 + 17 * fold);
        const x = r * Math.cos(a),
          y =
            0.68 * r * Math.sin(a) +
            (u - 0.5) * 46 * Math.cos(3 * a) +
            18 * fold;
        points.push(
          (x * 0.97 - y * 0.24).toFixed(1) +
            "," +
            (x * 0.24 + y * 0.97).toFixed(1),
        );
      }
      const path = document.createElementNS(
        "http://www.w3.org/2000/svg",
        "polygon",
      );
      path.setAttribute("points", points.join(" "));
      path.setAttribute("stroke-width", line % 5 === 0 ? "1.15" : ".72");
      coil.append(path);
    }
  }
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let frame = 0,
    last = 0,
    dx = 0,
    dy = 0,
    hover = 0,
    x = 0,
    y = 0,
    boost = 0;
  function draw(t) {
    frame = requestAnimationFrame(draw);
    if (t - last < 40) return;
    last = t;
    x += (dx - x) * 0.12;
    y += (dy - y) * 0.12;
    boost += (hover - boost) * 0.12;
    tilt.style.transform =
      "translate(" +
      x.toFixed(2) +
      "px," +
      y.toFixed(2) +
      "px) scale(" +
      (1 + 0.019 * Math.sin(t / 1600) + 0.045 * boost).toFixed(4) +
      ")";
  }
  function motion() {
    cancelAnimationFrame(frame);
    root.classList.toggle("paused", document.hidden);
    if (!document.hidden && !reduced.matches)
      frame = requestAnimationFrame(draw);
    else tilt.style.transform = "";
  }
  root.onpointermove = (e) => {
    const b = root.getBoundingClientRect();
    dx = 9 * ((e.clientX - b.left) / b.width - 0.5);
    dy = 9 * ((e.clientY - b.top) / b.height - 0.5);
  };
  root.onpointerleave = () => {
    dx = dy = 0;
  };
  google.onpointerenter = google.onfocus = () => {
    hover = 1;
  };
  google.onpointerleave = google.onblur = () => {
    hover = 0;
  };
  document.addEventListener("visibilitychange", motion);
  reduced.addEventListener("change", motion);
  motion();
  return () => {
    clearTimeout(redirectTimer);
    cancelAnimationFrame(frame);
    document.removeEventListener("visibilitychange", motion);
    reduced.removeEventListener("change", motion);
  };
}
