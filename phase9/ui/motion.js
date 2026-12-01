// The accessible value is final immediately. Only its decorative copy counts up.
function revealMeasurement(node, measured, formatValue, duration) {
  if (
    !Number.isFinite(measured) ||
    document.hidden ||
    matchMedia("(prefers-reduced-motion: reduce)").matches
  )
    return;
  const final = node.textContent;
  const accessible = document.createElement("span");
  accessible.className = "sr-only";
  accessible.textContent = final;
  const visual = document.createElement("span");
  visual.setAttribute("aria-hidden", "true");
  node.replaceChildren(accessible, visual);
  const start = performance.now();
  let frame;
  function finish() {
    cancelAnimationFrame(frame);
    node.textContent = final;
    document.removeEventListener("visibilitychange", finish);
  }
  function update(now) {
    const progress = Math.min(1, (now - start) / duration);
    if (progress >= 1 || !node.isConnected || document.hidden) return finish();
    visual.textContent = formatValue(
      measured * (1 - Math.pow(1 - progress, 3)),
    );
    frame = requestAnimationFrame(update);
  }
  document.addEventListener("visibilitychange", finish);
  visual.textContent = final;
  frame = requestAnimationFrame(update);
}
