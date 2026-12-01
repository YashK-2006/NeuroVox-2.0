// Attach controls to the actual media element; playhead events remain available to the plot.
function attachPlayer(audio, label) {
  const bar = document.createElement("div");
  bar.className = "player";
  const button = document.createElement("button");
  button.dataset.variant = "secondary";
  button.type = "button";
  const time = document.createElement("span");
  function slider(name, max, step) {
    const input = document.createElement("input");
    input.type = "range";
    input.min = "0";
    input.max = max;
    input.step = step;
    input.setAttribute("aria-label", label + " " + name);
    return input;
  }
  const seek = slider("position", "1", ".001");
  const volume = slider("volume", "1", ".05");
  volume.className = "volume";
  volume.value = String(audio.volume);
  volume.oninput = () => {
    audio.volume = Number(volume.value);
  };
  seek.oninput = () => {
    if (Number.isFinite(audio.duration))
      audio.currentTime = Number(seek.value) * audio.duration;
  };
  const stamp = (seconds) =>
    Math.floor(seconds / 60) +
    ":" +
    String(Math.floor(seconds % 60)).padStart(2, "0");
  function sync() {
    const ready = Number.isFinite(audio.duration) && audio.duration > 0;
    button.disabled = seek.disabled = !ready;
    button.textContent = audio.paused ? "Play" : "Pause";
    button.setAttribute("aria-label", button.textContent + " " + label);
    seek.value = ready ? String(audio.currentTime / audio.duration) : "0";
    time.textContent = ready
      ? stamp(audio.currentTime) + " / " + stamp(audio.duration)
      : "—";
  }
  button.onclick = async () => {
    if (!audio.paused) return audio.pause();
    try {
      await audio.play();
    } catch {
      time.textContent = "Playback unavailable";
    }
  };
  for (const event of [
    "loadedmetadata",
    "emptied",
    "timeupdate",
    "play",
    "pause",
    "ended",
  ])
    audio.addEventListener(event, sync);
  bar.append(button, seek, time, volume);
  audio.after(bar);
  sync();
}
