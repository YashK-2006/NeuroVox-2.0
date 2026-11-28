const icons = {
  mic: '<rect x="9" y="2" width="6" height="13" rx="3"/><path d="M5 10v2a7 7 0 0014 0v-2M12 19v3m-4 0h8"/>',
  wave: '<path d="M2 12h3l2-7 3 14 3-17 3 18 2-10 2 2h2"/>',
  book: '<path d="M3 4c3-1 6 0 9 2 3-2 6-3 9-2v15c-3-1-6 0-9 2-3-2-6-3-9-2zM12 6v15"/>',
  upload:
    '<path d="M12 15V3m-4 4 4-4 4 4M4 15v4c0 1 1 2 2 2h12c1 0 2-1 2-2v-4"/>',
  scan: '<path d="M3 8V5c0-1 1-2 2-2h3m8 0h3c1 0 2 1 2 2v3m0 8v3c0 1-1 2-2 2h-3m-8 0H5c-1 0-2-1-2-2v-3M5 12h3l2-4 3 8 2-4h4"/>',
  sliders:
    '<path d="M3 6h6m4 0h8M3 12h11m4 0h3M3 18h3m4 0h11"/><circle cx="11" cy="6" r="2"/><circle cx="16" cy="12" r="2"/><circle cx="8" cy="18" r="2"/>',
  shield: '<path d="m12 2 8 3v6c0 5-4 8-8 11-4-3-8-6-8-11V5zM12 8v5m0 3h.01"/>',
  play: '<path d="m8 4 12 8-12 8z"/>',
  pause: '<path d="M8 5v14m8-14v14"/>',
  lock: '<rect x="5" y="10" width="14" height="11" rx="3"/><path d="M8 10V7a4 4 0 018 0v3"/>',
  down: '<path d="M12 4v15m-6-6 6 6 6-6"/>',
  download: '<path d="M12 3v12m-4-4 4 4 4-4M4 17v3h16v-3"/>',
};
const svg = (key) =>
  '<svg viewBox="0 0 24 24" aria-hidden="true">' + icons[key] + "</svg>";
function element(tag, text) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  return e;
}
function clock(s) {
  s = Math.max(0, Math.floor(s || 0));
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}
function format(n) {
  return n == null
    ? "Unavailable"
    : n.toLocaleString("en-US", {
        maximumFractionDigits: 3,
        minimumFractionDigits: 2,
      });
}
function paintSize(canvas) {
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    dpr = Math.min(devicePixelRatio || 1, 2);
  if (!w || !h) return null;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const c = canvas.getContext("2d");
  c.scale(dpr, dpr);
  return { c, w, h };
}
function ribbon(canvas) {
  const s = paintSize(canvas);
  if (!s) return;
  const { c, w, h } = s;
  // A decorative interference ribbon. The measured waveform has its own canvas and axes.
  const glow = c.createRadialGradient(
    0.59 * w,
    0.56 * h,
    0,
    0.59 * w,
    0.56 * h,
    w * 0.42,
  );
  glow.addColorStop(0, "rgba(66,86,190,.15)");
  glow.addColorStop(1, "rgba(43,93,160,0)");
  c.fillStyle = glow;
  c.fillRect(0, 0, w, h);
  for (let j = 0; j < 66; j++) {
    const v = j / 65;
    const grad = c.createLinearGradient(0, 0, w, 0);
    grad.addColorStop(0, "rgba(114,136,251,0)");
    grad.addColorStop(0.23, "rgba(119,141,255,.58)");
    grad.addColorStop(0.54, "rgba(158,164,255,.80)");
    grad.addColorStop(0.76, "rgba(100,220,247,.78)");
    grad.addColorStop(1, "rgba(98,213,253,0)");
    c.strokeStyle = grad;
    c.lineWidth = 0.78;
    c.beginPath();
    for (let i = 0; i <= 240; i++) {
      const t = i / 240,
        env = Math.pow(Math.sin(Math.PI * t), 0.85);
      const wave =
        Math.sin(2 * Math.PI * (1.42 * t + 0.38 * v) + 0.7) *
        (0.54 + 0.22 * Math.sin(Math.PI * t));
      const y =
        h *
        (0.49 +
          env *
            (wave * 0.44 +
              (v - 0.5) * 0.26 +
              Math.sin(t * 16 + v * 4) * 0.055));
      if (i) c.lineTo(t * w, y);
      else c.moveTo(0, y);
    }
    c.stroke();
  }
}
// All three traces use seconds from the start of the full recording.
function drawRecordingTraces($, sample, offset, span) {
  const {rate, trace} = sample;
  const start = trace.first / rate, end = trace.last / rate;
  function panel(id, from, to, caption, ylabel, limits) {
    const {c, w, h} = paintSize($(id));
    const left = 45, right = w - 10, top = 10, bottom = h - 38;
    const x = (seconds) => left + (seconds - from) / (to - from) * (right - left);
    const y = (value) => bottom - (value - limits[0]) / (limits[1] - limits[0]) * (bottom - top);
    c.font = "11px -apple-system,Arial";
    c.strokeStyle = "#577087";
    c.strokeRect(left, top, right - left, bottom - top);
    c.fillStyle = "#c6d5e5";
    c.textAlign = "center";
    c.fillText(caption, (left + right) / 2, h - 4);
    const decimals = to - from <= 0.1 ? 3 : 2;
    for (let i = 0; i <= 4; i++) {
      const time = from + i * (to - from) / 4;
      c.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
      c.fillText(time.toFixed(decimals), x(time), bottom + 14);
    }
    c.save();
    c.translate(10, (top + bottom) / 2);
    c.rotate(-Math.PI / 2);
    c.textAlign = "center";
    c.fillText(ylabel, 0, 0);
    c.restore();
    c.textAlign = "right";
    if (id !== "pulseTrace") {
      for (const value of limits)
        c.fillText(String(+value.toPrecision(3)), left - 4, y(value) + 3);
    }
    c.save();
    c.beginPath();
    c.rect(left, top, right - left, bottom - top);
    c.clip();
    return {c, x, y, top, bottom};
  }
  const visiblePitch = trace.pitch_hz.filter(hz => hz > 0);
  const low = visiblePitch.length ? Math.max(0, Math.floor(Math.min(...visiblePitch) - 5)) : 0;
  const high = visiblePitch.length ? Math.ceil(Math.max(...visiblePitch) + 5) : 1;
  const pitch = panel("pitchTrace", offset, offset + span, "Time in full recording (s)", "Pitch (Hz)", [low, high]);
  pitch.c.fillStyle = "#ffbd5b38";
  pitch.c.fillRect(pitch.x(start), pitch.top, pitch.x(end) - pitch.x(start), pitch.bottom - pitch.top);
  pitch.c.fillStyle = "#90dfec";
  trace.pitch_hz.forEach((hz, i) => {
    if (hz > 0) pitch.c.fillRect(pitch.x(trace.pitch_start + i * trace.pitch_step) - 1, pitch.y(hz) - 1, 2.4, 2.4);
  });
  pitch.c.restore();

  function marks(plot, times, color) {
    plot.c.strokeStyle = color;
    plot.c.beginPath();
    for (const t of times) {
      plot.c.moveTo(plot.x(t), plot.top);
      plot.c.lineTo(plot.x(t), plot.bottom);
    }
    plot.c.stroke();
  }
  const windowLabel = trace.candidate ? "Candidate segment" : "Selected segment";
  const pulses = panel("pulseTrace", start, end, windowLabel + " · recording time (s)", "Pulse marks", [0, 1]);
  marks(pulses, trace.pulse_times, "#93d7e5");
  if (!trace.pulse_times.length) {
    pulses.c.textAlign = "center";
    pulses.c.fillText("No pulses detected", pulses.x((start + end) / 2), (pulses.top + pulses.bottom) / 2);
  }
  pulses.c.restore();

  const samples = trace.detail_samples;
  const from = trace.detail_first / rate, to = (trace.detail_first + samples.length - 1) / rate;
  const peak = Math.max(0.00001, Math.abs(Math.min(...samples)), Math.abs(Math.max(...samples)));
  const detail = panel("detailTrace", from, to, "Central 70 ms · orange pulse marks · time (s)", "Amplitude", [-peak, peak]);
  marks(detail, trace.pulse_times.filter(t => t >= from && t <= to), "#ffac58");
  detail.c.strokeStyle = "#9be5f2";
  detail.c.beginPath();
  samples.forEach((v, i) => {
    const x = detail.x((trace.detail_first + i) / rate);
    if (i === 0) detail.c.moveTo(x, detail.y(v));
    else detail.c.lineTo(x, detail.y(v));
  });
  detail.c.stroke();
  detail.c.restore();
}
function wavBlob(chunks, rate) {
  const n = chunks.reduce((a, b) => a + b.length, 0),
    buf = new ArrayBuffer(44 + 2 * n),
    d = new DataView(buf);
  const str = (i, t) =>
    [...t].forEach((c, k) => d.setUint8(i + k, c.charCodeAt(0)));
  str(0, "RIFF");
  d.setUint32(4, 36 + n * 2, true);
  str(8, "WAVE");
  str(12, "fmt ");
  d.setUint32(16, 16, true);
  d.setUint16(20, 1, true);
  d.setUint16(22, 1, true);
  d.setUint32(24, rate, true);
  d.setUint32(28, rate * 2, true);
  d.setUint16(32, 2, true);
  d.setUint16(34, 16, true);
  str(36, "data");
  d.setUint32(40, n * 2, true);
  let k = 44;
  for (const chunk of chunks)
    for (const v of chunk) {
      const x = Math.max(-1, Math.min(1, v));
      d.setInt16(k, Math.round(x * (x < 0 ? 32768 : 32767)), true);
      k += 2;
    }
  return new Blob([buf], { type: "audio/wav" });
}
function asBase64(blob) {
  return new Promise((ok, fail) => {
    const r = new FileReader();
    r.onload = () => ok(r.result.split(",")[1]);
    r.onerror = fail;
    r.readAsDataURL(blob);
  });
}
function makeWorkspace(root, emit) {
  const $ = (id) => root.querySelector("#" + id),
    audio = $("audio"),
    segmentAudio = $("segmentAudio"),
    plot = $("plot");
  root
    .querySelectorAll("[data-icon]")
    .forEach((e) => (e.innerHTML = svg(e.dataset.icon)));
  let token = "",
    state = "waiting",
    sample = null,
    result = null,
    url = "",
    segmentUrl = "",
    traceLayout = "",
    pcm = null,
    zoom = 1,
    offset = 0,
    hoverX = null,
    recording = null,
    pending = false,
    view = "story",
    alive = true;
  const keyNames = ["Jitter", "Shimmer", "HNR", "NHR"],
    units = ["%", "%", "dB", "ratio"],
    meanings = [
      "Variation in cycle length",
      "Variation in cycle amplitude",
      "Harmonics relative to noise",
      "Noise relative to harmonics",
    ];
  function status(next, message = "") {
    state = next;
    screeningResult();
    const names = {
      waiting: "Waiting",
      loading: "Checking /a/…",
      requesting: "Microphone access",
      recording: "Recording",
      ready: "Ready",
      analyzing: "Analyzing",
      complete: "Complete",
      retake: "Retake",
    };
    $("status").textContent = names[next];
    $("status").dataset.state = next;
    if ($("screenClass") && next === "complete") {
      $("feedback").textContent = result?.screening?.status === "scored"
        ? $("screenClass").textContent + ". This voice model cannot diagnose or rule out Parkinson’s."
        : "No screening result. " + ($("screenScore").textContent || "Record another sustained “ah”.");
    } else {
      $("feedback").textContent = ($("screenClass") && next === "retake" ? "No screening result. " : "") + message;
    }
    $("feedback").dataset.issue = String(next === "retake");
    $("privacyNote").hidden = next !== "waiting";
    $("inputLevel").hidden = next !== "recording";
    $("analyze").hidden = !["ready", "analyzing"].includes(next);
    $("viewResults").hidden = next !== "complete";
    $("clear").hidden = next === "waiting";
    $("clear").textContent =
      next === "recording"
        ? "Discard recording"
        : next === "requesting"
          ? "Cancel"
          : "Clear sample";
    const busy = ["requesting", "loading", "analyzing"].includes(next);
    $("analyze").disabled = next !== "ready";
    $("analyze").querySelector("span").textContent =
      next === "analyzing" ? "Analyzing…" : "Analyze sample";
    $("upload").disabled = next === "recording";
    $("record").disabled = next === "requesting";
    $("clear").disabled = next === "waiting";
    $("record").dataset.active = next === "recording";
    $("recLabel").textContent =
      next === "recording"
        ? "Stop recording"
        : next === "requesting"
          ? "Requesting access…"
          : next === "retake"
            ? "Record again"
            : sample
              ? "Record new sample"
              : "Start recording";
    $("record").setAttribute("aria-label", $("recLabel").textContent);
    $("status").setAttribute("aria-busy", String(busy));
    $("plotempty").hidden = !!sample;
    $("plotempty").innerHTML =
      svg("wave") +
      (next === "recording" ? "Recording audio" : "Waiting for audio");
  }
  function updatePlayhead() {
    const head = $("playhead");
    const fraction = sample
      ? ((audio.currentTime - offset) * zoom) / sample.duration
      : -1;
    head.hidden =
      !sample || audio.currentTime <= 0 || fraction < 0 || fraction > 1;
    if (!head.hidden)
      head.style.left = 45 + fraction * (plot.clientWidth - 55) + "px";
  }
  function playbackUI() {
    const t = audio.currentTime || 0;
    $("playtime").textContent = clock(t);
    $("seek").value = t;
    $("seek").setAttribute("aria-valuetext", t.toFixed(1) + " seconds");
    updatePlayhead();
    $("play").innerHTML = svg(audio.paused ? "play" : "pause");
    $("play").setAttribute(
      "aria-label",
      audio.paused ? "Play sample" : "Pause sample",
    );
  }
  function forgetSample() {
    audio.pause();
    segmentAudio.pause();
    segmentAudio.removeAttribute("src");
    segmentAudio.load();
    if (segmentUrl) URL.revokeObjectURL(segmentUrl);
    segmentUrl = "";
    traceLayout = "";
    plot.closest(".wavepanel").classList.remove("has-trace");
    $("recordingTraces").hidden = $("segmentPlayer").hidden = $("fullLabel").hidden = true;
    audio.removeAttribute("src");
    audio.load();
    if (url) URL.revokeObjectURL(url);
    url = "";
    sample = null;
    pcm = null;
    result = null;
    zoom = 1;
    offset = 0;
    hoverX = null;
    $("hover").hidden = true;
    $("play").disabled = $("seek").disabled = true;
    $("length").textContent = "0:00";
    $("timer").textContent = "Microphone";
    $("wavnote").textContent = "Listen back before analyzing.";
    $("plotempty").hidden = false;
    $("full").open = false;
    playbackUI();
    measurements();
    chart();
  }
  function fresh() {
    token = crypto.randomUUID();
    pending = false;
    forgetSample();
    return token;
  }
  function clear() {
    disposeMic();
    fresh();
    status("waiting");
    emit({ op: "clear", token });
  }
  async function load(blob, name) {
    disposeMic();
    const id = fresh();
    status("loading");
    if (blob.size > 12 * 1024 * 1024) {
      emit({ op: "clear", token });
      status("retake", "Choose a WAV file under 12 MiB.");
      return;
    }
    try {
      const wav = await asBase64(blob);
      if (id === token) {
        pending = true;
        emit({ op: "load", token, wav, name });
      }
    } catch {
      if (id === token) {
        emit({ op: "clear", token });
        status(
          "retake",
          "The file could not be read. Choose a local WAV file.",
        );
      }
    }
  }
  function setAudio(v) {
    const raw = Uint8Array.from(atob(v.playback), (c) => c.charCodeAt(0));
    url = URL.createObjectURL(new Blob([raw], { type: "audio/wav" }));
    audio.src = url;
    // The server serializes the mono preview as little-endian PCM16 WAV.
    const dv = new DataView(raw.buffer);
    let off = 12,
      len = 0;
    while (off + 8 <= raw.length) {
      len = dv.getUint32(off + 4, true);
      if (dv.getUint32(off) === 0x64617461) {
        off += 8;
        break;
      }
      off += 8 + len + (len % 2);
    }
    pcm = new Int16Array(raw.buffer, off, len / 2);
    let peak = 1;
    for (const value of pcm) peak = Math.max(peak, Math.abs(value));
    sample = { name: v.name, duration: v.duration, rate: v.rate, peak: peak / 32768, trace: v.trace };
    $("fullLabel").hidden = false;
    if (v.trace) {
      const {first, last} = v.trace;
      // Keep exactly [first, last) samples from the same PCM16 mono preview.
      const header = raw.slice(0, off);
      const size = (last - first) * 2;
      const fields = new DataView(header.buffer);
      fields.setUint32(4, off - 8 + size, true);
      fields.setUint32(off - 4, size, true);
      segmentUrl = URL.createObjectURL(new Blob([header, raw.subarray(off + 2 * first, off + 2 * last)], {type: "audio/wav"}));
      segmentAudio.src = segmentUrl;
      const segmentLabel = v.trace.candidate ? "Candidate segment" : "Selected segment";
      $("segmentPlayer").querySelector("label").textContent = segmentLabel;
      segmentAudio.setAttribute("aria-label", "Play " + segmentLabel.toLowerCase());
      plot.closest(".wavepanel").classList.add("has-trace");
      $("recordingTraces").hidden = $("segmentPlayer").hidden = $("fullLabel").hidden = false;
    }
    $("play").disabled = $("seek").disabled = false;
    $("seek").max = v.duration;
    $("length").textContent = v.duration.toFixed(2) + " s";
    $("timer").textContent = v.duration.toFixed(2) + " s";
    $("plotempty").hidden = true;
  }
  function receive(v) {
    if (!v || v.token !== token) return;
    if (!pending && state !== "waiting") return;
    pending = false;
    if (v.playback && !sample) setAudio(v);
    result = v.result || null;
    status(v.status, v.error || "");
    if (sample)
      $("wavnote").textContent =
        sample.name +
        " · " +
        sample.rate / 1000 +
        " kHz" +
        " · Full recording " + sample.duration.toFixed(3) + " s" +
        (sample.trace ? (sample.trace.candidate ? " · Candidate segment (vowel check failed) " :
          result ? " · Analyzed segment " : " · Selected segment ") +
          (sample.trace.first / sample.rate).toFixed(3) + "–" +
          (sample.trace.last / sample.rate).toFixed(3) + " s" : " · No segment selected");
    measurements();
    chart();
  }
  $("viewResults").onclick = () => {
    const target = $("screenClass") || $("measureTitle");
    target.focus({ preventScroll: true });
    target.scrollIntoView({ block: "start" });
  };
  if ($("screenClass")) $("viewResults").querySelector("span").textContent = "View screening explanation";
  function chart() {
    const s = paintSize(plot);
    if (!s) return;
    const { c, w, h } = s,
      L = 45,
      R = w - 10,
      T = 10,
      B = h - 30;
    const duration = sample?.duration || 1,
      span = duration / zoom;
    offset = Math.max(0, Math.min(offset, duration - span));
    const peak = sample?.peak || 1;
    const X = (t) => L + ((t - offset) / span) * (R - L),
      Y = (a) => T + ((1 - a / peak) / 2) * (B - T);
    c.font = "10px -apple-system,Arial";
    c.fillStyle = "#b3c5d9";
    c.strokeStyle = "#8bb3cc23";
    c.lineWidth = 1;
    for (const amp of [-peak, 0, peak]) {
      c.beginPath();
      c.moveTo(L, Y(amp));
      c.lineTo(R, Y(amp));
      c.stroke();
      c.textAlign = "right";
      c.fillText(String(+amp.toPrecision(2)), L - 5, Y(amp) + 3);
    }
    c.save();
    c.translate(10, (T + B) / 2);
    c.rotate(-Math.PI / 2);
    c.textAlign = "center";
    c.fillText("Amplitude", 0, 0);
    c.restore();
    for (let j = 0; j <= 4; j++) {
      const x = L + ((R - L) * j) / 4;
      c.beginPath();
      c.moveTo(x, T);
      c.lineTo(x, B);
      c.stroke();
      c.textAlign = j === 4 ? "right" : j === 0 ? "left" : "center";
      if (sample || j === 0)
        c.fillText(
          (offset + (span * j) / 4).toFixed(sample ? 2 : 0),
          x,
          B + 12,
        );
    }
    c.textAlign = "center";
    c.fillText("Time (s)", (L + R) / 2, h - 4);
    c.save();
    c.beginPath();
    c.rect(L, T, R - L, B - T);
    c.clip();
    if (sample?.trace) {
      const start = sample.trace.first / sample.rate, end = sample.trace.last / sample.rate;
      c.fillStyle = "#ffbd5b38";
      c.fillRect(X(start), T, X(end) - X(start), B - T);
      c.strokeStyle = "#ffc271";
      c.setLineDash([3, 3]);
      for (const t of [start, end]) {
        c.beginPath();
        c.moveTo(X(t), T);
        c.lineTo(X(t), B);
        c.stroke();
      }
      c.setLineDash([]);
    }
    if (pcm) {
      c.beginPath();
      c.strokeStyle = "#76e1ff";
      c.lineWidth = 1.3;
      for (let x = L; x < R; x++) {
        const a = Math.floor(
            (offset + ((x - L) * span) / (R - L)) * sample.rate,
          ),
          b = Math.min(
            pcm.length,
            Math.max(
              a + 1,
              Math.floor(
                (offset + ((x + 1 - L) * span) / (R - L)) * sample.rate,
              ),
            ),
          );
        let mn = 1,
          mx = -1;
        for (let i = a; i < b; i++) {
          const value = pcm[i] / 32768;
          mn = Math.min(value, mn);
          mx = Math.max(value, mx);
        }
        if (b > a) {
          c.moveTo(x, Y(mn));
          c.lineTo(x, Y(mx) + 0.65);
        }
      }
      c.stroke();
      if (hoverX !== null) {
        const x = Math.max(L, Math.min(R, hoverX)),
          t = offset + ((x - L) * span) / (R - L);
        const a =
          pcm[Math.min(pcm.length - 1, Math.floor(t * sample.rate))] / 32768;
        $("hover").textContent = t.toFixed(3) + " s · " + a.toFixed(3);
        $("hover").hidden = false;
        c.strokeStyle = "#d8f3ff94";
        c.beginPath();
        c.moveTo(x, T);
        c.lineTo(x, B);
        c.stroke();
      }
    }
    c.restore();
    const layout = [w, zoom, offset, devicePixelRatio].join("/");
    if (sample?.trace && layout !== traceLayout) {
      drawRecordingTraces($, sample, offset, span);
      traceLayout = layout;
    }
    $("plus").disabled = !pcm || zoom >= 32;
    $("minus").disabled = $("zoomreset").disabled = !pcm || zoom <= 1;
    $("zoomreset").textContent = zoom + "×";
    updatePlayhead();
  }
  function changeZoom(z) {
    const old = zoom;
    zoom = Math.max(1, Math.min(32, z));
    if (sample) offset += (sample.duration * (1 / old - 1 / zoom)) / 2;
    chart();
  }
  $("plus").onclick = () => changeZoom(zoom * 2);
  $("minus").onclick = () => changeZoom(zoom / 2);
  $("zoomreset").onclick = () => changeZoom(1);
  let drag = null;
  plot.onpointerdown = (e) => {
    if (sample) {
      drag = [e.clientX, offset];
      plot.setPointerCapture(e.pointerId);
    }
  };
  plot.onpointermove = (e) => {
    if (!sample) return;
    hoverX = e.clientX - plot.getBoundingClientRect().left;
    if (drag)
      offset =
        drag[1] -
        ((e.clientX - drag[0]) * sample.duration) /
          zoom /
          (plot.clientWidth - 55);
    chart();
  };
  plot.onpointerup = plot.onpointercancel = () => (drag = null);
  plot.onpointerleave = () => {
    hoverX = null;
    $("hover").hidden = true;
    chart();
  };
  plot.onkeydown = (e) => {
    if (!sample) return;
    if (["+", "=", "-", "ArrowLeft", "ArrowRight"].includes(e.key)) {
      e.preventDefault();
      if (e.key.startsWith("Arrow")) {
        offset +=
          ((e.key === "ArrowLeft" ? -1 : 1) * sample.duration) / zoom / 4;
        chart();
      } else changeZoom(zoom * (e.key === "-" ? 0.5 : 2));
    }
  };
  $("play").onclick = async () => {
    if (audio.paused) {
      try {
        await audio.play();
      } catch {
        $("feedback").textContent =
          "Playback failed. Try uploading the sample again.";
      }
    } else audio.pause();
  };
  audio.ontimeupdate =
    audio.onpause =
    audio.onended =
      playbackUI;
  audio.onplay = () => { segmentAudio.pause(); playbackUI(); };
  segmentAudio.onplay = () => audio.pause();
  $("seek").oninput = () => {
    audio.currentTime = Number($("seek").value);
    playbackUI();
  };
  $("upload").onclick = () => $("file").click();
  $("file").onchange = (e) => {
    const f = e.target.files[0];
    e.target.value = "";
    if (f) load(f, f.name);
  };
  $("clear").onclick = clear;
  $("analyze").onclick = () => {
    if (!sample) return;
    audio.pause();
    status("analyzing");
    pending = true;
    emit({ op: "analyze", token });
  };
  function disposeMic() {
    const r = recording;
    if (!r) return;
    recording = null;
    clearInterval(r.timer);
    r.source?.disconnect();
    r.node?.disconnect();
    r.stream?.getTracks().forEach((t) => t.stop());
    if (r.ctx?.state !== "closed") r.ctx?.close().catch(() => {});
  }
  function inputLevel(r) {
    const db =
      r.frames && r.power ? 10 * Math.log10(r.power / r.frames) : -Infinity;
    const display = Number.isFinite(db) ? Math.round(db) + " dBFS" : "Silence";
    const level = Math.max(-60, Math.min(0, db));
    const clipping = r.frames > 0 && r.loud / r.frames >= 0.005;
    const tip = !r.frames
      ? "Listening for input…"
      : clipping
        ? "Near full scale · Move a little farther away."
        : db < -50
          ? "Very quiet · Move closer or check the microphone."
          : "Picking up sound";
    $("levelValue").textContent = display;
    $("levelMeter").style.setProperty(
      "--level",
      ((level + 60) / 60) * 100 + "%",
    );
    $("levelMeter").setAttribute("aria-valuenow", String(Math.round(level)));
    $("levelMeter").setAttribute("aria-valuetext", display);
    $("inputLevel").dataset.high = String(clipping);
    if ($("levelTip").textContent !== tip) $("levelTip").textContent = tip;
    r.frames = r.power = r.loud = 0;
  }
  async function start() {
    if (recording) {
      const r = recording;
      disposeMic();
      if (r.chunks.length)
        load(wavBlob(r.chunks, r.rate), "Microphone recording");
      else {
        status(
          "retake",
          "No audio arrived. Check the input device and try again.",
        );
      }
      return;
    }
    const id = fresh();
    emit({ op: "clear", token: id });
    status(
      "requesting",
      "Allow microphone access in your browser, or choose Upload WAV.",
    );
    let stream, ctx;
    try {
      if (!navigator.mediaDevices?.getUserMedia)
        throw new Error(
          "Microphone capture requires localhost or HTTPS. Open the app over HTTPS or upload a WAV.",
        );
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });
      if (id !== token || !alive) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      ctx = new AudioContext();
      await ctx.resume();
      const source = ctx.createMediaStreamSource(stream);
      const worklet = URL.createObjectURL(
        new Blob(
          [
            "class Capture extends AudioWorkletProcessor {process(inputs){const x=inputs[0]?.[0];if(x?.length)this.port.postMessage(x.slice());return true;}} registerProcessor('nv-pcm',Capture);",
          ],
          { type: "text/javascript" },
        ),
      );
      try {
        await ctx.audioWorklet.addModule(worklet);
      } finally {
        URL.revokeObjectURL(worklet);
      }
      if (id !== token || !alive) {
        stream.getTracks().forEach((t) => t.stop());
        await ctx.close();
        return;
      }
      const node = new AudioWorkletNode(ctx, "nv-pcm"),
        mute = ctx.createGain();
      mute.gain.value = 0;
      const r = {
        stream,
        ctx,
        source,
        node,
        chunks: [],
        rate: ctx.sampleRate,
        n: 0,
        frames: 0,
        power: 0,
        loud: 0,
      };
      recording = r;
      node.port.onmessage = (e) => {
        if (recording !== r) return;
        const left = r.rate * 30 - r.n;
        const chunk = e.data.subarray(0, Math.min(left, e.data.length));
        r.chunks.push(chunk);
        r.n += chunk.length;
        r.frames += chunk.length;
        for (const x of chunk) {
          r.power += x * x;
          if (Math.abs(x) >= 0.99) r.loud++;
        }
        if (r.n >= r.rate * 30) start();
      };
      source.connect(node);
      node.connect(mute);
      mute.connect(ctx.destination);
      status("recording");
      $("timer").textContent = "0:00 / 0:30";
      inputLevel(r);
      r.timer = setInterval(() => {
        $("timer").textContent = clock(r.n / r.rate) + " / 0:30";
        inputLevel(r);
      }, 200);
      stream.getAudioTracks()[0].onended = () => {
        if (recording === r) {
          disposeMic();
          status(
            "retake",
            "Microphone disconnected. Reconnect it or upload a WAV.",
          );
        }
      };
    } catch (err) {
      stream?.getTracks().forEach((t) => t.stop());
      if (ctx && ctx.state !== "closed") ctx.close().catch(() => {});
      if (id !== token || !alive) return;
      const reasons = {
        NotAllowedError:
          "Microphone permission was denied. Allow microphone access for this page, or choose Upload WAV.",
        NotFoundError:
          "No microphone was found. Connect an input or choose Upload WAV.",
        NotReadableError:
          "The microphone is unavailable. Close other recording apps, or upload a WAV.",
      };
      status(
        "retake",
        reasons[err.name] ||
          "Microphone capture failed. " +
            err.message +
            " You can upload a WAV instead.",
      );
    }
  }
  $("record").onclick = start;
  function row(body, values) {
    const tr = element("tr");
    values.forEach((v) => tr.append(element("td", v)));
    body.append(tr);
  }
  if ($("modelChoice")) $("modelChoice").onchange = screeningResult;
  function screeningResult() {
    if ($("screenClass")) {
      const choice = $("modelChoice").value;
      const combined = choice === "bigvsan";
      $("realEvidence").hidden = $("realCutoff").hidden = combined;
      $("combinedEvidence").hidden = $("combinedCutoff").hidden = !combined;
      const screening = result?.[choice];
      const scored = screening?.status === "scored";
      $("screenClass").textContent = scored
        ? "Voice model prediction: " + (screening.label === "PD" ? "Parkinson’s disease (PD)" : "Healthy control (HC)")
        : screening || state === "retake" ? "Insufficient recording quality" : "Awaiting recording";
      const margin = scored ? screening.score - screening.threshold : 0;
      $("screenScore").textContent = scored
        ? "The model assigns PD at " + screening.threshold.toFixed(3) + " or higher, and healthy control below it. " +
          "This recording scored " + screening.score.toFixed(3) + ", " +
          (margin === 0 ? "exactly at the cutoff" : (Math.abs(margin) < 0.001 ? "less than 0.001" : Math.abs(margin).toFixed(3)) +
            " points " + (margin > 0 ? "above" : "below") + " the cutoff") +
          ", so the model assigned " + (screening.label === "PD" ? "PD." : "healthy control.")
        : screening?.reason || "";
      const terms = scored && screening.terms;
      $("plainResult").hidden = !terms;
      $("screenWhy").hidden = !terms;
      $("screenDrivers").replaceChildren();
      $("screenTerms").replaceChildren();
      $("screenSum").textContent = "";
      $("screenWindow").textContent = "";
      if (!terms) return;
      const ordered = [...terms].sort((a, b) => Math.abs(b.points) - Math.abs(a.points));
      const signed = n => (n >= 0 ? "+" : "−") + Math.abs(n).toFixed(3);
      const reading = (n, unit) => Number(n.toPrecision(4)) + " " + unit;
      const describe = name => name === "Pitch" ? "voice pitch" : name.startsWith("Jitter") ? "cycle timing variation"
        : name.startsWith("Shimmer") ? "cycle loudness variation"
        : name === "HNR" ? "harmonics relative to noise" : "noise relative to harmonics";
      const netShift = terms.reduce((sum, t) => sum + t.points, 0);
      const pdDriver = ordered.find(t => t.points > 0);
      const controlDriver = ordered.find(t => t.points < 0);
      const plainFeature = t => t.name === "Pitch" ? "the pitch of your voice" : t.name.startsWith("Jitter")
        ? "the timing variation between vocal cycles"
        : t.name.startsWith("Shimmer")
          ? "the loudness variation between vocal cycles"
          : t.name === "HNR"
            ? "the balance of the voice’s regular tone and background noise"
            : "the amount of noise relative to the voice’s regular tone";
      const gap = Math.abs(margin);
      const closeness = "The score was " + gap.toFixed(3) + " model points from the cutoff" +
        (gap < 0.1 ? ", so it was a close result and small measurement changes could move it across the cutoff" : "");
      $("plainTitle").textContent = screening.label === "PD"
        ? "This recording was flagged for a Parkinson’s-like voice pattern"
        : "This recording was classified as more like the healthy-control examples";
      $("plainMeaning").textContent = screening.label === "PD"
        ? "In this research model, the combined voice measurements fell on the Parkinson’s side of the cutoff. This is a flag from the model, not a finding that you have Parkinson’s disease."
        : "In this research model, the combined voice measurements fell on the healthy-control side of the cutoff. This does not prove that you are free of Parkinson’s disease.";
      const capitalize = text => text.charAt(0).toUpperCase() + text.slice(1);
      const drivers = [];
      if (pdDriver) drivers.push(capitalize(plainFeature(pdDriver)) + " moved the score toward the Parkinson’s side");
      if (controlDriver) drivers.push(plainFeature(controlDriver) + " moved it toward the healthy-control side");
      $("plainReason").textContent = closeness + ". " +
        drivers.join(", while ") + ". Taken together, all " + terms.length + " measurements moved the score " +
        (netShift >= 0 ? "toward the Parkinson’s side" : "toward the healthy-control side") +
        ". The model then combined that movement with its starting score to make the classification above.";
      for (const direction of [1, -1]) {
        const t = ordered.find(x => direction * x.points > 0);
        if (t) $("screenDrivers").append(element("li",
          t.name + " (" + describe(t.name) + ") contributed " + signed(t.points) +
          " points, the largest shift toward " + (direction > 0 ? "PD" : "healthy control") +
          ". Measured " + reading(t.value, t.unit) + " versus a training average of " + reading(t.mean, t.unit) + "."));
      }
      const fmt = n => Number(n.toPrecision(4)).toString();
      ordered.forEach(t => row($("screenTerms"), [t.name + " (" + t.unit + ")",
        "(" + fmt(t.value) + " − " + fmt(t.mean) + ") ÷ " + fmt(t.scale) + " × " + fmt(t.weight),
        signed(t.points)]));
      const shift = terms.reduce((s,t) => s + t.points, 0);
      const base = screening.intercept;
      $("screenSum").textContent = (combined ? "At the weighted training averages, the combined model starts at " : "At the average values of the 11 training recordings, the model starts at ") +
        base.toFixed(3) + " (" + (base >= screening.threshold ? "PD" : "healthy-control") + " side of the cutoff). " +
        "Together, your measurements " + (shift < 0 ? "lowered" : "raised") + " it by " +
        Math.abs(shift).toFixed(3) + " points: " + base.toFixed(3) + (shift < 0 ? " − " : " + ") +
        Math.abs(shift).toFixed(3) + " ≈ " + screening.score.toFixed(3) + ".";
      $("screenWindow").textContent = "The app measured the sustained vowel from " + (screening.start ?? result.start).toFixed(2) +
        " to " + (screening.end ?? result.end).toFixed(2) + (combined ? " seconds. It used pitch, jitter, shimmer and harmonicity." : " seconds. It used cycle timing (jitter), cycle loudness (shimmer), and harmonic and noise measures.");
    }
  }
  function measurements() {
    $("tiles").replaceChildren();
    keyNames.forEach((name, i) => {
      const tile = element("div");
      tile.className = "tile";
      const val = result?.rows.find((r) => r.name === name)?.value;
      const strong = element("strong", result ? format(val) : "—");
      if (result && val == null) strong.style.fontSize = "12px";
      const value = element("div");
      value.className = "tile-value";
      value.append(strong);
      if (val != null) value.append(element("span", units[i]));
      tile.append(element("small", name), value, element("p", meanings[i]));
      $("tiles").append(tile);
    });
    $("measureRows").replaceChildren();
    $("full").hidden = !result;
    $("csv").hidden = !result;
    if (result) {
      $("full").querySelector("summary").textContent =
        "All " + result.rows.length + " measurements";
      result.rows.forEach((r) =>
        row($("measureRows"), [r.name, format(r.value), r.unit]),
      );
      $("measureNote").textContent =
        "Analyzed segment · " +
        result.start.toFixed(3) +
        "–" +
        result.end.toFixed(3) +
        " s";
    } else
      $("measureNote").textContent =
        "Values appear after you analyze a sample.";
  }
  $("csv").onclick = () => {
    if (!result) return;
    const lines = [
      "measurement,value,unit,segment_start_s,segment_end_s,sample_rate_hz,start_sample,end_sample,wav_sha256,parselmouth_version,praat_version,extraction_spec,pitch_floor_hz,pitch_ceiling_hz",
      ...result.rows.map((r) =>
        [
          r.name,
          r.value ?? "Unavailable",
          r.unit,
          result.start,
          result.end,
          result.sample_rate,
          result.start_sample,
          result.end_sample,
          result.wav_sha256,
          result.parselmouth_version,
          result.praat_version,
          result.extraction_spec,
          result.pitch_floor,
          result.pitch_ceiling,
        ].join(","),
      ),
    ];
    const u = URL.createObjectURL(
        new Blob([lines.join("\r\n") + "\r\n"], { type: "text/csv" }),
      ),
      a = element("a");
    a.href = u;
    a.download = "NeuroVox-measurements.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(u), 1000);
  };
  function route() {
    const next = location.hash.slice(1);
    return ["story", "study"].includes(next) ? next : "voice";
  }
  function nav(next, initial = false) {
    const changed = view !== next;
    view = next;
    for (const page of ["story", "voice", "study"]) {
      $(page + "Page").hidden = page !== next;
      const button = $(page + "Nav");
      if (page === next) button.setAttribute("aria-current", "page");
      else button.removeAttribute("aria-current");
    }
    root.querySelector(".intro").hidden = next === "story";
    const voice = next === "voice";
    $("title").textContent = voice ? "Voice analysis" : "Study results";
    $("subtitle").textContent = voice
      ? "Record a sustained “ah” (/a/) and explore its acoustic measurements."
      : "Historical motor-score estimates from the frozen telemonitoring study.";
    if (!voice) {
      audio.pause();
      segmentAudio.pause();
      if (recording || state === "requesting") clear();
    } else chart();
    if (!initial) {
      if (changed)
        $(next === "story" ? "storyTitle" : "title").focus({
          preventScroll: true,
        });
      root.querySelector(".top").scrollIntoView({ block: "start" });
    }
  }
  const syncRoute = () => nav(route());
  function go(page) {
    if (location.hash === "#" + page) nav(page);
    else location.hash = page;
  }
  window.addEventListener("hashchange", syncRoute);
  for (const page of ["story", "voice", "study"])
    $(page + "Nav").onclick = () => go(page);
  $("studyLink").onclick = () => go("study");
  $("journeyLink").onclick = () => {
    $("journeyTitle").focus({ preventScroll: true });
    $("journeyTitle").scrollIntoView({ block: "start" });
  };
  function signal(frequency) {
    $("signalFrequency").hidden = !frequency;
    $("signalAmplitude").hidden = frequency;
    $("frequencyButton").setAttribute("aria-pressed", String(frequency));
    $("amplitudeButton").setAttribute("aria-pressed", String(!frequency));
    $("signalCaption").textContent = frequency
      ? "Brighter bands show frequencies with more energy as the vowel is held."
      : "The height of the trace shows how strongly the microphone signal varies from moment to moment.";
  }
  $("frequencyButton").onclick = () => signal(true);
  $("amplitudeButton").onclick = () => signal(false);
  function story(data) {
    $("storyRecordings").textContent = data.recordings.toLocaleString("en-US");
    $("storyPatients").textContent = Object.values(data.patients).reduce(
      (sum, n) => sum + n,
      0,
    );
    $("storyMeasures").textContent = data.features;
    $("storyHorizon").textContent = "≈" + data.horizon + " days";
    for (const [key, title] of [
      ["train", "Train"],
      ["test", "Test"],
      ["validation", "Validation"],
    ]) {
      const count = data.patients[key];
      for (let i = 0; i < count; i++) {
        const dot = element("i");
        dot.dataset.cohort = key;
        $("peopleGrid").append(dot);
      }
      const group = element("div"),
        term = element("dt"),
        dot = element("i");
      group.dataset.cohort = key;
      term.append(dot, title);
      group.append(term, element("dd", String(count)));
      $("peopleLegend").append(group);
    }
  }
  function study(data) {
    story(data.story);
    $("settings").replaceChildren();
    for (const [k, v] of data.settings)
      $("settings").append(element("dt", k), element("dd", v));
    $("cohorts").className = "cohorts";
    $("cohorts").replaceChildren();
    $("intervals").replaceChildren();
    for (const partition of ["test", "validation"]) {
      const entries = data.study.filter((s) => s.partition === partition),
        label = partition === "test" ? "Test" : "Validation";
      const div = element("div");
      div.className = "cohort";
      div.append(
        element("h3", label + " cohort · " + entries[0].patients + " patients"),
      );
      const table = element("table");
      table.innerHTML =
        "<thead><tr><th>Task</th><th>Days</th><th>Frozen MAE</th><th>Baseline MAE</th></tr></thead>";
      const body = element("tbody");
      for (const r of entries) {
        row(body, [
          r.task,
          r.days,
          Number(r.model_mae).toFixed(3),
          Number(r.baseline_mae).toFixed(3) +
            " · " +
            (r.task === "T1" ? "mean" : "time only"),
        ]);
        row($("intervals"), [
          label,
          r.task,
          Number(r.width).toFixed(3),
          (Number(r.patient_macro_coverage) * 100).toFixed(1) + "%",
        ]);
      }
      table.append(body);
      div.append(table);
      $("cohorts").append(div);
    }
  }
  const observer = new ResizeObserver(() => {
    ribbon($("ribbon"));
    chart();
  });
  observer.observe($("ribbon"));
  observer.observe(plot);
  window.addEventListener("pagehide", disposeMic, { once: true });
  nav(route(), true);
  measurements();
  status("waiting");
  chart();
  ribbon($("ribbon"));
  return {
    receive,
    study,
    dispose() {
      alive = false;
      disposeMic();
      observer.disconnect();
      audio.pause();
      segmentAudio.pause();
      if (segmentUrl) URL.revokeObjectURL(segmentUrl);
      if (url) URL.revokeObjectURL(url);
      window.removeEventListener("pagehide", disposeMic);
      window.removeEventListener("hashchange", syncRoute);
    },
  };
}
export default function (component) {
  const root = component.parentElement.querySelector(".nv");
  if (!root.workspace) {
    root.workspace = makeWorkspace(root, (action) =>
      component.setTriggerValue("action", action),
    );
    root.workspace.study(component.data);
    const mo = new MutationObserver(() => {
      if (!root.isConnected) {
        root.workspace.dispose();
        mo.disconnect();
      }
    });
    mo.observe(document.body, { childList: true, subtree: true });
  }
  root.workspace.receive(component.data.view);
}
