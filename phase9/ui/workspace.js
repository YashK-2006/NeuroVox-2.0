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
// All three traces use seconds from the start of the full recording.
function drawRecordingTraces($, sample, offset, span) {
  const palette = getComputedStyle($("plot"));
  const {rate, trace} = sample;
  const start = trace.first / rate, end = trace.last / rate;
  function panel(id, from, to, caption, ylabel, limits) {
    const {c, w, h} = paintSize($(id));
    const left = 45, right = w - 10, top = 10, bottom = h - 38;
    const x = (seconds) => left + (seconds - from) / (to - from) * (right - left);
    const y = (value) => bottom - (value - limits[0]) / (limits[1] - limits[0]) * (bottom - top);
    c.font = palette.getPropertyValue("--axis-font").trim();
    c.strokeStyle = palette.getPropertyValue("--border-strong").trim();
    c.strokeRect(left, top, right - left, bottom - top);
    c.fillStyle = palette.getPropertyValue("--text-muted").trim();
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
  pitch.c.fillStyle = palette.getPropertyValue("--chart-selection").trim();
  pitch.c.fillRect(pitch.x(start), pitch.top, pitch.x(end) - pitch.x(start), pitch.bottom - pitch.top);
  pitch.c.fillStyle = palette.getPropertyValue("--info").trim();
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
  const windowLabel = trace.passage ? "Voiced excerpt" : trace.candidate ? "Candidate segment" : "Selected segment";
  const pulses = panel("pulseTrace", start, end, windowLabel + " · recording time (s)", "Pulse marks", [0, 1]);
  marks(pulses, trace.pulse_times, palette.getPropertyValue("--chart-line").trim());
  if (!trace.pulse_times.length) {
    pulses.c.textAlign = "center";
    pulses.c.fillText("No pulses detected", pulses.x((start + end) / 2), (pulses.top + pulses.bottom) / 2);
  }
  pulses.c.restore();

  const samples = trace.detail_samples;
  const from = trace.detail_first / rate, to = (trace.detail_first + samples.length - 1) / rate;
  const peak = Math.max(0.00001, Math.abs(Math.min(...samples)), Math.abs(Math.max(...samples)));
  const detail = panel("detailTrace", from, to, "Central 70 ms · mint pulse marks · time (s)", "Amplitude", [-peak, peak]);
  marks(detail, trace.pulse_times.filter(t => t >= from && t <= to), palette.getPropertyValue("--accent").trim());
  detail.c.strokeStyle = palette.getPropertyValue("--info").trim();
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
function makeWorkspace(root, emit, options) {
  const $ = (id) => root.querySelector("#" + id),
    audio = $("audio"),
    segmentAudio = $("segmentAudio"),
    plot = $("plot");
  root
    .querySelectorAll("[data-icon]")
    .forEach((e) => (e.innerHTML = svg(e.dataset.icon)));
  root.querySelector(".skip").onclick = event => {
    event.preventDefault();
    $("mainContent").focus();
  };
  $("logoutNav").onclick = () => emit({op:"signout"});
  if (options.guest) {
    $("guestNotice").hidden = false;
    $("modelChoice").replaceChildren($("modelChoice").querySelector('[value="motor"]'));
    $("modelChoice").disabled = true;
    $("logoutNav").textContent = "Exit demo";
  }
  const passageMode = () => $("modelChoice").value === "duevoci";
  const passageSubtitle = "Read a connected passage aloud and explore pauses, pitch and intensity.";
  attachPlayer($("referenceAudio"),"component preview");
  $("showToast").onclick = () => { $("toastPreview").textContent = "Notification preview"; };
  attachPlayer(segmentAudio, "selected segment");
  $("fullVolume").oninput = () => { audio.volume = Number($("fullVolume").value); };
  const motor = motorViews(root);
  const motorMode = () => $("modelChoice").value === "motor";
  let responseTimer;
  function awaitResponse() {
    pending = true;
    clearTimeout(responseTimer);
    responseTimer = setTimeout(() => {
      pending = false;
      status("error", "The request timed out. Record again or re-upload your WAV to retry.");
    }, 45000);
  }
  $("motorRetry").onclick = () => { clear(); location.hash = "voice"; };
  $("startMotor").onclick = () => {
    if (!motorMode()) { $("modelChoice").value = "motor"; $("modelChoice").onchange(); }
  };
  let previousPassage = false;
  let previousMotor = true;
  let segmentActive = false;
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
    const step = next === "complete" ? 2 : ["loading","ready","analyzing","retake","error"].includes(next) ? 1 : 0;
    Array.from($("voiceSteps").children).forEach((item,index) => {
      if (index === step) item.setAttribute("aria-current","step");
      else item.removeAttribute("aria-current");
      item.hidden = index === 3 && !motorMode();
    });
    if (!["analyzing","loading"].includes(next)) clearTimeout(responseTimer);
    showClassification(message);

    const names = {
      waiting: "Waiting",
      loading: passageMode() ? "Loading passage…" : "Checking /a/…",
      requesting: "Microphone access",
      recording: "Recording",
      ready: "Ready",
      analyzing: "Analyzing",
      complete: "Complete",
      retake: "Recording needs attention",
      error: "Processing error",
    };
    $("status").textContent = names[next];
    $("status").dataset.state = next;
    $("feedback").textContent = message;
    $("feedback").dataset.issue = String(["retake","error"].includes(next));
    $("privacyNote").hidden = next !== "waiting";
    $("pauseCapture").hidden = next !== "recording";
    $("pauseCapture").textContent = "Pause capture";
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
      (next === "recording" ? "Recording audio" : "Record or upload a WAV to see its waveform");
  }
  function updatePlayhead() {
    const head = $("playhead");
    const time = segmentActive && sample?.trace ? sample.trace.first / sample.rate + segmentAudio.currentTime : audio.currentTime;
    const fraction = sample
      ? ((time - offset) * zoom) / sample.duration
      : -1;
    head.hidden =
      !sample || time <= 0 || fraction < 0 || fraction > 1;
    if (!head.hidden)
      head.style.transform = "translateX(" + (45 + fraction * (plot.clientWidth - 55)) + "px)";
  }
  function playbackUI() {
    const t = audio.currentTime || 0;
    $("playtime").textContent = sample ? clock(t) : "—";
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
    segmentActive = false;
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
    $("length").textContent = "—";
    $("timer").textContent = "Microphone";
    $("wavnote").textContent = "";
    $("plotempty").hidden = false;
    $("full").open = false;
    playbackUI();
    measurements();
    chart();
  }
  function fresh() {
    token = crypto.randomUUID();
    pending = false;
    motor.show(null);
    forgetSample();
    return token;
  }
  function clear() {
    disposeMic();
    fresh();
    status("waiting");
    emit({ op: "clear", token });
  }
  async function load(blob, name, source = "upload") {
    disposeMic();
    const id = fresh();
    status("loading");
    const maxMiB = passageMode() ? 40 : 12;
    if (blob.size > maxMiB * 1024 * 1024) {
      emit({ op: "clear", token });
      status("retake", "Choose a WAV file under " + maxMiB + " MiB.");
      return;
    }
    try {
      const wav = await asBase64(blob);
      if (id === token) {
        awaitResponse();
        emit({ op: "load", token, wav, name, source, task: passageMode() ? "passage" : motorMode() ? "motor" : "vowel" });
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
      const segmentLabel = v.trace.passage ? "Voiced inspection excerpt" : v.trace.candidate ? "Candidate segment" : "Selected segment";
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
    if (!token && v?.playback) {
      previousMotor = !!v.motor;
      if (v.motor) $("modelChoice").value = "motor";
      else if (v.task === "vowel" && motorMode()) $("modelChoice").value = "screening";
      token = v.token;
      if (v.task === "passage") {
        previousPassage = true;
        previousMotor = false;
        $("modelChoice").value = "duevoci";
        $("modelChoice").onchange();
      }
    }
    if (!v || v.token !== token) return;
    if (!pending && state !== "waiting") return;
    pending = false;
    if (v.playback && !sample) setAudio(v);
    result = v.result || null;
    if (v.motor_result && v.status === "complete") {
      motor.show(v.motor_result);
      if (motorMode() && view === "voice") location.hash = "results";
    }
    const warn = v.result?.motor_updrs_report?.quality?.warning;
    status(
      v.status === "retake" && !v.playback ? "error" : v.status,
      v.error || (warn ? "Lower-confidence note: " + warn : ""),
    );
    if ($("gateDebugPanel")) {
      const devGate = new URLSearchParams(location.search).get("gate_debug") === "1" || localStorage.getItem("nv_gate_debug") === "1";
      const details = v.gate_details || v.result?.motor_updrs_report?.gate_details || [];
      $("gateDebugPanel").hidden = !(devGate && details.length);
      if (!$("gateDebugPanel").hidden) {
        $("gateDebugBody").textContent = details.map((d) => `${d.passed ? "PASS" : "FAIL"} ${d.name}: ${d.measured} ${d.unit} (req ${d.threshold})`).join("\n");
      }
    }
    if (sample)
      $("wavnote").textContent =
        sample.name +
        " · " +
        sample.rate / 1000 +
        " kHz" +
        " · Full recording " + sample.duration.toFixed(3) + " s" +
        (sample.trace ? (sample.trace.passage ? " · Voiced inspection excerpt " : sample.trace.candidate ? " · Candidate segment (vowel check failed) " :
          result ? " · Analyzed segment " : " · Selected segment ") +
          (sample.trace.first / sample.rate).toFixed(3) + "–" +
          (sample.trace.last / sample.rate).toFixed(3) + " s" : passageMode() ? " · " + (v.trace_note || "Connected passage") : " · No segment selected");
    $("excerptNote").hidden = !sample?.trace?.passage;
    measurements();
    chart();
  }
  $("viewResults").onclick = () => {
    if (motorMode()) { location.hash = "results"; return; }
    const target = $("screenClass") || $("measureTitle");
    target.focus({ preventScroll: true });
    target.scrollIntoView({ block: "start" });
  };
  if ($("screenClass")) $("viewResults").querySelector("span").textContent = "View screening explanation";
  function chart() {
    const palette = getComputedStyle(plot);
    const s = paintSize(plot);
    if (!s || !sample) return;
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
    c.font = palette.getPropertyValue("--axis-font").trim();
    c.fillStyle = palette.getPropertyValue("--text-muted").trim();
    c.strokeStyle = palette.getPropertyValue("--border").trim();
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
      c.fillStyle = palette.getPropertyValue("--chart-selection").trim();
      c.fillRect(X(start), T, X(end) - X(start), B - T);
      c.strokeStyle = palette.getPropertyValue("--accent").trim();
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
      c.strokeStyle = palette.getPropertyValue("--chart-line").trim();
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
        c.strokeStyle = palette.getPropertyValue("--text-subtle").trim();
        c.beginPath();
        c.moveTo(x, T);
        c.lineTo(x, B);
        c.stroke();
      }
    }
    c.restore();
    const layout = [w, zoom, offset, devicePixelRatio].join("/");
    if (sample?.trace && $("recordingTraces").open && layout !== traceLayout) {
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
  audio.onplay = () => { segmentActive = false; segmentAudio.pause(); playbackUI(); };
  segmentAudio.onplay = () => { segmentActive = true; audio.pause(); updatePlayhead(); };
  segmentAudio.ontimeupdate = segmentAudio.onseeked = updatePlayhead;
  $("seek").oninput = () => {
    segmentAudio.pause();
    segmentActive = false;
    audio.currentTime = Number($("seek").value);
    playbackUI();
  };
  $("upload").onclick = () => $("file").click();
  $("file").onchange = (e) => {
    const f = e.target.files[0];
    e.target.value = "";
    if (f) load(f, "Uploaded WAV · " + f.name);
  };
  $("clear").onclick = clear;
  $("analyze").onclick = () => {
    if (!sample) return;
    audio.pause();
    status("analyzing");
    awaitResponse();
    emit({ op: "analyze", token });
  };
  function disposeMic() {
    const r = recording;
    if (!r) return;
    recording = null;
    clearInterval(r.timer);
    if (r.media && r.media.state !== "inactive") r.media.stop();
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
      String((level + 60) / 60),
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
      if (r.finishing) return;
      if (r.media && r.media.state !== "inactive") {
        r.finishing = true;
        const current = token;
        r.media.onstop = async () => {
          if (recording !== r || token !== current) return;
          try {
            const buffer = await new Blob(r.parts).arrayBuffer();
            const decoded = await r.ctx.decodeAudioData(buffer);
            if (recording === r && token === current)
              load(wavBlob([decoded.getChannelData(0).subarray(0, Math.round(r.n * decoded.sampleRate / r.rate))], decoded.sampleRate), "Microphone recording", "microphone");
          } catch {
            if (recording === r) { disposeMic(); status("error","The browser could not decode the recording. Retry or upload a PCM WAV."); }
          }
        };
        r.media.stop();
        status("loading","Preparing your recording…");
        return;
      }
      disposeMic();
      if (r.chunks.length)
        load(wavBlob(r.chunks, r.rate), "Microphone recording", "microphone");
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
      const captureLimit = passageMode() ? Math.min(300, Math.floor((40 * 2**20 - 44) / (2 * ctx.sampleRate))) : 30;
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
      // Prefer lossless MediaRecorder. Other browsers use the existing PCM worklet.
      const mime = ["audio/wav;codecs=1","audio/webm;codecs=pcm"].find(type =>
        window.MediaRecorder?.isTypeSupported(type));
      if (mime) {
        try {
          r.media = new MediaRecorder(stream, {mimeType:mime});
          r.parts = [];
          r.media.ondataavailable = event => { if (recording === r && event.data.size) r.parts.push(event.data); };
          r.media.start();
        } catch { r.media = null; }
      }
      recording = r;
      node.port.onmessage = (e) => {
        if (recording !== r || r.paused) return;
        const left = r.rate * captureLimit - r.n;
        const chunk = e.data.subarray(0, Math.min(left, e.data.length));
        if (!r.media) r.chunks.push(chunk);
        r.n += chunk.length;
        r.frames += chunk.length;
        for (const x of chunk) {
          r.power += x * x;
          if (Math.abs(x) >= 0.99) r.loud++;
        }
        if (r.n >= r.rate * captureLimit && (!r.media || r.media.state === "recording")) start();
      };
      source.connect(node);
      node.connect(mute);
      mute.connect(ctx.destination);
      status("recording");
      $("timer").textContent = "0:00 / " + clock(captureLimit);
      $("inputLevel").hidden = true;
      r.timer = setInterval(() => {
        $("timer").textContent = clock(r.n / r.rate) + " · " + Math.ceil(captureLimit - r.n / r.rate) + " s remaining";
        if (!r.paused && r.n > 0) { $("inputLevel").hidden = false; inputLevel(r); }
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
  $("pauseCapture").onclick = () => {
    if (!recording) return;
    recording.paused = !recording.paused;
    if (recording.media) { if (recording.paused) recording.media.pause(); else recording.media.resume(); }
    for (const track of recording.stream.getAudioTracks()) track.enabled = !recording.paused;
    $("pauseCapture").textContent = recording.paused ? "Resume capture" : "Pause capture";
    $("status").textContent = recording.paused ? "Recording paused" : "Recording";
    $("inputLevel").hidden = recording.paused;
  };
  $("record").onclick = start;
  function row(body, values) {
    const tr = element("tr");
    values.forEach((v) => tr.append(element("td", v)));
    body.append(tr);
  }
  $("modelChoice").onchange = () => {
    const passage = passageMode();
    if (passage !== previousPassage || previousMotor !== motorMode()) {
      previousMotor = motorMode();
      previousPassage = passage;
      clear();
    }
    $("captureTitle").textContent = passage ? "Read a passage aloud." : "Record a sustained “ah”.";
    $("guideTitle").textContent = passage ? "DueVoci passage-reading guide" : "Recording guide";
    $("vowelSteps").hidden = $("vowelInstructions").hidden = $("guidePhoto").hidden = passage;
    $("speechSteps").hidden = $("passageInstructions").hidden = !passage;
    $("settings").parentElement.hidden = passage;
    $("subtitle").textContent = passage ? passageSubtitle : "Record a sustained “ah” (/a/) and explore its acoustic measurements.";
    showClassification($("feedback").textContent);
  };
  function showClassification(message) {
    $("classificationTitle").parentElement.hidden = motorMode();
    $("viewResults").querySelector("span").textContent = motorMode() ? "View motor UPDRS report" : "View screening explanation";
    if ($("openMotorReport")) $("openMotorReport").onclick = () => { location.hash = "results"; };
    const updrs = !motorMode() && !passageMode() ? result?.motor_updrs_report : null;
    if ($("updrsInline")) {
      $("updrsInline").hidden = !updrs;
      $("updrsInlineSymptoms").replaceChildren();
      $("updrsInlineTerms").replaceChildren();
      if (updrs) {
        const updrsReady = !!updrs.quality?.passed;
        $("updrsInlineDrivers").hidden = !updrsReady;
        $("openMotorReport").hidden = !updrsReady;
        if (!updrsReady) {
          $("updrsInlineTier").textContent = "Unavailable";
          $("updrsInlineScore").textContent =
            "UPDRS motor estimate unavailable for this segment: " +
            (updrs.quality?.issues?.join(" ") || "quality threshold not met.");
          $("updrsInlineDrivers").open = false;
        } else {
          const scaleMax = updrs.scale_max || 132;
          $("updrsInlineTier").textContent =
            updrs.motor_updrs.toFixed(1) + " / " + scaleMax + " pts";
          $("updrsInlineScore").textContent =
            (updrs.severity_label || "Estimated UPDRS range") +
            " · 90% empirical interval " +
            updrs.interval.lower.toFixed(1) +
            "–" +
            updrs.interval.upper.toFixed(1) +
            " pts (NeuroVoz sustained-/a/ acoustic estimate).";
          $("updrsInlineScope").textContent = updrs.limitation_note || "";
          for (const s of updrs.symptoms || []) {
            const item = element("article");
            item.className = "symptom-item";
            const head = element("div");
            head.className = "symptom-head";
            head.append(element("strong", s.name));
            const pill = element(
              "span",
              Math.round(s.probability * 100) + "% · " + s.status,
            );
            pill.className = "badge";
            head.append(pill);
            const meta = element(
              "p",
              s.domain +
                " · Tier prevalence: " +
                s.tier_counts +
                " (" +
                Math.round(s.tier_prevalence * 100) +
                "%) · Dev CV AUROC " +
                Number(s.dev_cv_auroc).toFixed(2),
            );
            meta.className = "symptom-meta";
            item.append(head, meta, element("small", s.explanation));
            $("updrsInlineSymptoms").append(item);
          }
          for (const f of updrs.top_features || []) {
            row($("updrsInlineTerms"), [
              f.name,
              f.value != null
                ? Number(f.value.toPrecision(4)) + " " + (f.unit || "")
                : "—",
              (f.shap >= 0 ? "+" : "") + Number(f.shap).toFixed(2) + " pts",
            ]);
          }
        }
      }
    }
    if (motorMode()) return;
    const model = $("modelChoice");
    const name = model.selectedOptions[0].textContent.split(" · ")[0];
    const prediction = result?.[model.value];
    const scored = prediction?.status === "scored";
    $("screenTerms").replaceChildren();
    $("screenWhy").hidden = !scored;
    if (!scored) {
      $("screenWhy").open = false;
      const failed = prediction || state === "retake" || state === "error";
      $("screenClass").textContent = failed ? "No classification available" :
        state === "analyzing" ? "Analyzing recording…" : "Awaiting analysis";
      $("screenScore").textContent = failed ? prediction?.reason || message :
        (passageMode() ? "Record or upload a passage" : "Record or upload a sustained “ah”") + ", then choose Analyze sample.";
      return;
    }
    const pd = prediction.label === "PD";
    $("screenClass").textContent = name + " prediction: " + (pd ? "Parkinson’s class (PD)" : "Healthy-control class (HC)");
    $("screenScore").textContent = "This recording scored " + prediction.score.toFixed(3) +
      " model points. " + name + " assigns the PD class at " + prediction.threshold.toFixed(3) +
      " or above. This score falls " + (pd ? "at or above" : "below") + " that cutoff.";
    const first = prediction.start ?? result.start, last = prediction.end ?? result.end;
    $("screenWindow").textContent = (passageMode() ? "DueVoci measured connected speech across the passage." : name + " used " + first.toFixed(3) + "–" + last.toFixed(3) + " seconds of this take.") +
      " Each contribution is the measurement’s difference from its training mean, divided by its training spread and multiplied by its learned weight. Adding these points to the starting score of " +
      prediction.intercept.toFixed(3) + " gives the model score.";
    for (const term of [...prediction.terms].sort((a,b) => Math.abs(b.points) - Math.abs(a.points))) {
      row($("screenTerms"), [term.name, Number(term.value.toPrecision(4)) + " " + term.unit,
        (term.points >= 0 ? "+" : "") + term.points.toFixed(3)]);
    }
  }
  let animatedTake;
  function measurements() {
    $("tiles").replaceChildren();
    $("tiles").hidden = passageMode();
    if (!passageMode()) keyNames.forEach((name, i) => {
      const tile = element("div");
      tile.className = "tile";
      const val = result?.rows.find((r) => r.name === name)?.value;
      const strong = element("strong", result ? format(val) : "—");
      if (result && val == null) strong.className = "unavailable";
      const value = element("div");
      value.className = "tile-value";
      value.append(strong);
      if (val != null) value.append(element("span", units[i]));
      tile.append(element("small", name), value, element("p", meanings[i]));
      $("tiles").append(tile);
      if (animatedTake !== token && result && !passageMode()) {
        revealMeasurement(strong,val,format,parseFloat(getComputedStyle(root).getPropertyValue("--dur-base")));
      }
    });
    if (result) animatedTake = token;
    $("measureRows").replaceChildren();
    $("full").hidden = !result;
    $("csv").hidden = !result;
    if (result) {
      $("full").querySelector("summary").textContent =
        "All " + result.rows.length + " measurements";
      result.rows.forEach((r) =>
        row($("measureRows"), [r.name, format(r.value), r.unit, r.definition]),
      );
      if (passageMode()) $("full").open = true;
      $("measureNote").textContent = passageMode() ? "DueVoci v2 · 16 kHz analysis · " + (result.notch_hz ? result.notch_hz + " Hz hum filter applied." : "No hum filter needed by the detector.") :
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
    const u = URL.createObjectURL(
        new Blob([result.csv], { type: "text/csv" }),
      ),
      a = element("a");
    a.href = u;
    a.download = "NeuroVox-measurements.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(u), 1000);
  };
  function route() {
    const next = location.hash.slice(1);
    return ["guide", "study", "voice", "dashboard", "history", "results", "styleguide"].includes(next) ? next : "story";
  }
  function nav(next, initial = false) {
    if (next === "voice" && !options.access) {
      emit({op:"open", page:"signin"});
      next = "story";
    }
    const changed = view !== next;
    if (changed && view === "story" && !initial) root.querySelector(".cover").classList.add("seen");
    view = next;
    for (const page of ["story", "guide", "voice", "study","dashboard","history","results","styleguide"]) {
      $(page + "Page").hidden = page !== next;
      const button = page === "story" ? $("brand") : $(page + "Nav");
      if (!button) continue;
      if (page === next) button.setAttribute("aria-current", "page");
      else button.removeAttribute("aria-current");
    }
    root.dataset.page = next;
    $("menu").setAttribute("aria-expanded", "false");
    root.querySelector(".intro").hidden = !["voice","study"].includes(next);
    const voice = next === "voice";
    $("title").textContent = voice ? "Voice lab" : "Study results";
    $("subtitle").textContent = voice
      ? (passageMode() ? passageSubtitle : "Record a sustained “ah” (/a/) and explore its acoustic measurements.")
      : "Held-out research results for voice screening and motor-score estimation.";
    if (!voice) {
      audio.pause();
      segmentAudio.pause();
      if (recording || state === "requesting") clear();
    } else chart();
    if (!initial) {
      if (changed)
        ($(next+"Title") || $("title")).focus({
          preventScroll: true,
        });
      root.scrollIntoView({ block: "start", behavior: "instant" });
    }
  }
  const syncRoute = () => {
    const next = route();
    if (next === view) return;
    if (!document.hidden && document.startViewTransition && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      document.startViewTransition(() => nav(next));
    } else nav(next);
  };
  window.addEventListener("hashchange", syncRoute);
  $("menu").onclick = () => $("menu").setAttribute("aria-expanded", String($("menu").getAttribute("aria-expanded") !== "true"));
  $("mainNav").onclick = () => $("menu").setAttribute("aria-expanded","false");
  root.addEventListener("keydown", e => {
    if (e.key === "Tab" && $("menu").getAttribute("aria-expanded") === "true") {
      const first = $("menu"), last = $("logoutNav");
      if (e.shiftKey && e.target === first) { e.preventDefault(); last.focus(); }
      if (!e.shiftKey && e.target === last) { e.preventDefault(); first.focus(); }
    }
    if(e.key === "Escape" && $("menu").getAttribute("aria-expanded") === "true") {
      $("menu").setAttribute("aria-expanded","false"); $("menu").focus();
    }
  });
  function study(data) {
    const summary = $("studySummary");
    summary.replaceChildren();
    if ($("modelBenchmarks") && data.benchmarks) {
      const box = $("modelBenchmarks");
      box.replaceChildren();
      for (const [heading, items] of [
        ["Live models shipped in Voice Lab", data.benchmarks.live_app || []],
        ["Offline multi-task & reference research models", data.benchmarks.research || []],
      ]) {
        if (!items.length) continue;
        box.append(element("h3", heading));
        const wrap = element("div");
        wrap.className = "scroll";
        const table = element("table");
        const head = table.createTHead().insertRow();
        for (const label of [
          "Model",
          "Speech task",
          "Training dataset",
          "Test coverage",
          "Test accuracy",
          "Balanced acc. / r",
          "Details / AUROC",
        ]) {
          head.append(element("th", label));
        }
        const body = table.createTBody();
        for (const item of items) {
          row(body, [
            item.model,
            item.task,
            item.dataset,
            item.coverage,
            item.accuracy,
            item.balanced_accuracy,
            item.details,
          ]);
        }
        wrap.append(table);
        box.append(wrap);
      }
    }
    if ($("screenStudies")) $("screenStudies").replaceChildren();
    for (const group of data.screening) {
      const panel = $("screenStudies");
      panel.append(element("h3",group.title),element("p",group.context));
      if (!group.rows.length) { panel.append(element("p","Study artifact unavailable.")); continue; }
      const wrap = element("div"); wrap.className = "scroll";
      const table = element("table");
      const header = table.createTHead().insertRow();
      for (const label of ["Cohort","Scored / enrolled","Sensitivity","Specificity","Balanced accuracy"]) header.append(element("th",label));
      const body = table.createTBody();
      for (const record of group.rows) row(body,record);
      wrap.append(table); panel.append(wrap);
      // TODO(review): approve denominator and undefined-rate explanations.
      const test = group.rows.find(record => ["Test", "Locked test", "Test (gated)"].includes(record[0]));
      if (test) {
        const tile = element("article"); tile.className = "tile";
        tile.append(element("small",group.title + " · Test"),element("strong",test[4] + " balanced accuracy"),element("p",test[1] + " speakers scored / enrolled"));
        summary.append(tile);
      }
      for (const tr of body.rows) {
        const counts = tr.cells[1].textContent.split("/").map(Number);
        for (const td of Array.from(tr.cells).slice(2)) {
          if (td.textContent === "Undefined" || counts[0] < 10) {
            const note = td.textContent === "Undefined"
              ? "The study could not estimate this rate for this group."
              : "Based on " + tr.cells[1].textContent + " speakers scored / enrolled.";
            td.title = note;
            td.tabIndex = 0;
            td.setAttribute("aria-label",td.textContent + ". " + note);
          }
        }
      }
      panel.append(element("p","Rates describe scored speakers. A small denominator makes each decision count more. Undefined means the rate could not be estimated."));
    }
    $("settings").replaceChildren();
    for (const [k, v] of data.settings)
      $("settings").append(element("dt", k), element("dd", v));
    $("cohorts").className = "cohorts";
    $("cohorts").replaceChildren();
    $("intervals").replaceChildren();
    for (const partition of ["test", "validation"]) {
      const entries = data.study.filter((s) => s.partition === partition),
        label = partition === "test" ? "Test" : "Validation";
      if (!entries.length) { $("cohorts").append(element("p",label + " artifact unavailable.")); continue; }
      const div = element("div");
      div.className = "cohort scroll";
      div.append(
        element("h3", label + " cohort · " + entries[0].patients + " patients"),
      );
      const table = element("table");
      table.innerHTML =
        "<thead><tr><th>Task</th><th>Days</th><th>Frozen MAE</th><th>Baseline MAE</th><th>Paired difference [95% CI]</th></tr></thead>";
      const body = element("tbody");
      for (const r of entries) {
        row(body, [
          r.task,
          r.days,
          Number(r.model_mae).toFixed(3),
          Number(r.baseline_mae).toFixed(3) +
            " · " +
            (r.task === "T1" ? "mean" : "time only"),
          format(+r.mae_difference) + " [" + format(+r.ci_low) + ", " + format(+r.ci_high) + "]",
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

    chart();
  });

  observer.observe(plot);
  window.addEventListener("pagehide", disposeMic, { once: true });
  const disposeJourney = mountJourney(root);
  if (!location.hash && ["dashboard","results","history","voice"].includes(options.initialPage)) history.replaceState(history.state, "", "#"+options.initialPage);
  if (options.initialPage === "home" && new URLSearchParams(location.search).get("page") === "home") history.replaceState(history.state, "", "#story");
  nav(route(), true);
  $("recordingTraces").ontoggle = () => { traceLayout = ""; if ($("recordingTraces").open) chart(); };
  measurements();
  status("waiting");
  chart();

  return {
    receive,
    motorHistory: motor.history,
    setAccess(access) {
      if (options.access === access) return;
      options.access = access;
      if (!access) {
        disposeMic();
        forgetSample();
        token = "";
        status("waiting");
        nav("story", true);
      }
    },
    study,
    dispose() {
      clearTimeout(responseTimer);
      alive = false;
      disposeJourney();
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
      component.setTriggerValue("action", action), {guest: component.data.guest, access: component.data.access, initialPage: component.data.initialPage},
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
  root.workspace.setAccess(component.data.access);
  root.workspace.motorHistory(component.data.motorHistory || [], component.data.motorVersion || "");
  root.workspace.receive(component.data.view);
}
