// All audio stays inside this component. Never send files to Streamlit.
export default function ({ parentElement }) {
  const root = parentElement.querySelector(".local-preview");
  const find = (selector) => root.querySelector(selector);
  const mic = find(".mic"), stop = find(".stop"), clear = find(".clear");
  const file = find("input"), player = find("audio"), chart = find("canvas");
  const status = find("output");
  let recorder, stream, url, context, generation = 0, timeout;

  function releaseMic() {
    clearTimeout(timeout);
    stream?.getTracks().forEach(track => track.stop());
    stream = null;
  }

  function reset() {
    generation++;
    if (recorder?.state === "recording") recorder.stop();
    releaseMic();
    recorder = null;
    if (context && context.state !== "closed") context.close().catch(() => {});
    context = null;
    player.pause();
    player.removeAttribute("src");
    player.load();
    if (url) URL.revokeObjectURL(url);
    url = null;
    player.hidden = chart.hidden = clear.hidden = stop.hidden = true;
    mic.disabled = file.disabled = false;
    status.textContent = "";
  }

  async function preview(blob, current) {
    if (current !== generation) return;
    clear.hidden = false;
    status.textContent = "Reading audio…";
    try {
      if (blob.size > 16 * 1024 * 1024) throw Error("Choose audio smaller than 16 MiB.");
      const ctx = new AudioContext();
      context = ctx;
      const audio = await ctx.decodeAudioData(await blob.arrayBuffer());
      if (current !== generation) return;
      await ctx.close();
      if (current !== generation) return;
      context = null;
      const data = audio.getChannelData(0);
      const g = chart.getContext("2d"), w = chart.width, h = chart.height;
      g.fillStyle = "#102d35";
      g.fillRect(0, 0, w, h);
      g.strokeStyle = "#9fe1d9";
      g.beginPath();
      for (let x = 0; x < w; x++) {
        const start = Math.floor(x * data.length / w);
        const end = Math.min(data.length, Math.max(start + 1, Math.floor((x + 1) * data.length / w)));
        let lo = data[start], hi = lo;
        for (let i = start + 1; i < end; i++) {
          lo = Math.min(lo, data[i]); hi = Math.max(hi, data[i]);
        }
        g.moveTo(x, (1 - hi) * h / 2);
        g.lineTo(x, (1 - lo) * h / 2 + 1);
      }
      g.stroke();
      player.src = url = URL.createObjectURL(blob);
      chart.hidden = player.hidden = false;
      status.textContent = "Full waveform · 0 to " + audio.duration.toFixed(2) + " seconds · first channel";
    } catch (e) {
      if (current !== generation) return;
      reset();
      status.textContent = blob.size > 16 * 1024 * 1024 ? "Choose audio smaller than 16 MiB." : "This browser could not read the audio. Try a PCM WAV.";
    }
  }

  file.onchange = () => {
    const selected = file.files[0];
    if (!selected) return;
    file.value = "";
    reset();
    preview(selected, generation);
  };
  mic.onclick = async () => {
    reset();
    const current = generation;
    mic.disabled = file.disabled = true;
    clear.hidden = false;
    status.textContent = "Waiting for microphone permission…";
    try {
      const captured = await navigator.mediaDevices.getUserMedia({audio: true});
      if (current !== generation) { captured.getTracks().forEach(t => t.stop()); return; }
      stream = captured;
      recorder = new MediaRecorder(stream);
      const chunks = [], mime = recorder.mimeType;
      recorder.ondataavailable = event => chunks.push(event.data);
      recorder.onstop = () => {
        if (current !== generation) return;
        releaseMic();
        mic.disabled = file.disabled = false;
        stop.hidden = true;
        preview(new Blob(chunks, {type: mime}), current);
      };
      recorder.onerror = () => {
        if (current !== generation) return;
        reset(); status.textContent = "Recording was interrupted. Try again or choose a WAV.";
      };
      recorder.start();
      stop.hidden = false;
      status.textContent = "Recording. Press Stop when finished.";
      timeout = setTimeout(() => { if (recorder?.state === "recording") recorder.stop(); }, 30000);
    } catch (e) {
      if (current !== generation) return;
      reset();
      status.textContent = e.name === "NotAllowedError" ? "Microphone access was denied. You can choose a WAV instead." : "Microphone recording is unavailable. Choose a WAV.";
    }
  };
  stop.onclick = () => { if (recorder?.state === "recording") recorder.stop(); };
  clear.onclick = reset;
  return reset;
}
