(() => {
  const statusEl = document.getElementById("status");
  const conversationEl = document.getElementById("conversation");
  const composer = document.getElementById("composer");
  const textInput = document.getElementById("text-input");
  const micToggle = document.getElementById("mic-toggle");
  const hintEl = document.getElementById("hint");
  const patientBadgeEl = document.getElementById("patient-badge");

  // Which patient this tab is acting as, from ?patient_id=pat-1. A TESTING
  // AFFORDANCE, NOT AUTHENTICATION -- the client asserts an identity and the
  // server takes its word for it. Fine against the mock API on localhost;
  // anything real needs a server-side identity check.
  const patientId = new URLSearchParams(location.search).get("patient_id");

  // The thread key is scoped per patient on purpose. sessionStorage is
  // per-tab, so a flat key would leave a tab on its existing thread after
  // switching patient -- carrying the previous patient's booking history
  // into the new identity, which is exactly the leak you'd be testing for.
  // Scoping it also means each persona keeps its own conversation in the
  // tab, so switching back and forth resumes the right one.
  const sessionKey = `voice_session_id:${patientId || "anon"}`;
  const sessionId =
    sessionStorage.getItem(sessionKey) ||
    (() => {
      const id = crypto.randomUUID();
      sessionStorage.setItem(sessionKey, id);
      return id;
    })();

  let ws = null;
  let audioPlaybackQueue = [];
  let isPlaying = false;
  let currentAudio = null;
  let playingTurnId = null;
  let voiceMode = sessionStorage.getItem("voice_mode") === "on";
  let streamingBubble = null; // agent bubble receiving token frames
  let interimBubble = null; // live transcript while the user is speaking

  // continuous capture
  let audioContext = null;
  let captureNode = null;
  let micStream = null;
  let frameSeq = 0;
  let aecAvailable = true;
  let lastVoiceAt = 0;
  const SILENCE_RMS = 0.012; // upstream bandwidth gate only
  const TRAILING_MS = 1200; // keep sending through pauses the server must see

  // ---------------------------------------------------------- rendering

  function escapeHtml(s) {
    return s
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Minimal markdown for agent bubbles in text mode: code spans, bold,
  // italics, links, bullet lists, paragraphs. Input is escaped first.
  function renderMarkdown(md) {
    const inline = (s) =>
      s
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/(^|\s)\*([^*\s][^*]*)\*(?=\s|$|[.,!?])/g, "$1<em>$2</em>")
        .replace(
          /\[([^\]]+)\]\((https?:[^)\s]+)\)/g,
          '<a href="$2" target="_blank" rel="noopener">$1</a>'
        );

    const lines = escapeHtml(md).split(/\r?\n/);
    const parts = [];
    let list = null;
    for (const line of lines) {
      const item = line.match(/^\s*(?:[-*+]|\d+[.)])\s+(.*)$/);
      if (item) {
        if (!list) list = [];
        list.push(`<li>${inline(item[1])}</li>`);
        continue;
      }
      if (list) {
        parts.push(`<ul>${list.join("")}</ul>`);
        list = null;
      }
      if (line.trim()) parts.push(`<p>${inline(line.trim())}</p>`);
    }
    if (list) parts.push(`<ul>${list.join("")}</ul>`);
    return parts.join("");
  }

  function addBubble(text, kind, opts = {}) {
    const bubble = document.createElement("div");
    bubble.className = `bubble ${kind}`;
    if (kind === "agent" && opts.markdown) {
      bubble.innerHTML = renderMarkdown(text);
    } else {
      bubble.textContent = text;
    }
    if (opts.mic) {
      const tag = document.createElement("span");
      tag.className = "mic-tag";
      tag.textContent = "\u{1F3A4}";
      tag.title = "spoken";
      bubble.prepend(tag);
    }
    conversationEl.appendChild(bubble);
    conversationEl.scrollTop = conversationEl.scrollHeight;
    return bubble;
  }

  function setStatus(text) {
    statusEl.textContent = text;
  }

  if (patientBadgeEl) {
    patientBadgeEl.textContent = patientId ? `Patient: ${patientId}` : "Anonymous";
    patientBadgeEl.classList.toggle("is-identified", Boolean(patientId));
  }

  // ---------------------------------------------------------- transport

  function connect() {
    // Browser timezone rides along so the agent resolves "tomorrow"/"next
    // Thursday" in the user's zone, not the server's.
    const tz = Intl.DateTimeFormat().resolvedOptions().timeZone || "";
    // patient_id is omitted entirely when unset, so an anonymous session is
    // byte-for-byte the request it was before this existed.
    const patientParam = patientId
      ? `&patient_id=${encodeURIComponent(patientId)}`
      : "";
    const url =
      `${window.GATEWAY_WS_BASE}/ws/session/${sessionId}` +
      `?tz=${encodeURIComponent(tz)}${patientParam}`;
    ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      setStatus("Connected");
      applyMode();
    };

    ws.onclose = () => {
      // Reconnect keeps the same thread_id, so the server rehydrates the
      // conversation from the checkpointer; in-flight turns are dropped.
      setStatus("Disconnected -- reconnecting...");
      stopPlayback();
      setTimeout(connect, 1500);
    };

    ws.onerror = () => {
      setStatus("Connection error");
    };

    ws.onmessage = (event) => {
      if (typeof event.data === "string") {
        handleControlMessage(JSON.parse(event.data));
      } else {
        // legacy whole-response audio (push-to-talk bridge)
        audioPlaybackQueue.push({
          turnId: playingTurnId,
          seq: 0,
          charEnd: 0,
          blob: new Blob([event.data], { type: "audio/mpeg" }),
        });
        if (!isPlaying) playNextInQueue();
      }
    };
  }

  const STATE_LABELS = {
    IDLE: "Ready",
    LISTENING: "Listening...",
    THINKING: "Thinking...",
    SPEAKING: "Speaking...",
  };

  function handleControlMessage(msg) {
    switch (msg.type) {
      case "state":
        setStatus(STATE_LABELS[msg.value] || msg.value);
        break;
      case "transcript_interim":
        renderInterim(msg.text);
        break;
      case "transcript_final":
        // voice turns: the server's transcript is the user bubble
        clearInterim();
        addBubble(msg.text, "user", { mic: true });
        break;
      case "audio_chunk":
        enqueueChunk(msg);
        break;
      case "token":
        // incremental agent output; turn_complete carries the
        // authoritative final text and reconciles
        if (!streamingBubble) {
          streamingBubble = addBubble("", "agent");
          streamingBubble.dataset.raw = "";
        }
        streamingBubble.dataset.raw += msg.text;
        streamingBubble.innerHTML = renderMarkdown(streamingBubble.dataset.raw);
        conversationEl.scrollTop = conversationEl.scrollHeight;
        break;
      case "turn_complete":
        if (msg.text) {
          if (streamingBubble) {
            streamingBubble.innerHTML = renderMarkdown(msg.text);
          } else {
            addBubble(msg.text, "agent", { markdown: true });
          }
        }
        streamingBubble = null;
        break;
      case "cancelled":
        // server confirmed a barge-in (or refused a confirmation): stop
        // immediately and drop everything still queued
        stopPlayback();
        streamingBubble = null;
        break;
      case "error":
        addBubble(msg.message, "error");
        break;
      // handoff (disabled): the server no longer sends this frame.
      // case "handoff":
      //   setStatus("Connecting you with a team member...");
      //   break;
      default:
        break;
    }
  }

  // ------------------------------------------------------------- text

  composer.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = textInput.value.trim();
    if (!text || !ws || ws.readyState !== WebSocket.OPEN) return;
    // client renders its own typed bubble; the server does not echo text turns
    addBubble(text, "user");
    ws.send(
      JSON.stringify({ type: "text_input", text, turn_id: crypto.randomUUID() })
    );
    textInput.value = "";
    setStatus("Thinking...");
  });

  // ------------------------------------------------------------ voice

  // Persistent, user-visible mode toggle -- not a hold-to-talk-only UI.
  // Voice mode reveals the talk button; the text box stays usable.
  function applyMode() {
    micToggle.classList.toggle("active", voiceMode);
    micToggle.setAttribute("aria-pressed", String(voiceMode));
    hintEl.textContent = voiceMode
      ? "Listening -- just talk. You can still type at any time."
      : "Type a message, or tap the mic for hands-free voice.";
  }

  micToggle.addEventListener("click", async () => {
    voiceMode = !voiceMode;
    sessionStorage.setItem("voice_mode", voiceMode ? "on" : "off");
    applyMode();
    send({ type: "mode_change", mode: voiceMode ? "voice" : "text" });

    if (voiceMode) {
      try {
        await startContinuousCapture();
      } catch (err) {
        console.error("mic unavailable", err);
        addBubble("Microphone unavailable -- you can still type.", "error");
        voiceMode = false;
        sessionStorage.setItem("voice_mode", "off");
        applyMode();
      }
    } else {
      stopContinuousCapture();
    }
  });

  // ------------------------------------------------- interim transcript

  function renderInterim(text) {
    if (!interimBubble) {
      interimBubble = addBubble("", "user", { mic: true });
      interimBubble.classList.add("interim");
    }
    interimBubble.textContent = text;
    conversationEl.scrollTop = conversationEl.scrollHeight;
  }

  function clearInterim() {
    if (interimBubble) interimBubble.remove();
    interimBubble = null;
  }

  // ------------------------------------------------------- playback

  // Chunks carry the character range of the response they voice, so the
  // server can be told exactly how much the user actually heard -- that
  // is what lets it truncate history correctly after a barge-in.
  function enqueueChunk(msg) {
    const bytes = Uint8Array.from(atob(msg.pcm), (c) => c.charCodeAt(0));
    audioPlaybackQueue.push({
      turnId: msg.turn_id,
      seq: msg.seq,
      charEnd: msg.char_end,
      blob: new Blob([bytes], { type: msg.codec === "mp3" ? "audio/mpeg" : "audio/wav" }),
    });
    if (!isPlaying) playNextInQueue();
  }

  function stopPlayback() {
    audioPlaybackQueue = [];
    if (currentAudio) {
      currentAudio.pause();
      currentAudio.src = "";
      currentAudio = null;
    }
    isPlaying = false;
    // Playback did NOT complete, so no completion ack is owed for this
    // turn. Clearing the id also stops a later queue drain from acking
    // the abandoned turn instead of the one actually playing.
    playingTurnId = null;
  }

  async function playNextInQueue() {
    const next = audioPlaybackQueue.shift();
    if (!next) {
      isPlaying = false;
      if (playingTurnId) {
        send({ type: "playback_complete", turn_id: playingTurnId });
        playingTurnId = null;
      }
      return;
    }
    isPlaying = true;
    if (playingTurnId !== next.turnId) {
      playingTurnId = next.turnId;
      send({ type: "playback_started", turn_id: next.turnId });
    }

    const url = URL.createObjectURL(next.blob);
    const audio = new Audio(url);
    currentAudio = audio;
    audio.onended = () => {
      URL.revokeObjectURL(url);
      // acknowledge how far through the response we got
      send({
        type: "playback_progress",
        turn_id: next.turnId,
        chars_played: next.charEnd,
      });
      playNextInQueue();
    };
    try {
      await audio.play();
    } catch (err) {
      console.error("playback failed", err);
      playNextInQueue();
    }
  }

  function send(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(payload));
  }

  // -------------------------------------------------- continuous mic

  async function startContinuousCapture() {
    // Echo cancellation must survive the worklet path or the mic hears
    // our own playback and self-triggers barge-in. The worklet taps the
    // processed graph (see audio-capture-worklet.js), not a raw device.
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    });

    const track = micStream.getAudioTracks()[0];
    const applied = track.getSettings ? track.getSettings() : {};
    if (applied.echoCancellation === false) {
      // Correctness over features: without AEC, gate the mic during
      // playback (loses true barge-in but stops self-triggering).
      aecAvailable = false;
      console.warn("echo cancellation unavailable -- gating mic during playback");
    }

    audioContext = new AudioContext();
    await audioContext.audioWorklet.addModule("src/audio-capture-worklet.js");
    const source = audioContext.createMediaStreamSource(micStream);
    captureNode = new AudioWorkletNode(audioContext, "capture-processor", {
      processorOptions: { targetRate: 16000 },
    });

    captureNode.port.onmessage = (event) => {
      const { pcm, rms } = event.data;
      if (!voiceMode) return;
      if (!aecAvailable && isPlaying) return; // fallback: mic gated while speaking
      // Client-side gate: don't ship silence. Bandwidth only -- the
      // server's own VAD remains the sole authority on turn boundaries.
      if (rms < SILENCE_RMS && !recentlyVoiced()) return;
      if (rms >= SILENCE_RMS) lastVoiceAt = performance.now();
      send({
        type: "audio_frame",
        seq: frameSeq++,
        pcm: btoa(String.fromCharCode(...new Uint8Array(pcm))),
      });
    };

    source.connect(captureNode);
    // Keep the node alive without routing mic audio to the speakers.
    const sink = audioContext.createGain();
    sink.gain.value = 0;
    captureNode.connect(sink).connect(audioContext.destination);
  }

  function recentlyVoiced() {
    // keep streaming through short pauses so the server's segmenter sees
    // the silence that ends a turn
    return performance.now() - lastVoiceAt < TRAILING_MS;
  }

  function stopContinuousCapture() {
    if (captureNode) captureNode.port.onmessage = null;
    if (audioContext) audioContext.close();
    if (micStream) micStream.getTracks().forEach((t) => t.stop());
    audioContext = null;
    captureNode = null;
    micStream = null;
  }

  applyMode();
  connect();
})();
