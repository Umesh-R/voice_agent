(() => {
  const statusEl = document.getElementById("status");
  const conversationEl = document.getElementById("conversation");
  const talkBtn = document.getElementById("talk-btn");

  const sessionId =
    sessionStorage.getItem("voice_session_id") ||
    (() => {
      const id = crypto.randomUUID();
      sessionStorage.setItem("voice_session_id", id);
      return id;
    })();

  let ws = null;
  let mediaRecorder = null;
  let recordedChunks = [];
  let audioPlaybackQueue = [];
  let isPlaying = false;

  function addBubble(text, kind) {
    const bubble = document.createElement("div");
    bubble.className = `bubble ${kind}`;
    bubble.textContent = text;
    conversationEl.appendChild(bubble);
    conversationEl.scrollTop = conversationEl.scrollHeight;
  }

  function setStatus(text) {
    statusEl.textContent = text;
  }

  function connect() {
    const url = `${window.GATEWAY_WS_URL}?session_id=${sessionId}`;
    ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      setStatus("Connected");
      talkBtn.disabled = false;
    };

    ws.onclose = () => {
      setStatus("Disconnected -- reconnecting...");
      talkBtn.disabled = true;
      setTimeout(connect, 1500);
    };

    ws.onerror = () => {
      setStatus("Connection error");
    };

    ws.onmessage = (event) => {
      if (typeof event.data === "string") {
        handleControlMessage(JSON.parse(event.data));
      } else {
        enqueueAudio(event.data);
      }
    };
  }

  function handleControlMessage(msg) {
    switch (msg.type) {
      case "session_started":
        setStatus("Ready");
        break;
      case "transcript":
        addBubble(msg.text, "user");
        break;
      case "agent_text":
        addBubble(msg.text, "agent");
        break;
      case "error":
        addBubble(msg.message, "error");
        break;
      case "turn_end":
        setStatus("Ready");
        break;
      default:
        break;
    }
  }

  function enqueueAudio(arrayBuffer) {
    audioPlaybackQueue.push(arrayBuffer);
    if (!isPlaying) playNextInQueue();
  }

  async function playNextInQueue() {
    const next = audioPlaybackQueue.shift();
    if (!next) {
      isPlaying = false;
      return;
    }
    isPlaying = true;
    const blob = new Blob([next], { type: "audio/mpeg" });
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    audio.onended = () => {
      URL.revokeObjectURL(url);
      playNextInQueue();
    };
    try {
      await audio.play();
    } catch (err) {
      console.error("playback failed", err);
      playNextInQueue();
    }
  }

  async function startRecording() {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordedChunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) recordedChunks.push(e.data);
    };
    mediaRecorder.onstop = () => {
      stream.getTracks().forEach((track) => track.stop());
      const blob = new Blob(recordedChunks, { type: mediaRecorder.mimeType });
      if (ws && ws.readyState === WebSocket.OPEN) {
        blob.arrayBuffer().then((buf) => ws.send(buf));
        setStatus("Thinking...");
      }
    };
    mediaRecorder.start();
    talkBtn.classList.add("recording");
    talkBtn.textContent = "Recording... release to send";
  }

  function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
      mediaRecorder.stop();
    }
    talkBtn.classList.remove("recording");
    talkBtn.textContent = "Hold to talk";
  }

  talkBtn.addEventListener("mousedown", startRecording);
  talkBtn.addEventListener("touchstart", (e) => {
    e.preventDefault();
    startRecording();
  });
  talkBtn.addEventListener("mouseup", stopRecording);
  talkBtn.addEventListener("mouseleave", stopRecording);
  talkBtn.addEventListener("touchend", (e) => {
    e.preventDefault();
    stopRecording();
  });

  connect();
})();
