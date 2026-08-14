// AudioWorklet capture: resamples the mic to 16 kHz mono and emits
// 512-sample int16 frames (32 ms) -- Silero's expected frame size, so the
// server never has to resample per frame.
//
// Runs on the audio thread. It deliberately taps the *processed* stream
// (the node graph fed by getUserMedia with echoCancellation on), not a
// raw device tap: bypassing the processing chain is how a mic ends up
// hearing the agent's own playback and self-triggering barge-in.

class CaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.targetRate = (options.processorOptions && options.processorOptions.targetRate) || 16000;
    this.frameSamples = 512;
    this.ratio = sampleRate / this.targetRate;
    this.buffer = new Float32Array(this.frameSamples);
    this.filled = 0;
    this.position = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const channel = input[0];

    // linear resample to the target rate
    while (this.position < channel.length) {
      const index = Math.floor(this.position);
      this.buffer[this.filled++] = channel[index];
      this.position += this.ratio;

      if (this.filled === this.frameSamples) {
        const pcm = new Int16Array(this.frameSamples);
        let energy = 0;
        for (let i = 0; i < this.frameSamples; i++) {
          const s = Math.max(-1, Math.min(1, this.buffer[i]));
          pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
          energy += s * s;
        }
        // rms rides along so the main thread can gate the upstream
        // without decoding the payload
        this.port.postMessage(
          { pcm: pcm.buffer, rms: Math.sqrt(energy / this.frameSamples) },
          [pcm.buffer]
        );
        this.filled = 0;
      }
    }
    this.position -= channel.length;
    return true;
  }
}

registerProcessor("capture-processor", CaptureProcessor);
