// Records raw microphone audio (Float32 PCM) with the browser's voice processing turned
// off: echo cancellation, noise suppression and auto-gain would reshape the cry.

export class Recorder {
  async start({ onLevel } = {}) {
    if (!navigator.mediaDevices?.getUserMedia) throw Object.assign(new Error("unsupported"), { code: "unsupported" });
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
    } catch (e) {
      throw Object.assign(new Error(e.message), { code: "denied" });
    }
    const Ctx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new Ctx();
    await this.ctx.resume();
    this.chunks = [];
    const source = this.ctx.createMediaStreamSource(this.stream);
    const take = (data) => {
      this.chunks.push(data);
      if (onLevel) {
        let s = 0;
        for (let i = 0; i < data.length; i++) s += data[i] * data[i];
        onLevel(Math.sqrt(s / data.length));
      }
    };
    if (this.ctx.audioWorklet) {
      await this.ctx.audioWorklet.addModule(new URL("./recorder-worklet.js", import.meta.url));
      this.node = new AudioWorkletNode(this.ctx, "pcm-capture");
      this.node.port.onmessage = (e) => take(e.data);
      source.connect(this.node);
    } else {
      // very old browsers
      this.node = this.ctx.createScriptProcessor(4096, 1, 1);
      this.node.onaudioprocess = (e) => take(new Float32Array(e.inputBuffer.getChannelData(0)));
      source.connect(this.node);
      this.node.connect(this.ctx.destination);
    }
    this.source = source;
    this.startedAt = performance.now();
  }

  elapsed() {
    return this.startedAt ? (performance.now() - this.startedAt) / 1000 : 0;
  }

  async stop() {
    const sampleRate = this.ctx.sampleRate;
    try {
      this.source.disconnect();
      this.node.disconnect();
    } catch {}
    this.stream.getTracks().forEach((t) => t.stop()); // releases the mic indicator
    await this.ctx.close();
    const n = this.chunks.reduce((a, c) => a + c.length, 0);
    const samples = new Float32Array(n);
    let o = 0;
    for (const c of this.chunks) {
      samples.set(c, o);
      o += c.length;
    }
    this.chunks = [];
    return { samples, sampleRate };
  }
}

// Play a 16 kHz clip back so the parent can hear what was analysed.
export async function playClip(audio16k) {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  const buf = ctx.createBuffer(1, audio16k.length, 16000);
  buf.copyToChannel(audio16k, 0);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  src.onended = () => ctx.close();
  src.start();
}
