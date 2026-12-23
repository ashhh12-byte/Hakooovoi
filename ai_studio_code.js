import { KokoroTTS, TextSplitterStream } from "https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/dist/kokoro.web.js";

const MODEL_ID = "onnx-community/Kokoro-82M-v1.0-ONNX";

let tts = null;
let loadedQuality = null;
let cancelledJobId = null;

async function detectWebGPU() {
  if (typeof navigator === "undefined" || !navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

self.onmessage = async (event) => {
  const data = event.data;

  if (data.type === "cancel") {
    cancelledJobId = data.id;
    return;
  }

  if (data.type === "load") {
    try {
      const quality = data.quality || "balanced";
      if (tts && loadedQuality === quality) {
        self.postMessage({ type: "ready", quality, device: "cached", dtype: quality === "studio" ? "fp32" : "q8" });
        return;
      }

      const hasWebGPU = await detectWebGPU();
      let device = quality === "studio" && hasWebGPU ? "webgpu" : "wasm";
      let dtype = device === "webgpu" ? "fp32" : "q8";

      const progress_callback = (p) => {
        if (p.status === "progress" || p.status === "initiate" || p.status === "done") {
          self.postMessage({
            type: "progress",
            file: p.file,
            progress: p.progress,
            loaded: p.loaded,
            total: p.total,
            status: p.status
          });
        }
      };

      try {
        tts = await KokoroTTS.from_pretrained(MODEL_ID, { dtype, device, progress_callback });
      } catch (gpuErr) {
        // Automatic safe fallback to WASM q8 if WebGPU fails on this device
        if (device === "webgpu") {
          device = "wasm";
          dtype = "q8";
          tts = await KokoroTTS.from_pretrained(MODEL_ID, { dtype, device, progress_callback });
        } else {
          throw gpuErr;
        }
      }

      loadedQuality = quality;
      self.postMessage({ type: "ready", quality, device, dtype });
    } catch (err) {
      self.postMessage({ type: "error", error: err?.message || String(err) });
    }
    return;
  }

  if (data.type === "generate") {
    if (!tts) {
      self.postMessage({ type: "error", error: "Model is not loaded yet." });
      return;
    }

    const { id, text, voice, speed } = data;
    cancelledJobId = null;

    try {
      const splitter = new TextSplitterStream();
      const stream = tts.stream(splitter, {
        voice: voice || "af_heart",
        speed: typeof speed === "number" ? speed : 1.0
      });

      splitter.push(text);
      splitter.close();

      for await (const { text: chunkText, audio } of stream) {
        if (cancelledJobId === id) {
          self.postMessage({ type: "cancelled", id });
          return;
        }
        const copy = new Float32Array(audio.audio);
        self.postMessage(
          {
            type: "chunk",
            id,
            text: chunkText,
            samples: copy.buffer,
            sampleRate: audio.sampling_rate || 24000
          },
          [copy.buffer]
        );
      }

      self.postMessage({ type: "done", id });
    } catch (err) {
      self.postMessage({ type: "error", error: err?.message || String(err) });
    }
  }
};