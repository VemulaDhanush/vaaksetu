function decodeId3Text(bytes, encoding) {
  if (!bytes || !bytes.length) return "";
  try {
    if (encoding === 0) {
      return new TextDecoder("iso-8859-1").decode(bytes).replace(/\0/g, "").trim();
    }
    if (encoding === 1) {
      const hasBeBom = bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff;
      const enc = hasBeBom ? "utf-16be" : "utf-16le";
      const start = bytes.length >= 2 && ((bytes[0] === 0xff && bytes[1] === 0xfe) || hasBeBom) ? 2 : 0;
      return new TextDecoder(enc).decode(bytes.subarray(start)).replace(/\0/g, "").trim();
    }
    if (encoding === 2) {
      return new TextDecoder("utf-16be").decode(bytes).replace(/\0/g, "").trim();
    }
    return new TextDecoder("utf-8").decode(bytes).replace(/\0/g, "").trim();
  } catch (_) {
    return "";
  }
}

function findNullTerminator(bytes, start, encoding) {
  const isUtf16 = encoding === 1 || encoding === 2;
  if (isUtf16) {
    for (let i = start; i + 1 < bytes.length; i += 2) {
      if (bytes[i] === 0 && bytes[i + 1] === 0) return i + 2;
    }
    return start;
  }
  for (let i = start; i < bytes.length; i += 1) {
    if (bytes[i] === 0) return i + 1;
  }
  return start;
}

/**
 * Inspect ID3v2 headers in uploaded MP3/audio files for real Title, Artist, and embedded USLT lyrics.
 */
export async function extractAudioMetadata(file) {
  const result = { title: "", artist: "", album: "", lyrics: "" };
  try {
    const slice = file.slice(0, 512 * 1024);
    const buf = await slice.arrayBuffer();
    const bytes = new Uint8Array(buf);
    if (bytes.length < 10 || bytes[0] !== 0x49 || bytes[1] !== 0x44 || bytes[2] !== 0x33) {
      return result;
    }

    const majorVer = bytes[3];
    const flags = bytes[5];
    const tagSize =
      ((bytes[6] & 0x7f) << 21) |
      ((bytes[7] & 0x7f) << 14) |
      ((bytes[8] & 0x7f) << 7) |
      (bytes[9] & 0x7f);

    let offset = 10;
    // Skip extended header if present
    if (flags & 0x40 && offset + 4 <= bytes.length) {
      const extSize =
        majorVer === 4
          ? ((bytes[offset] & 0x7f) << 21) |
            ((bytes[offset + 1] & 0x7f) << 14) |
            ((bytes[offset + 2] & 0x7f) << 7) |
            (bytes[offset + 3] & 0x7f)
          : (bytes[offset] << 24) | (bytes[offset + 1] << 16) | (bytes[offset + 2] << 8) | bytes[offset + 3];
      offset += majorVer === 4 ? extSize : extSize + 4;
    }

    const limit = Math.min(bytes.length, 10 + tagSize);
    while (offset + 10 <= limit) {
      const frameId = String.fromCharCode(
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3]
      );
      if (!/^[A-Z0-9]{4}$/.test(frameId)) break;

      const frameSize =
        majorVer === 4
          ? ((bytes[offset + 4] & 0x7f) << 21) |
            ((bytes[offset + 5] & 0x7f) << 14) |
            ((bytes[offset + 6] & 0x7f) << 7) |
            (bytes[offset + 7] & 0x7f)
          : ((bytes[offset + 4] << 24) >>> 0) +
            (bytes[offset + 5] << 16) +
            (bytes[offset + 6] << 8) +
            bytes[offset + 7];

      offset += 10;
      if (frameSize <= 0 || offset + frameSize > bytes.length) break;

      const payload = bytes.subarray(offset, offset + frameSize);
      const encoding = payload[0];

      if (frameId === "TIT2") {
        result.title = decodeId3Text(payload.subarray(1), encoding);
      } else if (frameId === "TPE1") {
        result.artist = decodeId3Text(payload.subarray(1), encoding);
      } else if (frameId === "TALB") {
        result.album = decodeId3Text(payload.subarray(1), encoding);
      } else if (frameId === "USLT" && payload.length > 4) {
        const textStart = findNullTerminator(payload, 4, encoding);
        const lyr = decodeId3Text(payload.subarray(textStart), encoding);
        if (lyr && !result.lyrics) result.lyrics = lyr;
      }

      offset += frameSize;
    }
  } catch (_) {
    // Ignore malformed tags gracefully
  }
  return result;
}

function encodeMonoPcm16WavBase64(floatSamples, sampleRate = 16000) {
  const numSamples = floatSamples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(off + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM subchunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // Byte rate
  view.setUint16(32, 2, true); // Block align
  view.setUint16(34, 16, true); // Bits per sample
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i += 1) {
    const s = Math.max(-1, Math.min(1, floatSamples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }

  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

/**
 * Decode any browser-playable audio file (.mp3/.wav/.m4a/.webm/.ogg) to 16kHz mono PCM WAV base64.
 * Pass maxSeconds=null (default) to process the full audio length without trimming.
 */
export async function encodeAudioFileToWavBase64(file, maxSeconds = null) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  if (!AudioCtx || !OfflineCtx) {
    throw new Error("Browser Web Audio API is unavailable for decoding this audio file.");
  }

  const arrayBuf = await file.arrayBuffer();
  const ctx = new AudioCtx();
  let decoded;
  try {
    decoded = await ctx.decodeAudioData(arrayBuf);
  } finally {
    ctx.close?.().catch(() => {});
  }

  const targetSr = 16000;
  const hasLimit = typeof maxSeconds === "number" && Number.isFinite(maxSeconds) && maxSeconds > 0;
  const clippedDuration = hasLimit ? Math.min(decoded.duration, maxSeconds) : decoded.duration;
  const targetLength = Math.max(1, Math.ceil(clippedDuration * targetSr));
  const offline = new OfflineCtx(1, targetLength, targetSr);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start(0, 0, clippedDuration);

  const rendered = await offline.startRendering();
  const channelData = rendered.getChannelData(0);
  return {
    wav_base64: encodeMonoPcm16WavBase64(channelData, targetSr),
    duration_sec: Number(decoded.duration.toFixed(1)),
    trimmed: hasLimit ? decoded.duration > maxSeconds : false,
  };
}

