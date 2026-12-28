// The audio endpoints accept WAV. Convert short voice memos entirely in
// memory, once at import, without starting an audio output or a microphone.
const sampleRate = 16000;
const maxSeconds = 300;
const tooLong = "Choose an MP3 or M4A recording up to 5 minutes long.";
const cannotRead = "Couldn’t decode this recording. Try a WAV file.";

export const AUDIO_EXTENSIONS = ["wav", "mp3", "m4a"];

export function isVoiceMemo(name: string) {
  return /\.(mp3|m4a)$/i.test(name);
}

// Check the duration before asking the platform decoder to allocate PCM.
async function checkDuration(file: File) {
  const url = URL.createObjectURL(file);
  const audio = document.createElement("audio");
  try {
    await new Promise<void>((resolve, reject) => {
      const fail = () => reject(new Error(cannotRead));
      const timeout = setTimeout(fail, 10000);
      audio.preload = "metadata";
      audio.onloadedmetadata = () => {
        clearTimeout(timeout);
        resolve();
      };
      audio.onerror = () => {
        clearTimeout(timeout);
        fail();
      };
      audio.src = url;
    });
    if (!Number.isFinite(audio.duration) || audio.duration <= 0)
      throw new Error(cannotRead);
    if (audio.duration > maxSeconds) throw new Error(tooLong);
  } finally {
    audio.onloadedmetadata = audio.onerror = null;
    audio.removeAttribute("src");
    URL.revokeObjectURL(url);
  }
}

export function voiceWAV(
  buffer: Pick<
    AudioBuffer,
    "length" | "numberOfChannels" | "sampleRate" | "getChannelData"
  >,
) {
  const { length, numberOfChannels } = buffer;
  if (length > sampleRate * maxSeconds) throw new Error(tooLong);
  if (
    !length ||
    buffer.sampleRate !== sampleRate ||
    numberOfChannels < 1 ||
    numberOfChannels > 2
  )
    throw new Error(cannotRead);
  const bytes = new ArrayBuffer(44 + 2 * length);
  const view = new DataView(bytes);
  const tag = (offset: number, name: string) => {
    for (let i = 0; i < name.length; i++)
      view.setUint8(offset + i, name.charCodeAt(i));
  };
  tag(0, "RIFF");
  view.setUint32(4, bytes.byteLength - 8, true);
  tag(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  tag(36, "data");
  view.setUint32(40, length * 2, true);
  const left = buffer.getChannelData(0);
  const right = numberOfChannels === 2 ? buffer.getChannelData(1) : left;
  for (let i = 0; i < length; i++) {
    const value = Math.round((left[i] + right[i]) * 16384);
    view.setInt16(44 + 2 * i, Math.max(-32768, Math.min(32767, value)), true);
  }
  return bytes;
}

export async function importRecording(file: File): Promise<File> {
  if (!isVoiceMemo(file.name)) return file;
  await checkDuration(file);
  let audio: AudioBuffer;
  try {
    const context = new OfflineAudioContext(1, 1, sampleRate);
    audio = await context.decodeAudioData(await file.arrayBuffer());
  } catch {
    throw new Error(cannotRead);
  }
  const name = file.name.slice(0, file.name.lastIndexOf(".")) + ".wav";
  return new File([voiceWAV(audio)], name, { type: "audio/wav" });
}
