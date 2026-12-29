const types = new Map([
  ["png", "image/png"],
  ["jpg", "image/jpeg"],
  ["jpeg", "image/jpeg"],
  ["gif", "image/gif"],
  ["webp", "image/webp"],
  ["wav", "audio/wav"],
]);

export function mediaType(filename: string) {
  const dot = filename.lastIndexOf(".");
  return dot >= 0
    ? types.get(filename.slice(dot + 1).toLowerCase())
    : undefined;
}

export function isImageFile(filename: string): boolean {
  return mediaType(filename)?.startsWith("image/") ?? false;
}
