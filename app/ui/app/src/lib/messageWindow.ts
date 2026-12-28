// Begin with a recent page, keeping its opening question with the reply.
// Long tool runs can extend a page, but never scan the whole chat on each token.
export function pageStart(messages: { role: string }[], end = messages.length) {
  const offset = Math.max(0, end - 16);
  for (let i = offset; i > Math.max(0, offset - 16); i--) {
    if (messages[i]?.role === "user") return i;
  }
  return offset < 16 ? 0 : offset;
}

export function messageStart(
  messages: { role: string }[],
  first: number,
  hash: string,
) {
  const target = /^message-(\d+)$/.exec(hash);
  const recent = Math.min(first, pageStart(messages));
  return target && Number(target[1]) < recent
    ? pageStart(messages, Number(target[1]) + 8)
    : recent;
}
