type Turn = { role: string };
const pageSize = 16;

// Preserve the opening question and reply when possible. Bound the scan
// even for imported histories containing very long sequences of tool calls.
export function pageStart(messages: Turn[], end = messages.length) {
  const offset = Math.max(0, end - pageSize);
  for (let i = offset; i > Math.max(0, offset - pageSize); i--) {
    if (messages[i]?.role === "user") return i;
  }
  return offset < pageSize ? 0 : offset;
}

// An open end follows the live tail as new messages arrive.
export function pageEnd(messages: Turn[], first: number) {
  const offset = first + pageSize;
  if (offset >= messages.length) return;
  for (let i = offset; i < Math.min(messages.length, offset + pageSize); i++) {
    if (messages[i].role === "user") return i;
  }
  return offset;
}

export type MessagePage = { first: number; end?: number };

export function messagePage(
  messages: Turn[],
  hash: string,
  saved?: MessagePage,
): MessagePage {
  const match = /^message-(\d+)$/.exec(hash);
  const target = match ? Number(match[1]) : -1;
  const recent = pageStart(messages);
  if (target >= 0 && target < messages.length) {
    if (target >= recent) return { first: recent };
    const offset = Math.max(0, target - pageSize / 2);
    return {
      first: pageStart(messages, offset + pageSize),
      end: pageEnd(messages, offset),
    };
  }
  if (saved && saved.first <= recent) {
    const { first, end } = saved;
    if (end === undefined || (first < end && end < messages.length))
      return { first, end };
  }
  return { first: recent };
}
