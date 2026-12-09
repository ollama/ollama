// Cut on UTF-8 boundaries so shortening a result never corrupts a character.
function prefix(bytes: Buffer, limit: number) {
  let end = Math.min(limit, bytes.length);
  while (end > 0 && (bytes[end] & 0xc0) === 0x80) end--;
  return bytes.subarray(0, end).toString();
}

function suffix(bytes: Buffer, limit: number) {
  let start = Math.max(0, bytes.length - limit);
  while (start < bytes.length && (bytes[start] & 0xc0) === 0x80) start++;
  return bytes.subarray(start).toString();
}

export type ReadTruncation = {content: string; outputLines: number; firstLineExceedsLimit: boolean};

function visibleLines(start: number, end: number): string {
  const range = start === end ? "line " + start : "lines " + start + "–" + end;
  return "[Showing " + range + ". More content omitted.]";
}

export function readResultText(text: string, bytesLeft: number, offset: number, limit?: number, truncation?: ReadTruncation): string {
  if (truncation?.firstLineExceedsLimit) return "[Line " + offset + " exceeds the read limit.]";
  if (truncation) {
    if (Buffer.byteLength(truncation.content) > bytesLeft) return shortenToolText(truncation.content, bytesLeft, offset);
    return truncation.content + "\n\n" + visibleLines(offset, offset + truncation.outputLines - 1);
  }
  if (limit !== undefined && text.split("\n").length > limit) {
    const footer = /\n\n\[(\d+) more lines in file\. Use offset=(\d+) to continue\.\]$/.exec(text);
    if (footer && Number(footer[2]) === offset + limit) {
      const page = text.slice(0, footer.index);
      if (Buffer.byteLength(page) > bytesLeft) return shortenToolText(page, bytesLeft, offset);
      return page + "\n\n[" + footer[1] + " more lines in file.]";
    }
  }
  return shortenToolText(text, bytesLeft, offset);
}

export function shortenToolText(text: string, limit: number, readOffset?: number, outputPath?: string): string {
  if (Buffer.byteLength(text) <= limit) return text;
  const bytes = Buffer.from(text);
  if (readOffset !== undefined) {
    if (limit === 0) return "[File content omitted.]";
    const head = prefix(bytes, limit);
    const complete = head.slice(0, head.lastIndexOf("\n") + 1);
    if (!complete) return head + "\n[Line " + readOffset + " truncated.]";
    const end = readOffset + complete.split("\n").length - 2;
    return complete + visibleLines(readOffset, end);
  }
  const headBytes = Math.floor(limit * 0.75);
  const marker = outputPath ? "[Output shortened. Full output: " + outputPath + "]" : "[Output shortened.]";
  return prefix(bytes, headBytes) + "\n" + marker + "\n" + suffix(bytes, limit - headBytes);
}
