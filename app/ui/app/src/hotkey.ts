const latin = /^[\p{ASCII}\p{Script=Latin}]/u;
const letterOrDigit = /^[\p{L}\p{M}\p{Nd}]/u;
const marks: Record<string, string> = {
  BracketLeft: "[",
  BracketRight: "]",
  Comma: ",",
  Equal: "=",
  Minus: "-",
  Slash: "/",
};

export function hotkey(e: KeyboardEvent) {
  const key = e.key.toLowerCase();
  const typed = latin.test(key) || !letterOrDigit.test(key);
  if (typed && key !== "unidentified") return key;
  return marks[e.code] ?? e.code.replace(/^(Key|Digit)/, "").toLowerCase();
}
