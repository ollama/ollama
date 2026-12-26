// Matching finds names by a few letters of them, for the model search and the
// commands.

// plain is a name without what's between its words, which people leave out.
export const plain = (s: string) => s.toLowerCase().replace(/[^a-z\d]/g, "");

// matched is which letters of a name a search finds, each of its words
// anywhere, or nothing if one isn't there.
export function matched(name: string, query: string): Set<number> | undefined {
  const at = [...name].flatMap((c, i) => (plain(c) ? [i] : []));
  const found = new Set<number>();
  for (const word of query.split(/\s+/).map(plain)) {
    const from = plain(name).indexOf(word);
    if (from < 0) return undefined;
    for (let i = from; i < from + word.length; i++) found.add(at[i]);
  }
  return found;
}

// Letters is a name with what's found in it dark, and the rest gray. With
// nothing searched for, it's all dark.
export function Letters({ name, found }: { name: string; found: Set<number> }) {
  const runs: { text: string; on: boolean }[] = [];
  [...name].forEach((c, i) => {
    const on = !found.size || found.has(i);
    const last = runs.at(-1);
    if (last?.on === on) last.text += c;
    else runs.push({ text: c, on });
  });
  return runs.map(({ text, on }, i) => (
    <span key={i} className={on ? "" : "text-subtle"}>
      {text}
    </span>
  ));
}
