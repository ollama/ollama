// Only a single, lower-case command at the start of the composer opens the
// picker. Leave paths and prose containing slashes alone.
export function skillCommand(content: string) {
  const part = /^\/([a-z0-9-]*)(?:\s|$)/.exec(content);
  const name = part?.[1] || undefined;
  const prefix = part && content === "/" + part[1] ? part[1] : undefined;
  return { name, prefix };
}

export function selectSkill(content: string, name: string, active?: string) {
  const { prefix } = skillCommand(content);
  const body =
    prefix !== undefined
      ? ""
      : active
        ? content.slice(active.length + 1).trimStart()
        : content;
  return "/" + name + " " + body;
}

export function matchingSkills<T extends { name: string; description: string }>(
  skills: readonly T[],
  query: string,
  inline: boolean,
) {
  const term = query.trim().toLowerCase().replace(/^\//, "");
  if (!term) return skills;
  const primary: T[] = [];
  const secondary: T[] = [];
  for (const skill of skills) {
    const name = skill.name.toLowerCase();
    if (name === term) primary.unshift(skill);
    else if (name.startsWith(term)) primary.push(skill);
    else if (
      name.includes(term) ||
      (!inline && skill.description.toLowerCase().includes(term))
    )
      secondary.push(skill);
  }
  return primary.concat(secondary);
}
