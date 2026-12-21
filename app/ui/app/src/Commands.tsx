import {
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
  type KeyboardEvent,
  type Ref,
} from "react";
import { call } from "./bridge";
import { Letters, matched, plain } from "./match";
import { keepInView, panel } from "./Menu";
import { useEfforts, useModels } from "./Pickers";
import {
  agentMode,
  lookUp,
  newChat,
  pickModel,
  refresh,
  setPrefs,
  toast,
  togglePanel,
  useStore,
} from "./store";
import type { Block } from "./types";
import { Icon, copy } from "./ui";

// Commands are what the message box offers over it as the person types: / for
// commands and skills, and @ for files in the folder the chat works in. They
// have the names they have in Ollama's agent in the terminal.

// Choice is something to pick. One with run does it, one with gives has more to
// pick from, or takes some other name, and one with neither goes in the message.
type Choice = {
  name: string;
  // also is another name it goes by.
  also?: string;
  note?: string;
  checked?: boolean;
  run?: () => void;
  gives?: Choice[];
  other?(typed: string): void;
};

type Skill = { name: string; description: string };

// word is the / or @ word the cursor is at the end of, or what a command is
// given after it, and where it begins.
export function word(text: string, cursor: number) {
  const before = text.slice(0, cursor);
  const given = /^\/([a-z]+) ([^\n]*)$/.exec(before);
  if (given) return { kind: given[1], typed: given[2], from: 0 };
  const found = /(?:^|\s)([/@])(\S*)$/.exec(before);
  if (!found) return null;
  const [, kind, typed] = found;
  return { kind, typed, from: cursor - typed.length - 1 };
}

// Handle is how the message box asks: whether a key was for the commands, and
// whether what's sent was a command, which ran.
export type Handle = {
  key(e: KeyboardEvent): boolean;
  ran(text: string): boolean;
};

// skills are the last ones listed, so they're there at once. The message box
// has them listed as a chat opens.
let skills: Skill[] = [];
export const listSkills = async (id?: string) =>
  (skills = await call<Skill[]>("skills.list", { id }).catch(() => skills));

export function Commands({
  ref,
  text,
  cursor,
  onText,
  onSend,
}: {
  ref: Ref<Handle>;
  text: string;
  cursor: number;
  onText(text: string, cursor: number): void;
  onSend(text: string): void;
}) {
  const chat = useStore((s) => s.open?.chat);
  const agent = useStore(agentMode);
  const commands = useCommands();
  const at = word(text, cursor);
  const kind = at?.kind ?? "";
  const typed = at?.typed ?? "";
  const [mine, setMine] = useState(skills);
  // files are those found, and for what, which shows until there are others.
  const [files, setFiles] = useState({ typed: "", found: [] as string[] });
  const [picked, setPicked] = useState(0);
  // closed is the word it was closed at, with Escape.
  const [closed, setClosed] = useState(-1);
  const list = useRef<HTMLDivElement>(null);
  const pointer = useRef("");
  const id = chat?.id;

  useEffect(() => {
    if (agent) listSkills(id).then(setMine);
  }, [agent, id]);
  useEffect(() => {
    refresh("models").catch(() => {});
  }, []);
  useEffect(() => {
    if (kind !== "@" || !agent) return;
    let live = true;
    call<string[]>("files.find", { id, text: typed })
      .then((found) => live && setFiles({ typed, found }))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [kind, typed, agent, id]);
  useEffect(() => setPicked(0), [kind, typed]);

  const own: Choice[] = agent
    ? mine
        .filter((s) => !commands.some((c) => [c.name, c.also].includes(s.name)))
        .map((s) => ({ name: s.name, note: s.description }))
    : [];
  const all: Choice[] =
    kind === "@"
      ? files.found.filter((f) => f !== typed).map((name) => ({ name }))
      : kind === "/"
        ? at!.from === 0
          ? [...commands, ...own]
          : own
        : (commands.find((c) => c.name === kind)?.gives ?? []);
  const starts = (c: Choice) => plain(c.name).startsWith(plain(typed));
  const found = all
    .flatMap((c) => {
      const letters = matched(c.name, kind === "@" ? files.typed : typed);
      if (letters) return [{ c, letters }];
      return typed && c.also?.startsWith(typed)
        ? [{ c, letters: new Set<number>() }]
        : [];
    })
    .sort((a, b) =>
      kind === "@" ? 0 : Number(starts(b.c)) - Number(starts(a.c)),
    );
  const open = !!at && at.from !== closed && found.length > 0;
  const sign = kind === "@" ? "@" : kind === "/" ? "/" : "";

  // put has the word, or the whole of a command, be something else.
  const put = (now: string) => {
    const from = at?.from ?? 0;
    onText(text.slice(0, from) + now + text.slice(cursor), from + now.length);
  };
  // pick does what's picked. Return sends a skill picked by itself, and Tab
  // leaves it to say more.
  const pick = (c: Choice, tab?: boolean) => {
    if (c.gives) return put(`/${c.name} `);
    if (c.run && !(tab && sign)) {
      onText("", 0);
      return c.run();
    }
    if (c.run || kind === "@" || tab || at!.from > 0 || text.length > cursor)
      return put(sign + c.name + (c.name.endsWith("/") ? "" : " "));
    onSend("/" + c.name);
  };

  useImperativeHandle(ref, () => ({
    key(e) {
      if (!open || e.nativeEvent.isComposing) return false;
      if (e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return false;
      const by = { ArrowDown: 1, ArrowUp: -1 }[e.key];
      if (by) setPicked((picked + by + found.length) % found.length);
      else if (e.key === "Escape") setClosed(at.from);
      else if (e.key === "Enter" || e.key === "Tab")
        pick(found[Math.min(picked, found.length - 1)].c, e.key === "Tab");
      else return false;
      e.preventDefault();
      return true;
    },
    ran(text) {
      const said = /^\/([a-z\d-]+)(?:\s+(.*))?$/.exec(text);
      if (!said) return false;
      const [, name, rest = ""] = said;
      const c = commands.find((c) => c.name === name || c.also === name);
      if (!c && (rest || own.some((s) => s.name === name))) return false;
      const other = rest && c?.other && (() => c.other!(rest));
      const run = c?.gives
        ? (c.gives.find((g) => plain(g.name) === plain(rest))?.run ?? other)
        : !rest && c?.run;
      if (run) {
        onText("", 0);
        run();
      } else toast(`${text} isn't a command. Type / to see them.`);
      return true;
    },
  }));

  useEffect(() => keepInView(list.current, picked), [picked]);

  if (!open) return null;
  return (
    <div
      ref={list}
      role="listbox"
      aria-label={kind === "@" ? "Files" : "Commands"}
      className={`${panel} !absolute bottom-[calc(100%+8px)] left-0 z-10 !max-h-[263px] w-full cursor-default`}
      // The cursor stays in the message box.
      onMouseDown={(e) => e.preventDefault()}
      // Rows that move under a pointer that doesn't aren't picked.
      onMouseMove={(e) => {
        const spot = `${e.clientX},${e.clientY}`;
        const row = (e.target as Element).closest("[role=option]");
        if (pointer.current && pointer.current !== spot && row)
          setPicked([...list.current!.children].indexOf(row));
        pointer.current = spot;
      }}
    >
      {found.map(({ c, letters }, i) => (
        <button
          key={`${i}:${c.name}`}
          type="button"
          role="option"
          aria-selected={i === picked}
          onClick={() => pick(c)}
          className={`flex h-[30px] w-full items-center gap-4 rounded-[9px] px-2.5 text-left leading-5 active:!transform-none ${i === picked ? "bg-hover dark:bg-active" : ""}`}
        >
          <span className="min-w-[120px] shrink-0 font-mono text-[13px] text-ink">
            {sign && <span className="text-subtle">{sign}</span>}
            <Letters name={c.name} found={letters} />
          </span>
          {c.note && (
            <span className="truncate text-[13px] text-muted">{c.note}</span>
          )}
          {c.checked && (
            <span className="ml-auto text-accent">
              <Icon name="checkmark" size={12} weight="medium" />
            </span>
          )}
        </button>
      ))}
    </div>
  );
}

// answered is what Ollama wrote since the last message.
const answered = (blocks: Block[]) =>
  blocks
    .slice(blocks.findLastIndex((b) => b.kind === "user") + 1)
    .flatMap((b) => (b.kind === "text" && b.text?.trim()) || [])
    .join("\n\n");

// useCommands are the commands there are now: ones with nothing to do, such as
// summarizing a chat that hasn't begun, aren't there.
function useCommands(): Choice[] {
  const open = useStore((s) => s.open);
  const prefs = useStore((s) => s.app?.prefs);
  const agent = useStore(agentMode);
  const models = useModels();
  const { levels, level } = useEfforts();
  const blocks = open?.blocks ?? [];
  const busy =
    open?.chat.status === "working" || open?.chat.status === "waiting";
  const answer = answered(blocks);
  const only = (when: unknown, ...c: Choice[]) => (when ? c : []);
  const importing = (from: string) => ({
    name: `import ${from}`,
    run: () =>
      void call<string>("skills.import", { text: from }).then(toast, toast),
  });
  return [
    ...only(blocks.length, {
      name: "new",
      also: "clear",
      note: "Start a new chat",
      run: newChat,
    }),
    {
      name: "model",
      note: "Switch models",
      gives: models.map((m) => ({
        name: m.label || m.name,
        checked: m.name === prefs?.model,
        run: () => pickModel(m),
      })),
      other: (name) =>
        void lookUp(name).then(
          ([m]) => (m ? pickModel(m) : toast(`There's no model ${name}`)),
          toast,
        ),
    },
    ...only(levels.length, {
      name: "think",
      note: "Set how hard it thinks",
      gives: levels.map((effort) => ({
        name: effort,
        checked: effort === level,
        run: () => void setPrefs({ effort }),
      })),
    }),
    ...only(blocks.length && !busy, {
      name: "compact",
      note: "Summarize older messages",
      run: () => void call("chat.compact", { id: open!.chat.id }).catch(toast),
    }),
    ...only(answer, {
      name: "copy",
      note: "Copy the last answer",
      run: () => {
        copy(answer);
        toast("Copied");
      },
    }),
    ...only(agent && blocks.length, {
      name: "diff",
      note: "See what changed",
      run: togglePanel,
    }),
    ...only(agent, {
      name: "skills",
      note: "Import skills from Claude or Codex",
      gives: ["claude", "codex"].map(importing),
    }),
  ];
}
