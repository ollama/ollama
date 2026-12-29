import { Transition } from "@headlessui/react";
import { matchingSkills } from "@/lib/skillCommand";
import { useEffect, useRef, useState, type RefObject } from "react";
import { CommandLineIcon, ArrowPathIcon } from "@heroicons/react/24/outline";
import { useComposerMenu } from "@/hooks/useComposerMenu";
import { useSkills } from "@/hooks/useSkills";

export function SkillPicker({
  onPick,
  active,
  remote,
  prefix,
  composer,
}: {
  onPick: (name: string) => void;
  active?: string;
  remote: boolean;
  prefix?: string;
  composer: RefObject<HTMLTextAreaElement | null>;
}) {
  const [inline, setInline] = useState(false);
  const { dropdownRef, isOpen, setIsOpen, menuProps, panel } = useComposerMenu(
    () => composer.current?.focus({ preventScroll: true }),
    inline,
  );
  const [query, setQuery] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const [selected, setSelected] = useState(0);
  const { data = [], isLoading, isError, refetch } = useSkills(isOpen);
  const matches = isOpen || panel ? matchingSkills(data, query, inline) : [];
  const chosen = Math.min(selected, Math.max(0, matches.length - 1));
  useEffect(() => {
    if (prefix === undefined) {
      if (inline) setIsOpen(false);
      return;
    }
    if (document.activeElement !== composer.current) return;
    setInline(true);
    setQuery(prefix);
    setSelected(0);
    setIsOpen(true);
  }, [prefix, composer, setIsOpen, inline]);
  useEffect(() => {
    list.current?.children[chosen]?.scrollIntoView({ block: "nearest" });
  }, [chosen, isOpen, query]);

  useEffect(() => {
    if (!isOpen) return;
    const field: HTMLElement | null = inline ? composer.current : input.current;
    if (!field) return;
    function navigate(event: KeyboardEvent) {
      if (
        event.isComposing ||
        event.shiftKey ||
        event.metaKey ||
        event.ctrlKey ||
        event.altKey
      )
        return;
      if (
        (event.key === "Enter" || (inline && event.key === "Tab")) &&
        matches[chosen]
      ) {
        event.preventDefault();
        event.stopPropagation();
        pick(matches[chosen].name);
      } else if (
        matches.length &&
        (event.key === "ArrowUp" || event.key === "ArrowDown")
      ) {
        event.preventDefault();
        event.stopPropagation();
        setSelected(
          (chosen + (event.key === "ArrowDown" ? 1 : -1) + matches.length) %
            matches.length,
        );
      }
    }
    field.addEventListener("keydown", navigate);
    return () => field.removeEventListener("keydown", navigate);
  });

  function pick(name: string) {
    onPick(name);
    setIsOpen(false);
  }
  return (
    <div ref={dropdownRef} className="relative">
      <button
        type="button"
        className={active ? "text-blue-500" : ""}
        title="Skills"
        aria-label="Skills"
        aria-expanded={isOpen}
        onClick={() => {
          setInline(false);
          setSelected(0);
          setQuery("");
          setIsOpen(!isOpen);
        }}
      >
        <CommandLineIcon className="size-5 stroke-[1.7]" />
      </button>
      <Transition
        {...menuProps}
        aria-label="Global skills"
        className="composer-menu absolute z-50 flex w-80 flex-col rounded-xl border border-neutral-200 bg-white p-1 text-sm text-neutral-800 shadow-lg dark:border-white/10 dark:bg-neutral-800 dark:text-white"
      >
        <div className="flex items-center px-2.5 py-1">
          <h3 className="font-semibold">Skills</h3>
          <button
            type="button"
            className="ml-auto rounded-md p-1 hover:bg-neutral-500/10"
            title="Refresh skills"
            onClick={() => void refetch()}
          >
            <ArrowPathIcon className="size-4" />
          </button>
        </div>
        {!inline && (
          <input
            ref={input}
            data-menu-search=""
            placeholder="Find a skill"
            spellCheck={false}
            autoCorrect="off"
            autoCapitalize="off"
            aria-label="Find a skill"
            className="mx-1 mb-1 rounded-lg bg-neutral-500/10 p-2 outline-none"
            value={query}
            onChange={(event) => {
              setSelected(0);
              setQuery(event.target.value);
            }}
          />
        )}
        <div ref={list} className="min-h-0 overflow-y-auto overscroll-contain">
          {matches.map((skill, index) => (
            <button
              type="button"
              aria-current={chosen === index}
              onPointerMove={() => {
                if (index !== chosen) setSelected(index);
              }}
              className="block w-full min-w-0 text-left px-2.5 py-2 hover:bg-neutral-500/10 aria-current:bg-neutral-500/15 rounded-lg"
              key={skill.name}
              onClick={() => pick(skill.name)}
            >
              <span className="block font-medium truncate">/{skill.name}</span>
              <span className="line-clamp-2 text-xs text-neutral-500 dark:text-neutral-400">
                {skill.description}
              </span>
            </button>
          ))}
          {!matches.length && (
            <p className="p-3 text-xs">
              {isLoading
                ? "Loading…"
                : isError
                  ? "Couldn’t read skills."
                  : data.length
                    ? "No matching skills."
                    : "Add SKILL.md inside a skill folder in ~/.agents/skills."}
            </p>
          )}
        </div>
        <div className="px-2.5 pt-2 pb-1 text-xs text-neutral-500 dark:text-neutral-400">
          {remote
            ? "Sharing a skill with Cloud requires confirmation."
            : "Applies to your next message only."}
        </div>
      </Transition>
    </div>
  );
}
