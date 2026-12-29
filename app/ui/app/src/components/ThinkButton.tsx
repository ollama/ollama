import { Transition } from "@headlessui/react";
import {
  LightBulbIcon,
  ChevronDownIcon,
  CheckIcon,
} from "@heroicons/react/24/outline";
import { useComposerMenu } from "@/hooks/useComposerMenu";
import type { ReasoningOptions, ReasoningValue } from "@/api";
import { reasoningLabel } from "@/lib/reasoning";

export interface ReasoningControl {
  options: ReasoningOptions;
  value: ReasoningValue;
  onChange: (level?: ReasoningValue) => void;
  customized: boolean;
}

export function ReasoningButtons({
  control,
  onSelect,
}: {
  control: ReasoningControl;
  onSelect?: () => void;
}) {
  const { options, value, onChange } = control;
  return (
    <div
      role="group"
      aria-label="Reasoning"
      className={
        onSelect
          ? ""
          : "flex flex-wrap gap-0.5 rounded-lg bg-neutral-500/10 p-0.5"
      }
    >
      {options.values.map((level) => (
        <button
          type="button"
          className={
            onSelect
              ? "hover:bg-neutral-500/10"
              : "min-h-7 min-w-12 flex-1 truncate rounded-md px-2 text-xs font-medium text-neutral-500 hover:text-neutral-950 aria-pressed:bg-white aria-pressed:text-neutral-950 aria-pressed:shadow-sm dark:text-neutral-400 dark:hover:text-white dark:aria-pressed:bg-neutral-600 dark:aria-pressed:text-white"
          }
          key={JSON.stringify(level)}
          aria-pressed={level === value}
          title={reasoningLabel(level)}
          onClick={() => {
            if (level !== value) onChange(level);
            onSelect?.();
          }}
        >
          {reasoningLabel(level)}
          {onSelect && level === value && <CheckIcon className="ml-auto" />}
        </button>
      ))}
    </div>
  );
}

export function ThinkButton({ control }: { control: ReasoningControl }) {
  const { dropdownRef, isOpen, setIsOpen, menuProps } = useComposerMenu();
  const label = reasoningLabel(control.value);
  return (
    <div ref={dropdownRef} className="relative">
      <button
        type="button"
        title={`Reasoning · ${label}`}
        aria-label={`Reasoning · ${label}`}
        aria-expanded={isOpen}
        className={`reasoning-control w-auto! h-9 gap-1.5 px-2 text-sm ${control.value === false ? "" : "text-blue-600 dark:text-blue-400"}`}
        onClick={() => setIsOpen(!isOpen)}
      >
        <LightBulbIcon className="size-[18px]" />
        <span className="max-w-20 truncate">{label}</span>
        <ChevronDownIcon className="size-3" />
      </button>
      <Transition
        {...menuProps}
        className="composer-menu action-menu absolute w-44 overflow-y-auto"
      >
        <p className="px-2.5 py-2 text-xs font-medium text-neutral-500 dark:text-neutral-400">
          Reasoning
        </p>
        <ReasoningButtons control={control} onSelect={() => setIsOpen(false)} />
        {control.customized && (
          <button
            type="button"
            className="border-t border-neutral-500/15 text-xs hover:bg-neutral-500/10"
            onClick={() => {
              control.onChange();
              setIsOpen(false);
            }}
          >
            Use default
          </button>
        )}
      </Transition>
    </div>
  );
}
