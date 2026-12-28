import * as React from "react";

export interface SliderProps {
  label?: string;
  options?: { value: number; label: string }[];
  value?: number;
  onChange?: (value: number) => void;
  className?: string;
  disabled?: boolean;
}

const Slider = React.forwardRef<HTMLDivElement, SliderProps>(
  (
    {
      label,
      options = [],
      value = 0,
      onChange,
      disabled = false,
      className = "",
    },
    ref,
  ) => {
    const [drag, setDrag] = React.useState<number | null>(null);
    if (!options.length) return null;
    const current = options.reduce(
      (best, option, index) =>
        Math.abs(option.value - value) < Math.abs(options[best].value - value)
          ? index
          : best,
      0,
    );
    const index = drag ?? current;
    const commit = (next: number) => {
      setDrag(null);
      if (!disabled && options[next].value !== value)
        onChange?.(options[next].value);
    };
    return (
      <div
        className={`space-y-1 ${disabled ? "opacity-50" : ""} ${className}`}
        ref={ref}
      >
        <input
          type="range"
          min={0}
          max={options.length - 1}
          step={1}
          disabled={disabled}
          aria-label={label}
          aria-valuetext={options[index].label}
          value={index}
          className="block h-6 w-full enabled:cursor-pointer accent-blue-600 dark:accent-blue-500"
          onPointerDown={(event) => {
            if (event.button !== 0 || disabled) return;
            // WebKit's native thumb must keep pointer capture during a drag.
            event.currentTarget.focus({ preventScroll: true });
            setDrag(index);
          }}
          onChange={(e) => {
            const next = e.currentTarget.valueAsNumber;
            if (drag === null) commit(next);
            else setDrag(next);
          }}
          onPointerUp={(e) => {
            if (drag !== null) commit(e.currentTarget.valueAsNumber);
          }}
          onPointerCancel={() => setDrag(null)}
          onBlur={() => setDrag(null)}
        />
        <div className="flex items-center justify-between">
          {options.map((option, i) => (
            <button
              type="button"
              key={option.value}
              disabled={disabled}
              className="inline-flex h-6 w-6 items-center justify-center text-xs tabular-nums text-neutral-500 hover:text-neutral-900 aria-pressed:text-blue-600 aria-pressed:font-medium dark:text-neutral-400 dark:hover:text-white dark:aria-pressed:text-blue-400"
              aria-pressed={i === index}
              onClick={() => commit(i)}
            >
              {option.label}
            </button>
          ))}
        </div>
      </div>
    );
  },
);

Slider.displayName = "Slider";

export { Slider };
