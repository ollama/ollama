type KeyboardTarget = EventTarget & {
  tagName?: string;
  isContentEditable?: boolean;
};

function isEditableTarget(target: EventTarget | null) {
  if (!target || typeof target !== "object") {
    return false;
  }

  const { tagName, isContentEditable } = target as KeyboardTarget;
  return (
    isContentEditable === true || tagName === "INPUT" || tagName === "TEXTAREA"
  );
}

export function preventPageSelectAll(event: KeyboardEvent) {
  const isSelectAll =
    (event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "a";

  if (isSelectAll && !isEditableTarget(event.target)) {
    event.preventDefault();
  }
}

// A restored textarea initially has its caret at zero. Page-level typing and
// paste resume at the end, while editing inside the field keeps the selection.
export function focusComposerFromPage(
  field: HTMLTextAreaElement | null,
  source: HTMLElement,
) {
  if (
    !field ||
    field.disabled ||
    field.readOnly ||
    field === field.ownerDocument.activeElement ||
    source.isContentEditable ||
    source.closest(
      'input, textarea, select, [role="combobox"], [role="dialog"], [role="menu"], [role="textbox"]',
    )
  )
    return;
  field.focus({ preventScroll: true });
  field.setSelectionRange(field.value.length, field.value.length);
}
