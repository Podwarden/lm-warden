"use client";

// One checkbox-switch for prompt shaping (#363). Its label names the feature, so checked
// means shaping is ON. The holder and admin key fields in the API are "off" switches
// (`prompt_shaping_off`); the callers invert them, this component never sees the inversion.

import { useId, type ReactNode } from "react";

export function PromptShapingSwitch({
  label,
  help,
  checked,
  disabled,
  note,
  onChange,
}: {
  label: string;
  help?: ReactNode;
  checked: boolean;
  disabled?: boolean;
  /** Why it cannot be changed, shown under the help text. */
  note?: ReactNode;
  onChange: (on: boolean) => void;
}) {
  const id = useId();
  return (
    <div data-testid="prompt-shaping-switch">
      <div className="flex items-center gap-2.5">
        <input
          id={id}
          type="checkbox"
          checked={checked}
          disabled={disabled}
          onChange={(e) => {
            if (!disabled) onChange(e.target.checked);
          }}
          className="accent-[rgb(var(--vw-btn))] disabled:opacity-45"
        />
        <label htmlFor={id} className="text-[13px] text-chat-muted">
          {label}
        </label>
      </div>
      {help && <p className="m-0 mt-1 text-[12px] leading-[1.45] text-chat-dim">{help}</p>}
      {note && <p className="m-0 mt-1 text-[12px] leading-[1.45] text-chat-muted">{note}</p>}
    </div>
  );
}
