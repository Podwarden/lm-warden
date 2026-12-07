"use client";

// The one row every Settings field wears: label, tags and a short help on the left; the control
// (with its unit after it) on the right. Shared by the environment-backed fields, the runtime
// fields and the Prompt cache controls.

import { useState, type ReactNode } from "react";
import { Mark } from "@/components/kv/parts";
import { groupDigits } from "@/lib/env-format";

export const inputCls =
  "rounded-md border border-chat-rule bg-chat-page px-2.5 py-1.5 text-[13px] text-chat-fg disabled:opacity-45";

/** "after restart" (the api reads it at start) or "next model load". */
export function RestartTag({ kind, testId }: { kind: "warden-restart" | "model-reload"; testId?: string }) {
  return (
    <Mark tone="info" testId={testId}>
      {kind === "warden-restart" ? "after restart" : "next model load"}
    </Mark>
  );
}

export function FieldRow({
  label,
  htmlFor,
  tags,
  help,
  children,
  testId,
  names,
  dirty,
}: {
  label: ReactNode;
  /** Id of the control the label names; leave out when the label names a group. */
  htmlFor?: string;
  tags?: ReactNode;
  help?: ReactNode;
  children: ReactNode;
  testId?: string;
  /** For tests: the variables this row edits. */
  names?: string;
  dirty?: boolean;
}) {
  return (
    <div
      className="grid gap-2 py-3 min-[760px]:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)] min-[760px]:gap-5"
      data-testid={testId}
      data-env-names={names}
      data-dirty={dirty ? "true" : undefined}
    >
      <div>
        <div className="flex flex-wrap items-center gap-2">
          {htmlFor ? (
            <label htmlFor={htmlFor} className="text-[13.5px] font-semibold">
              {label}
            </label>
          ) : (
            <span className="text-[13.5px] font-semibold">{label}</span>
          )}
          {tags}
        </div>
        {help && <p className="m-0 mt-1 text-[12.5px] leading-[1.45] text-chat-muted">{help}</p>}
      </div>
      <div className="min-w-0 space-y-1.5">{children}</div>
    </div>
  );
}

/** An on/off switch with its state in words. The row's label names it. */
export function Switch({
  id,
  checked,
  disabled,
  onChange,
  describedBy,
}: {
  id: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (v: boolean) => void;
  describedBy?: string;
}) {
  return (
    <span className="inline-flex items-center gap-2.5 text-[13px]">
      <span className="relative inline-flex h-5 w-9 flex-none">
        <input
          id={id}
          type="checkbox"
          role="switch"
          aria-checked={checked}
          aria-describedby={describedBy}
          className="peer m-0 h-5 w-9 cursor-pointer appearance-none rounded-full border border-vw-rule-soft bg-chat-surface-2 transition-colors checked:border-vw-live/70 checked:bg-vw-ok-bg focus:outline-none focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-chat-accent disabled:cursor-not-allowed disabled:opacity-50 motion-reduce:transition-none"
          checked={checked}
          disabled={disabled}
          onChange={(e) => onChange(e.target.checked)}
        />
        <span
          aria-hidden="true"
          className="pointer-events-none absolute left-[3px] top-[3px] h-3.5 w-3.5 rounded-full bg-chat-muted transition-transform peer-checked:translate-x-4 peer-checked:bg-vw-live peer-disabled:opacity-50 motion-reduce:transition-none"
        />
      </span>
      <span>{checked ? "On" : "Off"}</span>
    </span>
  );
}

/** A number typed as plain digits. The thousands separators show only while the box is not
 *  being edited, so the cursor never jumps. */
export function NumberBox({
  id,
  value,
  placeholder,
  disabled,
  onChange,
  onBlur,
  label,
  decimal,
  className,
}: {
  id?: string;
  value: string;
  placeholder?: string;
  disabled?: boolean;
  onChange: (v: string) => void;
  onBlur?: () => void;
  label?: string;
  decimal?: boolean;
  className?: string;
}) {
  const [focused, setFocused] = useState(false);
  return (
    <input
      id={id}
      type="text"
      aria-label={label}
      inputMode={decimal ? "decimal" : "numeric"}
      autoComplete="off"
      value={focused ? value : groupDigits(value)}
      placeholder={placeholder ? groupDigits(placeholder) : undefined}
      disabled={disabled}
      onFocus={() => setFocused(true)}
      onBlur={() => {
        setFocused(false);
        onBlur?.();
      }}
      onChange={(e) => onChange(e.target.value.replace(/,/g, ""))}
      className={`${className ?? "w-[140px]"} text-right tabular-nums ${inputCls}`}
    />
  );
}
