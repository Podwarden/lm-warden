"use client";

import { FieldRow, inputCls } from "@/components/settings/field-row";
import { RUNTIME_HINTS } from "@/lib/settings-hints";
import type {
  Draft,
  RuntimeKey,
} from "@/components/settings/hooks/use-runtime-settings";

// ---------------------------------------------------------------------------
// HomePageField — what the instance's address (`/`) shows (spec 2026-11-04).
// An Off / Built-in radio, plus what Off answers (the console, or a 404).
// A mode this control does not offer (an edition's own) is left untouched:
// neither radio is checked and the off action stays editable only for Off.
// ---------------------------------------------------------------------------

interface Props {
  draft: Draft;
  setField: <K extends RuntimeKey>(k: K, v: Draft[K]) => void;
  disabled: boolean;
}

const MODES = [
  { value: "off", label: "Off" },
  { value: "builtin", label: "Built-in" },
] as const;

const OFF_ACTIONS = [
  { value: "console", label: "Open the console" },
  { value: "404", label: "Not found (404)" },
] as const;

export function HomePageField({ draft, setField, disabled }: Props) {
  const modeHint = RUNTIME_HINTS.home_page_mode;
  const actionHint = RUNTIME_HINTS.home_page_off_action;
  return (
    <>
      <FieldRow label={modeHint.label} help={<span id="home-page-mode-hint">{modeHint.hint}</span>}>
        <fieldset className="m-0 border-0 p-0" disabled={disabled}>
          <div className="flex gap-4" role="radiogroup" aria-label={modeHint.label} aria-describedby="home-page-mode-hint">
            {MODES.map((m) => (
              <label key={m.value} className="flex cursor-pointer items-center gap-2 text-[13px]">
                <input
                  type="radio"
                  name="home_page_mode"
                  value={m.value}
                  checked={draft.home_page_mode === m.value}
                  onChange={() => setField("home_page_mode", m.value)}
                  className="accent-[rgb(var(--vw-btn))]"
                />
                {m.label}
              </label>
            ))}
          </div>
        </fieldset>
      </FieldRow>
      <FieldRow
        label={actionHint.label}
        htmlFor="home-page-off-action"
        help={<span id="home-page-off-action-hint">{actionHint.hint}</span>}
      >
        <select
          id="home-page-off-action"
          aria-describedby="home-page-off-action-hint"
          className={inputCls}
          value={draft.home_page_off_action}
          disabled={disabled || draft.home_page_mode !== "off"}
          onChange={(e) => setField("home_page_off_action", e.target.value)}
        >
          {OFF_ACTIONS.map((a) => (
            <option key={a.value} value={a.value}>
              {a.label}
            </option>
          ))}
        </select>
      </FieldRow>
    </>
  );
}
