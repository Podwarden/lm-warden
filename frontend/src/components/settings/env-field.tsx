"use client";

// Environment-backed settings drawn as normal, labelled fields (GET/PATCH /api/settings/env).
//
// The fields of a tab edit a shared draft (`useEnvDraft`); the tab's own Save sends the changes.
// A field shows its value in the unit its label uses and converts to the stored unit on save.
// "Reset to default" marks a saved value to be cleared on Save, which drops it so the host file
// (or the default) applies again. The api's refusal shows under the field.

import { createContext, useContext, useState, type ReactNode } from "react";
import { Skeleton } from "@/components/ui/skeleton";
import { SettingSection } from "@/components/settings/setting-section";
import { Mark } from "@/components/kv/parts";
import { FieldRow, NumberBox, Switch, inputCls } from "@/components/settings/field-row";
import { fieldsOf, type EnvFieldSpec } from "@/lib/env-fields";
import { groupDigits } from "@/lib/env-format";
import {
  isNum,
  isOn,
  methodOf,
  tidy,
  type CopyMethod,
  type EnvDraft,
  type EnvSetting,
} from "@/components/settings/use-env-draft";

const EnvCtx = createContext<EnvDraft | null>(null);

export function EnvTab({ env, children }: { env: EnvDraft; children: ReactNode }) {
  return <EnvCtx.Provider value={env}>{children}</EnvCtx.Provider>;
}

function useEnv(): EnvDraft {
  const c = useContext(EnvCtx);
  if (!c) throw new Error("EnvSection must be inside EnvTab");
  return c;
}

// ---------------------------------------------------------------------------
// The frame every editable field wears
// ---------------------------------------------------------------------------

function Frame({
  spec,
  settings,
  control,
}: {
  spec: EnvFieldSpec;
  settings: EnvSetting[];
  control: ReactNode;
}) {
  const env = useEnv();
  const afterRestart = settings.some((s) => s.applies === "warden-restart");
  const pending = settings.some((s) => s.restart_pending);
  const fromHost = settings.some(
    (s) => s.group !== "kv-connector" && s.saved == null && s.environment != null && s.environment !== "",
  );
  const marked = env.isReset(spec.name);
  const canReset = settings.some((s) => s.saved != null) && !marked;
  const error = env.errors[spec.name];
  return (
    <FieldRow
      testId={`env-row-${spec.name}`}
      names={settings.map((s) => s.name).join(" ")}
      label={spec.label}
      htmlFor={`env-${spec.name}`}
      help={spec.help}
      tags={
        <>
          {afterRestart && (
            <Mark tone="info" testId={`env-after-restart-${spec.name}`}>
              after restart
            </Mark>
          )}
          {pending && (
            <Mark tone="warn" testId={`env-restart-${spec.name}`}>
              restart needed
            </Mark>
          )}
          {fromHost && (
            <Mark tone="idle" testId={`env-host-${spec.name}`}>
              from the host file
            </Mark>
          )}
        </>
      }
    >
      <div className="flex flex-wrap items-center gap-3">
        {control}
        {canReset && (
          <button
            type="button"
            data-testid={`env-reset-${spec.name}`}
            disabled={!env.editing || env.saving}
            onClick={() => env.markReset(spec)}
            className="bg-transparent p-0 text-[12px] text-chat-accent underline-offset-2 hover:underline disabled:cursor-not-allowed disabled:opacity-45"
          >
            Reset to default
          </button>
        )}
      </div>
      {marked && (
        <p className="m-0 text-[12px] text-chat-muted" data-testid={`env-reset-note-${spec.name}`}>
          Goes back to the default when you save.
        </p>
      )}
      {error && (
        <p role="alert" className="m-0 text-[12.5px] text-vw-danger-fg" data-testid={`env-error-${spec.name}`}>
          {error}
        </p>
      )}
    </FieldRow>
  );
}

// ---------------------------------------------------------------------------
// Fields
// ---------------------------------------------------------------------------

function PlainField({ spec, s }: { spec: EnvFieldSpec; s: EnvSetting }) {
  const env = useEnv();
  const draft = env.valueOf(spec);
  const off = !env.editing || env.saving;
  const id = `env-${spec.name}`;
  const set = (v: string) => env.setValue(spec, v);

  let control: ReactNode;
  if (s.kind === "bool") {
    control = <Switch id={id} checked={draft === "true"} disabled={off} onChange={(v) => set(v ? "true" : "false")} />;
  } else if (spec.options || s.kind === "choice") {
    const opts = spec.options ?? s.choices.map((c) => ({ value: c, label: c }));
    control = (
      <select id={id} value={draft} disabled={off} onChange={(e) => set(e.target.value)} className={inputCls}>
        {!opts.some((o) => o.value === draft) && <option value={draft}>{draft || "(unset)"}</option>}
        {opts.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    );
  } else if (isNum(s)) {
    const f = spec.factor ?? 1;
    control = (
      <span className="inline-flex items-center gap-2">
        <NumberBox
          id={id}
          value={draft}
          placeholder={s.default ? tidy(Number(s.default) / f) : undefined}
          disabled={off}
          onChange={set}
          onBlur={() => env.check(spec)}
          decimal={s.kind === "float" || f !== 1}
        />
        {spec.unit && <span className="text-[12.5px] text-chat-muted">{spec.unit}</span>}
      </span>
    );
  } else {
    control = (
      <input
        id={id}
        type="text"
        autoComplete="off"
        value={draft}
        placeholder={spec.blank ?? s.default ?? undefined}
        disabled={off}
        onChange={(e) => set(e.target.value)}
        className={`w-full max-w-[360px] ${inputCls}`}
      />
    );
  }
  return <Frame spec={spec} settings={[s]} control={control} />;
}

const WINDOW_PRESETS = [0, 256, 512, 1024, 2048];

/** Sliding-window chunk: Off (0), a preset, or a custom number of tokens. */
function WindowChunkField({ spec, s }: { spec: EnvFieldSpec; s: EnvSetting }) {
  const env = useEnv();
  const value = env.valueOf(spec);
  const off = !env.editing || env.saving;
  // Custom stays chosen while the number happens to equal a preset.
  const [forced, setForced] = useState(false);
  const custom = forced || !WINDOW_PRESETS.includes(Number(value));
  const control = (
    <span className="inline-flex flex-wrap items-center gap-2">
      <select
        id={`env-${spec.name}`}
        value={custom ? "custom" : value}
        disabled={off}
        onChange={(e) => {
          if (e.target.value === "custom") setForced(true);
          else {
            setForced(false);
            env.setValue(spec, e.target.value);
          }
        }}
        className={inputCls}
      >
        {WINDOW_PRESETS.map((n) => (
          <option key={n} value={String(n)}>
            {n === 0 ? "Off" : `Every ${n.toLocaleString("en-US")} tokens`}
          </option>
        ))}
        <option value="custom">Custom</option>
      </select>
      {custom && (
        <span className="inline-flex items-center gap-2">
          <NumberBox
            label="Custom number of tokens"
            value={value}
            disabled={off}
            onChange={(v) => env.setValue(spec, v)}
            onBlur={() => env.check(spec)}
            decimal={false}
          />
          <span className="text-[12.5px] text-chat-muted">tokens</span>
        </span>
      )}
    </span>
  );
  return <Frame spec={spec} settings={[s]} control={control} />;
}


const COPY_LABEL: Record<CopyMethod, string> = {
  standard: "Standard",
  batched: "Batched",
  kernel: "GPU kernel",
};

/** Copy method: one choice over two switches (LMW_KV_COPY_BATCH, LMW_KV_COPY_KERNEL). */
function CopyMethodField({ spec, batch, kernel }: { spec: EnvFieldSpec; batch: EnvSetting; kernel: EnvSetting }) {
  const env = useEnv();
  const value = (env.valueOf(spec) || methodOf(false, false)) as CopyMethod;
  const control = (
    <select
      id={`env-${spec.name}`}
      value={value}
      disabled={!env.editing || env.saving}
      onChange={(e) => env.setValue(spec, e.target.value)}
      className={inputCls}
    >
      {(Object.keys(COPY_LABEL) as CopyMethod[]).map((m) => (
        <option key={m} value={m}>
          {COPY_LABEL[m]}
        </option>
      ))}
    </select>
  );
  return <Frame spec={spec} settings={[batch, kernel]} control={control} />;
}

/** A value set on the host: shown with the reason and the variable name in small print. */
function ReadOnlyField({ spec, s }: { spec: EnvFieldSpec; s: EnvSetting }) {
  let value: string;
  if (s.secret) value = s.environment || s.in_effect ? "set" : "not set";
  else {
    const raw = s.in_effect ?? s.environment ?? s.default;
    const text = raw === null || raw === undefined ? "" : String(raw);
    value = spec.flag ? (isOn(text) ? "On" : "Off") : text || "not set";
  }
  return (
    <FieldRow testId={`env-row-${spec.name}`} names={spec.name} label={spec.label} help={spec.help}>
      <p className="m-0 break-all text-[13px]" data-testid={`env-value-${spec.name}`}>
        {value}
      </p>
      <p className="m-0 text-[11.5px] text-chat-muted" data-testid={`env-locked-${spec.name}`}>
        {spec.reason ?? s.locked_reason ?? "Set on the host."} <span className="!font-mono">{spec.name}</span>
      </p>
    </FieldRow>
  );
}

function Field({ spec }: { spec: EnvFieldSpec }) {
  const { byName } = useEnv();
  const s = byName.get(spec.name);
  if (!s) return null;
  if (spec.readOnly || !s.editable) return <ReadOnlyField spec={spec} s={s} />;
  if (spec.composite === "window-chunk") return <WindowChunkField spec={spec} s={s} />;
  if (spec.composite === "copy-method") {
    if (spec.name !== "LMW_KV_COPY_BATCH") return null;
    const kernel = byName.get("LMW_KV_COPY_KERNEL");
    return kernel ? <CopyMethodField spec={spec} batch={s} kernel={kernel} /> : null;
  }
  return <PlainField spec={spec} s={s} />;
}

// ---------------------------------------------------------------------------
// A section of fields
// ---------------------------------------------------------------------------

export function EnvSection({
  id,
  title,
  subtitle,
  plain,
  children,
}: {
  id: string;
  title: string;
  subtitle?: string;
  /** A heading and rows, with no card (inside a collapsed block). */
  plain?: boolean;
  /** Runtime fields of the same section, drawn before the environment-backed ones. */
  children?: ReactNode;
}) {
  const { tab, loading, error } = useEnv();
  const specs = fieldsOf(tab, id);
  const ordered = [...specs.filter((s) => !s.readOnly), ...specs.filter((s) => s.readOnly)];
  const body =
    !loading && !error && ordered.length === 0 ? null : loading ? (
      <Skeleton className="h-10 w-full" />
    ) : error ? (
      <p role="alert" className="m-0 text-[12.5px] text-vw-danger-fg">
        Could not load these settings.
      </p>
    ) : (
      <div className="divide-y divide-chat-rule" data-testid={`env-section-${tab}-${id}`}>
        {ordered.map((s) => (
          <Field key={s.name} spec={s} />
        ))}
      </div>
    );
  if (plain) {
    return (
      <div className="space-y-1">
        <h4 className="m-0 text-[13.5px] font-semibold">{title}</h4>
        {subtitle && <p className="m-0 text-[12.5px] text-chat-muted">{subtitle}</p>}
        {children}
        {body}
      </div>
    );
  }
  return (
    <SettingSection title={title} subtitle={subtitle}>
      {children}
      {body}
    </SettingSection>
  );
}
