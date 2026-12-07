"use client";

// The environment-backed fields of one tab, edited in a draft with the tab's own save flow.
// Fields change the draft; Save sends the changed ones in one PATCH /api/settings/env (null for
// a field marked "Reset to default"); the api checks every value and answers 400/422 with a
// detail, which lands on the field and keeps the draft.

import { useState } from "react";
import useSWR from "swr";
import { authFetch, authFetchJSON } from "@/lib/auth-fetch";
import { detailOf } from "@/lib/token-series";
import {
  restartBannerLines,
  type UseRuntimeSettingsResult,
} from "@/components/settings/hooks/use-runtime-settings";
import { ENV_FIELDS, type EnvFieldSpec, type TabId } from "@/lib/env-fields";
import { rangeMessage } from "@/lib/env-format";

export const ENV_URL = "/api/settings/env";

export type EnvKind = "int" | "float" | "bool" | "choice" | "str" | "csv";

export interface EnvSetting {
  name: string;
  group: string;
  description: string;
  kind: EnvKind;
  default: string | null;
  minimum: number | null;
  maximum: number | null;
  choices: string[];
  applies: "model-load" | "warden-restart";
  editable: boolean;
  locked_reason: string | null;
  managed_by: string | null;
  secret: boolean;
  environment: string | null;
  saved: string | number | boolean | null;
  in_effect: string | number | boolean | null;
  restart_pending: boolean;
}

export const isOn = (v: unknown) => /^(1|true|yes|on)$/i.test(String(v ?? "").trim());
export const isNum = (s: EnvSetting) => s.kind === "int" || s.kind === "float";
export const tidy = (n: number) => String(Number(n.toFixed(6)));

export type CopyMethod = "standard" | "batched" | "kernel";

export function methodOf(batch: unknown, kernel: unknown): CopyMethod {
  return isOn(kernel) ? "kernel" : isOn(batch) ? "batched" : "standard";
}

/** A raw stored value as the field shows it, in the unit of its label. */
export function displayOf(s: EnvSetting, spec: EnvFieldSpec, raw: unknown): string {
  if (s.kind === "bool") return isOn(raw) ? "true" : "false";
  if (raw === null || raw === undefined || raw === "") return "";
  if (isNum(s)) {
    const n = Number(raw);
    return Number.isNaN(n) ? String(raw) : tidy(n / (spec.factor ?? 1));
  }
  const text = String(raw);
  return spec.alias?.[text] ?? text;
}

/** The value the field starts from: saved, else in effect, else the default. */
export function initialOf(spec: EnvFieldSpec, byName: Map<string, EnvSetting>): string | null {
  const s = byName.get(spec.name);
  if (!s) return null;
  const live = (x: EnvSetting) => x.saved ?? x.in_effect ?? x.default;
  if (spec.composite === "copy-method") {
    const k = byName.get("LMW_KV_COPY_KERNEL");
    return k ? methodOf(live(s), live(k)) : null;
  }
  const raw = s.secret ? null : live(s);
  const shown = displayOf(s, spec, raw);
  return spec.composite === "window-chunk" ? shown || "0" : shown;
}

/** What the field shows once its saved value is cleared: the host file's value, else the default. */
export function defaultOf(spec: EnvFieldSpec, byName: Map<string, EnvSetting>): string {
  const s = byName.get(spec.name);
  if (!s) return "";
  const fallback = (x: EnvSetting) =>
    x.group !== "kv-connector" && !x.secret && x.environment != null && x.environment !== "" ? x.environment : x.default;
  if (spec.composite === "copy-method") {
    const k = byName.get("LMW_KV_COPY_KERNEL");
    return k ? methodOf(fallback(s), fallback(k)) : "standard";
  }
  const shown = displayOf(s, spec, fallback(s));
  return spec.composite === "window-chunk" ? shown || "0" : shown;
}

/** What to send for a typed value, converted to the stored unit. */
export function payloadOf(s: EnvSetting, spec: EnvFieldSpec, draft: string): { value?: unknown; error?: string } {
  const v = draft.trim();
  if (s.kind === "bool") return { value: draft === "true" };
  if (isNum(s)) {
    if (v === "") return s.default === "" ? { value: "" } : { error: "Enter a number." };
    const n = Number(v);
    if (Number.isNaN(n)) return { error: "Enter a number." };
    const factor = spec.factor ?? 1;
    const stored = s.kind === "int" ? Math.round(n * factor) : Number((n * factor).toFixed(6));
    if (s.kind === "int" && factor === 1 && !Number.isInteger(n)) return { error: "Enter a whole number." };
    if ((s.minimum != null && stored < s.minimum) || (s.maximum != null && stored > s.maximum)) {
      return { error: rangeMessage(s.minimum, s.maximum, spec) };
    }
    return { value: stored };
  }
  return { value: v };
}

function windowProblem(v: string, s: EnvSetting, spec: EnvFieldSpec): string | undefined {
  const n = Number(v.trim());
  if (v.trim() === "" || !Number.isInteger(n) || n < 0) return "Enter a whole number, 0 or more.";
  if (s.maximum != null && n > s.maximum) return rangeMessage(s.minimum, s.maximum, { ...spec, unit: "tokens" });
  return undefined;
}

export interface EnvDraft {
  tab: TabId;
  loading: boolean;
  error: unknown;
  byName: Map<string, EnvSetting>;
  /** Fields are editable. */
  editing: boolean;
  saving: boolean;
  valueOf(spec: EnvFieldSpec): string;
  setValue(spec: EnvFieldSpec, v: string): void;
  isReset(name: string): boolean;
  markReset(spec: EnvFieldSpec): void;
  /** Check one field's value now (when it loses focus) and show the plain-words problem. */
  check(spec: EnvFieldSpec): void;
  errors: Record<string, string>;
  /** Primary names of the fields with an unsaved change. */
  dirtyNames: string[];
  /** The restart kinds the last save returned. */
  kinds: string[];
  restartLines: string[];
  clearKinds(): void;
  discard(): void;
  /** PATCH the changed fields; true when nothing is left to save. */
  save(): Promise<boolean>;
}

/** The fields drawn by a tab, one per variable (a composite is drawn once, by its first name). */
function drawn(tab: TabId): EnvFieldSpec[] {
  return ENV_FIELDS.filter((s) => s.tab === tab && !s.readOnly && s.name !== "LMW_KV_COPY_KERNEL");
}

export function useEnvDraft(tab: TabId, opts: { editing: boolean; enabled?: boolean }): EnvDraft {
  const { data, error, isLoading, mutate } = useSWR<{ settings: EnvSetting[] }>(
    opts.enabled === false ? null : ENV_URL,
    authFetchJSON,
    { revalidateOnFocus: false },
  );
  const byName = new Map((data?.settings ?? []).map((s) => [s.name, s]));
  const [values, setValues] = useState<Record<string, string>>({});
  const [resets, setResets] = useState<Set<string>>(new Set());
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [kinds, setKinds] = useState<string[]>([]);
  const [saving, setSaving] = useState(false);

  const specs = drawn(tab);
  const dirtySpecs = specs.filter((spec) => {
    const initial = initialOf(spec, byName);
    if (initial === null) return false;
    return resets.has(spec.name) || (spec.name in values && values[spec.name].trim() !== initial.trim());
  });

  function setValue(spec: EnvFieldSpec, v: string) {
    setValues((o) => ({ ...o, [spec.name]: v }));
    setResets((r) => {
      if (!r.has(spec.name)) return r;
      const n = new Set(r);
      n.delete(spec.name);
      return n;
    });
    setErrors((e) => {
      if (!(spec.name in e)) return e;
      const { [spec.name]: _gone, ...rest } = e;
      void _gone;
      return rest;
    });
  }

  function discard() {
    setValues({});
    setResets(new Set());
    setErrors({});
  }

  async function save(): Promise<boolean> {
    const body: Record<string, unknown> = {};
    const errs: Record<string, string> = {};
    for (const spec of dirtySpecs) {
      const s = byName.get(spec.name);
      if (!s) continue;
      if (resets.has(spec.name)) {
        body[spec.name] = null;
        if (spec.composite === "copy-method") body.LMW_KV_COPY_KERNEL = null;
        continue;
      }
      const v = values[spec.name] ?? "";
      if (spec.composite === "copy-method") {
        body[spec.name] = v !== "standard";
        body.LMW_KV_COPY_KERNEL = v === "kernel";
      } else if (spec.composite === "window-chunk") {
        const problem = windowProblem(v, s, spec);
        if (problem) errs[spec.name] = problem;
        else body[spec.name] = Number(v.trim());
      } else {
        const p = payloadOf(s, spec, v);
        if (p.error) errs[spec.name] = p.error;
        else body[spec.name] = p.value;
      }
    }
    if (Object.keys(errs).length > 0) {
      setErrors(errs);
      return false;
    }
    if (Object.keys(body).length === 0) return true;
    setSaving(true);
    setErrors({});
    try {
      const r = await authFetch(ENV_URL, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!r.ok) {
        let detail = `HTTP ${r.status}`;
        try {
          detail = detailOf(await r.json()) ?? detail;
        } catch {
          /* not JSON */
        }
        const next: Record<string, string> = {};
        for (const part of detail.split("; ")) {
          const hit =
            dirtySpecs.find((sp) => part.includes(sp.name) || (sp.composite === "copy-method" && part.includes("LMW_KV_COPY_KERNEL"))) ??
            dirtySpecs[0];
          if (hit) next[hit.name] = [next[hit.name], part.replace(/^[A-Z][A-Z0-9_]*: /, "")].filter(Boolean).join(" ");
        }
        setErrors(next);
        return false;
      }
      let k: string[] = [];
      try {
        k = ((await r.json()) as { requires_restart_kinds?: string[] }).requires_restart_kinds ?? [];
      } catch {
        /* no body */
      }
      setKinds(k);
      setValues({});
      setResets(new Set());
      await mutate();
      return true;
    } catch (e) {
      const first = dirtySpecs[0];
      if (first) setErrors({ [first.name]: e instanceof Error ? e.message : String(e) });
      return false;
    } finally {
      setSaving(false);
    }
  }

  return {
    tab,
    loading: opts.enabled === false ? false : isLoading || (!data && !error),
    error,
    byName,
    editing: opts.editing,
    saving,
    valueOf: (spec) => values[spec.name] ?? initialOf(spec, byName) ?? "",
    setValue,
    isReset: (name) => resets.has(name),
    markReset: (spec) => {
      setValues((o) => ({ ...o, [spec.name]: defaultOf(spec, byName) }));
      setResets((r) => new Set(r).add(spec.name));
      setErrors((e) => {
        const { [spec.name]: _gone, ...rest } = e;
        void _gone;
        return rest;
      });
    },
    check: (spec) => {
      const s = byName.get(spec.name);
      const initial = initialOf(spec, byName);
      if (!s || initial === null || !(spec.name in values) || resets.has(spec.name)) return;
      if (values[spec.name].trim() === initial.trim()) return;
      const problem =
        spec.composite === "window-chunk"
          ? windowProblem(values[spec.name], s, spec)
          : spec.composite
            ? undefined
            : payloadOf(s, spec, values[spec.name]).error;
      setErrors((e) => {
        const { [spec.name]: _old, ...rest } = e;
        void _old;
        return problem ? { ...rest, [spec.name]: problem } : rest;
      });
    },
    errors,
    dirtyNames: dirtySpecs.map((s) => s.name),
    kinds,
    restartLines: restartBannerLines(kinds.map((k) => (k === "model-load" ? "model-reload" : k))),
    clearKinds: () => setKinds([]),
    discard,
    save,
  };
}

// ---------------------------------------------------------------------------
// One save flow per tab
// ---------------------------------------------------------------------------

/** What SettingsTabShell needs: the runtime hook's lifecycle, with environment fields joined in. */
export interface ShellControls {
  draft: unknown;
  dirty: readonly string[];
  isLoading: boolean;
  error: unknown;
  editing: boolean;
  saving: boolean;
  saveError: string | null;
  restartBanner: string[];
  edit(): void;
  cancel(): void;
  reset(): void;
  save(): Promise<void>;
}

const unique = (xs: string[]) => [...new Set(xs)];

/** A tab with runtime settings: its Edit / Cancel / Save also cover the environment fields.
 *  The environment values are checked and saved first; if they are refused nothing else is sent. */
export function useRuntimeFlow(
  tab: TabId,
  rt: UseRuntimeSettingsResult,
): { env: EnvDraft; controls: ShellControls } {
  const env = useEnvDraft(tab, { editing: rt.editing });
  const controls: ShellControls = {
    draft: rt.draft,
    dirty: [...rt.dirty, ...env.dirtyNames],
    isLoading: rt.isLoading,
    error: rt.error,
    editing: rt.editing,
    saving: rt.saving || env.saving,
    saveError: rt.saveError,
    restartBanner: unique([...env.restartLines, ...rt.restartBanner]),
    edit: () => {
      env.clearKinds();
      rt.edit();
    },
    cancel: () => {
      env.discard();
      rt.cancel();
    },
    reset: () => {
      env.discard();
      rt.reset();
    },
    save: async () => {
      if (env.dirtyNames.length > 0 && !(await env.save())) return;
      if (rt.dirty.length > 0) await rt.save();
      else rt.cancel();
    },
  };
  return { env, controls };
}

/** A tab with environment fields only, on the same Edit / Cancel / Save flow. */
export function useEnvOnlyFlow(tab: TabId): { env: EnvDraft; controls: ShellControls } {
  const [editing, setEditing] = useState(false);
  const env = useEnvDraft(tab, { editing });
  const controls: ShellControls = {
    draft: env.error ? null : env.loading ? null : {},
    dirty: env.dirtyNames,
    isLoading: env.loading,
    error: env.error,
    editing,
    saving: env.saving,
    saveError: null,
    restartBanner: env.restartLines,
    edit: () => {
      env.clearKinds();
      setEditing(true);
    },
    cancel: () => {
      env.discard();
      setEditing(false);
    },
    reset: env.discard,
    save: async () => {
      if (env.dirtyNames.length === 0 || (await env.save())) setEditing(false);
    },
  };
  return { env, controls };
}
