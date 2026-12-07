"use client";

// Settings, "Prompt cache" tab (owner, 2026-11-22: its own tab). Three sections:
// - Store size (kv_store_ram_gib, kv_store_nvme_dir, kv_store_nvme_cap_gb): read when the
//   warden starts, so the section carries the restart chip.
// - What gets dropped first (kv_evict_policy lru | fair, kv_idle_ram_min, kv_idle_nvme_h):
//   applies now, pushed to the store. The idle times act only under fair share, so under
//   oldest first they are disabled and say why.
// - Making room early (kv_ram_high_pct / kv_ram_low_pct / kv_nvme_high_pct / kv_nvme_low_pct):
//   applies now. Past the high mark the store drops parts in the background down to the low
//   mark; a high mark of 100 turns it off for that tier. The low mark must be below the high.
// - New keys (kv_isolation_default sharing | isolated): applies now, to new keys only.
// - Fields an Enterprise build adds (ee.promptCacheFields, e.g. disk compression) get a section
//   of their own, with the restart chip.
// Edited in place; Save sends only what changed, Discard drops the edits.

import { useEffect, useState, type ReactNode } from "react";
import useSWR, { useSWRConfig } from "swr";
import { authFetch, authFetchJSON } from "@/lib/auth-fetch";
import { detailOf } from "@/lib/token-series";
import { Skeleton } from "@/components/ui/skeleton";
import { btn } from "@/components/tokens/detail/styles";
import { Mark } from "@/components/kv/parts";
import { PromptShapingSwitch } from "@/components/kv/prompt-shaping-switch";
import { cn } from "@/lib/utils";
import { fmtGiB, fmtGB, sinceAgo, type KvUsage } from "@/lib/kv";
import ee from "@/lib/extensions";
import { useEdition, hasFeature } from "@/lib/edition";
import { FieldRow, NumberBox, RestartTag } from "@/components/settings/field-row";
import { EnvTab, EnvSection } from "@/components/settings/env-field";
import { useEnvDraft, type EnvDraft } from "@/components/settings/use-env-draft";

const RUNTIME = "/api/settings/runtime";

type Key =
  | "kv_store_ram_gib"
  | "kv_store_nvme_dir"
  | "kv_store_nvme_cap_gb"
  | "kv_evict_policy"
  | "kv_idle_ram_min"
  | "kv_idle_nvme_h"
  | "kv_ram_high_pct"
  | "kv_ram_low_pct"
  | "kv_nvme_high_pct"
  | "kv_nvme_low_pct"
  | "kv_isolation_default"
  | "prompt_shaping";

// The core keys, then whatever an extension adds: the draft is keyed by string.
type Draft = Record<string, string>;

const DEFAULTS: Draft = {
  kv_store_ram_gib: "16",
  kv_store_nvme_dir: "",
  kv_store_nvme_cap_gb: "250",
  kv_evict_policy: "lru",
  kv_idle_ram_min: "120",
  kv_idle_nvme_h: "168",
  kv_ram_high_pct: "90",
  kv_ram_low_pct: "80",
  kv_nvme_high_pct: "90",
  kv_nvme_low_pct: "80",
  kv_isolation_default: "sharing",
  // "true" = on; the key is absent until someone saves it, which reads as on.
  prompt_shaping: "true",
};
const BOOLEAN: string[] = ["prompt_shaping"];
const CORE_KEYS = Object.keys(DEFAULTS) as Key[];
const NUMERIC: string[] = [
  "kv_store_ram_gib",
  "kv_store_nvme_cap_gb",
  "kv_idle_ram_min",
  "kv_idle_nvme_h",
  "kv_ram_high_pct",
  "kv_ram_low_pct",
  "kv_nvme_high_pct",
  "kv_nvme_low_pct",
];

/** The two marks of one tier checked as the api checks them: whole numbers, high 50 to 100,
 *  low 1 to 99, and low below high unless high is 100 (off). Null when fine. */
export function watermarkError(high: string, low: string): string | null {
  const h = high.trim();
  const l = low.trim();
  if (!/^\d+$/.test(h) || !/^\d+$/.test(l)) return "Both marks are whole numbers.";
  const hn = Number(h);
  const ln = Number(l);
  if (hn < 50 || hn > 100) return "The high mark is between 50 and 100.";
  if (ln < 1 || ln > 99) return "The low mark is between 1 and 99.";
  if (hn < 100 && ln >= hn) return "The low mark must be below the high mark.";
  return null;
}

function fromRuntime(
  r: Record<string, string | null | undefined>,
  keys: string[] = CORE_KEYS,
  defaults: Record<string, string> = DEFAULTS,
): Draft {
  const out: Draft = { ...defaults };
  for (const k of keys) {
    const v = r[k];
    if (v != null && v !== "") out[k] = String(v);
  }
  return out;
}

/** One running engine's tier, as GET /api/system/kv-store lists it per model. */
export interface KvModelTier {
  state: "on" | "unavailable" | "reattaching" | "off_until_reload";
  reason: string | null;
  generation: number | null;
}

/** What the tab says of an engine whose tier is not simply on. */
export const TIER_LABEL: Record<string, string> = {
  reattaching: "attaching to the restarted store again",
  off_until_reload: "tier off until the model is reloaded",
  unavailable: "the store is not answering",
};

interface KvStoreStatus {
  models?: Record<string, KvModelTier>;
  daemon: {
    healthy: boolean;
    generation: number;
    ram_requested_bytes: number | null;
    ram_granted_bytes: number | null;
    /** Why there is no RAM pool (e.g. it does not fit /dev/shm), null when fine. */
    pool_error?: string | null;
    /** Why the disk tier is off (e.g. the folder is on the root disk), null when fine. */
    nvme_error?: string | null;
    nvme_cap_effective_bytes?: number | null;
    /** Why the disk cap in force is under the setting, null when it is not. */
    nvme_cap_note?: string | null;
  };
}

function GuardNote({ testId, children }: { testId: string; children: ReactNode }) {
  return (
    <p className="m-0 mt-1.5 break-words text-[12.5px] text-amber-300" data-testid={testId}>
      {children}
    </p>
  );
}

function Section({ title, sub, children }: { title: string; sub?: string; children: ReactNode }) {
  return (
    <section className="rounded-xl border border-vw-rule-soft/70 bg-chat-surface/55 px-4 py-3.5">
      <div className="border-b border-chat-rule pb-2.5">
        <h3 className="m-0 text-[15px] font-semibold">{title}</h3>
        {sub && <p className="m-0 mt-0.5 text-[12.5px] text-chat-muted">{sub}</p>}
      </div>
      <div className="divide-y divide-chat-rule">{children}</div>
    </section>
  );
}

function Field({
  id,
  label,
  help,
  restart,
  children,
}: {
  id?: string;
  label: string;
  help?: ReactNode;
  /** The api reads it at start. */
  restart?: boolean;
  children: ReactNode;
}) {
  return (
    <FieldRow label={label} htmlFor={id} help={help} tags={restart ? <RestartTag kind="warden-restart" /> : null}>
      {children}
    </FieldRow>
  );
}

function NumberInput({ id, value, unit, disabled, onChange }: { id: string; value: string; unit: string; disabled?: boolean; onChange: (v: string) => void }) {
  return (
    <span className="inline-flex items-center gap-2">
      <NumberBox id={id} value={value} disabled={disabled} onChange={onChange} className="w-[110px]" />
      <span className="text-[12.5px] text-chat-muted">{unit}</span>
    </span>
  );
}

function Choice<T extends string>({
  name,
  label,
  value,
  options,
  onChange,
}: {
  name: string;
  /** The group's accessible name. */
  label: string;
  value: T;
  options: { v: T; title: ReactNode; help: string }[];
  onChange: (v: T) => void;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="grid gap-2 min-[700px]:grid-cols-2">
      {options.map((o) => {
        const on = value === o.v;
        return (
          <label
            key={o.v}
            className={cn(
              "flex cursor-pointer gap-2.5 rounded-lg border px-3 py-2.5",
              on ? "border-chat-accent/60 bg-vw-amber-bg/25" : "border-vw-rule-soft/60",
            )}
          >
            <input
              type="radio"
              name={name}
              value={o.v}
              checked={on}
              onChange={() => onChange(o.v)}
              className="mt-1 accent-[rgb(var(--vw-btn))]"
            />
            <span>
              <span className="block text-[13.5px] font-semibold">{o.title}</span>
              <span className="block text-[12.5px] leading-[1.4] text-chat-muted">{o.help}</span>
            </span>
          </label>
        );
      })}
    </div>
  );
}

/** Global defaults for the engine's KV connector, applied at each model's next load. */
function AdvancedTuning({ env, open, setOpen }: { env: EnvDraft; open: boolean; setOpen: (v: (o: boolean) => boolean) => void }) {
  return (
    <section className="rounded-xl border border-vw-rule-soft/70 bg-chat-surface/55 px-4 py-3.5" data-testid="kv-advanced-tuning">
      <button
        type="button"
        aria-expanded={open}
        aria-controls="kv-advanced-body"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between gap-2 bg-transparent p-0 text-left text-chat-fg"
      >
        <span className="text-[15px] font-semibold">Advanced tuning</span>
        <span className="text-[12.5px] text-chat-muted">{open ? "Hide" : "Show"}</span>
      </button>
      {open && (
        <div id="kv-advanced-body" className="mt-2.5 space-y-4 border-t border-chat-rule pt-2.5">
          <p className="m-0 text-[12.5px] text-chat-muted">
            Applies to each model at its next load. A model&apos;s own engine settings override these.
          </p>
          <EnvTab env={env}>
            <EnvSection plain id="resume" title="Resuming" />
            <EnvSection plain id="load" title="Loading from the store" />
            <EnvSection plain id="lookup" title="Lookups" />
            <EnvSection plain id="copy" title="Copying blocks" />
            <EnvSection plain id="saves" title="Saving blocks" />
            <EnvSection plain id="more" title="More" />
          </EnvTab>
        </div>
      )}
    </section>
  );
}

export function PromptCacheTab() {
  const { data, error, isLoading, mutate } = useSWR<Record<string, string | null>>(RUNTIME, authFetchJSON, {
    revalidateOnFocus: false,
  });
  const { mutate: globalMutate } = useSWRConfig();
  const { data: status } = useSWR<KvStoreStatus>("/api/system/kv-store", authFetchJSON, {
    refreshInterval: 15_000,
    shouldRetryOnError: false,
  });
  const { data: usage } = useSWR<KvUsage>("/api/kv/usage", authFetchJSON, {
    refreshInterval: 30_000,
    shouldRetryOnError: false,
  });
  const { data: models } = useSWR<{ models: { kv_store?: string }[] }>("/api/models", authFetchJSON, {
    shouldRetryOnError: false,
  });
  const edition = useEdition();
  const eeFields = ee.promptCacheFields.filter((f) => hasFeature(edition, f.feature));
  const keys: string[] = [...CORE_KEYS, ...eeFields.map((f) => f.key)];
  const defaults: Record<string, string> = { ...DEFAULTS, ...Object.fromEntries(eeFields.map((f) => [f.key, f.default])) };

  const [draft, setDraft] = useState<Draft | null>(null);
  const [seeded, setSeeded] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  // The connector tuning joins this tab's own Save and Discard. Its values load when it is opened.
  const [tuningOpen, setTuningOpen] = useState(false);
  const env = useEnvDraft("prompt-cache", { editing: true, enabled: tuningOpen });

  useEffect(() => {
    if (!data) return;
    const fresh = fromRuntime(data, keys, defaults);
    const sig = JSON.stringify(fresh);
    if (sig === seeded) return;
    setSeeded(sig);
    setDraft(fresh);
    // keys and defaults follow the edition, which loads after the settings
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data, seeded, eeFields.length]);

  if (isLoading || (!data && !error)) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-8 w-64" />
        <Skeleton className="h-64 w-full" />
      </div>
    );
  }
  if (error && !data) {
    return (
      <div role="alert" className="rounded-md border border-red-700 bg-red-900/30 p-4 text-sm text-red-200">
        Failed to load settings{error instanceof Error ? `: ${error.message}` : "."}
      </div>
    );
  }
  if (!data || !draft) return null;

  const snap = fromRuntime(data, keys, defaults);
  const dirty = keys.filter((k) => (draft[k] ?? "").trim() !== snap[k]);
  const changes = dirty.length + env.dirtyNames.length;
  const ramMarks = watermarkError(draft.kv_ram_high_pct ?? "", draft.kv_ram_low_pct ?? "");
  const nvmeMarks = watermarkError(draft.kv_nvme_high_pct ?? "", draft.kv_nvme_low_pct ?? "");
  const set = (k: string) => (v: string) => {
    setDraft((d) => (d ? { ...d, [k]: v } : d));
    setNotice(null);
    setSaveError(null);
  };
  const fair = draft.kv_evict_policy === "fair";

  async function save() {
    if (!draft) return;
    if (ramMarks || nvmeMarks) {
      setSaveError(`${ramMarks ? "RAM" : "Disk"} marks: ${ramMarks ?? nvmeMarks}`);
      return;
    }
    const body: Record<string, unknown> = {};
    for (const k of dirty) {
      const v = draft[k].trim();
      if (NUMERIC.includes(k)) {
        if (!/^\d+$/.test(v)) {
          setSaveError("Sizes and times are whole numbers.");
          return;
        }
        body[k] = Number(v);
      } else if (BOOLEAN.includes(k)) body[k] = v === "true";
      else body[k] = v;
    }
    setSaving(true);
    setSaveError(null);
    try {
      // The tuning values are checked and saved first; if they are refused nothing else is sent.
      let tuned: string[] = [];
      if (env.dirtyNames.length > 0) {
        if (!(await env.save())) return;
        tuned = ["tuning"];
      }
      if (dirty.length === 0) {
        setNotice(tuned.length ? "Saved. Models pick up the tuning at their next load." : null);
        return;
      }
      const r = await authFetch(RUNTIME, {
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
        setSaveError(detail);
        return;
      }
      let kinds: string[] = [];
      try {
        const j = (await r.json()) as { requires_restart?: string[] };
        kinds = j.requires_restart ?? [];
      } catch {
        /* no body */
      }
      setNotice(
        kinds.includes("warden-restart")
          ? "Saved. Restart the warden for the store size and compression to take effect."
          : tuned.length
            ? "Saved. The store uses the new settings now. Models pick up the tuning at their next load."
            : "Saved. The store uses the new settings now.",
      );
      await mutate();
      void globalMutate("/api/kv/usage");
    } catch (e) {
      setSaveError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  }

  const d = status?.daemon;
  const storeOn = models ? models.models.some((m) => m.kv_store && m.kv_store !== "off") : undefined;
  const state = d?.healthy ? "running" : storeOn === false ? "off" : status ? "down" : null;
  const ago = sinceAgo(usage?.since);
  const disk = usage?.tiers?.nvme;

  return (
    <div className="space-y-4">
      {state && (
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[12.5px] text-chat-muted" data-testid="kv-store-status">
          <Mark tone={state === "running" ? "ok" : state === "down" ? "bad" : "idle"}>
            {state === "running"
              ? "KV cache store running"
              : state === "down"
                ? "KV cache store not answering"
                : "No model uses the store, so it is not running"}
          </Mark>
          {state === "running" && d && d.ram_granted_bytes != null && d.ram_requested_bytes != null && (
            <span>
              · RAM granted {fmtGiB(d.ram_granted_bytes)} of {Math.round(d.ram_requested_bytes / 1024 ** 3)} asked
              {disk && disk.capacity > 0 && (
                <>
                  {" "}
                  · disk {fmtGB(disk.used).replace(" GB", "")} of {fmtGB(disk.capacity)} used
                </>
              )}
              {ago && <> · started {ago}</>}
            </span>
          )}
        </div>
      )}

      {status?.models && Object.values(status.models).some((t) => t.state !== "on") && (
        <ul className="m-0 list-none space-y-0.5 p-0 text-[12.5px] text-chat-muted" data-testid="kv-model-tiers">
          {Object.entries(status.models)
            .filter(([, t]) => t.state !== "on")
            .map(([id, t]) => (
              <li key={id} data-testid={`kv-model-tier-${id}`} data-state={t.state} title={t.reason ?? undefined}>
                <span className="font-semibold">{id}</span>: {TIER_LABEL[t.state] ?? t.state}
              </li>
            ))}
        </ul>
      )}

      <Section
        title="Store size"
        sub="How much RAM and disk the store may use."
      >
        <Field id="kv-ram-gib" restart label="RAM tier size" help="The store gets less when the host is short of memory; the status line shows what it got.">
          <NumberInput id="kv-ram-gib" value={draft.kv_store_ram_gib} unit="GiB" onChange={set("kv_store_ram_gib")} />
          {d?.pool_error && <GuardNote testId="kv-pool-error">KV cache store off: {d.pool_error}</GuardNote>}
        </Field>
        <Field id="kv-nvme-dir" restart label="Disk folder" help="Empty means no disk tier. Use a fast local disk.">
          <input
            id="kv-nvme-dir"
            value={draft.kv_store_nvme_dir}
            placeholder="/path/to/fast/disk"
            onChange={(e) => set("kv_store_nvme_dir")(e.target.value)}
            className="w-full max-w-[320px] rounded-md border border-chat-rule bg-chat-page px-2.5 py-1.5 !font-mono text-[13px] text-chat-fg"
          />
          {d?.nvme_error && <GuardNote testId="kv-nvme-error">{d.nvme_error}</GuardNote>}
          {!d?.nvme_error && d?.nvme_cap_note && (
            <GuardNote testId="kv-nvme-cap-note">Disk tier {d.nvme_cap_note}</GuardNote>
          )}
        </Field>
        <Field id="kv-nvme-cap" restart label="Disk tier size" help="Most the store may write to that folder.">
          <NumberInput id="kv-nvme-cap" value={draft.kv_store_nvme_cap_gb} unit="GB" onChange={set("kv_store_nvme_cap_gb")} />
        </Field>
      </Section>

      {eeFields.length > 0 && (
        <Section
          title="Disk compression"
          sub="Compress cached parts before they are written to the disk tier."
        >
          {eeFields.map((f) => (
            <Field key={f.key} id={`kv-ee-${f.key}`} restart label="Compression" help="Parts already on disk keep working whatever you pick.">
              <f.Component id={`kv-ee-${f.key}`} value={draft[f.key] ?? f.default} onChange={set(f.key)} />
            </Field>
          ))}
        </Section>
      )}

      <Section
        title="What gets dropped first"
        sub="When a tier is full, the store drops a cached part to make room."
      >
        <Field label="Eviction policy">
          <Choice
            name="kv-evict-policy"
            label="Eviction policy"
            value={draft.kv_evict_policy as "lru" | "fair"}
            onChange={set("kv_evict_policy")}
            options={[
              { v: "lru", title: "Oldest first", help: "Drops the part used least recently, whoever wrote it. Default." },
              {
                v: "fair",
                title: (
                  <>
                    Fair share{" "}
                    <Mark tone="warn" className="ml-1 align-middle">
                      trial
                    </Mark>
                  </>
                ),
                help: "Splits each tier between models by weight, then between keys by priority + 1, and drops from whoever is most over their share.",
              },
            ]}
          />
        </Field>
        <Field id="kv-idle-ram" label="Keep recent parts in RAM for" help="Under fair share, a part used within this time is dropped only after idle parts. Default 120.">
          <NumberInput id="kv-idle-ram" value={draft.kv_idle_ram_min} unit="minutes" disabled={!fair} onChange={set("kv_idle_ram_min")} />
        </Field>
        <Field id="kv-idle-nvme" label="Keep recent parts on disk for" help="The same on disk. Default 168 (7 days).">
          <NumberInput id="kv-idle-nvme" value={draft.kv_idle_nvme_h} unit="hours" disabled={!fair} onChange={set("kv_idle_nvme_h")} />
        </Field>
        {!fair && (
          <p className="m-0 py-3 text-[12.5px] text-chat-muted">The two times, key caps and model weights only work with fair share.</p>
        )}
      </Section>

      <Section
        title="Making room early"
        sub="Past the high mark the store drops parts in the background, down to the low mark, so a save rarely has to wait for room. 100 turns it off."
      >
        <Field id="kv-ram-high" label="RAM tier" help="Start dropping at this much use, stop at the low mark. Defaults 90 and 80.">
          <span className="inline-flex flex-wrap items-center gap-x-4 gap-y-2">
            <span className="inline-flex items-center gap-2">
              <span className="text-[12.5px] text-chat-muted">High</span>
              <NumberInput id="kv-ram-high" value={draft.kv_ram_high_pct} unit="%" onChange={set("kv_ram_high_pct")} />
            </span>
            <span className="inline-flex items-center gap-2">
              <label htmlFor="kv-ram-low" className="text-[12.5px] text-chat-muted">
                Low
              </label>
              <NumberInput id="kv-ram-low" value={draft.kv_ram_low_pct} unit="%" onChange={set("kv_ram_low_pct")} />
            </span>
          </span>
          {ramMarks && <GuardNote testId="kv-ram-marks-error">{ramMarks}</GuardNote>}
        </Field>
        <Field id="kv-nvme-high" label="Disk tier" help="The same for the disk, as a share of the disk tier size.">
          <span className="inline-flex flex-wrap items-center gap-x-4 gap-y-2">
            <span className="inline-flex items-center gap-2">
              <span className="text-[12.5px] text-chat-muted">High</span>
              <NumberInput id="kv-nvme-high" value={draft.kv_nvme_high_pct} unit="%" onChange={set("kv_nvme_high_pct")} />
            </span>
            <span className="inline-flex items-center gap-2">
              <label htmlFor="kv-nvme-low" className="text-[12.5px] text-chat-muted">
                Low
              </label>
              <NumberInput id="kv-nvme-low" value={draft.kv_nvme_low_pct} unit="%" onChange={set("kv_nvme_low_pct")} />
            </span>
          </span>
          {nvmeMarks && <GuardNote testId="kv-nvme-marks-error">{nvmeMarks}</GuardNote>}
        </Field>
      </Section>

      <Section title="New keys">
        <Field label="Cache for new keys" help="Existing keys keep their setting. The web chat always shares.">
          <Choice
            name="kv-isolation-default"
            label="Cache for new keys"
            value={draft.kv_isolation_default as "sharing" | "isolated"}
            onChange={set("kv_isolation_default")}
            options={[
              { v: "sharing", title: "Shared", help: "New keys reuse each other's cached prompts. Fastest. Default." },
              { v: "isolated", title: "Isolated", help: "Each new key has its own cache. Slower first turns; no key can tell what another sent." },
            ]}
          />
        </Field>
      </Section>

      <Section title="Prompt shaping" sub="Changes LM Warden would make to prompts only so more of them hit the cache. None ship yet.">
        <Field
          label="Prompt shaping for cache reuse"
          help="Off: LM Warden makes no cache-only changes to any prompt, for all keys and models. Key and model settings (thinking, alias parameters, prompt diet) still apply. No such changes ship yet. A key or a model can also switch it off on its own."
        >
          <PromptShapingSwitch
            label="Prompt shaping for cache reuse"
            checked={draft.prompt_shaping !== "false"}
            onChange={(on) => set("prompt_shaping")(on ? "true" : "false")}
          />
        </Field>
      </Section>

      <AdvancedTuning env={env} open={tuningOpen} setOpen={setTuningOpen} />

      <div className="flex flex-wrap items-center justify-end gap-3">
        {saveError && (
          <span role="alert" className="text-[12.5px] text-vw-danger-fg">
            {saveError}
          </span>
        )}
        {!saveError && notice && (
          <span role="status" className="text-[12.5px] text-chat-muted">
            {notice}
          </span>
        )}
        {changes > 0 && <span className="text-[12.5px] text-chat-accent">Unsaved</span>}
        <button
          type="button"
          className={btn()}
          disabled={changes === 0 || saving}
          onClick={() => {
            env.discard();
            setDraft(snap);
            setSaveError(null);
          }}
        >
          Discard
        </button>
        <button type="button" className={btn("primary")} disabled={changes === 0 || saving || !!ramMarks || !!nvmeMarks} onClick={() => void save()}>
          {saving ? "Saving…" : "Save"}
        </button>
      </div>
    </div>
  );
}
