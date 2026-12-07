"use client";

// /key/settings — what the admin set on this key, visible and locked; the key's name is the one thing its holder
// may change.

import { useEffect, useState } from "react";

import { KeyShell, useKeyAuthRedirect } from "@/components/key-area/key-shell";
import { HolderCacheUse, HolderPromptCache } from "@/components/kv/holder-prompt-cache";
import { ModelIsolationList } from "@/components/kv/parts";
import type { KvKeyReport } from "@/lib/kv";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { type MeKey, meWrite, REASONING_LEVELS, type ReasoningLevel, useMe } from "@/lib/key-area/api";
import { K } from "@/lib/key-area/strings";

function guardText(k: MeKey): { value: string; note: string | null } {
  const g = k.guard_effective;
  const mode = g?.mode ?? "off";
  if (mode === "off") return { value: K.settings.guardOff, note: null };
  const parts = [K.settings.guardModes[mode] ?? mode, ...(g?.packs ?? [])];
  if (g?.rules) parts.push(K.settings.ownRules(g.rules));
  return { value: parts.join(" · "), note: g?.source?.mode === "platform" ? K.settings.fromPlatform : null };
}

function Row({ label, children, action }: { label: string; children: React.ReactNode; action?: React.ReactNode }) {
  return (
    <tr className="border-b border-slate-800/60 align-top">
      <td className="w-1/3 px-2 py-2">
        {label}
        <small className="block text-xs text-slate-500 sm:hidden">{K.settings.byAdmin}</small>
      </td>
      <td className="px-2 py-2">{children}</td>
      <td className="hidden px-2 py-2 text-xs text-slate-500 sm:table-cell">{action ?? K.settings.byAdmin}</td>
    </tr>
  );
}

/** The holder's own reasoning settings (0073): a default level and a budget under the admin's cap. */
function ReasoningRow({ data, write }: { data: MeKey; write: (body: unknown) => Promise<string | null> }) {
  const cap = data.reasoning_budget ?? null;
  const [level, setLevel] = useState<ReasoningLevel | "none">(data.holder_reasoning_effort ?? "none");
  const [budget, setBudget] = useState(data.holder_reasoning_budget?.toString() ?? "");
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    setLevel(data.holder_reasoning_effort ?? "none");
    setBudget(data.holder_reasoning_budget?.toString() ?? "");
  }, [data.holder_reasoning_effort, data.holder_reasoning_budget]);

  const raw = budget.trim();
  const n = raw === "" ? null : Number(raw);
  const levelChanged = (level === "none" ? null : level) !== (data.holder_reasoning_effort ?? null);
  const budgetChanged = n !== (data.holder_reasoning_budget ?? null);
  // Only a budget being changed is checked against the cap: one saved before the admin lowered the cap must not
  // block changing the level.
  const invalid = budgetChanged && n !== null && (!Number.isInteger(n) || n < 1 || (cap !== null && n > cap));
  const changed = levelChanged || budgetChanged;

  async function save(e: React.FormEvent) {
    e.preventDefault();
    if (busy || invalid || !changed) return;
    setBusy(true);
    setNote(null);
    const body: Record<string, unknown> = {};
    if (levelChanged) body.reasoning_effort = level === "none" ? null : level;
    if (budgetChanged) body.reasoning_budget = n;
    const err = await write(body);
    setNote(err ?? K.settings.saved);
    setBusy(false);
  }

  return (
    <tr className="border-b border-slate-800/60 align-top">
      <td className="px-2 py-2">
        {K.settings.reasoning}
        <small className="block text-xs text-slate-500">{K.settings.reasoningByYou}</small>
      </td>
      <td className="px-2 py-2" colSpan={2}>
        <form onSubmit={save} className="space-y-2">
          {cap !== null && <p className="text-xs text-slate-400">{K.settings.reasoningCap(cap)}</p>}
          <div className="flex flex-wrap items-end gap-3">
            <label className="block text-xs text-slate-400">
              {K.settings.reasoningLevel}
              <Select<ReasoningLevel | "none">
                className="mt-1 w-56"
                ariaLabel={K.settings.reasoningLevel}
                value={level}
                onChange={setLevel}
                options={[
                  { value: "none", label: K.settings.reasoningLevelNone },
                  ...REASONING_LEVELS.map((l) => ({ value: l, label: K.settings.reasoningLevels[l] ?? l })),
                ]}
              />
            </label>
            <label className="block text-xs text-slate-400" htmlFor="key-reasoning-budget">
              {K.settings.reasoningBudget}
              <Input
                id="key-reasoning-budget"
                className="mt-1 w-40"
                inputMode="numeric"
                min={1}
                max={cap ?? undefined}
                type="number"
                value={budget}
                aria-invalid={invalid}
                onChange={(e) => setBudget(e.target.value)}
              />
            </label>
            <Button type="submit" variant="outline" disabled={busy || invalid || !changed}>
              {K.settings.reasoningSave}
            </Button>
            {note && (
              <span role="status" className="text-xs text-slate-400">
                {note}
              </span>
            )}
          </div>
          <p className="text-xs text-slate-500">{K.settings.reasoningBudgetHint(cap)}</p>
        </form>
      </td>
    </tr>
  );
}

function Settings() {
  const { data, mutate, error } = useMe<MeKey>("/api/me/key");
  const { data: report, mutate: mutateReport } = useMe<KvKeyReport>("/api/me/key/cache", 30_000);
  const [name, setName] = useState("");
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [writeError, setWriteError] = useState<unknown>(null);
  useKeyAuthRedirect(error ?? writeError);

  useEffect(() => {
    if (data) setName(data.name);
  }, [data]);

  if (!data) return null;
  const guard = guardText(data);
  const isolated = data.kv_isolation === "isolated";

  async function kvWrite(url: string, method: "PATCH" | "POST", body: unknown): Promise<string | null> {
    try {
      const r = await meWrite(url, method, body);
      if (!r.ok) {
        let detail = `HTTP ${r.status}`;
        try {
          const j = (await r.json()) as { detail?: unknown };
          if (typeof j.detail === "string") detail = j.detail;
        } catch {
          /* not JSON */
        }
        return detail;
      }
      await mutate((await r.json()) as MeKey, { revalidate: false });
      void mutateReport();
      return null;
    } catch (err) {
      setWriteError(err);
      return K.settings.saveError;
    }
  }
  const trimmed = name.trim();

  async function save(e: React.FormEvent) {
    e.preventDefault();
    if (busy || !trimmed || trimmed === data?.name) return;
    setBusy(true);
    setNote(null);
    try {
      const r = await meWrite("/api/me/key", "PATCH", { name: trimmed });
      if (!r.ok) {
        setNote(K.settings.saveError);
        return;
      }
      await mutate((await r.json()) as MeKey, { revalidate: false });
      setNote(K.settings.saved);
    } catch (err) {
      setWriteError(err);
      setNote(K.settings.saveError);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-4">
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-slate-800 text-left text-xs text-slate-500">
            {K.settings.cols.map((c, i) => (
              <th key={i} className={i === 2 ? "hidden px-2 py-1.5 font-medium sm:table-cell" : "px-2 py-1.5 font-medium"}>
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          <Row label={K.settings.models}>
            {data.models?.length ? (
              <ModelIsolationList models={data.models} isolated={isolated} refusedOnly />
            ) : data.allowed_models?.length ? (
              data.allowed_models.join(", ")
            ) : (
              K.settings.allModels
            )}
          </Row>
          <Row label={K.settings.priority}>{data.priority ?? "—"}</Row>
          <Row label={K.settings.thinking}>
            {K.settings.thinkingValues[data.thinking_policy ?? "client"] ?? data.thinking_policy}
          </Row>
          <ReasoningRow data={data} write={(body) => kvWrite("/api/me/key", "PATCH", body)} />
          <Row label={K.settings.relay}>{data.anthropic_relay ? K.settings.yes : K.settings.no}</Row>
          <Row label={K.settings.promptLens}>
            {data.prompt_lens === false
              ? K.settings.promptLensOff
              : data.prompt_lens_view_available
                ? K.settings.promptLensOn
                : K.settings.promptLensPlatformOff}
          </Row>
          <Row label={K.settings.engineFacts}>
            {data.engine_facts === false ? K.settings.engineFactsOff : K.settings.engineFactsOn}
          </Row>
          <Row label={K.settings.guard}>
            {guard.value}
            {guard.note && <small className="block text-xs text-slate-400">{guard.note}</small>}
          </Row>
          <tr className="align-top">
            <td className="px-2 py-2">
              <label htmlFor="key-name">{K.settings.nameLabel}</label>
            </td>
            <td className="px-2 py-2" colSpan={2}>
              <form onSubmit={save} className="flex flex-wrap items-center gap-2">
                <Input
                  id="key-name"
                  className="max-w-xs"
                  maxLength={64}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                />
                <Button type="submit" variant="outline" disabled={busy || !trimmed || trimmed === data.name}>
                  {K.settings.save}
                </Button>
                {note && (
                  <span role="status" className="text-xs text-slate-400">
                    {note}
                  </span>
                )}
              </form>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
      <HolderPromptCache
        isolation={data.kv_isolation ?? "sharing"}
        models={data.models ?? []}
        onIsolate={() => kvWrite("/api/me/key", "PATCH", { kv_isolation: "isolated" })}
        onReset={() => kvWrite("/api/me/key/kv-reset", "POST", {})}
        shapingOff={data.prompt_shaping_off === true}
        shapingAdminOff={data.prompt_shaping_admin_off === true}
        onShaping={(off) => kvWrite("/api/me/key", "PATCH", { prompt_shaping_off: off })}
      />
      {report?.windows && <HolderCacheUse report={report} />}
    </div>
  );
}

export default function KeySettingsPage() {
  return (
    <KeyShell>
      <Settings />
    </KeyShell>
  );
}
