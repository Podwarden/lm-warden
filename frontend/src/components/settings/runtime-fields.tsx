"use client";

import { RUNTIME_HINTS, type FieldHint } from "@/lib/settings-hints";
import type { RuntimeKey, UseRuntimeSettingsResult } from "@/components/settings/hooks/use-runtime-settings";
import { RuntimeField } from "@/components/settings/runtime-field";
import type { GpuInfo } from "@/components/gpu/gpu-checklist";

/** The runtime settings of one section, in the given order. Needs the tab's controls loaded. */
export function RuntimeFields({
  keys,
  controls,
  gpus,
}: {
  keys: readonly RuntimeKey[];
  controls: UseRuntimeSettingsResult;
  gpus?: GpuInfo[];
}) {
  const { draft, editing, saving, setField } = controls;
  if (!draft) return null;
  return (
    <>
      {keys.map((k) => {
        const hint: FieldHint | undefined = RUNTIME_HINTS[k];
        if (!hint) return null;
        return (
          <RuntimeField
            key={k}
            fieldKey={k}
            hint={hint}
            draft={draft}
            setField={setField}
            disabled={!editing || saving}
            gpus={gpus}
          />
        );
      })}
    </>
  );
}
