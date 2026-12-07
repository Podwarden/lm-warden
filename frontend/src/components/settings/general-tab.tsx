"use client";

import useSWR from "swr";
import { RUNTIME_GENERAL_KEYS } from "@/lib/settings-hints";
import { useRuntimeSettings } from "@/components/settings/hooks/use-runtime-settings";
import { SettingsTabShell } from "@/components/settings/settings-tab-shell";
import { SettingSection } from "@/components/settings/setting-section";
import { RuntimeFields } from "@/components/settings/runtime-fields";
import { EnvTab, EnvSection } from "@/components/settings/env-field";
import { useRuntimeFlow } from "@/components/settings/use-env-draft";
import { authFetchJSON } from "@/lib/auth-fetch";
import type { GpuInfo } from "@/components/gpu/gpu-checklist";

// ---------------------------------------------------------------------------
// General tab: Admin account / Hugging Face / Defaults for models.
// Privacy settings moved to Privacy & data (spec 2026-12-06-settings-tabs-design.md).
// ---------------------------------------------------------------------------

export function GeneralTab() {
  const controls = useRuntimeSettings(RUNTIME_GENERAL_KEYS);
  const flow = useRuntimeFlow("general", controls);

  // GPU inventory for the default_gpu_indices checkbox picker. /api/system/gpus
  // has a 2 s server-side cache so this is cheap; an empty list (no NVIDIA /
  // probe error) just yields ghost rows for any configured index.
  const { data: gpuData } = useSWR<{ gpus: GpuInfo[]; probed_at: string; probe_error: string | null }>(
    "/api/system/gpus",
    authFetchJSON,
  );
  const gpus = gpuData?.gpus ?? [];

  return (
    <EnvTab env={flow.env}>
      <SettingsTabShell title="General" controls={flow.controls}>
        <SettingSection title="Admin account" subtitle="The single admin account used to sign in.">
          <RuntimeFields keys={["admin_username", "admin_password"]} controls={controls} />
        </SettingSection>
        <EnvSection
          id="huggingface"
          title="Hugging Face"
          subtitle="The access token and cache folder used when pulling model files."
        >
          <RuntimeFields keys={["hf_token"]} controls={controls} />
        </EnvSection>
        <SettingSection
          title="Defaults for models"
          subtitle="Pre-fills the Add Model modal. Does not affect existing models."
        >
          <RuntimeFields keys={["default_gpu_indices"]} controls={controls} gpus={gpus} />
        </SettingSection>
      </SettingsTabShell>
    </EnvTab>
  );
}
