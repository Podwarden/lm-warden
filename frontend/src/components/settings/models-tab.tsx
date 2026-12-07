"use client";

import { RUNTIME_MODELS_KEYS } from "@/lib/settings-hints";
import { useRuntimeSettings } from "@/components/settings/hooks/use-runtime-settings";
import { SettingsTabShell } from "@/components/settings/settings-tab-shell";
import { SettingSection } from "@/components/settings/setting-section";
import { RuntimeFields } from "@/components/settings/runtime-fields";
import { EnvTab, EnvSection } from "@/components/settings/env-field";
import { useRuntimeFlow } from "@/components/settings/use-env-draft";
import { ModelTab } from "@/components/settings/model-tab";

// ---------------------------------------------------------------------------
// Models & engines: the engine version, how a model loads, the watchdog, GPU readings and logs,
// then the link to the model being served (the old Model tab, unchanged).
//
// `vllm_version` is read when the api starts (the image tag is used when engines are spawned).
// `log_retention_lines` only affects the next log read. Environment-backed fields carry their
// own "after restart" tag.
// ---------------------------------------------------------------------------

export function ModelsTab() {
  const controls = useRuntimeSettings(RUNTIME_MODELS_KEYS);
  const flow = useRuntimeFlow("models", controls);
  return (
    <EnvTab env={flow.env}>
      <SettingsTabShell title="Models & engines" controls={flow.controls}>
        <SettingSection
          title="Engine"
          subtitle="The vLLM version used to start models."
        >
          <RuntimeFields keys={["vllm_version"]} controls={controls} />
        </SettingSection>
        <EnvSection id="loading" title="Loading a model" subtitle="How long a load may take before LM Warden steps in." />
        <EnvSection
          id="watchdog"
          title="Watchdog"
          subtitle="Checks each loaded engine and restarts it when it stops answering."
        >
          <RuntimeFields
            keys={[
              "watchdog_enabled",
              "watchdog_restore_on_boot",
              "watchdog_interval_s",
              "watchdog_failure_threshold",
              "watchdog_max_restarts",
            ]}
            controls={controls}
          />
        </EnvSection>
        <EnvSection id="gpu" title="GPU readings" />
        <EnvSection id="logs" title="Logs" subtitle="How much of each log the console shows and keeps.">
          <RuntimeFields keys={["log_retention_lines"]} controls={controls} />
        </EnvSection>
        <SettingSection title="Model being served" subtitle="Each model's own settings are on its page.">
          <ModelTab />
        </SettingSection>
      </SettingsTabShell>
    </EnvTab>
  );
}
