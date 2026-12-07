"use client";

import { EnvTab, EnvSection } from "@/components/settings/env-field";
import { useEnvOnlyFlow } from "@/components/settings/use-env-draft";
import { SettingsTabShell } from "@/components/settings/settings-tab-shell";

// Advanced: measurement cadences and estimates, then the read-only values set on the host.

export function AdvancedTab() {
  const flow = useEnvOnlyFlow("advanced");
  return (
    <EnvTab env={flow.env}>
      <SettingsTabShell title="Advanced" controls={flow.controls}>
        <EnvSection id="live" title="Live stats" subtitle="How often the console's numbers are refreshed." />
        <EnvSection id="estimates" title="Estimates" />
        <EnvSection id="measure" title="Measurements" />
        <EnvSection
          id="host"
          title="Set on the host"
          subtitle="Install values and secrets. Change them in the compose file or the host environment. Secrets show only whether they are set."
        />
      </SettingsTabShell>
    </EnvTab>
  );
}
