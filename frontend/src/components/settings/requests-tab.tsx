"use client";

import { EnvTab, EnvSection } from "@/components/settings/env-field";
import { useEnvOnlyFlow } from "@/components/settings/use-env-draft";
import { SettingsTabShell } from "@/components/settings/settings-tab-shell";

// Requests & limits: every value here is an environment setting, on the same Edit / Save flow as
// the other tabs. A saved value replaces the host file's at the next api restart (each field
// carries the "after restart" tag).

export function RequestsTab() {
  const flow = useEnvOnlyFlow("requests");
  return (
    <EnvTab env={flow.env}>
      <SettingsTabShell title="Requests & limits" controls={flow.controls}>
        <EnvSection id="time" title="Time limits" subtitle="When a request or a stream is cut off." />
        <EnvSection id="size" title="Size and load" />
        <EnvSection id="media" title="Images and media" />
        <EnvSection id="runaway" title="Runaway answers" subtitle="Answers that think or repeat without end." />
      </SettingsTabShell>
    </EnvTab>
  );
}
