"use client";

import { RUNTIME_PRIVACY_KEYS } from "@/lib/settings-hints";
import { useRuntimeSettings } from "@/components/settings/hooks/use-runtime-settings";
import { SettingsTabShell } from "@/components/settings/settings-tab-shell";
import { RuntimeFields } from "@/components/settings/runtime-fields";
import { EnvTab, EnvSection } from "@/components/settings/env-field";
import { useRuntimeFlow } from "@/components/settings/use-env-draft";
import { PromptLensSource, usePromptLensMemoryNote } from "@/components/settings/prompt-lens-source";
import { GuardPlatformTab } from "@/components/settings/guard-tab";

// Privacy & data: what the server keeps of the requests it serves, and the Sensitive data
// default (the old Sensitive data tab, unchanged).

export function PrivacyTab() {
  const controls = useRuntimeSettings(RUNTIME_PRIVACY_KEYS);
  const flow = useRuntimeFlow("privacy", controls);
  const { snapshot, editing } = controls;
  // Memory-only: the server's note replaces the on-disk line (nothing is kept).
  const memoryNote = usePromptLensMemoryNote();
  const lensHint = memoryNote
    ? `Watch requests live. ${memoryNote}`
    : "Watch requests live. Nothing goes to disk unless a key keeps captures.";
  return (
    <EnvTab env={flow.env}>
      <SettingsTabShell title="Privacy & data" controls={flow.controls}>
        <EnvSection id="lens" title="Prompt Lens" subtitle={lensHint}>
          <RuntimeFields keys={["prompt_lens_enabled"]} controls={controls} />
          <PromptLensSource saved={snapshot?.prompt_lens_enabled} editing={editing} />
        </EnvSection>
        <EnvSection id="history" title="Request history" />
        <EnvSection id="attachments" title="Chat attachments" />
        <EnvSection id="captures" title="Captures" />
        <GuardPlatformTab />
        <EnvSection
          id="content-log"
          title="Content logging"
          subtitle={
            memoryNote
              ? "The content log is off in this edition: no prompts or answers are written to disk."
              : "Writes full prompts and answers to disk. Set on the host, on purpose."
          }
        />
      </SettingsTabShell>
    </EnvTab>
  );
}
