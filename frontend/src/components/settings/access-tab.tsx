"use client";

import { RUNTIME_ACCESS_KEYS } from "@/lib/settings-hints";
import { useRuntimeSettings } from "@/components/settings/hooks/use-runtime-settings";
import { SettingsTabShell } from "@/components/settings/settings-tab-shell";
import { SettingSection } from "@/components/settings/setting-section";
import { RuntimeFields } from "@/components/settings/runtime-fields";
import { EnvTab, EnvSection } from "@/components/settings/env-field";
import { useRuntimeFlow } from "@/components/settings/use-env-draft";
import { AdminTokensTab } from "@/components/settings/admin-tokens-tab";

// ---------------------------------------------------------------------------
// Access & security: browser sign-in, API keys (with the admin access tokens list) and the
// read-only "who may connect" values that are set on the host.
//
// Session lifetimes are read when the api starts; key defaults and live-update tickets apply
// at once.
// ---------------------------------------------------------------------------

export function AccessTab() {
  const controls = useRuntimeSettings(RUNTIME_ACCESS_KEYS);
  const flow = useRuntimeFlow("access", controls);
  return (
    <EnvTab env={flow.env}>
      <SettingsTabShell title="Access & security" controls={flow.controls}>
        <SettingSection
          title="Browser sign-in"
          subtitle="How long a signed-in browser stays signed in."
        >
          <RuntimeFields
            keys={["session_access_ttl_minutes", "session_refresh_ttl_days", "sse_ticket_ttl_seconds"]}
            controls={controls}
          />
        </SettingSection>
        <SettingSection
          title="API keys"
          subtitle="Pre-fills the new-key dialog. Existing keys are unaffected."
        >
          <RuntimeFields keys={["default_token_expiration_days", "rotation_grace_hours"]} controls={controls} />
        </SettingSection>
        <AdminTokensTab />
        <EnvSection
          id="who"
          title="Who may connect"
          subtitle="These are security boundaries. Set them on the host, on purpose."
        />
      </SettingsTabShell>
    </EnvTab>
  );
}
