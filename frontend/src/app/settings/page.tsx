"use client";

import { useState } from "react";
import { Tabs } from "@/components/ui/tabs";
import { GeneralTab } from "@/components/settings/general-tab";
import { AccessTab } from "@/components/settings/access-tab";
import { ModelsTab } from "@/components/settings/models-tab";
import { RequestsTab } from "@/components/settings/requests-tab";
import { PromptCacheTab } from "@/components/settings/prompt-cache-tab";
import { PrivacyTab } from "@/components/settings/privacy-tab";
import { WebsiteTab } from "@/components/settings/website-tab";
import { PricesTab } from "@/components/settings/prices-tab";
import { AdvancedTab } from "@/components/settings/advanced-tab";
import ee from "@/lib/extensions";
import { useEdition, hasFeature } from "@/lib/edition";

// ---------------------------------------------------------------------------
// Settings: nine tabs (spec docs/superpowers/specs/2026-12-06-settings-tabs-design.md).
//
// Operators change LM Warden's behaviour here like any other option; environment variable
// names appear only in small print on values that are set on the host. Extension tabs
// (e.g. "Home page" in the Enterprise edition) are appended after the core ones.
// ---------------------------------------------------------------------------

const CORE_TABS: { id: string; label: string }[] = [
  { id: "general", label: "General" },
  { id: "access", label: "Access & security" },
  { id: "models", label: "Models & engines" },
  { id: "requests", label: "Requests & limits" },
  { id: "prompt-cache", label: "Prompt cache" },
  { id: "privacy", label: "Privacy & data" },
  { id: "website", label: "Website & updates" },
  { id: "prices", label: "Prices" },
  { id: "advanced", label: "Advanced" },
];

export default function SettingsPage() {
  // Default to General — first port of call for fresh installs
  // (admin credentials, HF token, default GPU indices).
  const [activeTab, setActiveTab] = useState<string>("general");
  const edition = useEdition();
  const coreIds = new Set(CORE_TABS.map((t) => t.id));
  const eeTabs = ee.settingsTabs.filter((t) => {
    if (!hasFeature(edition, t.feature)) return false;
    if (coreIds.has(t.id)) {
      console.warn(`Settings: skipping extension tab "${t.id}": id collides with a core tab`);
      return false;
    }
    return true;
  });
  const tabs = [...CORE_TABS, ...eeTabs];
  const EeTab = eeTabs.find((t) => t.id === activeTab)?.Component;

  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold">Settings</h1>
      <Tabs
        tabs={tabs}
        activeTab={activeTab}
        onTabChange={(id) => setActiveTab(id)}
      >
        {activeTab === "general" && <GeneralTab />}
        {activeTab === "access" && <AccessTab />}
        {activeTab === "models" && <ModelsTab />}
        {activeTab === "requests" && <RequestsTab />}
        {activeTab === "prompt-cache" && <PromptCacheTab />}
        {activeTab === "privacy" && <PrivacyTab />}
        {activeTab === "website" && <WebsiteTab />}
        {activeTab === "prices" && <PricesTab />}
        {activeTab === "advanced" && <AdvancedTab />}
        {EeTab && <EeTab />}
      </Tabs>
    </div>
  );
}
