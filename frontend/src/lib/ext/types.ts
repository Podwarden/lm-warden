import type { ComponentType } from "react";
import type { LucideIcon } from "lucide-react";

// Editions split: the shapes an Enterprise build plugs into the core UI.
// The community build resolves `@ee` to src/ee-stub, where every field is empty.
export type EeNavItem = { href: string; label: string; icon: LucideIcon; feature: string };
export type EeSettingsTab = {
  id: string;
  label: string;
  feature: string;
  Component: ComponentType;
};
// A field an extension adds to the Settings > Prompt cache tab: core draws the section, keeps the
// value in the tab's draft under `key` and sends it with the other changes.
export type EePromptCacheField = {
  key: string;
  feature: string;
  /** What the draft holds while the runtime settings have no value for the key. */
  default: string;
  Component: ComponentType<{ id: string; value: string; onChange: (v: string) => void }>;
};
export type EeModule = {
  navItems: EeNavItem[];
  settingsTabs: EeSettingsTab[];
  promptCacheFields: EePromptCacheField[];
  // rendered at /ui/enterprise?view=<id>
  views: Record<string, ComponentType>;
  // key detail page slots
  tokenPanels: Record<string, ComponentType<{ tokenId: string }>>;
  loginProviders: { id: string; label: string; href: string }[];
};
