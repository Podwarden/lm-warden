import type { EeModule } from "@/lib/ext/types";

// Community build: every extension slot is empty.
const ee: EeModule = {
  navItems: [],
  settingsTabs: [],
  promptCacheFields: [],
  views: {},
  tokenPanels: {},
  loginProviders: [],
};

export default ee;
