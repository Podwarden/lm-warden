// Compile-time guard: the generated OpenAPI schema of GET /api/kv/live must fit the
// page's own types (src/lib/kv-live/types.ts). A backend change that breaks the page
// fails `npm run typecheck` here instead of at runtime.
import type { components } from "@/lib/api-types.generated";
import type { KvLive } from "./types";

export const kvLiveFitsSchema = (x: components["schemas"]["KvLive"]): KvLive => x;
