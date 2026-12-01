"use client";

// /kv-store: the KV Cache Store, live. Admin only like the rest of the console
// (the endpoint, GET /api/kv/live, is admin only). The page body and its
// playback logic live in components/kv/kv-live-view and lib/kv-live.

import { KvLiveView } from "@/components/kv/kv-live-view";

export default function Page() {
  return <KvLiveView />;
}
