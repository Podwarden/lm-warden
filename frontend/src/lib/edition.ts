"use client";

import useSWR from "swr";
import { authFetchJSON } from "@/lib/auth-fetch";

export type ConsoleLink = { label: string; href: string };
export type Edition = { edition: string; features: string[]; console_links: ConsoleLink[] };

/**
 * GET /api/edition (admin). Returns undefined while loading and on any error
 * (401/403 for non-admins or logged-out visitors included); gated UI treats
 * undefined as "no extra features".
 */
export function useEdition(enabled = true): Edition | undefined {
  return useEditionState(enabled).edition;
}

/** useEdition, and whether the answer is still on its way (`loading`), so a page can
 *  wait for it instead of showing its "not available" state first. */
export function useEditionState(enabled = true): { edition: Edition | undefined; loading: boolean } {
  const { data, isLoading } = useSWR<Partial<Edition> & { edition: string }>(
    enabled ? "/api/edition" : null,
    authFetchJSON,
    { revalidateOnFocus: false, shouldRetryOnError: false },
  );
  const edition = data
    ? { edition: data.edition, features: data.features ?? [], console_links: data.console_links ?? [] }
    : undefined;
  return { edition, loading: isLoading };
}

export function hasFeature(e: Edition | undefined, feature: string): boolean {
  return !!e && e.features.includes(feature);
}
