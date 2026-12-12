'use client';

// Warns, on every admin page, while lmw loads unsigned engine modules
// (VW_MODULES_ALLOW_UNSIGNED=1). Reads GET /api/system/backends, the route that
// reports the flag. The banner is advisory: a failed fetch shows nothing. Like
// UpdateBanner it fires no request on the login/setup pages or for a key
// holder's session (isUnauthRoute), where the admin-only route would 401.

import { usePathname } from 'next/navigation';
import useSWR from 'swr';
import { authFetchJSON } from '@/lib/auth-fetch';
import { isUnauthRoute } from '@/components/nav-bar';
import type { SystemBackends } from '@/lib/system-backends';

export function UnsignedModulesBanner() {
  const path = usePathname() ?? '';
  const off = isUnauthRoute(path);
  // Same key as useBackendCapability, so SWR shares the one request.
  const { data } = useSWR<SystemBackends>(off ? null : '/api/system/backends', authFetchJSON, {
    revalidateOnFocus: false,
    shouldRetryOnError: false,
  });
  if (off || !data || data.modules_allow_unsigned !== true) return null;
  return (
    <div role="status" className="border-b border-amber-800 bg-amber-950/70 text-amber-100 text-sm">
      <div className="container mx-auto px-4 py-2">
        Unsigned engine modules are allowed (VW_MODULES_ALLOW_UNSIGNED=1). Use this only for development.
      </div>
    </div>
  );
}
