'use client';
// /ui/enterprise?view=<id> — host for the views an extension module registers
// (EeModule.views). Core only looks the id up; with no extension (Community)
// every id is "not found". `useSearchParams` needs <Suspense> in a static export.
//
// A view is gated like the nav item that opens it: when nav items link to
// `/enterprise?view=<id>`, the view shows only while /api/edition lists one of
// their features, and is "not found" otherwise (also when the edition cannot be
// read). A view no nav item links to has no feature to check.
import { Suspense } from 'react';
import { useSearchParams } from 'next/navigation';
import { hasFeature, useEditionState } from '@/lib/edition';
import ee from '@/lib/extensions';

/** The features of the nav items that open view `id`. */
function viewFeatures(id: string): string[] {
  return (ee.navItems ?? [])
    .filter(({ href }) => {
      const at = href.indexOf('?');
      if (at < 0) return false;
      const path = href.slice(0, at).replace(/\/$/, '');
      return path === '/enterprise' && new URLSearchParams(href.slice(at + 1)).get('view') === id;
    })
    .map(({ feature }) => feature);
}

function NotFound() {
  return (
    <div className="mx-auto max-w-md py-16 text-center">
      <p className="font-mono text-sm text-chat-dim">404</p>
      <h1 className="mt-2 text-xl font-semibold">View not found.</h1>
    </div>
  );
}

function ViewHost() {
  const id = useSearchParams().get('view');
  const View = id && Object.prototype.hasOwnProperty.call(ee.views, id) ? ee.views[id] : null;
  const features = View && id ? viewFeatures(id) : [];
  const gated = features.length > 0;
  const { edition, loading } = useEditionState(gated);
  if (!View) return <NotFound />;
  if (gated) {
    if (loading) return null;
    if (!features.some((f) => hasFeature(edition, f))) return <NotFound />;
  }
  return <View />;
}

export default function Page() {
  return (
    <Suspense fallback={null}>
      <ViewHost />
    </Suspense>
  );
}
