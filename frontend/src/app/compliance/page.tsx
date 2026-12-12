'use client';
// The public compliance page, /ui/compliance/ (issue #376). `<web base>/compliance`
// redirects here (lmw/src/redirects.rs, app/webui/redirects.py); the LM Warden OS console
// shows a QR code for that URL. Anyone may open it: it is on the unauthenticated route
// lists (session-gate.tsx, nav-bar.tsx, breadcrumbs.ts), so no session check runs and no
// admin request is made. It reads only GET /api/compliance/public.
//
// Every string from the api is rendered as a React text node, which escapes it: a
// statement holding markup shows the markup, it never runs. Nothing here invents a claim:
// with no statement the page says so.

import { useEffect, useState } from 'react';

import {
  type ComplianceSection,
  type ComplianceState,
  loadPublicCompliance,
  SOURCE_LABEL,
} from '@/lib/compliance';

function Section({ section }: { section: ComplianceSection }) {
  return (
    <section aria-labelledby={`compliance-${section.source}`} className="mt-8">
      <h2 id={`compliance-${section.source}`} className="text-lg font-semibold">
        {SOURCE_LABEL[section.source]}
      </h2>
      {!section.available ? (
        <p className="mt-2 text-sm text-chat-muted">
          This part of the statement is unavailable: it could not be read.
        </p>
      ) : (
        <>
          {section.notice && <p className="mt-2 text-sm text-chat-muted">{section.notice}</p>}
          {section.statements.map((s) => (
            <article key={s.id} className="mt-5">
              <h3 className="font-medium">{s.title}</h3>
              <p className="mt-1 whitespace-pre-line text-sm leading-relaxed">{s.text}</p>
            </article>
          ))}
        </>
      )}
    </section>
  );
}

export default function CompliancePage() {
  const [state, setState] = useState<ComplianceState | null>(null);

  useEffect(() => {
    const ctl = new AbortController();
    void loadPublicCompliance(ctl.signal).then((s) => {
      if (!ctl.signal.aborted) setState(s);
    });
    return () => ctl.abort();
  }, []);

  return (
    <div className="mx-auto max-w-2xl py-8">
      <h1 className="text-xl font-semibold">Compliance statement</h1>
      {state === null && (
        <p role="status" className="mt-4 text-sm text-chat-muted">
          Loading…
        </p>
      )}
      {state?.kind === 'none' && (
        <p className="mt-4 text-sm text-chat-muted">
          No compliance statement is published on this system.
        </p>
      )}
      {state?.kind === 'unavailable' && (
        <p className="mt-4 text-sm text-chat-muted">
          The compliance statement is unavailable right now. Try again later.
        </p>
      )}
      {state?.kind === 'shown' &&
        state.data.sections.map((s) => <Section key={s.source} section={s} />)}
    </div>
  );
}
