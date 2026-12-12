/**
 * The public compliance page, /ui/compliance/ (issue #376). The LM Warden OS console's QR
 * code sends anyone, signed in or not, to `<web base>/compliance`, which redirects here.
 *
 * What must hold:
 *   - it opens logged out: no session check, no admin request, no nav chrome
 *   - it reads GET /api/compliance/public with no credential, and nothing else
 *   - statements render as text: markup in a statement is shown, never run
 *   - 404 says no statement is published; 503, a bad body or a network error says
 *     "unavailable"; nothing is invented
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen, waitFor } from '@testing-library/react';

let mockPath = '/compliance';
const mockRouterReplace = vi.fn();
vi.mock('next/navigation', () => ({
  usePathname: () => mockPath,
  useRouter: () => ({ replace: mockRouterReplace }),
}));

import CompliancePage from '@/app/compliance/page';
import { SessionGate } from '@/components/session-gate';
import { isUnauthRoute as navUnauth } from '@/components/nav-bar';
import { isUnauthRoute as gateUnauth } from '@/components/session-gate';
import { shouldHideBreadcrumb } from '@/lib/breadcrumbs';
import { parsePublicCompliance, PUBLIC_COMPLIANCE_URL } from '@/lib/compliance';
import { setAccessToken } from '@/lib/auth-fetch';

const OS = {
  source: 'os',
  available: true,
  notice: 'Prepared by the vendor; not an audit.',
  statements: [
    { id: 'disk', title: 'Disk encryption', text: 'The data disk is encrypted.' },
    { id: 'egress', title: 'Network', text: 'No outbound calls by default.' },
  ],
};
const LMW = {
  source: 'lmw',
  available: true,
  notice: 'Vendor-prepared evidence, not an assessment.',
  statements: [{ id: 'fips', title: 'FIPS 140-3', text: 'Not validated.' }],
};

type Answer = { status: number; body: string } | Error;

function stubFetch(answer: Answer) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
    const url = typeof input === 'string' ? input : (input as Request).url;
    if (url !== PUBLIC_COMPLIANCE_URL) throw new Error(`unexpected fetch: ${url}`);
    if (answer instanceof Error) throw answer;
    return new Response(answer.body, {
      status: answer.status,
      headers: { 'content-type': 'application/json' },
    });
  });
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

const ok = (sections: unknown[]) => ({ status: 200, body: JSON.stringify({ sections }) });

describe('compliance page', () => {
  beforeEach(() => {
    mockPath = '/compliance';
    setAccessToken(null);
  });
  afterEach(() => {
    cleanup();
  });

  it('is open to everyone: the gate, the nav and the breadcrumbs all stand aside', () => {
    for (const p of ['/compliance', '/compliance/']) {
      expect(gateUnauth(p), p).toBe(true);
      expect(navUnauth(p), p).toBe(true);
      expect(shouldHideBreadcrumb(p), p).toBe(true);
    }
    // Exact match: a look-alike gets no free pass.
    for (const p of ['/compliance-admin', '/compliancex', '/compliance/x']) {
      expect(gateUnauth(p), p).toBe(false);
      expect(navUnauth(p), p).toBe(false);
    }
  });

  it('renders behind the session gate with no session check', async () => {
    const fetchMock = stubFetch(ok([OS]));
    render(
      <SessionGate>
        <CompliancePage />
      </SessionGate>,
    );
    expect(await screen.findByText('Disk encryption')).toBeTruthy();
    // Only the public endpoint: no /api/auth/refresh, no admin route.
    expect(fetchMock.mock.calls.map((c) => c[0])).toEqual([PUBLIC_COMPLIANCE_URL]);
    expect(mockRouterReplace).not.toHaveBeenCalled();
  });

  it('reads the endpoint with no credential', async () => {
    const fetchMock = stubFetch(ok([OS]));
    render(<CompliancePage />);
    await screen.findByText('Disk encryption');
    const init = fetchMock.mock.calls[0][1] as RequestInit;
    expect(init.credentials).toBe('omit');
    expect(new Headers(init.headers).has('authorization')).toBe(false);
  });

  it('shows the OS summary, then LM Warden statements, in order', async () => {
    stubFetch(ok([OS, LMW]));
    const { container } = render(<CompliancePage />);
    await screen.findByText('FIPS 140-3');
    const headings = Array.from(container.querySelectorAll('h2')).map((h) => h.textContent);
    expect(headings).toEqual(['LM Warden OS', 'LM Warden']);
    const titles = Array.from(container.querySelectorAll('h3')).map((h) => h.textContent);
    expect(titles).toEqual(['Disk encryption', 'Network', 'FIPS 140-3']);
    expect(screen.getByText(OS.notice)).toBeTruthy();
    expect(screen.getByText(LMW.notice)).toBeTruthy();
    expect(screen.getByText('No outbound calls by default.')).toBeTruthy();
  });

  it('renders markup in a statement as inert text', async () => {
    const evil = {
      ...OS,
      notice: '<img src=x onerror="window.__pwned=1">',
      statements: [
        { id: 'x', title: '<b>bold</b>', text: '<script>window.__pwned=1</script>' },
      ],
    };
    stubFetch(ok([evil]));
    const { container } = render(<CompliancePage />);
    await screen.findByText('<script>window.__pwned=1</script>');
    expect(container.querySelector('script')).toBeNull();
    expect(container.querySelector('img')).toBeNull();
    expect(container.querySelector('b')).toBeNull();
    expect(screen.getByText('<b>bold</b>')).toBeTruthy();
    expect(screen.getByText('<img src=x onerror="window.__pwned=1">')).toBeTruthy();
    expect((window as unknown as { __pwned?: number }).__pwned).toBeUndefined();
  });

  it('never renders HTML from the data', () => {
    const files = ['app/compliance/page.tsx', 'lib/compliance.ts'].map((f) =>
      readFileSync(path.resolve(__dirname, '../../src', f), 'utf8'),
    );
    for (const src of files) {
      expect(src).not.toMatch(/dangerouslySetInnerHTML|innerHTML|summary\.md/);
    }
  });

  it('404: says no statement is published', async () => {
    stubFetch({ status: 404, body: '{"detail":{"error_code":"no_statement"}}' });
    render(<CompliancePage />);
    expect(await screen.findByText(/No compliance statement is published/)).toBeTruthy();
    expect(screen.queryByRole('heading', { level: 2 })).toBeNull();
  });

  it.each<[string, Answer]>([
    ['503', { status: 503, body: '{"detail":{"error_code":"statement_unavailable"}}' }],
    ['500', { status: 500, body: 'Internal Server Error' }],
    ['a body that is not JSON', { status: 200, body: '<html>nope</html>' }],
    ['a body of the wrong shape', { status: 200, body: '{"sections":[{"source":"os"}]}' }],
    ['no section to show', { status: 200, body: '{"sections":[]}' }],
    ['a network error', new TypeError('Failed to fetch')],
  ])('%s: says the statement is unavailable', async (_name, answer) => {
    stubFetch(answer);
    render(<CompliancePage />);
    expect(await screen.findByText(/statement is unavailable/i)).toBeTruthy();
    expect(screen.queryByRole('heading', { level: 3 })).toBeNull();
  });

  it('marks one unreadable source and shows the other', async () => {
    stubFetch(ok([{ source: 'os', available: false, notice: null, statements: [] }, LMW]));
    const { container } = render(<CompliancePage />);
    await screen.findByText('FIPS 140-3');
    const headings = Array.from(container.querySelectorAll('h2')).map((h) => h.textContent);
    expect(headings).toEqual(['LM Warden OS', 'LM Warden']);
    expect(screen.getByText(/could not be read/)).toBeTruthy();
  });

  it('shows a loading state first, and nothing from a previous visit', async () => {
    let release: (r: Response) => void = () => {};
    vi.stubGlobal(
      'fetch',
      vi.fn(() => new Promise<Response>((r) => { release = r; })),
    );
    render(<CompliancePage />);
    expect(screen.getByRole('status')).toBeTruthy();
    release(new Response(JSON.stringify({ sections: [OS] }), { status: 200 }));
    await waitFor(() => expect(screen.getByText('Disk encryption')).toBeTruthy());
  });
});

describe('parsePublicCompliance', () => {
  it('keeps only the known fields', () => {
    const parsed = parsePublicCompliance({
      sections: [{ ...OS, extra: 'x', statements: [{ id: 'a', title: 'T', text: 'x', more: 1 }] }],
    });
    expect(parsed).toEqual({
      sections: [{ source: 'os', available: true, notice: OS.notice, statements: [{ id: 'a', title: 'T', text: 'x' }] }],
    });
  });

  it.each([
    null,
    [],
    { sections: 'x' },
    { sections: [{ source: 'other', available: true, notice: null, statements: [] }] },
    { sections: [{ source: 'os', available: 'yes', notice: null, statements: [] }] },
    { sections: [{ source: 'os', available: true, notice: 3, statements: [] }] },
    { sections: [{ source: 'os', available: true, notice: null, statements: [{ id: 'a', title: 'T' }] }] },
  ])('refuses %j', (body) => {
    expect(parsePublicCompliance(body)).toBeNull();
  });
});
