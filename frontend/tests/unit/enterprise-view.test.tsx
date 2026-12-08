import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, cleanup } from '@testing-library/react';
import { SWRConfig } from 'swr';

const hoisted = vi.hoisted(() => ({ view: 'foo' as string | null }));
// `gated` is opened by a nav item that needs feature `x`; `foo` by none.
vi.mock('@/lib/extensions', () => ({
  default: {
    views: { foo: () => <p>foo view body</p>, gated: () => <p>gated view body</p> },
    navItems: [{ href: '/enterprise?view=gated', label: 'Gated', icon: () => null, feature: 'x' }],
  },
}));
vi.mock('next/navigation', () => ({
  useSearchParams: () => ({ get: (k: string) => (k === 'view' ? hoisted.view : null) }),
}));

import EnterprisePage from '@/app/enterprise/page';

function stubEdition(answer: Response | Promise<Response>) {
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo) => {
    const url = typeof input === 'string' ? input : (input as Request).url;
    if (url === '/api/edition') return answer;
    return new Response('{}', { status: 200 });
  }));
}

const edition = (features: string[]) =>
  new Response(JSON.stringify({ edition: 'enterprise', features }), { status: 200 });

function renderPage() {
  render(
    <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
      <EnterprisePage />
    </SWRConfig>,
  );
}

describe('/enterprise', () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it('renders the view named by ?view=', () => {
    hoisted.view = 'foo';
    render(<EnterprisePage />);
    expect(screen.getByText('foo view body')).toBeInTheDocument();
  });

  it('says not found for an unknown view', () => {
    hoisted.view = 'nope';
    render(<EnterprisePage />);
    expect(screen.getByText(/not found/i)).toBeInTheDocument();
  });

  it('says not found with no view param', () => {
    hoisted.view = null;
    render(<EnterprisePage />);
    expect(screen.getByText(/not found/i)).toBeInTheDocument();
  });

  it('renders a gated view while its nav item\'s feature is listed', async () => {
    hoisted.view = 'gated';
    stubEdition(edition(['x']));
    renderPage();
    expect(await screen.findByText('gated view body')).toBeInTheDocument();
  });

  it('says not found for a gated view whose feature is not listed, as for an unknown view', async () => {
    hoisted.view = 'gated';
    stubEdition(edition(['other']));
    renderPage();
    expect(await screen.findByText(/not found/i)).toBeInTheDocument();
    expect(screen.queryByText('gated view body')).toBeNull();
  });

  it('says not found for a gated view when the edition cannot be read', async () => {
    hoisted.view = 'gated';
    stubEdition(new Response('{"detail":"forbidden"}', { status: 403 }));
    renderPage();
    expect(await screen.findByText(/not found/i)).toBeInTheDocument();
  });

  it('shows neither the view nor not found while the edition is loading', () => {
    hoisted.view = 'gated';
    stubEdition(new Promise<Response>(() => {}));
    renderPage();
    expect(screen.queryByText('gated view body')).toBeNull();
    expect(screen.queryByText(/not found/i)).toBeNull();
  });
});
