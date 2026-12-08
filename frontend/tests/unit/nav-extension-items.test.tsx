import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react';
import { SWRConfig } from 'swr';
import { Box } from 'lucide-react';

// An extension nav item shows only while /api/edition lists its feature.
const hoisted = vi.hoisted(() => ({
  navItems: [] as unknown[],
  path: '/models',
  search: '',
}));
vi.mock('@/lib/extensions', () => ({
  default: new Proxy({}, { get: (_t, k) => (k === 'navItems' ? hoisted.navItems : undefined) }),
}));
vi.mock('@/components/header-metrics', () => ({ HeaderMetrics: () => null }));
vi.mock('next/navigation', () => ({
  usePathname: () => hoisted.path,
  useRouter: () => ({ replace: vi.fn() }),
  useSearchParams: () => new URLSearchParams(hoisted.search),
}));

import { NavBar, isActiveExtensionHref } from '@/components/nav-bar';

function stubApi(features: string[]) {
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo) => {
    const url = typeof input === 'string' ? input : (input as Request).url;
    if (url === '/api/edition') {
      return new Response(JSON.stringify({ edition: 'enterprise', features }), { status: 200 });
    }
    return new Response('{}', { status: 200 });
  }));
}

function open() {
  render(
    <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
      <NavBar />
    </SWRConfig>,
  );
  fireEvent.click(screen.getByRole('button', { name: /open menu/i }));
}

describe('NavBar extension items', () => {
  afterEach(() => {
    cleanup();
    hoisted.navItems = [];
    hoisted.path = '/models';
    hoisted.search = '';
    vi.unstubAllGlobals();
  });

  it('shows an item when its feature is listed', async () => {
    hoisted.navItems = [{ href: '/enterprise?view=foo', label: 'Foo page', icon: Box, feature: 'x' }];
    stubApi(['x']);
    open();
    const link = await screen.findByRole('menuitem', { name: /foo page/i });
    expect(link).toHaveAttribute('href', '/enterprise?view=foo');
  });

  it('hides an item whose feature is not listed', async () => {
    hoisted.navItems = [{ href: '/enterprise?view=foo', label: 'Foo page', icon: Box, feature: 'x' }];
    stubApi(['other']);
    open();
    await waitFor(() => expect(fetch).toHaveBeenCalledWith('/api/edition', expect.anything()));
    expect(screen.queryByRole('menuitem', { name: /foo page/i })).toBeNull();
  });

  it('hides it before the edition has loaded', () => {
    hoisted.navItems = [{ href: '/enterprise?view=foo', label: 'Foo page', icon: Box, feature: 'x' }];
    stubApi(['x']);
    open();
    expect(screen.queryByRole('menuitem', { name: /foo page/i })).toBeNull();
  });

  it('marks an item active on its own view only, as core items are marked', async () => {
    hoisted.navItems = [
      { href: '/enterprise?view=foo', label: 'Foo page', icon: Box, feature: 'x' },
      { href: '/enterprise?view=bar', label: 'Bar page', icon: Box, feature: 'x' },
    ];
    hoisted.path = '/enterprise';
    hoisted.search = 'view=foo';
    stubApi(['x']);
    open();
    const foo = await screen.findByRole('menuitem', { name: /foo page/i });
    expect(foo).toHaveAttribute('aria-current', 'page');
    expect(screen.getByRole('menuitem', { name: /bar page/i })).not.toHaveAttribute('aria-current');
    // A core item is not active off its own path.
    expect(screen.getByRole('menuitem', { name: /^models$/i })).not.toHaveAttribute('aria-current');
  });

  it('matches the path and every query parameter of the href', () => {
    const q = (s: string) => new URLSearchParams(s);
    expect(isActiveExtensionHref('/enterprise?view=foo', '/enterprise', q('view=foo'))).toBe(true);
    expect(isActiveExtensionHref('/enterprise?view=foo', '/enterprise/', q('view=foo&x=1'))).toBe(true);
    expect(isActiveExtensionHref('/enterprise?view=foo', '/enterprise', q('view=bar'))).toBe(false);
    expect(isActiveExtensionHref('/enterprise?view=foo', '/enterprise', q(''))).toBe(false);
    expect(isActiveExtensionHref('/enterprise?view=foo', '/models', q('view=foo'))).toBe(false);
    expect(isActiveExtensionHref('/plain', '/plain', null)).toBe(true);
  });
});
