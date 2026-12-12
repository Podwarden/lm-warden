// Unsigned-modules banner: shown only while /api/system/backends says
// modules_allow_unsigned is true; nothing when false, on error, or off the console.
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { render, screen, waitFor, cleanup } from '@testing-library/react';
import { SWRConfig } from 'swr';
import { setAccessToken, setCsrfToken } from '@/lib/auth-fetch';

let mockPath = '/models';
vi.mock('next/navigation', () => ({ usePathname: () => mockPath }));

import { UnsignedModulesBanner } from '@/components/modules/unsigned-modules-banner';

const TEXT = 'Unsigned engine modules are allowed (VW_MODULES_ALLOW_UNSIGNED=1). Use this only for development.';

function stub(body: object | null, code = 200) {
  const urls: string[] = [];
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo) => {
    const url = typeof input === 'string' ? input : (input as Request).url;
    urls.push(url);
    if (body === null) return new Response('no', { status: code });
    return new Response(JSON.stringify(body), { status: 200 });
  }));
  return urls;
}

const view = () =>
  render(<SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}><UnsignedModulesBanner /></SWRConfig>);

beforeEach(() => { mockPath = '/models'; setAccessToken('t'); setCsrfToken('c'); });
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe('UnsignedModulesBanner', () => {
  it('warns when unsigned modules are allowed', async () => {
    stub({ backends: [], modules_allow_unsigned: true });
    view();
    expect(await screen.findByRole('status')).toHaveTextContent(TEXT);
    // A standing notice, not an interruption.
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('is absent when they are not allowed', async () => {
    const urls = stub({ backends: [], modules_allow_unsigned: false });
    const { container } = view();
    await waitFor(() => expect(urls).toContain('/api/system/backends'));
    await new Promise((r) => setTimeout(r, 20));
    expect(container).toBeEmptyDOMElement();
  });

  it('is absent on a fetch error', async () => {
    stub(null, 500);
    const { container } = view();
    await new Promise((r) => setTimeout(r, 20));
    expect(container).toBeEmptyDOMElement();
  });

  it.each(['/login', '/setup/1', '/key/chat'])('makes no request on %s', async (p) => {
    mockPath = p;
    const urls = stub({ backends: [], modules_allow_unsigned: true });
    const { container } = view();
    await new Promise((r) => setTimeout(r, 20));
    expect(urls).toEqual([]);
    expect(container).toBeEmptyDOMElement();
  });
});
