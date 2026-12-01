// The cache store's use moved from the Models page to /kv-store: the page no
// longer renders the panel nor asks for what only the panel needed. The per-model
// store setting (kv-store-section) stays.
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, cleanup } from '@testing-library/react';
import { SWRConfig } from 'swr';
import { readFileSync, existsSync } from 'node:fs';
import path from 'node:path';

import { setAccessToken, setCsrfToken } from '@/lib/auth-fetch';
import { KV_USAGE } from './kv-fixtures';

vi.mock('next/navigation', () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
  usePathname: () => '/models',
}));

import ModelsPage from '@/app/models/page';

const json = (b: unknown) => new Response(JSON.stringify(b), { status: 200, headers: { 'Content-Type': 'application/json' } });
const calls: string[] = [];

beforeEach(() => {
  setAccessToken('jwt', 900);
  setCsrfToken('csrf');
  calls.length = 0;
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    calls.push(url);
    if (url === '/api/auth/refresh') return json({ access_token: 'jwt' });
    if (url === '/api/csrf') return json({ csrf: 'csrf' });
    if (url === '/api/models') {
      return json({
        models: [{
          id: 'm-qwen', served_model_name: 'qwen3-235b-a22b', hf_repo: 'org/qwen', hf_revision: 'main', gpu_indices: [0],
          tensor_parallel_size: 1, status: 'loaded', pulled_bytes: 0, pulled_total: null, last_error: null, backend: 'vllm',
          kv_store: 'ram+nvme',
        }],
      });
    }
    if (url.startsWith('/api/kv/usage')) return json(KV_USAGE);
    return json({});
  }));
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('Models page', () => {
  it('lists the model and its store setting but no KV cache store panel', async () => {
    render(
      <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
        <ModelsPage />
      </SWRConfig>,
    );
    expect(await screen.findByText('qwen3-235b-a22b')).toBeInTheDocument();
    expect(screen.getByTestId('model-kv-store')).toHaveTextContent('KV cache store: RAM + disk');
    expect(screen.queryByTestId('kv-usage-table')).toBeNull();
    expect(screen.queryByText(/since the store started/)).toBeNull();
    expect(screen.queryByText(/No model has the KV cache store on/)).toBeNull();
    expect(calls.some((u) => u.startsWith('/api/tokens'))).toBe(false);
  });

  it('the panel component is gone from the source tree', () => {
    const root = path.resolve(__dirname, '../../src');
    expect(existsSync(path.join(root, 'components/kv/kv-usage-panel.tsx'))).toBe(false);
    expect(readFileSync(path.join(root, 'app/models/page.tsx'), 'utf8')).not.toMatch(/KvUsagePanel|kv-usage-panel/);
  });
});
