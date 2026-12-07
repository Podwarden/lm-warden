/**
 * Prompt-shaping opt-out toggles (#363): the key holder's own switch (read-only when the
 * admin turned shaping off), the admin's per-key switch, the model setting and the install
 * setting. The holder and admin key fields are "off" switches in the API; the toggles read
 * as the feature, so checked = shaping on = `prompt_shaping_off: false`.
 */
import { Suspense } from 'react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { SWRConfig } from 'swr';
import { setAccessToken, setCsrfToken } from '@/lib/auth-fetch';

vi.mock('next/navigation', () => ({
  usePathname: () => '/key/settings',
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
}));

import KeySettingsPage from '@/app/key/settings/page';
import { TokenPromptCacheCard } from '@/components/kv/token-prompt-cache-card';
import { ModelSettingsPage } from '@/components/models/model-settings-page';
import { PromptCacheTab } from '@/components/settings/prompt-cache-tab';
import { KEY_REPORT, KV_USAGE } from './kv-fixtures';

const HOLDER_LABEL = 'Let LM Warden reorder my prompts for cache reuse';
const SHARED_LABEL = 'Prompt shaping for cache reuse';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const patchBodies = (f: ReturnType<typeof vi.fn>) =>
  f.mock.calls
    .filter(([, i]) => (i as RequestInit | undefined)?.method === 'PATCH')
    .map(([u, i]) => [String(u), JSON.parse(String((i as RequestInit).body))] as const);

describe('key holder toggle', () => {
  const DETAIL = {
    id: 'tok1', name: 'dana-laptop', prefix: 'vw_k2x7a', created_at: '2026-09-12 10:00:00', expires_at: null,
    is_revoked: false, is_expired: false, is_paused: false, allowed_models: null, priority: 5,
    thinking_policy: 'client', anthropic_relay: true, kv_isolation: 'sharing', guard_effective: { mode: 'off' },
    models: [], prompt_shaping_off: false, prompt_shaping_admin_off: false,
  };

  function page(detail: Record<string, unknown>) {
    sessionStorage.setItem('vw-sessions-token', 'jwt-1');
    sessionStorage.setItem('vw-sessions-exp', String(Date.now() + 600_000));
    const f = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = String(input).split('?')[0];
      const method = (init?.method ?? 'GET').toUpperCase();
      if (method === 'GET' && path === '/api/me/key') return new Response(JSON.stringify(detail));
      if (method === 'GET' && path === '/api/me/key/cache') return new Response(JSON.stringify(KEY_REPORT));
      if (method === 'PATCH' && path === '/api/me/key')
        return new Response(JSON.stringify({ ...detail, ...JSON.parse(String(init?.body)) }));
      return new Response('{}', { status: 404 });
    });
    vi.stubGlobal('fetch', f);
    render(
      <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
        <KeySettingsPage />
      </SWRConfig>,
    );
    return f;
  }

  it('shaping on: the toggle is checked with its help text; turning it off PATCHes prompt_shaping_off: true', async () => {
    const f = page(DETAIL);
    const sw = await screen.findByRole('checkbox', { name: HOLDER_LABEL });
    expect(sw).toBeChecked();
    expect(sw).toBeEnabled();
    expect(screen.getByText("Off: LM Warden makes no cache-only changes to your prompts. Your key's and the model's own settings still apply. No such changes ship yet.")).toBeInTheDocument();
    expect(screen.queryByText('Turned off by your administrator.')).toBeNull();
    fireEvent.click(sw);
    await waitFor(() => expect(patchBodies(f)).toEqual([['/api/me/key', { prompt_shaping_off: true }]]));
  });

  it('the holder switched it off: unchecked; turning it on PATCHes prompt_shaping_off: false', async () => {
    const f = page({ ...DETAIL, prompt_shaping_off: true });
    const sw = await screen.findByRole('checkbox', { name: HOLDER_LABEL });
    expect(sw).not.toBeChecked();
    fireEvent.click(sw);
    await waitFor(() => expect(patchBodies(f)).toEqual([['/api/me/key', { prompt_shaping_off: false }]]));
  });

  it('the admin turned it off: unchecked, disabled, with the reason, and nothing is sent', async () => {
    const f = page({ ...DETAIL, prompt_shaping_admin_off: true });
    const sw = await screen.findByRole('checkbox', { name: HOLDER_LABEL });
    expect(sw).not.toBeChecked();
    expect(sw).toBeDisabled();
    expect(screen.getByText('Turned off by your administrator.')).toBeInTheDocument();
    fireEvent.click(sw);
    expect(patchBodies(f)).toEqual([]);
  });
});

describe('admin key toggle', () => {
  const card = (prompt_shaping_off: boolean | undefined) => {
    const onSave = vi.fn().mockResolvedValue(null);
    render(
      <TokenPromptCacheCard
        token={{ id: 't1', kv_isolation: 'sharing', prompt_shaping_off }}
        policy="lru"
        models={[]}
        onSave={onSave}
        onReset={vi.fn()}
      />,
    );
    return onSave;
  };

  it('on by default (field absent); turning it off sends prompt_shaping_off: true', async () => {
    const onSave = card(undefined);
    const sw = screen.getByRole('checkbox', { name: SHARED_LABEL });
    expect(sw).toBeChecked();
    fireEvent.click(sw);
    await waitFor(() => expect(onSave).toHaveBeenCalledWith({ prompt_shaping_off: true }));
  });

  it('switched off: unchecked; turning it on sends prompt_shaping_off: false', async () => {
    const onSave = card(true);
    const sw = screen.getByRole('checkbox', { name: SHARED_LABEL });
    expect(sw).not.toBeChecked();
    fireEvent.click(sw);
    await waitFor(() => expect(onSave).toHaveBeenCalledWith({ prompt_shaping_off: false }));
  });
});

describe('model toggle', () => {
  beforeEach(() => { setAccessToken('jwt'); setCsrfToken('csrf'); });

  const settings = (o: Record<string, unknown> = {}) => ({
    id: 'abc', served_model_name: 'm', hf_repo: 'o/m', hf_revision: 'main', gpu_indices: [0],
    tensor_parallel_size: 1, dtype: null, max_model_len: null, gpu_memory_utilization: 0.9,
    trust_remote_code: false, extra_args: [], extra_env: {}, supports_tools: null,
    supports_vision: null, supports_reasoning: null, status: 'loaded', pulled_bytes: 0,
    pulled_total: null, last_error: null, backend: 'vllm', n_gpu_layers: null, mmproj_filename: null,
    thinking_policy: 'client', ...o,
  });

  async function open(s: Record<string, unknown>) {
    const f = vi.fn(async (input: RequestInfo, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : (input as Request).url;
      const method = (init?.method ?? 'GET').toUpperCase();
      if (url === '/api/models/abc/settings' && method === 'GET') return new Response(JSON.stringify(s));
      if (url === '/api/models/abc/settings' && method === 'PATCH') return new Response('{"ok":true}');
      if (url === '/api/system/gpus')
        return new Response(JSON.stringify({ gpus: [{ index: 0, name: 'A4000', memory_total_mib: 16376, memory_used_mib: 0, utilization_pct: 0 }], probed_at: new Date().toISOString(), probe_error: null }));
      throw new Error(`unexpected fetch: ${method} ${url}`);
    });
    vi.stubGlobal('fetch', f);
    render(
      <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
        <Suspense fallback={null}><ModelSettingsPage id="abc" /></Suspense>
      </SWRConfig>,
    );
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });
    await screen.findByLabelText(/HF revision/i);
    return f;
  }

  it('is on when the field is absent or true, even on a loaded model; off then saves {prompt_shaping: false}', async () => {
    const f = await open(settings({ prompt_shaping: true }));
    const sw = screen.getByRole('switch', { name: SHARED_LABEL });
    expect(sw).toBeChecked();
    expect(sw).toBeEnabled();
    fireEvent.click(sw);
    const save = screen.getByRole('button', { name: /save/i });
    await waitFor(() => expect(save).not.toBeDisabled());
    fireEvent.click(save);
    await waitFor(() => expect(patchBodies(f)).toEqual([['/api/models/abc/settings', { prompt_shaping: false }]]));
  });

  it('reads off from false', async () => {
    await open(settings({ prompt_shaping: false }));
    expect(screen.getByRole('switch', { name: SHARED_LABEL })).not.toBeChecked();
  });
});

describe('Settings toggle', () => {
  beforeEach(() => setAccessToken('admin'));
  afterEach(() => setAccessToken(null));

  function tab(runtime: Record<string, string | null>) {
    const f = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.startsWith('/api/settings/runtime') && init?.method === 'PATCH') return new Response(JSON.stringify({ ok: true, requires_restart: [] }));
      if (url.startsWith('/api/settings/runtime')) return new Response(JSON.stringify(runtime));
      if (url.startsWith('/api/system/kv-store'))
        return new Response(JSON.stringify({ daemon: { healthy: true, generation: 1, ram_requested_bytes: 1, ram_granted_bytes: 1 }, models: {} }));
      if (url.startsWith('/api/kv/usage')) return new Response(JSON.stringify(KV_USAGE));
      return new Response('{}', { status: 404 });
    });
    vi.stubGlobal('fetch', f);
    render(
      <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
        <PromptCacheTab />
      </SWRConfig>,
    );
    return f;
  }

  it('absent means on; turning it off saves {prompt_shaping: false}', async () => {
    const f = tab({});
    const sw = await screen.findByRole('checkbox', { name: SHARED_LABEL });
    expect(sw).toBeChecked();
    fireEvent.click(sw);
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    await waitFor(() => expect(patchBodies(f)).toEqual([['/api/settings/runtime', { prompt_shaping: false }]]));
  });

  it('reads "false" as off; turning it on saves {prompt_shaping: true}', async () => {
    const f = tab({ prompt_shaping: 'false' });
    const sw = await screen.findByRole('checkbox', { name: SHARED_LABEL });
    expect(sw).not.toBeChecked();
    fireEvent.click(sw);
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    await waitFor(() => expect(patchBodies(f)).toEqual([['/api/settings/runtime', { prompt_shaping: true }]]));
  });
});
