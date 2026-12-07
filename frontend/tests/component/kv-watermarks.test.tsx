/** Settings > Prompt cache: the watermark fields, their validation, and the per-engine tier labels. */
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { cleanup, render, screen, fireEvent, waitFor } from '@testing-library/react';
import { SWRConfig } from 'swr';

import { PromptCacheTab, watermarkError, TIER_LABEL } from '@/components/settings/prompt-cache-tab';
import { setAccessToken, setCsrfToken } from '@/lib/auth-fetch';
import { KV_USAGE } from './kv-fixtures';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  setAccessToken(null);
});
beforeEach(() => {
  setAccessToken('admin');
  setCsrfToken('c');
});

type Calls = { method: string; url: string; body?: unknown }[];

function tab(runtime: Record<string, unknown> = {}, models: Record<string, unknown> = {}) {
  const calls: Calls = [];
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? 'GET').toUpperCase();
      calls.push({ method, url, body: init?.body ? JSON.parse(String(init.body)) : undefined });
      if (url.startsWith('/api/settings/runtime')) {
        if (method === 'PATCH') return new Response(JSON.stringify({ ok: true, requires_restart: [] }));
        return new Response(JSON.stringify({ kv_store_nvme_dir: '/d', kv_store_nvme_cap_gb: '250', ...runtime }));
      }
      if (url.startsWith('/api/system/kv-store'))
        return new Response(
          JSON.stringify({
            daemon: { healthy: true, generation: 2, ram_requested_bytes: 8 * 1024 ** 3, ram_granted_bytes: 8 * 1024 ** 3 },
            models,
          }),
        );
      if (url.startsWith('/api/kv/usage')) return new Response(JSON.stringify(KV_USAGE));
      return new Response('{}', { status: 404 });
    }),
  );
  render(
    <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
      <PromptCacheTab />
    </SWRConfig>,
  );
  return calls;
}

const input = (id: string) => screen.getByLabelText(id, { selector: 'input' }) as HTMLInputElement;
const byId = (id: string) => document.getElementById(id) as HTMLInputElement;

describe('watermarkError', () => {
  it.each([
    ['90', '80', null],
    ['100', '99', null], // off: any low mark
    ['100', '1', null],
    ['50', '49', null],
    ['80', '80', 'The low mark must be below the high mark.'],
    ['70', '90', 'The low mark must be below the high mark.'],
    ['49', '10', 'The high mark is between 50 and 100.'],
    ['101', '10', 'The high mark is between 50 and 100.'],
    ['90', '0', 'The low mark is between 1 and 99.'],
    ['90', '100', 'The low mark is between 1 and 99.'],
    ['9x', '80', 'Both marks are whole numbers.'],
    ['', '80', 'Both marks are whole numbers.'],
    [' 90 ', ' 80 ', null],
  ])('high %j low %j', (h, l, want) => {
    expect(watermarkError(h, l)).toBe(want);
  });
});

describe('Prompt cache tab: watermarks', () => {
  it('shows the defaults 90 and 80 for both tiers when nothing is stored', async () => {
    tab();
    await screen.findByText('Making room early');
    expect(byId('kv-ram-high').value).toBe('90');
    expect(byId('kv-ram-low').value).toBe('80');
    expect(byId('kv-nvme-high').value).toBe('90');
    expect(byId('kv-nvme-low').value).toBe('80');
    expect(screen.queryByTestId('kv-ram-marks-error')).toBeNull();
  });

  it('shows stored values', async () => {
    tab({ kv_ram_high_pct: '95', kv_ram_low_pct: '60', kv_nvme_high_pct: 100, kv_nvme_low_pct: '70' });
    await screen.findByText('Making room early');
    expect([byId('kv-ram-high').value, byId('kv-ram-low').value]).toEqual(['95', '60']);
    expect([byId('kv-nvme-high').value, byId('kv-nvme-low').value]).toEqual(['100', '70']);
  });

  it('refuses a low mark not below the high one, says so, and disables Save', async () => {
    tab();
    await screen.findByText('Making room early');
    fireEvent.change(byId('kv-ram-low'), { target: { value: '90' } });
    expect(await screen.findByTestId('kv-ram-marks-error')).toHaveTextContent('The low mark must be below the high mark.');
    expect(screen.queryByTestId('kv-nvme-marks-error')).toBeNull();
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled();
    fireEvent.change(byId('kv-ram-low'), { target: { value: '85' } });
    await waitFor(() => expect(screen.queryByTestId('kv-ram-marks-error')).toBeNull());
    expect(screen.getByRole('button', { name: 'Save' })).toBeEnabled();
  });

  it('a high mark of 100 (off) takes any low mark', async () => {
    tab();
    await screen.findByText('Making room early');
    fireEvent.change(byId('kv-nvme-high'), { target: { value: '100' } });
    fireEvent.change(byId('kv-nvme-low'), { target: { value: '95' } });
    expect(screen.queryByTestId('kv-nvme-marks-error')).toBeNull();
    expect(screen.getByRole('button', { name: 'Save' })).toBeEnabled();
  });

  it('refuses out-of-range and non-numeric marks', async () => {
    tab();
    await screen.findByText('Making room early');
    fireEvent.change(byId('kv-nvme-high'), { target: { value: '30' } });
    expect(await screen.findByTestId('kv-nvme-marks-error')).toHaveTextContent('between 50 and 100');
    fireEvent.change(byId('kv-nvme-high'), { target: { value: 'abc' } });
    expect(await screen.findByTestId('kv-nvme-marks-error')).toHaveTextContent('whole numbers');
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled();
  });

  it('saves only what changed, as numbers, with no restart notice', async () => {
    const calls = tab();
    await screen.findByText('Making room early');
    fireEvent.change(byId('kv-ram-high'), { target: { value: '95' } });
    fireEvent.change(byId('kv-ram-low'), { target: { value: '70' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    await waitFor(() => expect(calls.some((c) => c.method === 'PATCH')).toBe(true));
    const patch = calls.find((c) => c.method === 'PATCH');
    expect(patch?.body).toEqual({ kv_ram_high_pct: 95, kv_ram_low_pct: 70 });
    expect(await screen.findByRole('status')).toHaveTextContent('Saved. The store uses the new settings now.');
  });

  it('sends nothing for an invalid pair', async () => {
    const calls = tab();
    await screen.findByText('Making room early');
    fireEvent.change(byId('kv-ram-low'), { target: { value: '95' } });
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled();
    expect(calls.some((c) => c.method === 'PATCH')).toBe(false);
  });

  it('has no compression control in the Community build', async () => {
    tab();
    await screen.findByText('Making room early');
    expect(screen.queryByText('Disk compression')).toBeNull();
    expect(document.getElementById('kv-ee-kv_store_compress')).toBeNull();
  });
});

describe('Prompt cache tab: engine tier states', () => {
  const MODELS = {
    qwen: { state: 'reattaching', reason: 'the KV store daemon restarted; the engine is attaching to the new one', generation: 1 },
    llama: { state: 'off_until_reload', reason: 'the engine did not reattach', generation: 1 },
    ok: { state: 'on', reason: null, generation: 2 },
  };

  it('labels a reattaching engine and one that is off until reload, and skips the ones that are on', async () => {
    tab({}, MODELS);
    const q = await screen.findByTestId('kv-model-tier-qwen');
    expect(q).toHaveTextContent('qwen: attaching to the restarted store again');
    expect(q).toHaveAttribute('data-state', 'reattaching');
    expect(screen.getByTestId('kv-model-tier-llama')).toHaveTextContent('tier off until the model is reloaded');
    expect(screen.queryByTestId('kv-model-tier-ok')).toBeNull();
  });

  it('shows no list when every engine is on', async () => {
    tab({}, { ok: MODELS.ok });
    await screen.findByText('Making room early');
    expect(screen.queryByTestId('kv-model-tiers')).toBeNull();
  });

  it('has a label for every state the api can report that is not "on"', () => {
    expect(Object.keys(TIER_LABEL).sort()).toEqual(['off_until_reload', 'reattaching', 'unavailable']);
  });
});
