/**
 * Every entry of the backend's environment catalogue (app/settings/env_catalog.py) must have a home
 * in the Settings menu: a field, a read-only row (the "Set on the host" list and its neighbours), or
 * the runtime setting that controls it. The list comes from tests/fixtures/env-catalogue.json,
 * which tests/test_env_catalogue_fixture.py keeps in step with the backend.
 */
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { SWRConfig } from 'swr';

import SettingsPage from '@/app/settings/page';
import { setAccessToken, setCsrfToken } from '@/lib/auth-fetch';
import { ENV_FIELDS, MANAGED_BY_RUNTIME } from '@/lib/env-fields';
import { RUNTIME_HINTS } from '@/lib/settings-hints';
import catalogue from '../fixtures/env-catalogue.json';

interface Entry {
  name: string;
  group: string;
  editable: boolean;
  managed_by: string | null;
  secret: boolean;
}
const CATALOGUE = catalogue as Entry[];

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  setAccessToken(null);
});
beforeEach(() => {
  setAccessToken('admin');
  setCsrfToken('c');
});

describe('the table of environment fields', () => {
  it('names only catalogue entries, each once', () => {
    const names = ENV_FIELDS.map((f) => f.name);
    expect(new Set(names).size).toBe(names.length);
    const known = new Set(CATALOGUE.map((c) => c.name));
    expect(names.filter((n) => !known.has(n))).toEqual([]);
  });

  it('places every catalogue entry: in the table, or with the runtime setting that manages it', () => {
    const inTable = new Set(ENV_FIELDS.map((f) => f.name));
    const missing = CATALOGUE.filter((c) => !inTable.has(c.name) && !MANAGED_BY_RUNTIME[c.name]).map((c) => c.name);
    expect(missing, `no home for: ${missing.join(', ')}`).toEqual([]);
  });

  it('points every managed entry at the runtime key the catalogue names, and that key has a field', () => {
    const managed = CATALOGUE.filter((c) => c.managed_by);
    expect(managed.map((c) => c.name).sort()).toEqual(Object.keys(MANAGED_BY_RUNTIME).sort());
    for (const c of managed) {
      expect(MANAGED_BY_RUNTIME[c.name].key).toBe(c.managed_by);
      expect(RUNTIME_HINTS[c.managed_by as string], c.name).toBeDefined();
    }
  });

  it('shows every locked entry read-only', () => {
    const byName = Object.fromEntries(ENV_FIELDS.map((f) => [f.name, f]));
    const bad = CATALOGUE.filter((c) => !c.editable && !c.managed_by && !byName[c.name]?.readOnly).map((c) => c.name);
    expect(bad).toEqual([]);
  });
});

describe('the Settings menu draws them', () => {
  it('renders a row for every catalogue entry across the tabs', async () => {
    // Every entry as a plain text setting: enough to be drawn.
    const settings = CATALOGUE.map((c) => ({
      name: c.name,
      group: c.group,
      description: '',
      kind: c.name.includes('COPY_') && c.name !== 'LMW_KV_COPY_BATCH_MB' ? 'bool' : 'str',
      default: '',
      minimum: null,
      maximum: null,
      choices: [],
      applies: c.group === 'kv-connector' ? 'model-load' : 'warden-restart',
      editable: c.editable && !c.managed_by,
      locked_reason: c.editable ? null : 'set on the host',
      managed_by: c.managed_by,
      secret: c.secret,
      environment: null,
      saved: null,
      in_effect: null,
      restart_pending: false,
    }));
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.startsWith('/api/settings/env')) return new Response(JSON.stringify({ settings }));
        if (url.startsWith('/api/settings/runtime')) return new Response(JSON.stringify({ admin_username: 'admin' }));
        if (url === '/api/edition') return new Response(JSON.stringify({ edition: 'community', features: [], load_errors: [] }));
        return new Response('{}', { status: 404 });
      }),
    );
    render(
      <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
        <SettingsPage />
      </SWRConfig>,
    );
    const seen = new Set<string>();
    const tabs = ['General', 'Access & security', 'Models & engines', 'Requests & limits', 'Prompt cache', 'Privacy & data', 'Website & updates', 'Prices', 'Advanced'];
    for (const label of tabs) {
      fireEvent.click(screen.getByRole('button', { name: label }));
      await act(async () => {
        await new Promise((r) => setTimeout(r, 30));
      });
      const adv = screen.queryByRole('button', { name: /Advanced tuning/ });
      if (adv) {
        fireEvent.click(adv);
        await act(async () => {
          await new Promise((r) => setTimeout(r, 30));
        });
      }
      document.querySelectorAll('[data-env-names]').forEach((el) =>
        (el.getAttribute('data-env-names') ?? '').split(' ').forEach((n) => seen.add(n)),
      );
    }
    const expected = CATALOGUE.filter((c) => !c.managed_by).map((c) => c.name);
    const missing = expected.filter((n) => !seen.has(n));
    expect(missing, `not drawn on any tab: ${missing.join(', ')}`).toEqual([]);
  });
});
