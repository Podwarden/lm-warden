import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, cleanup, act } from '@testing-library/react';
import { SWRConfig } from 'swr';
import SettingsPage from '@/app/settings/page';
import { setAccessToken, setCsrfToken } from '@/lib/auth-fetch';
import { promptLensSourceText } from '@/components/settings/prompt-lens-source';

// Settings > Privacy & data: the Prompt Lens switch (runtime setting
// `prompt_lens_enabled`, applied live). It explains what turning it on means,
// says which source decides the value in effect (the setting, the env
// variable under its new or deprecated name, or the default), and that kept
// captures on disk stay when it is turned off.

type Status = {
  enabled: boolean;
  source: 'setting' | 'env' | 'default';
  setting: boolean | null;
  env_var: string | null;
  env_value: boolean | null;
  last_change?: Record<string, unknown> | null;
};

function runtime(extra: Record<string, string | null> = {}) {
  return {
    admin_username: 'admin',
    admin_password: '***',
    hf_token: null,
    default_gpu_indices: '[]',
    prompt_lens_enabled: 'false',
    ...extra,
  };
}

function install(status: Status, rt = runtime()) {
  const calls: { method: string; url: string; body?: string }[] = [];
  let current = { ...status };
  let currentRt = { ...rt };
  const fetchMock = vi.fn(async (input: RequestInfo, init?: RequestInit) => {
    const url = typeof input === 'string' ? input : (input as Request).url;
    const method = (init?.method ?? 'GET').toUpperCase();
    calls.push({ method, url, body: typeof init?.body === 'string' ? init.body : undefined });
    if (method === 'GET' && url === '/api/settings/runtime') return new Response(JSON.stringify(currentRt));
    if (method === 'GET' && url === '/api/settings/env') return new Response(JSON.stringify({ settings: [] }));
    if (method === 'GET' && url === '/api/system/gpus') return new Response(JSON.stringify({ gpus: [] }));
    if (method === 'GET' && url === '/api/admin/prompt-lens/status') return new Response(JSON.stringify(current));
    if (method === 'PATCH' && url === '/api/settings/runtime') {
      const on = JSON.parse(String(init?.body)).prompt_lens_enabled as boolean | null;
      if (on === null) {
        const envOn = current.env_value === true;
        current = { ...current, enabled: envOn, source: current.env_var ? 'env' : 'default', setting: null };
        currentRt = { ...currentRt, prompt_lens_enabled: envOn ? 'true' : 'false' };
        return new Response(JSON.stringify({ ok: true, requires_restart: [], requires_restart_kinds: [] }));
      }
      current = { ...current, enabled: on, source: 'setting', setting: on };
      currentRt = { ...currentRt, prompt_lens_enabled: on ? 'true' : 'false' };
      return new Response(JSON.stringify({ ok: true, requires_restart: [], requires_restart_kinds: [] }));
    }
    return new Response('unmocked', { status: 404 });
  });
  vi.stubGlobal('fetch', fetchMock);
  return calls;
}

async function renderPage() {
  render(
    <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
      <SettingsPage />
    </SWRConfig>,
  );
  await act(async () => {
    await new Promise((r) => setTimeout(r, 0));
  });
  fireEvent.click(screen.getByRole('button', { name: 'Privacy & data' }));
  await act(async () => {
    await new Promise((r) => setTimeout(r, 0));
  });
}

describe('Settings — Prompt Lens switch', () => {
  beforeEach(() => {
    setAccessToken('test-jwt');
    setCsrfToken('test-csrf');
  });
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it('shows the switch on the Privacy & data tab with what it does', async () => {
    install({ enabled: false, source: 'default', setting: null, env_var: null, env_value: null });
    await renderPage();
    expect((await screen.findAllByText(/^Prompt Lens$/)).length).toBeGreaterThan(0);
    const box = screen.getByLabelText(/Prompt Lens/);
    expect(box).not.toBeChecked();
    const text = document.body.textContent ?? '';
    expect(text).toMatch(/prompts and replies are kept in memory only/i);
    expect(text).toMatch(/key holders see their own/i);
    expect(text).toMatch(/admins see all/i);
    expect(text).toMatch(/captures a key keeps on disk stay/i);
    expect(text).toMatch(/only admins can still open them/i);
    // Nothing saved: nothing to reset.
    expect(screen.queryByRole('button', { name: /use server default/i })).toBeNull();
    expect(await screen.findByTestId('prompt-lens-source')).toHaveTextContent(/Off by default/);
  });

  it('names the env variable in effect', async () => {
    install(
      { enabled: true, source: 'env', setting: null, env_var: 'VW_PROMPT_LENS_ENABLED', env_value: true },
      runtime({ prompt_lens_enabled: 'true' }),
    );
    await renderPage();
    const note = await screen.findByTestId('prompt-lens-source');
    await waitFor(() => expect(note).toHaveTextContent(/On, from VW_PROMPT_LENS_ENABLED/));
    expect(note).not.toHaveTextContent(/deprecated/);
    expect(screen.getByLabelText(/Prompt Lens/)).toBeChecked();
  });

  it('says when the setting overrides the env', async () => {
    install(
      { enabled: false, source: 'setting', setting: false, env_var: 'VW_PROMPT_LENS_ENABLED', env_value: true },
    );
    await renderPage();
    const note = await screen.findByTestId('prompt-lens-source');
    await waitFor(() => expect(note).toHaveTextContent(/Off, set here/));
    expect(note).toHaveTextContent(/overrides VW_PROMPT_LENS_ENABLED \(on\)/);
  });

  it('saves the switch alone and shows the new source', async () => {
    const calls = install({ enabled: false, source: 'default', setting: null, env_var: null, env_value: null });
    await renderPage();
    fireEvent.click(await screen.findByRole('button', { name: /^edit$/i }));
    fireEvent.click(screen.getByLabelText(/Prompt Lens/));
    const save = screen.getByRole('button', { name: /^save/i });
    await waitFor(() => expect(save).not.toBeDisabled());
    await act(async () => {
      fireEvent.click(save);
    });
    const patch = calls.find((c) => c.method === 'PATCH');
    expect(patch && JSON.parse(patch.body ?? '{}')).toEqual({ prompt_lens_enabled: true });
    await waitFor(() => expect(screen.getByTestId('prompt-lens-source')).toHaveTextContent(/On, set here/));
  });

  it('"Use server default" clears the saved switch so the env value applies again', async () => {
    const calls = install({
      enabled: false,
      source: 'setting',
      setting: false,
      env_var: 'VW_PROMPT_LENS_ENABLED',
      env_value: true,
    });
    await renderPage();
    const reset = await screen.findByRole('button', { name: /use server default/i });
    await act(async () => {
      fireEvent.click(reset);
    });
    const patch = calls.find((c) => c.method === 'PATCH');
    expect(patch && JSON.parse(patch.body ?? '{}')).toEqual({ prompt_lens_enabled: null });
    await waitFor(() =>
      expect(screen.getByTestId('prompt-lens-source')).toHaveTextContent(/On, from VW_PROMPT_LENS_ENABLED/),
    );
    await waitFor(() => expect(screen.getByLabelText(/Prompt Lens/)).toBeChecked());
  });

  it('shows who changed it last', async () => {
    install({
      enabled: true,
      source: 'setting',
      setting: true,
      env_var: null,
      env_value: null,
      last_change: {
        ts: 1795400000,
        actor: 'admin',
        via: 'session',
        old_enabled: false,
        new_enabled: true,
        old_source: 'default',
        new_source: 'setting',
      },
    } as Status);
    await renderPage();
    await waitFor(() =>
      expect(screen.getByTestId('prompt-lens-source')).toHaveTextContent(/Last changed by admin \(session\), off to on/),
    );
  });

  // Owner report 2026-11-23: with the value in effect coming from the env, the
  // checkbox already shows it, so ticking it changes nothing and Save (dirty
  // fields only) sends nothing: "On" could not be stored as a setting.
  it('env source: "Save as a setting here" stores the value in effect (in edit mode)', async () => {
    const calls = install(
      { enabled: true, source: 'env', setting: null, env_var: 'VW_PROMPT_LENS_ENABLED', env_value: true },
      runtime({ prompt_lens_enabled: 'true' }),
    );
    await renderPage();
    const store = await screen.findByRole('button', { name: /save as a setting here/i });
    // Same rules as the switch: only in edit mode.
    expect(store).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: /^edit$/i }));
    await waitFor(() => expect(screen.getByRole('button', { name: /save as a setting here/i })).toBeEnabled());
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /save as a setting here/i }));
    });
    const patch = calls.find((c) => c.method === 'PATCH');
    expect(patch && JSON.parse(patch.body ?? '{}')).toEqual({ prompt_lens_enabled: true });
    await waitFor(() => expect(screen.getByTestId('prompt-lens-source')).toHaveTextContent(/On, set here/));
    expect(screen.queryByRole('button', { name: /save as a setting here/i })).toBeNull();
    expect(screen.getByRole('button', { name: /use server default/i })).toBeInTheDocument();
  });

  it('env source: a refused save (admin token, session_only) says why', async () => {
    install(
      { enabled: true, source: 'env', setting: null, env_var: 'VW_PROMPT_LENS_ENABLED', env_value: true },
      runtime({ prompt_lens_enabled: 'true' }),
    );
    const base = globalThis.fetch as unknown as (i: RequestInfo, n?: RequestInit) => Promise<Response>;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo, init?: RequestInit) =>
      (init?.method ?? 'GET').toUpperCase() === 'PATCH'
        ? new Response(JSON.stringify({ detail: { code: 'session_only', message: 'Only a signed-in session can change this.' } }), { status: 403 })
        : base(input, init)));
    await renderPage();
    fireEvent.click(await screen.findByRole('button', { name: /^edit$/i }));
    await act(async () => {
      fireEvent.click(await screen.findByRole('button', { name: /save as a setting here/i }));
    });
    expect(await screen.findByRole('alert')).toHaveTextContent(/signed-in session/i);
  });

  it('outside edit mode the greyed switch says how to change it', async () => {
    install({ enabled: false, source: 'default', setting: null, env_var: null, env_value: null });
    await renderPage();
    expect(await screen.findByTestId('prompt-lens-edit-hint')).toHaveTextContent(/Press Edit to change/);
    fireEvent.click(screen.getByRole('button', { name: /^edit$/i }));
    await waitFor(() => expect(screen.queryByTestId('prompt-lens-edit-hint')).toBeNull());
  });
});


describe('Prompt Lens source text (on by default, #346)', () => {
  it('says On by default when nothing sets the switch', () => {
    const t = promptLensSourceText({
      enabled: true, source: 'default', setting: null, env_var: null, env_value: null,
    } as Parameters<typeof promptLensSourceText>[0]);
    expect(t).toMatch(/^On by default/);
  });
  it('says Off from the env when VW_PROMPT_LENS_ENABLED=false', () => {
    const t = promptLensSourceText({
      enabled: false, source: 'env', setting: null, env_var: 'VW_PROMPT_LENS_ENABLED', env_value: false,
    } as Parameters<typeof promptLensSourceText>[0]);
    expect(t).toMatch(/^Off, from VW_PROMPT_LENS_ENABLED/);
  });
});
