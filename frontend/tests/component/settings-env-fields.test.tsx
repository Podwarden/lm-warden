/** Environment-backed settings drawn as normal fields (/api/settings/env) on the Settings tabs. */
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { cleanup, render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import { SWRConfig } from 'swr';

import { ModelsTab } from '@/components/settings/models-tab';
import { PrivacyTab } from '@/components/settings/privacy-tab';
import { RequestsTab } from '@/components/settings/requests-tab';
import { AccessTab } from '@/components/settings/access-tab';
import { AdvancedTab } from '@/components/settings/advanced-tab';
import { PromptCacheTab } from '@/components/settings/prompt-cache-tab';
import { rangeMessage } from '@/lib/env-format';
import { setAccessToken, setCsrfToken } from '@/lib/auth-fetch';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  setAccessToken(null);
});
beforeEach(() => {
  setAccessToken('admin');
  setCsrfToken('c');
});

const MB = 1024 * 1024;
const GB = 1024 * MB;

const base = {
  description: '',
  default: null,
  minimum: null,
  maximum: null,
  choices: [],
  applies: 'warden-restart',
  editable: true,
  locked_reason: null,
  managed_by: null,
  secret: false,
  environment: null,
  saved: null,
  restart_pending: false,
};
const row = (o: Record<string, unknown> & { name: string }) => ({ ...base, in_effect: o.default ?? null, ...o });
const num = (name: string, group: string, def: string, extra: Record<string, unknown> = {}) =>
  row({ name, group, kind: 'int', default: def, minimum: 0, maximum: 1e9, ...extra });

const SETTINGS = [
  // minutes: stored in seconds
  num('VW_LOAD_STALL_TIMEOUT_S', 'model-loading', '1200', { kind: 'float', minimum: 1, maximum: 86400 }),
  num('VW_LOAD_STALL_WARN_S', 'model-loading', '300', { kind: 'float', environment: '600', in_effect: '600' }),
  num('VW_LOAD_MAX_S', 'model-loading', '', { kind: 'float', minimum: 60, maximum: 1e7 }),
  num('VW_ENGINE_LOG_MAX_BYTES', 'model-loading', String(32 * MB), { in_effect: String(64 * MB), saved: String(64 * MB) }),
  row({ name: 'VW_GPU_PROBE', group: 'model-loading', kind: 'choice', default: '', choices: ['', 'auto', 'nvidia-smi'], in_effect: 'auto' }),
  num('VW_REQUEST_HISTORY_MAX_ROWS', 'storage-and-retention', '1000000', { minimum: 1000, maximum: 1e9 }),
  // GB: stored in bytes
  num('VW_CHAT_QUOTA_USER_BYTES', 'storage-and-retention', String(2 * GB), { maximum: 2 ** 50 }),
  row({ name: 'VW_RUNAWAY_MODE', group: 'runaway-generation', kind: 'choice', default: 'off', choices: ['off', 'log', 'enforce'], in_effect: 'off' }),
  num('VW_REQUEST_MAX_WALL_S', 'proxy', '0', { kind: 'float', maximum: 1e6 }),
  // read-only
  row({ name: 'VW_FRONTEND_ORIGIN', group: 'network-and-security', kind: 'str', editable: false, locked_reason: 'a security boundary; set it in the host environment on purpose', environment: 'https://lm.example.com', in_effect: 'https://lm.example.com' }),
  row({ name: 'VW_COOKIE_SECRET', group: 'install', kind: 'str', secret: true, editable: false, locked_reason: 'a secret; set it in the host environment', environment: '********', in_effect: '********' }),
  row({ name: 'LM_SETUP_CODE', group: 'install', kind: 'str', secret: true, editable: false, locked_reason: 'a secret; set it in the host environment' }),
  row({ name: 'LM_BOOTSTRAP_ADMIN_USERNAME', group: 'install', kind: 'str', editable: false, locked_reason: 'a secret; set it in the host environment' }),
  row({ name: 'VW_DATA_DIR', group: 'install', kind: 'str', editable: false, locked_reason: 'set by the installation', default: '/data', in_effect: '/data' }),
  // connector
  row({ name: 'LMW_KV_WINDOW_CHUNK_TOKENS', group: 'kv-connector', kind: 'int', applies: 'model-load', default: '0', minimum: 0, maximum: 1e6 }),
  row({ name: 'LMW_KV_COPY_BATCH', group: 'kv-connector', kind: 'bool', applies: 'model-load', default: '0' }),
  row({ name: 'LMW_KV_COPY_KERNEL', group: 'kv-connector', kind: 'bool', applies: 'model-load', default: '0' }),
  row({ name: 'LMW_KV_LOOKUP_TIMEOUT_S', group: 'kv-connector', kind: 'float', applies: 'model-load', default: '0.3', minimum: 0.001, maximum: 60, saved: '0.5', in_effect: '0.5' }),
];

function mount(
  ui: React.ReactElement,
  patch: (body: unknown) => Response = () => new Response(JSON.stringify({ ok: true, requires_restart_kinds: [] })),
  settings: unknown[] = SETTINGS,
  runtimePatch: (body: unknown) => Response = () => new Response(JSON.stringify({ ok: true, requires_restart: [], requires_restart_kinds: [] })),
  lensStatus: Record<string, unknown> | null = null,
) {
  const calls: { method: string; url: string; body?: Record<string, unknown> }[] = [];
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? 'GET').toUpperCase();
      const body = init?.body ? JSON.parse(String(init.body)) : undefined;
      calls.push({ method, url, body });
      if (url.startsWith('/api/settings/env')) {
        return method === 'PATCH' ? patch(body) : new Response(JSON.stringify({ settings }));
      }
      if (lensStatus && url.startsWith('/api/admin/prompt-lens/status')) {
        return new Response(JSON.stringify(lensStatus));
      }
      if (url.startsWith('/api/settings/runtime')) {
        if (method === 'PATCH') return runtimePatch(body);
        return new Response(JSON.stringify({ admin_username: 'admin', vllm_version: '0.9.2', log_retention_lines: '5000', prompt_lens_enabled: 'false' }));
      }
      return new Response('{}', { status: 404 });
    }),
  );
  render(<SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>{ui}</SWRConfig>);
  return calls;
}
const envPatches = (c: { method: string; url: string; body?: Record<string, unknown> }[]) =>
  c.filter((x) => x.method === 'PATCH' && x.url.startsWith('/api/settings/env'));
const runtimePatches = (c: { method: string; url: string; body?: Record<string, unknown> }[]) =>
  c.filter((x) => x.method === 'PATCH' && x.url.startsWith('/api/settings/runtime'));
const inRow = (name: string) => within(screen.getByTestId(`env-row-${name}`));

const edit = async () => fireEvent.click(await screen.findByRole('button', { name: /^edit$/i }));
const save = () => fireEvent.click(screen.getByRole('button', { name: /^save/i }));

describe('env-backed fields: plain labels, units, one save', () => {
  it('shows a stored number in the unit of the label, with no variable name', async () => {
    mount(<ModelsTab />);
    const input = (await screen.findByLabelText('Give up after no progress')) as HTMLInputElement;
    expect(input.value).toBe('20'); // 1200 s
    expect(screen.getByTestId('env-row-VW_LOAD_STALL_TIMEOUT_S').textContent).toContain('minutes');
    expect(screen.queryByText('VW_LOAD_STALL_TIMEOUT_S')).toBeNull();
    expect(input).toBeDisabled(); // until Edit
    expect(inRow('VW_LOAD_STALL_TIMEOUT_S').queryByRole('button', { name: 'Save' })).toBeNull();
  });

  it('has no always-on range line', async () => {
    mount(<ModelsTab />);
    await screen.findByLabelText('Give up after no progress');
    expect(document.body.textContent).not.toMatch(/Allowed:/);
  });

  it('converts minutes to seconds on save and sends only the changed variable', async () => {
    const calls = mount(<ModelsTab />);
    await edit();
    fireEvent.change(await screen.findByLabelText('Give up after no progress'), { target: { value: '25' } });
    save();
    await waitFor(() => expect(envPatches(calls)).toHaveLength(1));
    expect(envPatches(calls)[0].body).toEqual({ VW_LOAD_STALL_TIMEOUT_S: 1500 });
    expect(runtimePatches(calls)).toHaveLength(0);
  });

  it('one Save sends the runtime change and the environment change, each to its own endpoint', async () => {
    const calls = mount(
      <ModelsTab />,
      () => new Response(JSON.stringify({ ok: true, requires_restart_kinds: ['warden-restart'] })),
      SETTINGS,
      () => new Response(JSON.stringify({ ok: true, requires_restart: ['warden-restart'], requires_restart_kinds: ['warden-restart'] })),
    );
    await edit();
    fireEvent.change(await screen.findByLabelText('vLLM version'), { target: { value: '0.10.0' } });
    fireEvent.change(screen.getByLabelText('Give up after no progress'), { target: { value: '30' } });
    fireEvent.change(screen.getByLabelText('Engine log size before it rotates'), { target: { value: '128' } });
    save();
    await waitFor(() => expect(runtimePatches(calls)).toHaveLength(1));
    expect(runtimePatches(calls)[0].body).toEqual({ vllm_version: '0.10.0' });
    expect(envPatches(calls)).toHaveLength(1);
    expect(envPatches(calls)[0].body).toEqual({ VW_LOAD_STALL_TIMEOUT_S: 1800, VW_ENGINE_LOG_MAX_BYTES: 128 * MB });
    // the environment values were checked first
    const order = calls.filter((c) => c.method === 'PATCH').map((c) => (c.url.includes('/env') ? 'env' : 'runtime'));
    expect(order).toEqual(['env', 'runtime']);
    // one restart notice for both
    await waitFor(() => expect(screen.getAllByText(/warden process must be restarted/)).toHaveLength(1));
  });

  it('a refused environment value keeps the draft, shows the error on the field and sends nothing else', async () => {
    const calls = mount(
      <ModelsTab />,
      () => new Response(JSON.stringify({ detail: 'VW_LOAD_STALL_TIMEOUT_S: not allowed right now' }), { status: 422 }),
    );
    await edit();
    fireEvent.change(await screen.findByLabelText('vLLM version'), { target: { value: '0.10.0' } });
    fireEvent.change(screen.getByLabelText('Give up after no progress'), { target: { value: '30' } });
    save();
    const err = await screen.findByTestId('env-error-VW_LOAD_STALL_TIMEOUT_S');
    expect(err.textContent).toBe('not allowed right now');
    expect(runtimePatches(calls)).toHaveLength(0);
    expect((screen.getByLabelText('Give up after no progress') as HTMLInputElement).value).toBe('30');
    expect((screen.getByLabelText('vLLM version') as HTMLInputElement).value).toBe('0.10.0');
    // still in edit mode, ready to fix and save again
    expect(screen.getByRole('button', { name: /^save/i })).not.toBeDisabled();
  });

  it('says in plain words when a number is out of range, and sends nothing', async () => {
    const calls = mount(<ModelsTab />);
    await edit();
    fireEvent.change(await screen.findByLabelText('Give up after no progress'), { target: { value: '2000' } });
    save();
    expect((await screen.findByTestId('env-error-VW_LOAD_STALL_TIMEOUT_S')).textContent).toBe('Enter a value from 1 second to 24 hours.');
    fireEvent.change(screen.getByLabelText('Overall load cap'), { target: { value: '0.001' } });
    save();
    expect((await screen.findByTestId('env-error-VW_LOAD_MAX_S')).textContent).toBe('Enter a value from 1 minute to 2,777 hours.');
    expect(envPatches(calls)).toHaveLength(0);
  });

  it('converts MB and GB to bytes, and fractions of a unit', async () => {
    const calls = mount(<PrivacyTab />);
    await edit();
    const quota = (await screen.findByLabelText('Attachments per user')) as HTMLInputElement;
    expect(quota.value).toBe('2');
    fireEvent.change(quota, { target: { value: '1.5' } });
    save();
    await waitFor(() => expect(envPatches(calls)).toHaveLength(1));
    expect(envPatches(calls)[0].body).toEqual({ VW_CHAT_QUOTA_USER_BYTES: 1.5 * GB });
  });

  it('shows large numbers with thousands separators and saves the plain number', async () => {
    const calls = mount(<PrivacyTab />);
    await edit();
    const rows = (await screen.findByLabelText('Keep at most')) as HTMLInputElement;
    expect(rows.value).toBe('1,000,000');
    fireEvent.change(rows, { target: { value: '2,500,000' } });
    expect(rows.value).toBe('2,500,000');
    save();
    await waitFor(() => expect(envPatches(calls)).toHaveLength(1));
    expect(envPatches(calls)[0].body).toEqual({ VW_REQUEST_HISTORY_MAX_ROWS: 2500000 });
  });

  it('shows MB for the engine log size and saves bytes', async () => {
    const calls = mount(<ModelsTab />);
    await edit();
    const input = (await screen.findByLabelText('Engine log size before it rotates')) as HTMLInputElement;
    expect(input.value).toBe('64');
    fireEvent.change(input, { target: { value: '0' } });
    save();
    await waitFor(() => expect(envPatches(calls)).toHaveLength(1));
    expect(envPatches(calls)[0].body).toEqual({ VW_ENGINE_LOG_MAX_BYTES: 0 });
  });

  it('a blank optional number saves as blank; a blank required number is refused', async () => {
    const calls = mount(<ModelsTab />);
    await edit();
    fireEvent.change(await screen.findByLabelText('Overall load cap'), { target: { value: '2' } });
    save();
    await waitFor(() => expect(envPatches(calls)).toHaveLength(1));
    expect(envPatches(calls)[0].body).toEqual({ VW_LOAD_MAX_S: 7200 });

    await edit();
    fireEvent.change(await screen.findByLabelText('Give up after no progress'), { target: { value: '' } });
    save();
    expect((await screen.findByTestId('env-error-VW_LOAD_STALL_TIMEOUT_S')).textContent).toBe('Enter a number.');
    expect(envPatches(calls)).toHaveLength(1);
  });

  it('Reset to default shows only for a saved value, and clears it on Save, not at once', async () => {
    const calls = mount(<ModelsTab />);
    await edit();
    await screen.findByLabelText('Engine log size before it rotates');
    expect(screen.queryByTestId('env-reset-VW_LOAD_STALL_TIMEOUT_S')).toBeNull();
    fireEvent.click(screen.getByTestId('env-reset-VW_ENGINE_LOG_MAX_BYTES'));
    expect(envPatches(calls)).toHaveLength(0);
    expect((screen.getByLabelText('Engine log size before it rotates') as HTMLInputElement).value).toBe('32');
    expect(screen.getByTestId('env-reset-note-VW_ENGINE_LOG_MAX_BYTES')).toBeTruthy();
    save();
    await waitFor(() => expect(envPatches(calls)).toHaveLength(1));
    expect(envPatches(calls)[0].body).toEqual({ VW_ENGINE_LOG_MAX_BYTES: null });
  });

  it('Cancel drops edits and marks', async () => {
    const calls = mount(<ModelsTab />);
    await edit();
    fireEvent.change(await screen.findByLabelText('Give up after no progress'), { target: { value: '30' } });
    fireEvent.click(screen.getByTestId('env-reset-VW_ENGINE_LOG_MAX_BYTES'));
    fireEvent.click(screen.getByRole('button', { name: /^cancel$/i }));
    expect((screen.getByLabelText('Give up after no progress') as HTMLInputElement).value).toBe('20');
    expect(screen.queryByTestId('env-reset-note-VW_ENGINE_LOG_MAX_BYTES')).toBeNull();
    expect(envPatches(calls)).toHaveLength(0);
  });

  it('tags a field that applies after a restart, and shows the notice after a save that asks for one', async () => {
    mount(<ModelsTab />, () => new Response(JSON.stringify({ ok: true, requires_restart_kinds: ['warden-restart'] })));
    await edit();
    await screen.findByLabelText('Give up after no progress');
    expect(screen.getByTestId('env-after-restart-VW_LOAD_STALL_TIMEOUT_S').textContent).toBe('after restart');
    fireEvent.change(screen.getByLabelText('Give up after no progress'), { target: { value: '30' } });
    save();
    await waitFor(() => expect(screen.getByRole('status').textContent).toMatch(/warden process must be restarted/));
  });

  it('says when the value comes from the host file, and not once it is saved', async () => {
    mount(<ModelsTab />);
    await screen.findByLabelText('Warn as stalled after');
    expect(screen.getByTestId('env-host-VW_LOAD_STALL_WARN_S').textContent).toBe('from the host file');
    expect((screen.getByLabelText('Warn as stalled after') as HTMLInputElement).value).toBe('10');
    expect(screen.queryByTestId('env-host-VW_ENGINE_LOG_MAX_BYTES')).toBeNull();
    expect(screen.queryByTestId('env-host-VW_LOAD_STALL_TIMEOUT_S')).toBeNull();
  });

  it('draws a choice with plain labels and maps the host value "auto" onto the first', async () => {
    const calls = mount(<ModelsTab />);
    await edit();
    const sel = (await screen.findByLabelText('Read GPUs with')) as HTMLSelectElement;
    expect(sel.value).toBe('');
    expect(within(sel).getByRole('option', { name: 'NVML, falling back to nvidia-smi' })).toBeTruthy();
    fireEvent.change(sel, { target: { value: 'nvidia-smi' } });
    save();
    await waitFor(() => expect(envPatches(calls)).toHaveLength(1));
    expect(envPatches(calls)[0].body).toEqual({ VW_GPU_PROBE: 'nvidia-smi' });
  });

  it('runaway mode reads Off / Record only / Stop them and saves off, log, enforce', async () => {
    const calls = mount(<RequestsTab />);
    await edit();
    const sel = await screen.findByLabelText('When an answer runs away');
    expect(within(sel).getAllByRole('option').map((o) => o.textContent)).toEqual(['Off', 'Record only', 'Stop them']);
    expect(screen.getByText(/content logging, which is set on the host/)).toBeTruthy();
    fireEvent.change(sel, { target: { value: 'enforce' } });
    save();
    await waitFor(() => expect(envPatches(calls)).toHaveLength(1));
    expect(envPatches(calls)[0].body).toEqual({ VW_RUNAWAY_MODE: 'enforce' });
  });
});

describe('validation on blur, and no re-formatting while typing', () => {
  it('shows the plain-words range as soon as a number loses focus', async () => {
    const calls = mount(<RequestsTab />);
    await edit();
    const box = (await screen.findByLabelText('Longest request')) as HTMLInputElement;
    fireEvent.focus(box);
    fireEvent.change(box, { target: { value: '999,999' } });
    expect(screen.queryByTestId('env-error-VW_REQUEST_MAX_WALL_S')).toBeNull();
    fireEvent.blur(box);
    expect((await screen.findByTestId('env-error-VW_REQUEST_MAX_WALL_S')).textContent).toBe('Enter a value up to 277 hours.');
    // typing again clears it; a fine value stays quiet on blur
    fireEvent.change(box, { target: { value: '30' } });
    expect(screen.queryByTestId('env-error-VW_REQUEST_MAX_WALL_S')).toBeNull();
    fireEvent.blur(box);
    expect(screen.queryByTestId('env-error-VW_REQUEST_MAX_WALL_S')).toBeNull();
    expect(envPatches(calls)).toHaveLength(0);
  });

  it('shows plain digits while the box has focus and separators once it does not', async () => {
    mount(<PrivacyTab />);
    await edit();
    const rows = (await screen.findByLabelText('Keep at most')) as HTMLInputElement;
    expect(rows.value).toBe('1,000,000');
    fireEvent.focus(rows);
    expect(rows.value).toBe('1000000');
    fireEvent.change(rows, { target: { value: '12345678' } });
    expect(rows.value).toBe('12345678');
    fireEvent.blur(rows);
    expect(rows.value).toBe('12,345,678');
  });
});

describe('every field wears the same row', () => {
  it('runtime fields have a short help, a unit after the number, the after-restart tag and no old chips', async () => {
    mount(<ModelsTab />);
    await edit();
    const version = await screen.findByLabelText('vLLM version');
    const row = version.closest('[class*="grid"]') as HTMLElement;
    expect(within(row).getByText('after restart')).toBeTruthy();
    expect(document.body.textContent).not.toMatch(/requires warden-restart|Some fields here require/);
    // a switch with its state in words, and units after numbers instead of "(seconds)" in the label
    expect((screen.getByLabelText('Watch engines and restart them') as HTMLInputElement).getAttribute('role')).toBe('switch');
    expect(screen.getByText('Restarts an engine that stops answering. Turn off only to keep a crashed engine as it is for debugging.')).toBeTruthy();
    const every = screen.getByLabelText('Check every');
    expect(every.parentElement?.textContent).toContain('seconds');
    expect(screen.getByLabelText('Restart after').parentElement?.textContent).toContain('failed checks');
    expect(screen.getByLabelText('Log lines shown in the console').parentElement?.textContent).toContain('lines');
  });

  it('a runtime number with a unit edits and saves like before', async () => {
    const calls = mount(<ModelsTab />);
    await edit();
    fireEvent.change(await screen.findByLabelText('Log lines shown in the console'), { target: { value: '8000' } });
    save();
    await waitFor(() => expect(runtimePatches(calls)).toHaveLength(1));
    expect(runtimePatches(calls)[0].body).toEqual({ log_retention_lines: 8000 });
  });
});

describe('plain-words ranges', () => {
  const minutes = { name: 'x', tab: 'models', section: 's', label: 'x', unit: 'minutes', factor: 60 } as const;
  it('picks the larger unit and rounds the safe way', () => {
    expect(rangeMessage(1, 86400, minutes)).toBe('Enter a value from 1 second to 24 hours.');
    expect(rangeMessage(null, 1e6, minutes)).toBe('Enter a value up to 277 hours.');
    expect(rangeMessage(60, null, minutes)).toBe('Enter a value of at least 1 minute.');
    expect(rangeMessage(0.5, 3600, { ...minutes, unit: 'seconds', factor: undefined })).toBe('Enter a value from 0.5 seconds to 1 hour.');
  });
  it('writes sizes in MB or GB and numbers with separators', () => {
    expect(rangeMessage(0, 2 ** 40, { ...minutes, unit: 'GB', factor: GB })).toBe('Enter a value up to 1,024 GB.');
    expect(rangeMessage(1000, 1_000_000_000, { ...minutes, unit: 'requests', factor: undefined })).toBe('Enter a value from 1,000 requests to 1,000,000,000 requests.');
  });
});

describe('read-only values', () => {
  it('shows the value, the reason and the variable name in small print, with nothing to edit', async () => {
    mount(<AccessTab />);
    await screen.findByTestId('env-row-VW_FRONTEND_ORIGIN');
    expect(screen.getByTestId('env-value-VW_FRONTEND_ORIGIN').textContent).toBe('https://lm.example.com');
    const small = screen.getByTestId('env-locked-VW_FRONTEND_ORIGIN').textContent ?? '';
    expect(small).toContain('a security boundary');
    expect(small).toContain('VW_FRONTEND_ORIGIN');
    expect(inRow('VW_FRONTEND_ORIGIN').queryByRole('button')).toBeNull();
    expect(inRow('VW_FRONTEND_ORIGIN').queryByRole('textbox')).toBeNull();
  });

  it('shows a secret only as set or not set', async () => {
    mount(<AdvancedTab />);
    await screen.findByTestId('env-row-VW_COOKIE_SECRET');
    expect(screen.getByTestId('env-value-VW_COOKIE_SECRET').textContent).toBe('set');
    expect(screen.getByTestId('env-value-LM_SETUP_CODE').textContent).toBe('not set');
    expect(document.body.textContent).not.toContain('********');
    expect(screen.getByTestId('env-value-VW_DATA_DIR').textContent).toBe('/data');
  });

  it('does not call the bootstrap username a secret', async () => {
    mount(<AdvancedTab />);
    const small = (await screen.findByTestId('env-locked-LM_BOOTSTRAP_ADMIN_USERNAME')).textContent ?? '';
    expect(small).toContain('set at install; change it in the host environment');
    expect(small).not.toMatch(/secret/);
  });
});

describe('Prompt cache: Advanced tuning', () => {
  async function open() {
    const calls = mount(<PromptCacheTab />);
    const toggle = await screen.findByRole('button', { name: /Advanced tuning/ });
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(calls.some((c) => c.url.startsWith('/api/settings/env'))).toBe(false);
    fireEvent.click(toggle);
    await screen.findByLabelText('Resume part-way through prompts');
    return calls;
  }
  const saveBottom = () => fireEvent.click(screen.getByRole('button', { name: 'Save' }));

  it('is collapsed until opened and has the note; the raw connector section is gone', async () => {
    await open();
    expect(screen.getByText('Applies to each model at its next load. A model\'s own engine settings override these.')).toBeTruthy();
    expect(screen.queryByText(/Connector tuning/)).toBeNull();
    expect(screen.queryByText('LMW_KV_WINDOW_CHUNK_TOKENS')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Save' })).toBeDisabled();
  });

  it('joins the tab\'s Discard and Save: nothing is sent until Save', async () => {
    const calls = await open();
    const sel = screen.getByLabelText('Resume part-way through prompts') as HTMLSelectElement;
    expect(sel.value).toBe('0');
    expect(within(sel).getAllByRole('option').map((o) => o.textContent)).toEqual([
      'Off', 'Every 256 tokens', 'Every 512 tokens', 'Every 1,024 tokens', 'Every 2,048 tokens', 'Custom',
    ]);
    fireEvent.change(sel, { target: { value: '1024' } });
    expect(envPatches(calls)).toHaveLength(0);
    fireEvent.click(screen.getByRole('button', { name: 'Discard' }));
    expect(sel.value).toBe('0');
    fireEvent.change(sel, { target: { value: '1024' } });
    saveBottom();
    await waitFor(() => expect(envPatches(calls)).toHaveLength(1));
    expect(envPatches(calls)[0].body).toEqual({ LMW_KV_WINDOW_CHUNK_TOKENS: 1024 });
    expect(runtimePatches(calls)).toHaveLength(0);
  });

  it('window chunk: Custom takes any number', async () => {
    const calls = await open();
    const sel = screen.getByLabelText('Resume part-way through prompts') as HTMLSelectElement;
    fireEvent.change(sel, { target: { value: 'custom' } });
    fireEvent.change(screen.getByLabelText('Custom number of tokens'), { target: { value: '300' } });
    saveBottom();
    await waitFor(() => expect(envPatches(calls)).toHaveLength(1));
    expect(envPatches(calls)[0].body).toEqual({ LMW_KV_WINDOW_CHUNK_TOKENS: 300 });
  });

  it('window chunk: a saved preset shows as that preset, and Off saves 0', async () => {
    const withSaved = SETTINGS.map((r) => (r.name === 'LMW_KV_WINDOW_CHUNK_TOKENS' ? { ...r, saved: '512', in_effect: '512' } : r));
    const calls = mount(<PromptCacheTab />, undefined, withSaved);
    fireEvent.click(await screen.findByRole('button', { name: /Advanced tuning/ }));
    const sel = (await screen.findByLabelText('Resume part-way through prompts')) as HTMLSelectElement;
    expect(sel.value).toBe('512');
    fireEvent.change(sel, { target: { value: '0' } });
    saveBottom();
    await waitFor(() => expect(envPatches(calls)).toHaveLength(1));
    expect(envPatches(calls)[0].body).toEqual({ LMW_KV_WINDOW_CHUNK_TOKENS: 0 });
  });

  it('window chunk: a saved odd value opens as Custom', async () => {
    const withSaved = SETTINGS.map((r) => (r.name === 'LMW_KV_WINDOW_CHUNK_TOKENS' ? { ...r, saved: '300', in_effect: '300' } : r));
    mount(<PromptCacheTab />, undefined, withSaved);
    fireEvent.click(await screen.findByRole('button', { name: /Advanced tuning/ }));
    const sel = (await screen.findByLabelText('Resume part-way through prompts')) as HTMLSelectElement;
    expect(sel.value).toBe('custom');
    expect((screen.getByLabelText('Custom number of tokens') as HTMLInputElement).value).toBe('300');
  });

  it('copy method maps onto the two switches', async () => {
    const calls = await open();
    const sel = screen.getByLabelText('Copy method') as HTMLSelectElement;
    expect(sel.value).toBe('standard');
    fireEvent.change(sel, { target: { value: 'batched' } });
    saveBottom();
    await waitFor(() => expect(envPatches(calls)).toHaveLength(1));
    expect(envPatches(calls)[0].body).toEqual({ LMW_KV_COPY_BATCH: true, LMW_KV_COPY_KERNEL: false });
    fireEvent.change(sel, { target: { value: 'kernel' } });
    saveBottom();
    await waitFor(() => expect(envPatches(calls)).toHaveLength(2));
    expect(envPatches(calls)[1].body).toEqual({ LMW_KV_COPY_BATCH: true, LMW_KV_COPY_KERNEL: true });
  });

  it('a connector field applies at the next load: no restart tag; Reset to default clears it on Save', async () => {
    const calls = await open();
    expect(screen.queryByTestId('env-after-restart-LMW_KV_LOOKUP_TIMEOUT_S')).toBeNull();
    expect((screen.getByLabelText('Lookup deadline') as HTMLInputElement).value).toBe('0.5');
    fireEvent.click(screen.getByTestId('env-reset-LMW_KV_LOOKUP_TIMEOUT_S'));
    expect(envPatches(calls)).toHaveLength(0);
    expect((screen.getByLabelText('Lookup deadline') as HTMLInputElement).value).toBe('0.3');
    saveBottom();
    await waitFor(() => expect(envPatches(calls)).toHaveLength(1));
    expect(envPatches(calls)[0].body).toEqual({ LMW_KV_LOOKUP_TIMEOUT_S: null });
  });
});

describe('Privacy & data: the Prompt Lens hint', () => {
  const STATUS = { enabled: true, source: 'default', setting: null, env_var: null, env_value: null, last_change: null };

  it('says nothing goes to disk unless a key keeps captures', async () => {
    mount(<PrivacyTab />, undefined, undefined, undefined, STATUS);
    expect(await screen.findByText('Watch requests live. Nothing goes to disk unless a key keeps captures.')).toBeTruthy();
  });

  it('under memory-only shows the server note instead', async () => {
    const note = 'This edition keeps Prompt Lens in memory only.';
    mount(<PrivacyTab />, undefined, undefined, undefined, { ...STATUS, memory_note: note });
    expect(await screen.findByText(`Watch requests live. ${note}`)).toBeTruthy();
    expect(document.body.textContent).not.toMatch(/unless a key keeps captures/);
    expect(screen.getByText('The content log is off in this edition: no prompts or answers are written to disk.')).toBeTruthy();
    expect(document.body.textContent).not.toMatch(/Writes full prompts and answers to disk/);
  });

  it('describes the content log as today without the note', async () => {
    mount(<PrivacyTab />, undefined, undefined, undefined, STATUS);
    expect(await screen.findByText('Writes full prompts and answers to disk. Set on the host, on purpose.')).toBeTruthy();
  });
});
