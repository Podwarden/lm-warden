import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup, act, waitFor } from '@testing-library/react';
import { SWRConfig } from 'swr';

// The setup wizard's GPU step. A host with no GPU (#371) can still finish
// setup: it serves cloud routers and connectors, which need none.

const push = vi.fn();
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push }),
}));

import GpusPage from '@/app/setup/gpus/page';
import { SetupCodeGate, clearSetupCode, getSetupCode, setSetupCode } from '@/app/setup/setup-code';

const NO_GPU_TEXT =
  'No GPUs found. You can still use LM Warden with cloud routers and connectors; local engines need a GPU.';

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

function renderPage() {
  // A fresh SWR cache per test, so one test's GPU list never leaks into the next.
  render(
    <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
      <GpusPage />
    </SWRConfig>,
  );
}

describe('setup GPU step', () => {
  let fetchMock: ReturnType<typeof vi.fn>;

  function stubGpus(gpus: unknown[]) {
    fetchMock = vi.fn(async (_url: string, init?: RequestInit) =>
      init?.method === 'POST' ? json({ step: 'hf_token' }) : json(gpus),
    );
    vi.stubGlobal('fetch', fetchMock);
  }

  beforeEach(() => {
    push.mockReset();
    clearSetupCode();
  });
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it('with no GPU detected, says LM Warden still works and offers Continue', async () => {
    stubGpus([]);
    renderPage();
    expect(await screen.findByText(NO_GPU_TEXT)).toBeInTheDocument();
    const button = screen.getByRole('button', { name: 'Continue' });
    expect(button).toBeEnabled();

    await act(async () => {
      fireEvent.click(button);
    });
    await waitFor(() => expect(push).toHaveBeenCalledWith('/setup/hf-token'));
    const post = fetchMock.mock.calls.find(([, init]) => (init as RequestInit | undefined)?.method === 'POST');
    expect(post?.[0]).toBe('/api/setup/gpus');
    expect(JSON.parse((post?.[1] as RequestInit).body as string)).toEqual({ allowed_gpu_indices: [] });
  });

  it('with no GPU detected, shows the server refusal and stays', async () => {
    fetchMock = vi.fn(async (_url: string, init?: RequestInit) =>
      init?.method === 'POST' ? json({ detail: 'not at gpus step (current: admin)' }, 400) : json([]),
    );
    vi.stubGlobal('fetch', fetchMock);
    renderPage();
    await act(async () => {
      fireEvent.click(await screen.findByRole('button', { name: 'Continue' }));
    });
    expect(await screen.findByText('not at gpus step (current: admin)')).toBeInTheDocument();
    expect(push).not.toHaveBeenCalled();
  });

  it('with GPUs, lists them and posts the selection', async () => {
    stubGpus([{ index: 0, name: 'A100', memory_total_mib: 40960, memory_used_mib: 0, utilization_pct: 0 }]);
    renderPage();
    expect(await screen.findByText('A100')).toBeInTheDocument();
    expect(screen.queryByText(NO_GPU_TEXT)).not.toBeInTheDocument();
    const button = screen.getByRole('button', { name: 'Continue' });
    // Every detected GPU is pre-selected once the list arrives.
    await waitFor(() => expect(button).toBeEnabled());
    await act(async () => {
      fireEvent.click(button);
    });
    await waitFor(() => expect(push).toHaveBeenCalledWith('/setup/hf-token'));
    const post = fetchMock.mock.calls.find(([, init]) => (init as RequestInit | undefined)?.method === 'POST');
    expect(JSON.parse((post?.[1] as RequestInit).body as string)).toEqual({ allowed_gpu_indices: [0] });
  });

  it('when GPU detection does not answer, shows the server reason and retries', async () => {
    const UNAVAILABLE = 'GPU detection is not available yet; try again in a moment.';
    let gets = 0;
    fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      if (init?.method === 'POST') return json({ step: 'hf_token' });
      gets += 1;
      return gets === 1 ? json({ detail: UNAVAILABLE }, 503) : json([]);
    });
    vi.stubGlobal('fetch', fetchMock);
    renderPage();
    expect(await screen.findByText(UNAVAILABLE)).toBeInTheDocument();
    // No way forward but a retry: a probe that did not answer is not "no GPUs".
    expect(screen.queryByRole('button', { name: 'Continue' })).not.toBeInTheDocument();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    });
    expect(await screen.findByText(NO_GPU_TEXT)).toBeInTheDocument();
  });

  it('when Continue meets a 503, shows the reason and stays on the step', async () => {
    const UNAVAILABLE = 'GPU detection is not available yet; try again in a moment.';
    fetchMock = vi.fn(async (_url: string, init?: RequestInit) =>
      init?.method === 'POST' ? json({ detail: UNAVAILABLE }, 503) : json([]),
    );
    vi.stubGlobal('fetch', fetchMock);
    renderPage();
    await act(async () => {
      fireEvent.click(await screen.findByRole('button', { name: 'Continue' }));
    });
    expect(await screen.findByText(UNAVAILABLE)).toBeInTheDocument();
    expect(push).not.toHaveBeenCalled();
  });

  // The GPU list needs the setup code like every setup call but /state: before
  // setup, anyone on the network can reach it.
  it('sends the setup code on the GPU list GET', async () => {
    setSetupCode('K7QM-3XRT-9WPD-HN2F');
    stubGpus([]);
    renderPage();
    expect(await screen.findByText(NO_GPU_TEXT)).toBeInTheDocument();
    const get = fetchMock.mock.calls.find(([, init]) => (init as RequestInit | undefined)?.method !== 'POST');
    expect(get?.[0]).toBe('/api/setup/gpus');
    expect(((get?.[1] as RequestInit).headers as Record<string, string>)['X-Setup-Code']).toBe('K7QM-3XRT-9WPD-HN2F');
  });

  it('asks for the code again when the GPU list GET is refused for it', async () => {
    setSetupCode('wrong-code');
    fetchMock = vi.fn(async () => json({ detail: 'setup code invalid' }, 403));
    vi.stubGlobal('fetch', fetchMock);
    render(
      <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
        <SetupCodeGate required source="file">
          <GpusPage />
        </SetupCodeGate>
      </SWRConfig>,
    );
    expect(await screen.findByRole('heading', { name: /enter the setup code/i })).toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent(/not accepted/);
    expect(getSetupCode()).toBeNull();
  });
});
