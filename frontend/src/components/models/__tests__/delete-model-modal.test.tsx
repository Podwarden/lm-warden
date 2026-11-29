// #349: the delete confirmation names the aliases that lose this model as a
// target, and which of them are left with no loaded target.
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import { SWRConfig } from 'swr';
import { setAccessToken, setCsrfToken } from '@/lib/auth-fetch';
import { DeleteModelModal } from '@/components/models/delete-model-modal';

const alias = (id: string, name: string, targets: object[], enabled = true) => ({
  id,
  name,
  targets,
  guard: 'inherit',
  thinking_policy: 'inherit',
  params: {},
  enabled,
  created_at: '',
  updated_at: '',
});

function stub(aliases: object[]) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () =>
      new Response(JSON.stringify({ aliases }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    ),
  );
}

function renderModal() {
  return render(
    <SWRConfig value={{ provider: () => new Map(), dedupingInterval: 0 }}>
      <DeleteModelModal
        open
        onClose={() => {}}
        modelId="m1"
        servedModelName="qwen"
        hfRepo="acme/qwen"
        onDeleted={() => {}}
      />
    </SWRConfig>,
  );
}

beforeEach(() => {
  setAccessToken('jwt');
  setCsrfToken('csrf');
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('DeleteModelModal alias warning', () => {
  it('names the aliases and which end up with no loaded target', async () => {
    stub([
      alias('a1', 'only-qwen', [{ id: 'm1', served_model_name: 'qwen', status: 'loaded' }]),
      alias('a2', 'with-backup', [
        { id: 'm1', served_model_name: 'qwen', status: 'loaded' },
        { id: 'm2', served_model_name: 'llama', status: 'loaded' },
      ]),
      alias('a3', 'unrelated', [{ id: 'm2', served_model_name: 'llama', status: 'loaded' }]),
    ]);
    renderModal();
    const box = await screen.findByTestId('delete-alias-warning');
    expect(box).toHaveTextContent('only-qwen');
    expect(box).toHaveTextContent('with-backup');
    expect(box).not.toHaveTextContent('unrelated');
    const orphaned = screen.getByTestId('delete-alias-orphaned');
    expect(orphaned).toHaveTextContent('only-qwen');
    expect(orphaned).not.toHaveTextContent('with-backup');
  });

  it('shows nothing when no alias uses the model', async () => {
    stub([alias('a3', 'unrelated', [{ id: 'm2', served_model_name: 'llama', status: 'loaded' }])]);
    renderModal();
    await screen.findByText('Delete model');
    await new Promise((r) => setTimeout(r, 30));
    expect(screen.queryByTestId('delete-alias-warning')).not.toBeInTheDocument();
  });
});
