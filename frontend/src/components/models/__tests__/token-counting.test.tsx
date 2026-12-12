// #369: the model page says how this model's tokens are counted.
import { describe, it, expect, afterEach } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import { TokenCounting } from '@/components/models/token-counting';

afterEach(cleanup);

describe('TokenCounting', () => {
  it('says "Counted by the engine" with the reason and the source', () => {
    render(
      <TokenCounting
        value={{ mode: 'engine', reason: 'no local tokenizer: not cached', source: 'engine:vllm' }}
      />,
    );
    expect(screen.getByTestId('token-counting-mode').textContent).toBe('Engine');
    expect(screen.getByText(/Counted by the engine/)).toBeTruthy();
    expect(screen.getByText(/no local tokenizer: not cached/)).toBeTruthy();
    expect(screen.getByTestId('token-counting-source').textContent).toBe('engine:vllm');
  });

  it("says \"Counted with the model's tokenizer\" and shows a long path in full", () => {
    const path = '/data/hf/hub/models--org--m/snapshots/0123456789abcdef0123456789abcdef01234567';
    render(<TokenCounting value={{ mode: 'tokenizer', reason: 'loaded', source: `path:${path}` }} />);
    expect(screen.getByText(/Counted with the model's tokenizer/)).toBeTruthy();
    const src = screen.getByTestId('token-counting-source');
    expect(src.textContent).toBe(`path:${path}`);
    expect(src.className).toContain('break-all');
    expect(src.className).not.toContain('truncate');
  });

  it('puts estimate in the warning style, with the reason', () => {
    render(<TokenCounting value={{ mode: 'estimate', reason: 'engine has no /tokenize', source: null }} />);
    const row = screen.getByTestId('token-counting');
    expect(row.getAttribute('data-mode')).toBe('estimate');
    expect(screen.getByText(/Estimated \(about 4 characters per token\)/)).toBeTruthy();
    expect(screen.getByText(/engine has no \/tokenize/)).toBeTruthy();
    expect(screen.getByTestId('token-counting-mode').className).toContain('amber');
    expect(screen.queryByTestId('token-counting-source')).toBeNull();
  });

  it("shows 'not measured yet' while loaded, nothing otherwise", () => {
    const { container, rerender } = render(<TokenCounting value={null} loaded />);
    expect(container.textContent).toBe('Token counting: not measured yet');
    rerender(<TokenCounting value={undefined} loaded={false} />);
    expect(container.textContent).toBe('');
  });
});
