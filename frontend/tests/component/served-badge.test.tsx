// Prompt Lens: where a request's prompt came from (KV store tiers), as a badge.
import { describe, it, expect, afterEach } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';

import { ServedBadge } from '@/components/prompt-lens/dock/served-badge';
import { breakdown, longText, shortText, tooltipText, type ServedRow } from '@/lib/prompt-lens/served';

afterEach(cleanup);

// the rows seen on prod
const SSD_ONLY: ServedRow = { prompt_tokens: 2231, cached_tokens: null, served_gpu_tokens: null, served_ram_tokens: 0, served_nvme_tokens: 2240, load_s: 1.73 };
const VRAM_HIT: ServedRow = { prompt_tokens: 2231, cached_tokens: 2231, served_gpu_tokens: 2231, served_ram_tokens: 0, served_nvme_tokens: 0, load_s: null };
const UNKNOWN: ServedRow = { prompt_tokens: 2231, served_gpu_tokens: null, served_ram_tokens: null, served_nvme_tokens: null, load_s: null };
const MIXED: ServedRow = { prompt_tokens: 65_300, served_gpu_tokens: 52_000, served_ram_tokens: 12_000, served_nvme_tokens: 0, load_s: 0.4 };

describe('served breakdown', () => {
  it('a load from SSD with no GPU figure: a disk load, the missing part is 0, never past the prompt', () => {
    const b = breakdown(SSD_ONLY);
    expect(b.known).toBe(true);
    expect([b.vram, b.ram, b.ssd, b.computed]).toEqual([0, 0, 2231, 0]);
    expect(shortText(b)).toBe('loaded from SSD 2.2k');
    expect(longText(b)).toBe('VRAM 0 · RAM 0 · SSD 2.2k · computed 0');
  });
  it('a VRAM hit with nothing loaded', () => {
    const b = breakdown(VRAM_HIT);
    expect(shortText(b)).toBe('cache 100%');
    expect(longText(b)).toBe('VRAM 2.2k · RAM 0 · SSD 0 · computed 0');
  });
  it('all three NULL: sources unknown, everything computed', () => {
    const b = breakdown(UNKNOWN);
    expect(b.known).toBe(false);
    expect(shortText(b)).toBe('sources unknown');
    expect(longText(b)).toBe('sources unknown');
    expect(b.computed).toBe(2231);
  });
  it('a mixed prompt: the long form from the issue, and the short form names the store tier', () => {
    const b = breakdown(MIXED);
    expect(longText(b)).toBe('VRAM 52k · RAM 12k · SSD 0 · computed 1.3k');
    expect(shortText(b)).toBe('cache 98% · RAM');
  });
  it('the tooltip lists tokens per source and the load time only when the store loaded something', () => {
    expect(tooltipText(breakdown(SSD_ONLY))).toContain('loaded from store in 1.7 s');
    expect(tooltipText(breakdown(SSD_ONLY))).toContain('SSD (store): 2,231 tokens');
    expect(tooltipText(breakdown(VRAM_HIT))).not.toContain('loaded from store');
    expect(tooltipText(breakdown(MIXED))).toContain('VRAM (already on the GPU): 52,000 tokens');
  });
});

describe('ServedBadge', () => {
  it('renders nothing until the row is known', () => {
    render(<ServedBadge row={undefined} />);
    expect(screen.queryByTestId('served-badge')).toBeNull();
  });
  it('the long form: coloured parts and a thin split bar with a segment per non-empty source', () => {
    render(<ServedBadge row={MIXED} />);
    const badge = screen.getByTestId('served-badge');
    expect(badge).toHaveTextContent('VRAM 52k · RAM 12k · SSD 0 · computed 1.3k');
    expect(badge).toHaveAttribute('title', expect.stringContaining('loaded from store in 0.4 s'));
    const segs = [...screen.getByTestId('served-bar').querySelectorAll('[data-seg]')].map((e) => e.getAttribute('data-seg'));
    expect(segs).toEqual(['vram', 'ram', 'computed']);
  });
  it('the short form of the prod rows', () => {
    const { unmount } = render(<ServedBadge row={SSD_ONLY} short />);
    expect(screen.getByTestId('served-badge')).toHaveTextContent('loaded from SSD 2.2k');
    unmount();
    render(<ServedBadge row={VRAM_HIT} short />);
    expect(screen.getByTestId('served-badge')).toHaveTextContent('cache 100%');
  });
  it('all NULL says sources unknown, with an explanatory tooltip and no bar', () => {
    render(<ServedBadge row={UNKNOWN} short />);
    const b = screen.getByTestId('served-badge');
    expect(b).toHaveTextContent('sources unknown');
    expect(b).toHaveAttribute('data-known', 'false');
    expect(screen.queryByTestId('served-bar')).toBeNull();
  });
});
