// The KV Cache Store page: what it shows for a live store, a store that is off, and no model;
// the delay selector; the polling cursor; the wheel's canvas, tooltip and hit test.
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';

import { readFileSync } from 'node:fs';
import { ago, KV_LIVE_POLL_MS, KvLiveView, playDelay, Tip } from '@/components/kv/kv-live-view';
import { Palette } from '@/lib/kv-live/scale';
import type { KvLive } from '@/lib/kv-live/types';
import { geometryFor, hitTest, WheelPainter } from '@/lib/kv-live/wheel-draw';
import { HOVER_LATCH_MS, nextHover, UNOWNED_SID } from '@/lib/kv-live/wheel-math';
import { readSnapshot, saveSnapshot, SNAP_KEY, SNAP_MAX_AGE_MS } from '@/lib/kv-live/cache';
import { newStats, WheelModel } from '@/lib/kv-live/wheel-model';
import { CAPACITY_STORE_OFF, event, live } from './kv-live-fixtures';

/** A canvas context that accepts every call: enough to run the painter without a real canvas. */
function fakeContext(): CanvasRenderingContext2D {
  const grad = { addColorStop: () => {} };
  const target: Record<string, unknown> = { createRadialGradient: () => grad, measureText: () => ({ width: 10 }) };
  return new Proxy(target, {
    get: (t, k: string) => (k in t ? t[k] : () => {}),
    set: (t, k: string, v) => { t[k] = v; return true; },
  }) as unknown as CanvasRenderingContext2D;
}

beforeEach(() => {
  try { window.localStorage.clear(); } catch { /* none */ }
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(() => fakeContext() as never);
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function page(resp: KvLive | ((after: string | null) => KvLive), pollMs = 5000) {
  // The answer lands on a later task, as it does over a network, so a test that waits on the loading
  // screen instead of the data fails every time rather than only under CPU contention in CI.
  const fetchLive = vi.fn(async (after: string | null) => {
    await new Promise((r) => setTimeout(r, 10));
    return typeof resp === 'function' ? resp(after) : resp;
  });
  render(<KvLiveView fetchLive={fetchLive} pollMs={pollMs} clock={() => 1_010_000} />);
  return fetchLive;
}

describe('KV Cache Store page', () => {
  it('shows one wheel canvas, the controls, the tier figures and the one-line exactness note', async () => {
    page(live({ events: [event({ request_id: 'old', started: 900, first_token: 904, ended: 909 })] }));
    await screen.findByTestId('kv-running-count'); // the wheel testid is also on the loading screen
    expect(screen.getByRole('heading', { level: 1, name: /KV Cache Store/ })).toBeInTheDocument();
    expect(document.querySelectorAll('canvas')).toHaveLength(1);
    expect(screen.getByRole('img', { name: /KV cache wheel: GPU pool .* of 316k tokens, 0 of 8 requests running/ })).toBeInTheDocument();
    expect(screen.getByTestId('kv-exact-note')).toHaveTextContent(
      'Tier totals and per-request sources are exact; which session owns which part of a tier is estimated.',
    );
    expect(screen.getByTestId('kv-use-gpu')).toHaveTextContent(/315,645 tokens/);
    expect(screen.getByTestId('kv-use-gpu')).toHaveTextContent(/split across 4 GPUs/);
    expect(screen.getByTestId('kv-use-ram')).toHaveTextContent('12.0 GiB of 24.0 GiB');
    expect(screen.getByTestId('kv-use-disk')).toHaveTextContent('60.0 GiB of 233 GiB');
    expect(screen.getByTestId('kv-scale')).toHaveTextContent(/up to 8 running at a time/);
    expect(within(screen.getByTestId('kv-feed')).getByText('team-agents')).toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'Totals' })).toHaveTextContent('Where prompt tokens came from');
    expect(screen.queryByRole('button', { name: 'Pause' })).toBeNull();
    // the squares of the old grid are gone
    expect(document.querySelectorAll('[data-tier], [data-slot]')).toHaveLength(0);
  });

  it('store off: the GPU ring only, with a note', async () => {
    page(live({ capacity: CAPACITY_STORE_OFF, tiers: { gpu_used_tokens: 90_000, ram: { used: 0, dead: 0 }, disk: { used: 0, dead: 0 }, by_key: [] } }));
    expect(await screen.findByTestId('kv-store-off')).toHaveTextContent(/store is off/);
    expect(document.querySelectorAll('canvas')).toHaveLength(1);
    expect(screen.queryByTestId('kv-use-ram')).toBeNull();
    expect(screen.queryByTestId('kv-use-disk')).toBeNull();
  });

  it('no model loaded: says so instead of drawing a wheel', async () => {
    page(live({
      capacity: { ...CAPACITY_STORE_OFF, gpu_kv_tokens: null, gpu_kv_bytes: null, gpus: null, max_running: null, bytes_per_token: null, model: null, store: null },
      tiers: { gpu_used_tokens: null, ram: { used: 0, dead: 0 }, disk: { used: 0, dead: 0 }, by_key: [] },
    }));
    expect(await screen.findByTestId('kv-no-model')).toBeInTheDocument();
    expect(document.querySelectorAll('canvas')).toHaveLength(0);
  });

  it('has no pause or delay controls: playback runs a fixed one poll interval plus a margin behind live', async () => {
    page(live(), KV_LIVE_POLL_MS);
    expect(await screen.findByTestId('kv-clock')).toHaveTextContent('3 s behind live');
    expect(screen.queryByRole('button', { name: /^\d+ s$/ })).toBeNull();
    expect(screen.queryByText('Delay')).toBeNull();
    expect(playDelay(KV_LIVE_POLL_MS)).toBe(3);
  });

  it('unknown limits and null counters: 8 running shown, sizes estimated, no empty counter rows', async () => {
    page(live({
      capacity: { ...live().capacity, max_running: null, gpu_kv_tokens: null, gpu_kv_bytes: 25 * 1024 ** 3, bytes_per_token: null },
      counters: { saved_positions: null, ram_evictions: 5, disk_bytes_written: null, disk_bytes_read: null, reloads: null, ram_reloads: null, disk_reloads: null },
    }));
    expect(await screen.findByTestId('kv-scale')).toHaveTextContent(/estimated at 85,000 bytes/i);
    expect(screen.getByTestId('kv-scale')).toHaveTextContent(/running limit unknown/);
    expect(screen.getByTestId('kv-use-gpu')).toHaveTextContent(/estimated/);
    expect(screen.queryByText(/Spilled to SSD/)).toBeNull();
  });

  it('a tier whose daemon is silent shows a dash, not 0', async () => {
    page(live({ tiers: { ...live().tiers, ram: { used: null, dead: null }, disk: { used: null, dead: null } } }));
    expect(await screen.findByTestId('kv-use-ram')).toHaveTextContent('— of 24.0 GiB');
    expect(screen.getByTestId('kv-use-disk')).toHaveTextContent(/^— of /);
  });

  it('polls again with the cursor the last answer gave', async () => {
    const f = page(live({ cursor: '1010:1' }), 20);
    await waitFor(() => expect(f.mock.calls.length).toBeGreaterThan(1));
    expect(f.mock.calls[0][0]).toBeNull();
    expect(f.mock.calls[1][0]).toBe('1010:1');
  });

  it('a failing endpoint is said, not hidden', async () => {
    const f = vi.fn(async () => { throw new Error('403 forbidden'); });
    render(<KvLiveView fetchLive={f} pollMs={5000} />);
    expect(await screen.findByRole('alert')).toHaveTextContent('403 forbidden');
  });

  it('a running request is listed with its prefill progress, and the wheel counts it', async () => {
    page(live({ running: [{ request_id: 'r1', session: '7dc3a44e91f2', key: 'team-agents', token_id: 'tok-team', phase: 'prefill', prompt_tokens: 5300, started: 990 }] }));
    const list = await screen.findByTestId('kv-running');
    expect(list).toHaveTextContent(/7dc3·a44e · team-agents · (prefill \d|decode )/);
    expect(screen.getByRole('img', { name: /1 of 8 requests running/ })).toBeInTheDocument();
  });

  it('a session chip follows its session', async () => {
    page(live());
    const chip = await screen.findByRole('button', { name: /earlier team/ });
    fireEvent.click(chip);
    expect(chip).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(chip);
    expect(chip).toHaveAttribute('aria-pressed', 'false');
  });
});

describe('wheel: hit test and tooltip', () => {
  const cfg = { gpuCap: 10_000, ramCap: 10_000, diskCap: 30_000, bpt: 85_000, bptEstimated: false, gpus: 1, slots: 8, slotsKnown: true, gpuEstimated: false, storeOn: true };
  const model = () => {
    const m = new WheelModel(cfg, { changed: () => {}, animate: () => true }, { feed: [], stats: newStats(), palette: new Palette() });
    const s = m.session('abcd1234ef56', 'team-agents', 'tk');
    Object.assign(s, { gpu: 4000, ram: 5000, disk: 9000, ctx: 9000, lastUsed: 5 });
    m.head = 20;
    for (const t of ['gpu', 'ram', 'disk'] as const) m.disp.snap(t, s.id, m.layout(t).find((z) => z.sid === s.id) ?? null);
    return { m, s };
  };
  const g = geometryFor(900, 700);

  it('finds the session under a point on each of the three rings, and nothing in a gap', () => {
    const { m, s } = model();
    // a point just clockwise of 12 o'clock at each ring's mid radius
    const at = (r: number) => ({ x: g.cx + Math.cos(-Math.PI / 2 + 0.05) * g.R * r, y: g.cy + Math.sin(-Math.PI / 2 + 0.05) * g.R * r });
    expect(hitTest(m, g, at(0.93).x, at(0.93).y)).toEqual({ tier: 'gpu', sid: s.id });
    expect(hitTest(m, g, at(0.74).x, at(0.74).y)).toEqual({ tier: 'ram', sid: s.id });
    expect(hitTest(m, g, at(0.3).x, at(0.3).y)).toEqual({ tier: 'disk', sid: s.id });
    // the free part of the GPU ring (4,000 of 10,000 is used: the arc ends at 144 degrees)
    const x = g.cx + Math.cos(Math.PI / 2) * g.R * 0.93, y = g.cy + Math.sin(Math.PI / 2) * g.R * 0.93;
    expect(hitTest(m, g, x, y)).toBeNull();
    expect(hitTest(m, g, g.cx + g.R * 1.3, g.cy)).toBeNull();
  });

  it('the tooltip names the session, its tokens on every tier and its state', () => {
    const { m, s } = model();
    render(<Tip m={m} tip={{ x: 10, y: 10, hit: { tier: 'gpu', sid: s.id } }} />);
    const tip = screen.getByRole('tooltip');
    expect(tip).toHaveTextContent('abcd·1234');
    expect(tip).toHaveTextContent('team-agents');
    expect(tip).toHaveTextContent(/GPU 4\.0k · RAM 5\.0k · SSD 9\.0k/);
    expect(tip).toHaveTextContent('idle in VRAM, reused if the session returns');
  });

  it('the last tooltip line speaks about the hovered tier, not just the session', () => {
    const { m, s } = model();
    expect(m.describe(s, 'gpu').state).toBe('idle in VRAM, reused if the session returns');
    expect(m.describe(s, 'ram').state).toBe('saved copy in RAM · loads back to the GPU if the session returns');
    expect(m.describe(s, 'disk').state).toBe('saved copy on SSD · loads back to the GPU if the session returns');
    s.reqs.set('r1', { t0: 1, phase: 'decode' } as never);
    expect(m.describe(s, 'gpu').state).toBe('decoding now');
    expect(m.describe(s, 'ram').state).toBe('saved copy in RAM · loads back to the GPU if the session returns · session is decoding on the GPU');
    expect(m.describe(s, 'disk').state).toMatch(/saved copy on SSD .* session is decoding on the GPU$/);
    s.reqs.set('r1', { t0: 1, phase: 'prefill' } as never);
    expect(m.describe(s, 'gpu').state).toBe('prefilling now');
  });

  it('a session at the front of a tight tier says how near the eviction line it is', () => {
    const { m, s } = model();
    s.ram = 9800; s.ctx = 9800;
    render(<Tip m={m} tip={{ x: 0, y: 0, hit: { tier: 'ram', sid: s.id } }} />);
    expect(screen.getByRole('tooltip')).toHaveTextContent(/near the front of the spill-to-disk line \(100 %\)/);
  });

  it('the painter runs against a 2D context for every tier, with a piece in flight', () => {
    const { m } = model();
    m.queue.enqueue({ sid: 'abcd1234ef56', from: 'ram', to: 'gpu', color: '#3bb273', tokens: 1000, move: false });
    const cv = document.createElement('canvas');
    const p = new WheelPainter(cv, fakeContext(), () => m, document.body);
    p.resize(900, 700, 2);
    for (let t = 0; t < 2000; t += 50) { m.frame(t, 0.05, false); p.draw(t); }
    p.hot = 'abcd1234ef56';
    p.reduced = true;
    p.draw(2100);
    expect(m.queue.length).toBe(0);
  });
});

describe('hover never sticks', () => {
  it('empty space always clears, whatever the rings are doing; a turning ring holds the hover only briefly', () => {
    expect(nextHover('a', null, true, 0)).toBeNull();
    expect(nextHover('a', null, false, 0)).toBeNull();
    expect(nextHover(null, 'b', true, 0)).toBe('b');
    expect(nextHover('a', 'b', true, HOVER_LATCH_MS - 1)).toBe('a'); // held while the rings turn ...
    expect(nextHover('a', 'b', true, HOVER_LATCH_MS + 1)).toBe('b'); // ... but never for good
    expect(nextHover('a', 'b', false, 0)).toBe('b');
  });

  it('hovering an arc shows the tooltip; leaving the canvas, or moving onto empty space, clears it at once', async () => {
    const rect = { x: 0, y: 0, left: 0, top: 0, right: 900, bottom: 700, width: 900, height: 700, toJSON: () => ({}) };
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(rect as DOMRect);
    page(live({ events: [event({ request_id: 'h1', started: 900, first_token: 904, ended: 909 })] }));
    const canvas = await screen.findByRole('img', { name: /KV cache wheel: GPU pool/ });
    const g = geometryFor(900, 700);
    const over = (r: number) => ({ clientX: g.cx + Math.cos(-Math.PI / 2 + 0.05) * g.R * r, clientY: g.cy + Math.sin(-Math.PI / 2 + 0.05) * g.R * r });
    for (const [r, where] of [[0.93, 'GPU pool'], [0.74, 'store RAM'], [0.3, 'store SSD']] as const) {
      await waitFor(() => { fireEvent.mouseMove(canvas, over(r)); expect(screen.getByRole('tooltip')).toHaveTextContent(where); });
      fireEvent.mouseLeave(canvas);
      expect(screen.queryByRole('tooltip')).toBeNull();
      await waitFor(() => { fireEvent.mouseMove(canvas, over(r)); expect(screen.getByRole('tooltip')).toBeInTheDocument(); });
      fireEvent.mouseMove(canvas, { clientX: 2, clientY: 2 }); // empty space
      expect(screen.queryByRole('tooltip')).toBeNull();
    }
    await waitFor(() => { fireEvent.mouseMove(canvas, over(0.93)); expect(screen.getByRole('tooltip')).toBeInTheDocument(); });
    fireEvent.mouseMove(document.body); // the pointer went somewhere that is not the canvas
    expect(screen.queryByRole('tooltip')).toBeNull();
  });

  it('the unowned GPU arc answers a hover with its own text', () => {
    const cfg = { gpuCap: 10_000, ramCap: 10_000, diskCap: 30_000, bpt: 85_000, bptEstimated: false, gpus: 1, slots: 8, slotsKnown: true, gpuEstimated: false, storeOn: true };
    const m = new WheelModel(cfg, { changed: () => {}, animate: () => true }, { feed: [], stats: newStats(), palette: new Palette() });
    m.unowned = 3000;
    m.disp.snap('gpu', UNOWNED_SID, m.layout('gpu').find((z) => z.sid === UNOWNED_SID) ?? null);
    const g = geometryFor(900, 700);
    const a = -Math.PI / 2 + 0.3 * Math.PI * 0.5;
    const hit = hitTest(m, g, g.cx + Math.cos(a) * g.R * 0.93, g.cy + Math.sin(a) * g.R * 0.93);
    expect(hit).toEqual({ tier: 'gpu', sid: UNOWNED_SID });
    render(<Tip m={m} tip={{ x: 0, y: 0, hit: hit! }} />);
    expect(screen.getByRole('tooltip')).toHaveTextContent('held by the engine, no request running (3.0k pool tokens)');
  });
});

describe('first paint', () => {
  it('draws the empty rings before any data arrives', () => {
    const fetchLive = vi.fn(() => new Promise<KvLive>(() => {}));
    render(<KvLiveView fetchLive={fetchLive} pollMs={5000} clock={() => 1_010_000} />);
    expect(document.querySelectorAll('canvas')).toHaveLength(1);
    expect(screen.getByRole('status')).toHaveTextContent('Loading the live KV cache');
  });

  it('paints a remembered snapshot at once, marked updating, until the first live poll', async () => {
    saveSnapshot(live({ events: [event({ request_id: 'c1', started: 900, first_token: 904, ended: 909 })] }), Date.now());
    const fetchLive = vi.fn(() => new Promise<KvLive>(() => {}));
    render(<KvLiveView fetchLive={fetchLive} pollMs={5000} clock={() => 1_010_000} />);
    expect(await screen.findByTestId('kv-clock')).toHaveTextContent('updating…');
    expect(within(screen.getByTestId('kv-feed')).getByText('team-agents')).toBeInTheDocument();
  });

  it('the snapshot store ignores old, foreign and unreadable data and survives broken storage', () => {
    const now = Date.now();
    window.localStorage.clear();
    expect(readSnapshot(now)).toBeNull();
    saveSnapshot(live(), now);
    expect(readSnapshot(now + 1000)?.cursor).toBe('1010:1');
    expect(readSnapshot(now + SNAP_MAX_AGE_MS + 1)).toBeNull();
    window.localStorage.setItem(SNAP_KEY, JSON.stringify({ v: 1, savedAt: now, resp: { now: 1, cursor: 'x' } }));
    expect(readSnapshot(now)).toBeNull();
    window.localStorage.setItem(SNAP_KEY, '{not json');
    expect(readSnapshot(now)).toBeNull();
    const real = Object.getOwnPropertyDescriptor(window, 'localStorage')!;
    const blocked = { getItem: () => { throw new Error('blocked'); }, setItem: () => { throw new Error('blocked'); } };
    Object.defineProperty(window, 'localStorage', { value: blocked, configurable: true });
    try {
      expect(() => saveSnapshot(live(), now)).not.toThrow();
      expect(readSnapshot(now)).toBeNull();
    } finally {
      Object.defineProperty(window, 'localStorage', real);
    }
  });
});

describe('the Requests card on a quiet server', () => {
  it('lists the backfilled requests with their age, and says so when there are none in 24 h', async () => {
    const old = { ...event({ request_id: 'bf1', started: 1000 - 1100, first_token: 1000 - 1096, ended: 1000 - 1090, prompt_tokens: 5000 }), backfill: true };
    page(live({ now: 1000, events: [], backfill: [old] }));
    const feed = await screen.findByTestId('kv-feed');
    expect(within(feed).getByTestId('kv-ago')).toHaveTextContent('18 min ago');
    cleanup();
    page(live({ now: 1000, events: [], backfill: [] }));
    expect(await screen.findByText('No requests in the last 24 h')).toBeInTheDocument();
  });
  it('ago() reads in seconds, minutes, hours and days', () => {
    expect([ago(5), ago(1100), ago(7300), ago(200_000)]).toEqual(['5 s ago', '18 min ago', '2 h ago', '2 d ago']);
  });
});

describe('collapsed corner cards', () => {
  const root = () => screen.getByTestId('kv-live');
  // 'kv-wheel' is also the testid of the loading placeholder, so it is there before the first fetch resolves;
  // 'kv-live' exists only once the data has rendered the cards.
  // kv-live and kv-wheel are also on the loading screen; kv-running-count only renders with data.
  const loaded = () => screen.findByTestId('kv-running-count');
  const store = () => window.localStorage.getItem('lmw.kvstore.collapsed');

  it('expanded by default: the legend, Requests and the whole totals card are there; the way back is not offered yet', async () => {
    page(live());
    await loaded();
    expect(root()).toHaveAttribute('data-collapsed', 'false');
    expect(screen.getByRole('region', { name: 'Tiers' })).toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'Requests' })).toBeInTheDocument();
    expect(screen.getByTestId('kv-totals-head')).toHaveTextContent('Where prompt tokens came from');
    expect(screen.queryByTestId('kv-totals')).toBeInTheDocument();
    expect(screen.getAllByRole('button', { name: 'Hide details' })[0]).toHaveAttribute('aria-expanded', 'true');
    expect(screen.queryByRole('button', { name: 'Show details', expanded: false })).toBeNull(); // the "i" button is hidden by CSS but in the tree; the bar is not a button yet
  });

  it('clicking the legend card collapses; the bar and the "i" button expand again; each choice is remembered', async () => {
    page(live());
    await loaded();
    fireEvent.click(screen.getByRole('region', { name: 'Tiers' }));
    expect(root()).toHaveAttribute('data-collapsed', 'true');
    expect(store()).toBe('1');
    // the totals card is now only its bar, a real button: Enter/Space on a button click it
    const bar = screen.getAllByRole('button', { name: 'Show details' }).find((b) => b.classList.contains('kvl-barbtn'))!;
    expect(bar).toHaveAttribute('aria-expanded', 'false');
    expect(bar.querySelector('.kvl-mix')).not.toBeNull();
    fireEvent.click(bar);
    expect(root()).toHaveAttribute('data-collapsed', 'false');
    expect(store()).toBe('0');
    fireEvent.click(screen.getAllByRole('button', { name: 'Hide details' })[0]); // the legend's own button, for the keyboard
    expect(root()).toHaveAttribute('data-collapsed', 'true');
    fireEvent.click(screen.getAllByRole('button', { name: 'Show details' }).find((b) => b.classList.contains('kvl-expand'))!);
    expect(root()).toHaveAttribute('data-collapsed', 'false');
  });

  it('the legend button does not toggle twice (its click does not reach the card)', async () => {
    page(live());
    await loaded();
    fireEvent.click(screen.getAllByRole('button', { name: 'Hide details' })[0]);
    expect(root()).toHaveAttribute('data-collapsed', 'true');
  });

  it('remembers the choice per viewer, and a broken storage means expanded without a failure', async () => {
    window.localStorage.setItem('lmw.kvstore.collapsed', '1');
    page(live());
    await loaded();
    await waitFor(() => expect(root()).toHaveAttribute('data-collapsed', 'true'));
    cleanup();
    const real = Object.getOwnPropertyDescriptor(window, 'localStorage')!;
    Object.defineProperty(window, 'localStorage', { value: { getItem: () => { throw new Error('blocked'); }, setItem: () => { throw new Error('blocked'); } }, configurable: true });
    try {
      page(live());
      await loaded();
      expect(root()).toHaveAttribute('data-collapsed', 'false');
      fireEvent.click(screen.getByRole('region', { name: 'Tiers' }));
      expect(root()).toHaveAttribute('data-collapsed', 'true'); // works for this visit even though it cannot be remembered
    } finally {
      Object.defineProperty(window, 'localStorage', real);
    }
  });

  it('what each mode shows is in the stylesheet: collapsed hides the legend and Requests, folds the totals card to its bar, animates ~200 ms, none under reduced motion, and applies on a phone', () => {
    const css = readFileSync('src/components/kv/kv-live.css', 'utf8');
    expect(css).toMatch(/\[data-collapsed="true"\] \.kvl-tr \{[^}]*visibility: hidden/);
    expect(css).toMatch(/\[data-collapsed="true"\] \.kvl-bl \{[^}]*visibility: hidden/);
    expect(css).toMatch(/\[data-collapsed="true"\] \.kvl-fade \{ max-height: 0; opacity: 0 \}/);
    expect(css).toMatch(/\.kvl \.kvl-card \{ transition: opacity \.2s/);
    expect(css).toMatch(/prefers-reduced-motion: reduce\) \{[^}]*transition: none/);
    expect(css).toMatch(/max-width: 760px\) \{[^@]*\[data-collapsed="true"\] \.kvl-tr, \.kvl\[data-collapsed="true"\] \.kvl-bl/);
    expect(css).toMatch(/\.kvl \.kvl-tr \{ cursor: pointer \}/);
  });
});

describe('one poll loop', () => {
  it('coming back to the tab again and again does not add a loop each time', async () => {
    const calls: number[] = [];
    const fetchLive = vi.fn(async () => { calls.push(Date.now()); return live(); });
    render(<KvLiveView fetchLive={fetchLive} pollMs={40} clock={() => 1_010_000} />);
    await waitFor(() => expect(calls.length).toBeGreaterThan(0));
    for (let i = 0; i < 8; i++) {
      Object.defineProperty(document, 'hidden', { value: true, configurable: true });
      document.dispatchEvent(new Event('visibilitychange'));
      Object.defineProperty(document, 'hidden', { value: false, configurable: true });
      document.dispatchEvent(new Event('visibilitychange'));
    }
    const before = calls.length;
    await new Promise((r) => setTimeout(r, 400));
    // one loop at 40 ms is about 10 calls in 400 ms; nine leaked loops would be about 90
    expect(calls.length - before).toBeLessThan(25);
  });
});

describe('the running count lives in the title card', () => {
  it('"N of slots running" is a line under the model name, not on the wheel', async () => {
    page(live());
    expect(await screen.findByTestId('kv-running-count')).toHaveTextContent('0 of 8 running');
  });
});
