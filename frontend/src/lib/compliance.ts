/**
 * The public compliance statement (issue #376): GET /api/compliance/public.
 *
 * Read by the public page /compliance, which anyone may open (the LM Warden OS console
 * links to it from a QR code). So the request carries no credential, and the body is
 * checked field by field: only the known fields of a well-formed answer are kept, and
 * anything else reads as "unavailable". The text is plain text; the page renders it as
 * text nodes, never as HTML.
 */

export const PUBLIC_COMPLIANCE_URL = '/api/compliance/public';

export type ComplianceSource = 'os' | 'lmw';

export interface ComplianceStatement {
  id: string;
  title: string;
  text: string;
}

export interface ComplianceSection {
  source: ComplianceSource;
  /** False: the file is there but could not be read. */
  available: boolean;
  notice: string | null;
  statements: ComplianceStatement[];
}

export interface PublicCompliance {
  sections: ComplianceSection[];
}

export type ComplianceState =
  | { kind: 'shown'; data: PublicCompliance }
  | { kind: 'none' }
  | { kind: 'unavailable' };

/** Section headings, in the order the api sends the sections (the OS summary first). */
export const SOURCE_LABEL: Record<ComplianceSource, string> = {
  os: 'LM Warden OS',
  lmw: 'LM Warden',
};

const isObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v);

function parseStatement(v: unknown): ComplianceStatement | null {
  if (!isObject(v)) return null;
  const { id, title, text } = v;
  if (typeof id !== 'string' || typeof title !== 'string' || typeof text !== 'string') return null;
  return { id, title, text };
}

function parseSection(v: unknown): ComplianceSection | null {
  if (!isObject(v)) return null;
  const { source, available, notice, statements } = v;
  if (source !== 'os' && source !== 'lmw') return null;
  if (typeof available !== 'boolean') return null;
  if (notice !== null && typeof notice !== 'string') return null;
  if (!Array.isArray(statements)) return null;
  const parsed = statements.map(parseStatement);
  if (parsed.some((s) => s === null)) return null;
  return { source, available, notice, statements: parsed as ComplianceStatement[] };
}

/** The answer's known fields, or null when it is not exactly the expected shape. */
export function parsePublicCompliance(body: unknown): PublicCompliance | null {
  if (!isObject(body) || !Array.isArray(body.sections)) return null;
  const sections = body.sections.map(parseSection);
  if (sections.some((s) => s === null)) return null;
  return { sections: sections as ComplianceSection[] };
}

/** Fetch and classify: 200 with something to show, 404 (nothing published), or anything
 *  else (503, a bad body, a network error) as unavailable. */
export async function loadPublicCompliance(signal?: AbortSignal): Promise<ComplianceState> {
  let r: Response;
  try {
    r = await fetch(PUBLIC_COMPLIANCE_URL, {
      credentials: 'omit',
      cache: 'no-cache',
      headers: { Accept: 'application/json' },
      signal,
    });
  } catch {
    return { kind: 'unavailable' };
  }
  if (r.status === 404) return { kind: 'none' };
  if (!r.ok) return { kind: 'unavailable' };
  let body: unknown;
  try {
    body = await r.json();
  } catch {
    return { kind: 'unavailable' };
  }
  const data = parsePublicCompliance(body);
  if (!data || !data.sections.some((s) => s.available)) return { kind: 'unavailable' };
  return { kind: 'shown', data };
}
