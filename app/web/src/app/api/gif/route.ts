/**
 * GET /api/gif?q=<phrase>
 *
 * Klipy GIF search proxy. Keeps the API key server-side — never exposed to
 * the browser. Returns the first result as { url, width, height, title }.
 *
 * Klipy response shape:
 *   { result, data: { data: [ { title, file: { hd|md|sm: { gif|webp|mp4|webm: { url, width, height, size } } } } ] } }
 *
 * File preference: file.md.mp4 → file.md.webp → file.md.gif → file.sm.mp4
 * On no result / fetch error / missing key → { url: null } (HTTP 200).
 */
export const runtime = 'nodejs';

// Light CDN cache — GIF searches rarely change minute-to-minute.
export const revalidate = 60;

const KLIPY_BASE = 'https://api.klipy.com/api/v1';

interface KlipyFileVariant {
  url?: string;
  width?: number;
  height?: number;
  size?: number;
}

interface KlipyFileFormats {
  gif?: KlipyFileVariant;
  webp?: KlipyFileVariant;
  mp4?: KlipyFileVariant;
  webm?: KlipyFileVariant;
}

interface KlipyItem {
  title?: string;
  file?: {
    hd?: KlipyFileFormats;
    md?: KlipyFileFormats;
    sm?: KlipyFileFormats;
  };
}

interface KlipyResponse {
  result?: unknown;
  data?: {
    data?: KlipyItem[];
  };
}

interface GifResult {
  url: string | null;
  width?: number;
  height?: number;
  title?: string;
}

function pickVariant(item: KlipyItem): GifResult | null {
  const f = item.file;
  if (!f) return null;

  // Preference: md.mp4 → md.webp → md.gif → sm.mp4
  const candidates: (KlipyFileVariant | undefined)[] = [
    f.md?.mp4,
    f.md?.webp,
    f.md?.gif,
    f.sm?.mp4,
  ];

  for (const v of candidates) {
    if (v?.url) {
      return {
        url: v.url,
        width: v.width,
        height: v.height,
        title: item.title,
      };
    }
  }

  return null;
}

export async function GET(request: Request): Promise<Response> {
  const { searchParams } = new URL(request.url);
  const phrase = searchParams.get('q');

  if (!phrase) {
    return Response.json({ url: null });
  }

  const apiKey = process.env.KLIPY_API_KEY;
  if (!apiKey) {
    console.warn('[gif] KLIPY_API_KEY not set — returning null');
    return Response.json({ url: null });
  }

  try {
    const klipyUrl =
      `${KLIPY_BASE}/${encodeURIComponent(apiKey)}/gifs/search` +
      `?q=${encodeURIComponent(phrase)}&per_page=8&rating=pg-13`;

    const res = await fetch(klipyUrl, {
      headers: { Accept: 'application/json' },
      // 5-second timeout to avoid blocking the UI
      signal: AbortSignal.timeout(5000),
    });

    if (!res.ok) {
      console.warn('[gif] Klipy returned', res.status);
      return Response.json({ url: null });
    }

    const json = (await res.json()) as KlipyResponse;
    const items = json?.data?.data;

    if (!items || items.length === 0) {
      return Response.json({ url: null });
    }

    const first = items[0];
    const result = pickVariant(first);

    if (!result) {
      return Response.json({ url: null });
    }

    return Response.json(result, {
      headers: {
        'Cache-Control': 'public, s-maxage=60, stale-while-revalidate=300',
      },
    });
  } catch (err) {
    console.warn('[gif] fetch error:', err);
    return Response.json({ url: null });
  }
}
