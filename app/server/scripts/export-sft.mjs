/**
 * export-sft.mjs — Export messages collection to JSONL for SFT / DPO training.
 *
 * Usage:
 *   node scripts/export-sft.mjs [options] > output.jsonl
 *
 * Options:
 *   --min-rating N   Only include messages with rating >= N (e.g. --min-rating 4)
 *   --dpo            Output DPO pairs (high rating vs low rating). STUB — see below.
 *   --help           Show this help and exit.
 *
 * SFT mode (default):
 *   One JSONL line per message turn:
 *     {"text":"<|user|>{prompt}<|assistant|>{response}<|endoftext|>"}
 *
 * DPO mode (--dpo):
 *   STUB — prints a placeholder. Full implementation: pair turns by (sessionId, turnIndex),
 *   pick the highest-rated as "chosen" and lowest-rated as "rejected" for each prompt,
 *   then emit {"prompt":..., "chosen":..., "rejected":...}.
 *
 * Requires MONGODB_URL in env (loaded from server/.env automatically when run from server/).
 */

import { MongoClient } from 'mongodb';
import { readFileSync } from 'fs';
import { resolve, dirname } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));

// Load .env from parent directory (server/)
try {
  const envPath = resolve(__dirname, '..', '.env');
  const lines = readFileSync(envPath, 'utf8').split('\n');
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const eqIdx = trimmed.indexOf('=');
    if (eqIdx === -1) continue;
    const key = trimmed.slice(0, eqIdx).trim();
    const value = trimmed.slice(eqIdx + 1).trim();
    if (!process.env[key]) process.env[key] = value;
  }
} catch {
  // .env not found — rely on environment variables already set
}

// Parse CLI args
const args = process.argv.slice(2);
if (args.includes('--help')) {
  // Print usage from the top-of-file comment and exit
  const src = readFileSync(fileURLToPath(import.meta.url), 'utf8');
  const block = src.match(/\/\*\*([\s\S]*?)\*\//)?.[1] ?? '';
  console.error(block.replace(/^ \* ?/gm, ''));
  process.exit(0);
}

const isDpo = args.includes('--dpo');
const minRatingIdx = args.indexOf('--min-rating');
const minRating = minRatingIdx !== -1 ? Number(args[minRatingIdx + 1]) : null;

if (!process.env.MONGODB_URL) {
  console.error('Error: MONGODB_URL is not set. Add it to server/.env or export it.');
  process.exit(1);
}

const client = new MongoClient(process.env.MONGODB_URL);
await client.connect();
const messages = client.db('chad').collection('messages');

if (isDpo) {
  // ---------------------------------------------------------------------------
  // DPO STUB
  // ---------------------------------------------------------------------------
  console.error('[dpo] DPO export is a stub. Implement pairing logic here.');
  console.error('Expected: group by (sessionId, turnIndex), pick chosen=highest rating, rejected=lowest.');
  // Example output shape:
  // {"prompt":"<|user|>{p}<|assistant|>", "chosen":"{good response}<|endoftext|>", "rejected":"{bad response}<|endoftext|>"}
  await client.close();
  process.exit(0);
}

// ---------------------------------------------------------------------------
// SFT mode
// ---------------------------------------------------------------------------
const filter = {};
if (minRating !== null && !isNaN(minRating)) {
  filter.rating = { $gte: minRating };
}

const cursor = messages.find(filter).sort({ createdAt: 1 });
let count = 0;
for await (const doc of cursor) {
  const text = `<|user|>${doc.prompt}<|assistant|>${doc.response}<|endoftext|>`;
  process.stdout.write(JSON.stringify({ text }) + '\n');
  count++;
}

await client.close();
console.error(`[export-sft] exported ${count} turn(s)${minRating ? ` (minRating=${minRating})` : ''}`);
