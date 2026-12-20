// End-to-end smoke test: drive the real app in headless Chromium (WASM path,
// since headless has no WebGPU). Validates worker + tokenizer special tokens +
// generate + streaming, the parts Python can't cover.
import { chromium, firefox, webkit } from 'playwright';

const URL = process.env.URL || 'http://localhost:4173/';
const PROMPT = process.env.PROMPT || 'tu kaisa hai bhai';
const ENGINE = process.env.ENGINE || 'chromium';
const THROTTLE = process.env.THROTTLE ? Number(process.env.THROTTLE) : 0;

const ENGINES = { chromium, firefox, webkit };
console.log(`### engine=${ENGINE}  url=${URL}  throttle=${THROTTLE || 'none'}`);
const browser = await ENGINES[ENGINE].launch({ headless: true });
const page = await browser.newPage();

if (THROTTLE && ENGINE === 'chromium') {
  const client = await page.context().newCDPSession(page);
  await client.send('Emulation.setCPUThrottlingRate', { rate: THROTTLE });
}

const errors = [];
page.on('console', (m) => {
  const t = m.text();
  if (m.type() === 'error') errors.push(t);
  if (/\[chad|WebGPU|WASM|error/i.test(t)) console.log('  [console]', t);
});
page.on('pageerror', (e) => errors.push(String(e)));

console.log('→ open', URL);
await page.goto(URL, { waitUntil: 'load' });
console.log('  crossOriginIsolated:', await page.evaluate(() => self.crossOriginIsolated));
console.log('  hardwareConcurrency:', await page.evaluate(() => navigator.hardwareConcurrency));
console.log('  SharedArrayBuffer:', await page.evaluate(() => typeof SharedArrayBuffer !== 'undefined'));

console.log('→ click "Load chad" (downloading + init, up to ~120s)…');
await page.click('#loadBtn');

// ready = composer visible + send enabled
await page.waitForSelector('#send:not([disabled])', { timeout: 180000 });
const device = await page.textContent('#deviceBadge');
console.log('✓ model ready · device =', device);

console.log('→ send:', JSON.stringify(PROMPT));
await page.fill('#input', PROMPT);
const t0 = Date.now();
await page.click('#send');

// wait until generation finishes: stop button hidden again AND a 2nd assistant bubble has text
await page.waitForFunction(() => {
  const bubbles = [...document.querySelectorAll('.msg.assistant .bubble')];
  const last = bubbles[bubbles.length - 1];
  const stopHidden = document.getElementById('stop')?.hidden !== false;
  return bubbles.length >= 2 && last && last.textContent.trim().length > 0 && stopHidden;
}, null, { timeout: 180000 });

const dt = (Date.now() - t0) / 1000;
const reply = await page.evaluate(() => {
  const b = [...document.querySelectorAll('.msg.assistant .bubble')];
  return b[b.length - 1].textContent.trim();
});

console.log('\n================ CHAD REPLY ================');
console.log(reply);
console.log('===========================================');
console.log(`⏱  ${dt.toFixed(1)}s · ~${reply.length} chars · ~${(reply.length / 4 / dt).toFixed(1)} tok/s (rough, ${device})\n`);

const ok = reply.length > 0 && !/^\[error/.test(reply);
if (errors.length) {
  console.log('⚠ page/console errors:');
  errors.slice(0, 8).forEach((e) => console.log('   -', e.slice(0, 200)));
}
await browser.close();

if (!ok) {
  console.log('✗ TEST FAILED');
  process.exit(1);
}
console.log('✓ TEST PASSED — in-browser inference works end-to-end');
