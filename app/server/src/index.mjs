/**
 * Chad backend — Express + MongoDB
 * Starts the HTTP server, connects to MongoDB, mounts all routes.
 */

import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import { connectDB } from './db.mjs';
import { publicRouter } from './routes/public.mjs';
import { adminRouter } from './routes/admin.mjs';

const PORT = Number(process.env.PORT) || 8080;
const MONGODB_URL = process.env.MONGODB_URL;
const CORS_ORIGIN = process.env.CORS_ORIGIN ?? '*';

if (!MONGODB_URL) {
  console.error('[startup] MONGODB_URL env is not set — exiting');
  process.exit(1);
}

// ---------------------------------------------------------------------------
// Express app
// ---------------------------------------------------------------------------
const app = express();

// Parse CORS_ORIGIN: '*' stays as-is; otherwise split by comma
const corsOrigin = CORS_ORIGIN === '*' ? '*' : CORS_ORIGIN.split(',').map((s) => s.trim());

app.use(cors({ origin: corsOrigin, optionsSuccessStatus: 200 }));
app.use(express.json({ limit: '512kb' }));

// Trust first proxy so req.ip works behind load balancers / Vercel edge
app.set('trust proxy', 1);

// Mount routes
app.use('/api', publicRouter);
app.use('/api/admin', adminRouter);

// 404 catch-all
app.use((_req, res) => {
  res.status(404).json({ ok: false, error: 'Not found' });
});

// Global error handler
app.use((err, _req, res, _next) => {
  console.error('[unhandled]', err);
  res.status(500).json({ ok: false, error: 'Internal server error' });
});

// ---------------------------------------------------------------------------
// Connect DB then start listening
// ---------------------------------------------------------------------------
await connectDB(MONGODB_URL);

app.listen(PORT, () => {
  console.log('[server] listening on port %d', PORT);
});
