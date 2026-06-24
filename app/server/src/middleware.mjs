/**
 * Shared middleware: admin auth check.
 */

const ADMIN_KEY = process.env.ADMIN_KEY;

/**
 * Express middleware that checks x-admin-key header against ADMIN_KEY env.
 * Returns 401 JSON if missing or wrong.
 */
export function requireAdmin(req, res, next) {
  const key = req.headers['x-admin-key'];
  if (!key || key !== ADMIN_KEY) {
    return res.status(401).json({ ok: false, error: 'Unauthorized' });
  }
  next();
}
