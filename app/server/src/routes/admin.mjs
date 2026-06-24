/**
 * Admin endpoints — require header x-admin-key matching ADMIN_KEY env.
 *
 * Routes:
 *   GET /api/admin/stats
 *   GET /api/admin/messages?limit=&skip=&minRating=
 *   GET /api/admin/visitors?limit=&skip=
 */

import { Router } from 'express';
import { requireAdmin } from '../middleware.mjs';
import { db } from '../db.mjs';

export const adminRouter = Router();

// All admin routes require auth
adminRouter.use(requireAdmin);

// ---------------------------------------------------------------------------
// GET /api/admin/stats
// ---------------------------------------------------------------------------
adminRouter.get('/stats', async (_req, res) => {
  try {
    const database = db();
    const visitors = database.collection('visitors');
    const messages = database.collection('messages');
    const sessions = database.collection('sessions');

    const now = new Date();
    const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
    const startOfD7 = new Date(now - 7 * 24 * 60 * 60 * 1000);
    const startOfD30 = new Date(now - 30 * 24 * 60 * 60 * 1000);

    // Run all aggregations concurrently for speed
    const [
      totalUsers,
      newToday,
      newD7,
      newD30,
      totalMessages,
      totalSessions,
      modelDownloads,
      ratingAgg,
      sourcesAgg,
      geoAgg,
      devicesAgg,
      msgOverTime,
      dlOverTime,
    ] = await Promise.all([
      visitors.countDocuments(),
      visitors.countDocuments({ firstSeen: { $gte: startOfToday } }),
      visitors.countDocuments({ firstSeen: { $gte: startOfD7 } }),
      visitors.countDocuments({ firstSeen: { $gte: startOfD30 } }),
      messages.countDocuments(),
      sessions.countDocuments(),
      visitors.countDocuments({ modelDownloaded: true }),

      // Average rating + distribution
      messages.aggregate([
        { $match: { rating: { $ne: null } } },
        {
          $group: {
            _id: null,
            avgRating: { $avg: '$rating' },
            r1: { $sum: { $cond: [{ $eq: ['$rating', 1] }, 1, 0] } },
            r2: { $sum: { $cond: [{ $eq: ['$rating', 2] }, 1, 0] } },
            r3: { $sum: { $cond: [{ $eq: ['$rating', 3] }, 1, 0] } },
            r4: { $sum: { $cond: [{ $eq: ['$rating', 4] }, 1, 0] } },
            r5: { $sum: { $cond: [{ $eq: ['$rating', 5] }, 1, 0] } },
          },
        },
      ]).toArray(),

      // Traffic sources
      visitors.aggregate([
        {
          $group: {
            _id: { $ifNull: ['$source.utm_source', '$source.referrer'] },
            count: { $sum: 1 },
          },
        },
        { $sort: { count: -1 } },
        { $limit: 20 },
        { $project: { _id: 0, source: { $ifNull: ['$_id', '(direct)'] }, count: 1 } },
      ]).toArray(),

      // Geo distribution
      visitors.aggregate([
        { $match: { 'geo.country': { $ne: null } } },
        { $group: { _id: '$geo.country', count: { $sum: 1 } } },
        { $sort: { count: -1 } },
        { $limit: 50 },
        { $project: { _id: 0, country: '$_id', count: 1 } },
      ]).toArray(),

      // Device types
      visitors.aggregate([
        {
          $group: {
            _id: { $ifNull: ['$device.deviceType', 'desktop'] },
            count: { $sum: 1 },
          },
        },
        { $sort: { count: -1 } },
        { $project: { _id: 0, type: '$_id', count: 1 } },
      ]).toArray(),

      // Messages over time (last 30 days, by day)
      messages.aggregate([
        { $match: { createdAt: { $gte: startOfD30 } } },
        {
          $group: {
            _id: {
              $dateToString: { format: '%Y-%m-%d', date: '$createdAt' },
            },
            count: { $sum: 1 },
          },
        },
        { $sort: { _id: 1 } },
        { $project: { _id: 0, date: '$_id', count: 1 } },
      ]).toArray(),

      // Downloads over time (last 30 days, by day)
      visitors.aggregate([
        { $match: { modelDownloaded: true, lastSeen: { $gte: startOfD30 } } },
        {
          $group: {
            _id: {
              $dateToString: { format: '%Y-%m-%d', date: '$lastSeen' },
            },
            count: { $sum: 1 },
          },
        },
        { $sort: { _id: 1 } },
        { $project: { _id: 0, date: '$_id', count: 1 } },
      ]).toArray(),
    ]);

    const ratingRow = ratingAgg[0] ?? null;

    return res.json({
      totalUsers,
      newUsers: { today: newToday, d7: newD7, d30: newD30 },
      totalMessages,
      totalSessions,
      modelDownloads,
      avgRating: ratingRow ? Math.round(ratingRow.avgRating * 100) / 100 : null,
      ratingDist: ratingRow
        ? { 1: ratingRow.r1, 2: ratingRow.r2, 3: ratingRow.r3, 4: ratingRow.r4, 5: ratingRow.r5 }
        : { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0 },
      sources: sourcesAgg,
      geo: geoAgg,
      devices: devicesAgg,
      messagesOverTime: msgOverTime,
      downloadsOverTime: dlOverTime,
    });
  } catch (err) {
    console.error('[admin/stats] error:', err);
    return res.status(500).json({ ok: false, error: 'Internal server error' });
  }
});

// ---------------------------------------------------------------------------
// GET /api/admin/messages?limit=50&skip=0&minRating=
// Returns messages newest first
// ---------------------------------------------------------------------------
adminRouter.get('/messages', async (req, res) => {
  try {
    const limit = Math.min(Number(req.query.limit) || 50, 200);
    const skip = Number(req.query.skip) || 0;
    const minRating = req.query.minRating ? Number(req.query.minRating) : null;

    const filter = {};
    if (minRating !== null && !isNaN(minRating)) {
      filter.rating = { $gte: minRating };
    }

    const messages = db().collection('messages');
    const docs = await messages
      .find(filter)
      .sort({ createdAt: -1 })
      .skip(skip)
      .limit(limit)
      .toArray();

    return res.json({ ok: true, messages: docs });
  } catch (err) {
    console.error('[admin/messages] error:', err);
    return res.status(500).json({ ok: false, error: 'Internal server error' });
  }
});

// ---------------------------------------------------------------------------
// GET /api/admin/visitors?limit=50&skip=0
// Returns visitors newest first
// ---------------------------------------------------------------------------
adminRouter.get('/visitors', async (req, res) => {
  try {
    const limit = Math.min(Number(req.query.limit) || 50, 200);
    const skip = Number(req.query.skip) || 0;

    const visitors = db().collection('visitors');
    const docs = await visitors
      .find({})
      .sort({ firstSeen: -1 })
      .skip(skip)
      .limit(limit)
      .toArray();

    return res.json({ ok: true, visitors: docs });
  } catch (err) {
    console.error('[admin/visitors] error:', err);
    return res.status(500).json({ ok: false, error: 'Internal server error' });
  }
});
