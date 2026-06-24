/**
 * MongoDB connection singleton.
 * Import { db } from './db.mjs' — call connectDB() once at startup.
 */

import { MongoClient } from 'mongodb';

let client;
let _db;

export async function connectDB(url, dbName = 'chad') {
  client = new MongoClient(url, { serverSelectionTimeoutMS: 10_000 });
  await client.connect();
  _db = client.db(dbName);
  await ensureIndexes(_db);
  console.log('[db] connected to MongoDB, db=%s', dbName);
  return _db;
}

export function db() {
  if (!_db) throw new Error('DB not initialised — call connectDB first');
  return _db;
}

async function ensureIndexes(database) {
  // visitors
  const visitors = database.collection('visitors');
  await visitors.createIndex({ visitorId: 1 }, { unique: true });
  await visitors.createIndex({ firstSeen: -1 });
  await visitors.createIndex({ 'geo.country': 1 });
  await visitors.createIndex({ 'source.utm_source': 1 });

  // sessions
  const sessions = database.collection('sessions');
  await sessions.createIndex({ sessionId: 1 }, { unique: true });
  await sessions.createIndex({ visitorId: 1 });
  await sessions.createIndex({ startedAt: -1 });

  // messages
  const messages = database.collection('messages');
  await messages.createIndex({ messageId: 1 }, { unique: true, sparse: true });
  await messages.createIndex({ createdAt: -1 });
  await messages.createIndex({ visitorId: 1 });
  await messages.createIndex({ sessionId: 1 });
  await messages.createIndex({ rating: 1 });

  // events
  const events = database.collection('events');
  await events.createIndex({ eventId: 1 }, { unique: true, sparse: true });
  await events.createIndex({ visitorId: 1 });
  await events.createIndex({ sessionId: 1 });
  await events.createIndex({ ts: -1 });
  await events.createIndex({ type: 1 });

  console.log('[db] indexes ensured');
}
