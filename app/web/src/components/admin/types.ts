// Admin API response types — match server/routes/admin.js

export interface AdminStats {
  totalUsers: number;
  newUsers: { today: number; d7: number; d30: number };
  totalMessages: number;
  totalSessions: number;
  modelDownloads: number;
  avgRating: number | null;
  ratingDist: Record<string, number>;
  sources: { source: string; count: number }[];
  geo: { country: string; count: number }[];
  devices: { type: string; count: number }[];
  messagesOverTime: { date: string; count: number }[];
  downloadsOverTime: { date: string; count: number }[];
}

export interface AdminMessage {
  _id: string;
  visitorId: string;
  sessionId: string;
  turnIndex: number;
  prompt: string;
  response: string;
  modelVersion: string;
  rating: number | null;
  latencyMs: number;
  tokPerSec: number;
  createdAt: string;
}

export interface AdminVisitor {
  visitorId: string;
  firstSeen: string;
  lastSeen: string;
  visitCount: number;
  geo: { country?: string; city?: string };
  device: { browser?: string; os?: string; deviceType?: string };
  modelDownloaded: boolean;
  source: { referrer?: string; utm_source?: string };
}
