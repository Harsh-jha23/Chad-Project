// Thin fetch wrapper for the admin API. All requests send the key from
// sessionStorage and fire-and-forget — callers should handle errors.

import type { AdminStats, AdminMessage, AdminVisitor } from "./types";

const base = process.env.NEXT_PUBLIC_API_URL ?? "";

function getKey(): string {
  if (typeof window === "undefined") return "";
  return sessionStorage.getItem("admin_key") ?? "";
}

async function adminFetch<T>(path: string): Promise<T> {
  const res = await fetch(`${base}${path}`, {
    headers: { "x-admin-key": getKey() },
  });
  if (res.status === 401 || res.status === 403) throw new Error("unauthorized");
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json() as Promise<T>;
}

export async function fetchStats(): Promise<AdminStats> {
  return adminFetch<AdminStats>("/api/admin/stats");
}

export async function fetchMessages(params: {
  limit?: number;
  skip?: number;
  minRating?: number;
}): Promise<AdminMessage[]> {
  const q = new URLSearchParams();
  if (params.limit !== undefined) q.set("limit", String(params.limit));
  if (params.skip !== undefined) q.set("skip", String(params.skip));
  if (params.minRating !== undefined) q.set("minRating", String(params.minRating));
  const envelope = await adminFetch<{ ok: boolean; messages: AdminMessage[] }>(
    `/api/admin/messages?${q}`
  );
  return envelope.messages;
}

export async function fetchVisitors(params: {
  limit?: number;
  skip?: number;
}): Promise<AdminVisitor[]> {
  const q = new URLSearchParams();
  if (params.limit !== undefined) q.set("limit", String(params.limit));
  if (params.skip !== undefined) q.set("skip", String(params.skip));
  const envelope = await adminFetch<{ ok: boolean; visitors: AdminVisitor[] }>(
    `/api/admin/visitors?${q}`
  );
  return envelope.visitors;
}
