/**
 * Server-side identity enrichment: geo + UA parsing.
 * Uses geoip-lite (offline, no API key) and ua-parser-js.
 */

import geoip from 'geoip-lite';
import { UAParser } from 'ua-parser-js';

/**
 * Extract the real client IP from a request, respecting x-forwarded-for.
 * @param {import('express').Request} req
 * @returns {string}
 */
export function getClientIP(req) {
  const forwarded = req.headers['x-forwarded-for'];
  if (forwarded) {
    // x-forwarded-for can be comma-separated; first entry is the original client
    return forwarded.split(',')[0].trim();
  }
  return req.socket?.remoteAddress ?? '127.0.0.1';
}

/**
 * Lookup geo info for an IP address using geoip-lite.
 * Returns a geo object; unknown fields are null.
 * @param {string} ip
 */
export function getGeo(ip) {
  // geoip-lite returns null for private/loopback addresses
  const result = geoip.lookup(ip);
  return {
    ip,
    country: result?.country ?? null,
    region: result?.region ?? null,
    city: result?.city ?? null,
    lat: result?.ll?.[0] ?? null,
    lon: result?.ll?.[1] ?? null,
  };
}

/**
 * Parse a User-Agent string into structured device info.
 * @param {string} ua
 */
export function parseUA(ua) {
  if (!ua) {
    return { ua: '', browser: null, browserVersion: null, os: null, deviceType: null, isMobile: false };
  }
  const parser = new UAParser(ua);
  const result = parser.getResult();
  const deviceType = result.device?.type ?? 'desktop'; // ua-parser returns undefined for desktop
  return {
    ua,
    browser: result.browser?.name ?? null,
    browserVersion: result.browser?.version ?? null,
    os: result.os?.name ?? null,
    deviceType,
    isMobile: deviceType === 'mobile',
  };
}
