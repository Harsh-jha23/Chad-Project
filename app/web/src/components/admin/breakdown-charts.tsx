"use client";

// Breakdown charts: rating distribution, sources, devices.
// Reuses recharts BarChart + Card.

import * as React from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Skeleton } from "@/components/ui/skeleton";
import type { AdminStats } from "./types";

const COLORS = [
  "oklch(0.6 0.15 180)",
  "oklch(0.6 0.15 240)",
  "oklch(0.6 0.15 300)",
  "oklch(0.6 0.12 30)",
  "oklch(0.6 0.12 90)",
];

function EmptyBar() {
  return (
    <div className="h-32 flex items-center justify-center text-xs text-muted-foreground">
      No data yet
    </div>
  );
}

interface BreakdownChartsProps {
  stats: AdminStats | null;
  loading: boolean;
}

export function BreakdownCharts({ stats, loading }: BreakdownChartsProps) {
  if (loading || !stats) {
    return (
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        {[0, 1, 2].map((i) => (
          <Card key={i}>
            <CardHeader className="pb-2">
              <Skeleton className="h-4 w-28" />
            </CardHeader>
            <CardContent>
              <Skeleton className="h-32 w-full" />
            </CardContent>
          </Card>
        ))}
      </div>
    );
  }

  // Rating distribution: keys 1-5
  const ratingData = [1, 2, 3, 4, 5].map((star) => ({
    star: `${star}★`,
    count: stats.ratingDist[String(star)] ?? 0,
  }));

  const sourceData = stats.sources.slice(0, 8).map((s) => ({
    name: s.source || "direct",
    count: s.count,
  }));

  const deviceData = stats.devices.map((d) => ({
    name: d.type || "unknown",
    count: d.count,
  }));

  const tooltipProps = {
    contentStyle: {
      background: "var(--popover)",
      border: "1px solid var(--border)",
      borderRadius: "var(--radius)",
      fontSize: 12,
      color: "var(--foreground)",
    },
    cursor: { fill: "var(--muted)", opacity: 0.4 },
  };

  return (
    <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
      {/* Rating distribution */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm font-medium text-muted-foreground uppercase tracking-widest">
            Rating distribution
          </CardTitle>
        </CardHeader>
        <CardContent>
          {ratingData.every((d) => d.count === 0) ? (
            <EmptyBar />
          ) : (
            <ResponsiveContainer width="100%" height={128}>
              <BarChart data={ratingData} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                <XAxis
                  dataKey="star"
                  tick={{ fontSize: 11, fill: "var(--muted-foreground)" }}
                  tickLine={false}
                  axisLine={false}
                />
                <YAxis
                  tick={{ fontSize: 10, fill: "var(--muted-foreground)" }}
                  tickLine={false}
                  axisLine={false}
                  allowDecimals={false}
                />
                <Tooltip {...tooltipProps} />
                <Bar dataKey="count" radius={[3, 3, 0, 0]}>
                  {ratingData.map((_, i) => (
                    <Cell key={i} fill={COLORS[i % COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </CardContent>
      </Card>

      {/* Sources */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm font-medium text-muted-foreground uppercase tracking-widest">
            Traffic sources
          </CardTitle>
        </CardHeader>
        <CardContent>
          {sourceData.length === 0 ? (
            <EmptyBar />
          ) : (
            <div className="space-y-2 pt-1">
              {sourceData.map((s, i) => (
                <div key={s.name} className="flex items-center gap-2">
                  <Badge
                    variant="secondary"
                    className="text-xs font-mono shrink-0 max-w-[120px] truncate"
                  >
                    {s.name}
                  </Badge>
                  <div className="flex-1 h-1.5 rounded-full bg-muted overflow-hidden">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${Math.round(
                          (s.count / Math.max(...sourceData.map((x) => x.count))) * 100
                        )}%`,
                        background: COLORS[i % COLORS.length],
                      }}
                    />
                  </div>
                  <span className="text-xs text-muted-foreground tabular-nums w-6 text-right">
                    {s.count}
                  </span>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Device types */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm font-medium text-muted-foreground uppercase tracking-widest">
            Device types
          </CardTitle>
        </CardHeader>
        <CardContent>
          {deviceData.length === 0 ? (
            <EmptyBar />
          ) : (
            <ResponsiveContainer width="100%" height={128}>
              <BarChart data={deviceData} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                <XAxis
                  dataKey="name"
                  tick={{ fontSize: 11, fill: "var(--muted-foreground)" }}
                  tickLine={false}
                  axisLine={false}
                />
                <YAxis
                  tick={{ fontSize: 10, fill: "var(--muted-foreground)" }}
                  tickLine={false}
                  axisLine={false}
                  allowDecimals={false}
                />
                <Tooltip {...tooltipProps} />
                <Bar dataKey="count" radius={[3, 3, 0, 0]}>
                  {deviceData.map((_, i) => (
                    <Cell key={i} fill={COLORS[i % COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
