"use client";

// KPI cards panel — reuses Card (ui/card) + @number-flow/react for animated counters.
// Pattern adapted from ComponentLibrary/src/components/demo/stats-section.tsx.

import * as React from "react";
import NumberFlow from "@number-flow/react";
import { motion } from "motion/react";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import type { AdminStats } from "./types";

interface KpiCardProps {
  label: string;
  value: number | string;
  sub?: string;
  delay?: number;
  format?: "number" | "decimal";
}

function KpiCard({ label, value, sub, delay = 0, format = "number" }: KpiCardProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, delay, ease: "easeOut" }}
    >
      <Card className="h-full">
        <CardContent className="pt-5 pb-5">
          <div className="text-3xl font-semibold tracking-tight tabular-nums mb-1">
            {typeof value === "number" ? (
              <NumberFlow
                value={value}
                format={
                  format === "decimal"
                    ? { minimumFractionDigits: 1, maximumFractionDigits: 1 }
                    : { useGrouping: true }
                }
              />
            ) : (
              value
            )}
          </div>
          <div className="text-xs text-muted-foreground uppercase tracking-widest">
            {label}
          </div>
          {sub && (
            <div className="text-xs text-muted-foreground mt-1">{sub}</div>
          )}
        </CardContent>
      </Card>
    </motion.div>
  );
}

function KpiSkeleton() {
  return (
    <Card className="h-full">
      <CardContent className="pt-5 pb-5 space-y-2">
        <Skeleton className="h-8 w-24" />
        <Skeleton className="h-3 w-16" />
      </CardContent>
    </Card>
  );
}

interface KpiCardsProps {
  stats: AdminStats | null;
  loading: boolean;
}

export function KpiCards({ stats, loading }: KpiCardsProps) {
  if (loading || !stats) {
    return (
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4">
        {Array.from({ length: 5 }).map((_, i) => (
          <KpiSkeleton key={i} />
        ))}
      </div>
    );
  }

  const cards: KpiCardProps[] = [
    { label: "Total Users", value: stats.totalUsers, delay: 0 },
    {
      label: "New Users",
      value: stats.newUsers.d7,
      sub: `today: ${stats.newUsers.today} · 30d: ${stats.newUsers.d30}`,
      delay: 0.05,
    },
    { label: "Total Messages", value: stats.totalMessages, delay: 0.1 },
    { label: "Model Downloads", value: stats.modelDownloads, delay: 0.15 },
    {
      label: "Avg Rating",
      value: stats.avgRating ?? 0,
      sub: "out of 5",
      delay: 0.2,
      format: "decimal",
    },
  ];

  return (
    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4">
      {cards.map((c) => (
        <KpiCard key={c.label} {...c} />
      ))}
    </div>
  );
}
