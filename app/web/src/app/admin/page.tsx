"use client";

/**
 * /admin — chad admin dashboard.
 *
 * Auth: key-entry gate backed by sessionStorage; key sent as x-admin-key header.
 * Panels: KPI cards, time-series charts, breakdowns (rating/sources/devices),
 *         geo map, paginated conversations table.
 *
 * All panels reuse components from ComponentLibrary / web/src/components/ui:
 *   - KPI cards: Card + @number-flow/react (kpi-cards.tsx)
 *   - Time-series: recharts LineChart + ui/chart.tsx conventions (time-series-charts.tsx)
 *   - Breakdowns: recharts BarChart + Badge (breakdown-charts.tsx)
 *   - Geo: dotted-map (geo-map.tsx)
 *   - Table: ui/table.tsx + @tanstack/react-table (messages-table.tsx)
 *   - Gate: Card + Input + Button (key-gate.tsx)
 */

import * as React from "react";
import { RefreshCw, LogOut } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { KeyGate } from "@/components/admin/key-gate";
import { KpiCards } from "@/components/admin/kpi-cards";
import { TimeSeriesCharts } from "@/components/admin/time-series-charts";
import { BreakdownCharts } from "@/components/admin/breakdown-charts";
import { GeoMap } from "@/components/admin/geo-map";
import { MessagesTable } from "@/components/admin/messages-table";
import { fetchStats } from "@/components/admin/api";
import type { AdminStats } from "@/components/admin/types";

function useAdminKey(): [boolean, () => void, () => void] {
  const [authed, setAuthed] = React.useState(false);
  const [checked, setChecked] = React.useState(false);

  React.useEffect(() => {
    const key = sessionStorage.getItem("admin_key");
    setAuthed(!!key);
    setChecked(true);
  }, []);

  const onAuth = React.useCallback(() => setAuthed(true), []);
  const onLogout = React.useCallback(() => {
    sessionStorage.removeItem("admin_key");
    setAuthed(false);
  }, []);

  return [authed && checked, onAuth, onLogout];
}

function DashboardHeader({
  onRefresh,
  onLogout,
  loading,
  lastUpdated,
}: {
  onRefresh: () => void;
  onLogout: () => void;
  loading: boolean;
  lastUpdated: Date | null;
}) {
  return (
    <div className="flex items-center justify-between gap-4 flex-wrap">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">chad admin</h1>
        <p className="text-xs text-muted-foreground mt-0.5">
          {lastUpdated
            ? `Last updated: ${lastUpdated.toLocaleTimeString()}`
            : "Loading data…"}
        </p>
      </div>
      <div className="flex items-center gap-2">
        <Button
          variant="outline"
          size="sm"
          onClick={onRefresh}
          disabled={loading}
          className="h-8 gap-1.5 text-xs"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </Button>
        <Button
          variant="ghost"
          size="sm"
          onClick={onLogout}
          className="h-8 gap-1.5 text-xs text-muted-foreground hover:text-foreground"
        >
          <LogOut className="h-3.5 w-3.5" />
          Sign out
        </Button>
      </div>
    </div>
  );
}

function Dashboard() {
  const [stats, setStats] = React.useState<AdminStats | null>(null);
  const [loading, setLoading] = React.useState(true);
  const [error, setError] = React.useState<string | null>(null);
  const [lastUpdated, setLastUpdated] = React.useState<Date | null>(null);
  const [, , onLogout] = useAdminKey();

  const load = React.useCallback(() => {
    setLoading(true);
    setError(null);
    fetchStats()
      .then((s) => {
        setStats(s);
        setLastUpdated(new Date());
        setLoading(false);
      })
      .catch((err: Error) => {
        setError(err.message === "unauthorized" ? "Session expired — please sign in again" : err.message);
        setLoading(false);
      });
  }, []);

  React.useEffect(() => {
    load();
    // Auto-refresh every 2 minutes
    const interval = setInterval(load, 2 * 60 * 1000);
    return () => clearInterval(interval);
  }, [load]);

  return (
    <div className="min-h-screen bg-background px-4 py-6 md:px-8">
      <div className="max-w-7xl mx-auto space-y-6">
        <DashboardHeader
          onRefresh={load}
          onLogout={onLogout}
          loading={loading}
          lastUpdated={lastUpdated}
        />

        {error && (
          <div className="rounded-md border border-destructive/30 bg-destructive/5 px-4 py-3 text-sm text-destructive">
            {error}
          </div>
        )}

        {/* KPI cards */}
        <section>
          <KpiCards stats={stats} loading={loading && !stats} />
        </section>

        {/* Time-series charts */}
        <section>
          <TimeSeriesCharts stats={stats} loading={loading && !stats} />
        </section>

        {/* Breakdowns */}
        <section>
          <BreakdownCharts stats={stats} loading={loading && !stats} />
        </section>

        {/* Geo map */}
        <section>
          <GeoMap stats={stats} loading={loading && !stats} />
        </section>

        {/* Recent conversations */}
        <section>
          <MessagesTable />
        </section>
      </div>
    </div>
  );
}

export default function AdminPage() {
  const [authed, onAuth, onLogout] = useAdminKey();
  const [checked, setChecked] = React.useState(false);

  React.useEffect(() => {
    setChecked(true);
  }, []);

  if (!checked) {
    // Avoid flash — don't render gate until we've read sessionStorage
    return (
      <div className="min-h-screen bg-background flex items-center justify-center">
        <Skeleton className="h-12 w-48" />
      </div>
    );
  }

  if (!authed) {
    return <KeyGate onAuthenticated={onAuth} />;
  }

  return <Dashboard />;
}
