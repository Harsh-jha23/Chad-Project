"use client";

// Recent conversations table — reuses ui/table.tsx + @tanstack/react-table.
// Paginated via the messages API (server-side pagination).

import * as React from "react";
import {
  useReactTable,
  getCoreRowModel,
  flexRender,
  createColumnHelper,
  type ColumnDef,
} from "@tanstack/react-table";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { fetchMessages } from "./api";
import type { AdminMessage } from "./types";

const PAGE_SIZE = 20;
const col = createColumnHelper<AdminMessage>();

const COLUMNS: ColumnDef<AdminMessage, string>[] = [
  col.accessor("createdAt", {
    header: "Time",
    cell: (info) => {
      const d = new Date(info.getValue());
      return (
        <span className="text-xs text-muted-foreground tabular-nums whitespace-nowrap">
          {d.toLocaleDateString()} {d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
        </span>
      );
    },
  }),
  col.accessor("prompt", {
    header: "Prompt",
    cell: (info) => (
      <span className="text-xs max-w-[200px] truncate block" title={info.getValue()}>
        {info.getValue()}
      </span>
    ),
  }),
  col.accessor("response", {
    header: "Response",
    cell: (info) => (
      <span className="text-xs max-w-[240px] truncate block text-muted-foreground" title={info.getValue()}>
        {info.getValue()}
      </span>
    ),
  }),
  col.accessor("modelVersion", {
    header: "Model",
    cell: (info) => (
      <Badge variant="secondary" className="text-xs font-mono">
        {info.getValue() || "—"}
      </Badge>
    ),
  }),
  col.accessor("rating", {
    header: "Rating",
    cell: (info) => {
      const r = info.getValue();
      if (!r) return <span className="text-muted-foreground text-xs">—</span>;
      return (
        <span className="text-sm">
          {"★".repeat(Number(r))}
          {"☆".repeat(5 - Number(r))}
        </span>
      );
    },
  }),
  col.accessor("latencyMs", {
    header: "Latency",
    cell: (info) => (
      <span className="text-xs text-muted-foreground tabular-nums">
        {info.getValue() ? `${Math.round(Number(info.getValue()) / 100) / 10}s` : "—"}
      </span>
    ),
  }),
] as ColumnDef<AdminMessage, string>[];

interface MessagesTableProps {
  minRating?: number;
}

export function MessagesTable({ minRating }: MessagesTableProps) {
  const [page, setPage] = React.useState(0);
  const [data, setData] = React.useState<AdminMessage[]>([]);
  const [loading, setLoading] = React.useState(true);
  const [error, setError] = React.useState<string | null>(null);
  const [hasMore, setHasMore] = React.useState(true);
  const [ratingFilter, setRatingFilter] = React.useState<string>(
    minRating != null ? String(minRating) : "all"
  );

  React.useEffect(() => {
    setLoading(true);
    setError(null);
    const params: { limit: number; skip: number; minRating?: number } = {
      limit: PAGE_SIZE,
      skip: page * PAGE_SIZE,
    };
    if (ratingFilter !== "all") params.minRating = Number(ratingFilter);

    fetchMessages(params)
      .then((rows) => {
        setData(rows);
        setHasMore(rows.length === PAGE_SIZE);
        setLoading(false);
      })
      .catch((err: Error) => {
        setError(err.message);
        setLoading(false);
      });
  }, [page, ratingFilter]);

  const table = useReactTable({
    data,
    columns: COLUMNS,
    getCoreRowModel: getCoreRowModel(),
    manualPagination: true,
    pageCount: -1,
  });

  return (
    <Card>
      <CardHeader className="pb-3 flex flex-row items-center justify-between gap-4 flex-wrap">
        <CardTitle className="text-sm font-medium text-muted-foreground uppercase tracking-widest">
          Recent conversations
        </CardTitle>
        <div className="flex items-center gap-2">
          <span className="text-xs text-muted-foreground">Min rating:</span>
          <Select value={ratingFilter} onValueChange={(v) => { setRatingFilter(v); setPage(0); }}>
            <SelectTrigger className="h-7 text-xs w-24">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All</SelectItem>
              <SelectItem value="1">1+</SelectItem>
              <SelectItem value="2">2+</SelectItem>
              <SelectItem value="3">3+</SelectItem>
              <SelectItem value="4">4+</SelectItem>
              <SelectItem value="5">5 only</SelectItem>
            </SelectContent>
          </Select>
        </div>
      </CardHeader>
      <CardContent className="p-0">
        {error ? (
          <div className="px-6 py-8 text-sm text-destructive">{error}</div>
        ) : loading ? (
          <div className="px-6 py-4 space-y-2">
            {Array.from({ length: 5 }).map((_, i) => (
              <Skeleton key={i} className="h-8 w-full" />
            ))}
          </div>
        ) : data.length === 0 ? (
          <div className="px-6 py-10 text-xs text-center text-muted-foreground">
            No conversations yet
          </div>
        ) : (
          <>
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  {table.getHeaderGroups().map((hg) => (
                    <TableRow key={hg.id} className="border-b border-border hover:bg-transparent">
                      {hg.headers.map((h) => (
                        <TableHead key={h.id} className="text-xs py-2">
                          {flexRender(h.column.columnDef.header, h.getContext())}
                        </TableHead>
                      ))}
                    </TableRow>
                  ))}
                </TableHeader>
                <TableBody>
                  {table.getRowModel().rows.map((row) => (
                    <TableRow key={row.id}>
                      {row.getVisibleCells().map((cell) => (
                        <TableCell key={cell.id} className="py-2.5">
                          {flexRender(cell.column.columnDef.cell, cell.getContext())}
                        </TableCell>
                      ))}
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
            <div className="flex items-center justify-between px-4 py-3 border-t border-border">
              <span className="text-xs text-muted-foreground">
                Page {page + 1}
              </span>
              <div className="flex gap-1">
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-7 w-7"
                  disabled={page === 0}
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                >
                  <ChevronLeft className="h-4 w-4" />
                </Button>
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-7 w-7"
                  disabled={!hasMore}
                  onClick={() => setPage((p) => p + 1)}
                >
                  <ChevronRight className="h-4 w-4" />
                </Button>
              </div>
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
