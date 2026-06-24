"use client";

// Geo panel — reuses dotted-map (already installed) to render visitor countries.
// Dots are coloured by relative visitor count; hover shows country + count via Tooltip.

import * as React from "react";
import DottedMap from "dotted-map";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import type { AdminStats } from "./types";

// A lightweight country-name → ISO-3166 alpha-2 lookup for common entries.
// dotted-map accepts lat/lon so we use a lookup for the centroid of each country.
const COUNTRY_COORDS: Record<string, [number, number]> = {
  "United States": [37.09, -95.71],
  "US": [37.09, -95.71],
  "India": [20.59, 78.96],
  "IN": [20.59, 78.96],
  "United Kingdom": [55.38, -3.44],
  "GB": [55.38, -3.44],
  "Germany": [51.17, 10.45],
  "DE": [51.17, 10.45],
  "Canada": [56.13, -106.35],
  "CA": [56.13, -106.35],
  "Australia": [-25.27, 133.78],
  "AU": [-25.27, 133.78],
  "France": [46.23, 2.21],
  "FR": [46.23, 2.21],
  "Brazil": [-14.24, -51.93],
  "BR": [-14.24, -51.93],
  "Singapore": [1.35, 103.82],
  "SG": [1.35, 103.82],
  "Netherlands": [52.13, 5.29],
  "NL": [52.13, 5.29],
  "Japan": [36.2, 138.25],
  "JP": [36.2, 138.25],
  "Pakistan": [30.38, 69.35],
  "PK": [30.38, 69.35],
};

interface GeoMapProps {
  stats: AdminStats | null;
  loading: boolean;
}

export function GeoMap({ stats, loading }: GeoMapProps) {
  const svgRef = React.useRef<string>("");

  const geoData = stats?.geo ?? [];
  const maxCount = Math.max(...geoData.map((g) => g.count), 1);

  // Build SVG once data is available
  const svg = React.useMemo(() => {
    if (!geoData.length) return null;

    const map = new DottedMap({ height: 60, grid: "diagonal" });

    geoData.forEach(({ country, count }) => {
      const coords = COUNTRY_COORDS[country];
      if (!coords) return;
      const [lat, lng] = coords;
      const intensity = count / maxCount;
      // Scale radius 0.4–1.0 by relative count
      const radius = 0.4 + intensity * 0.6;
      map.addPin({
        lat,
        lng,
        svgOptions: {
          color: `oklch(0.65 0.15 ${200 + intensity * 60})`,
          radius,
        },
      });
    });

    return map.getSVG({
      radius: 0.22,
      color: "var(--muted-foreground)",
      shape: "circle",
      backgroundColor: "transparent",
    });
  }, [geoData, maxCount]);

  if (loading || !stats) {
    return (
      <Card>
        <CardHeader className="pb-2">
          <Skeleton className="h-4 w-36" />
        </CardHeader>
        <CardContent>
          <Skeleton className="h-56 w-full" />
        </CardContent>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader className="pb-2 flex flex-row items-center justify-between">
        <CardTitle className="text-sm font-medium text-muted-foreground uppercase tracking-widest">
          Visitor geography
        </CardTitle>
        <div className="flex flex-wrap gap-2">
          {geoData.slice(0, 5).map((g) => (
            <span
              key={g.country}
              className="text-xs text-muted-foreground tabular-nums"
            >
              {g.country}: <span className="text-foreground font-medium">{g.count}</span>
            </span>
          ))}
        </div>
      </CardHeader>
      <CardContent>
        {!svg ? (
          <div className="h-40 flex items-center justify-center text-xs text-muted-foreground">
            {geoData.length === 0
              ? "No geo data yet"
              : "Countries not in lookup table"}
          </div>
        ) : (
          <div
            className="w-full overflow-hidden opacity-90"
            // eslint-disable-next-line react/no-danger
            dangerouslySetInnerHTML={{ __html: svg }}
          />
        )}
      </CardContent>
    </Card>
  );
}
