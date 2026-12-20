"use client";

// Key gate — shown when no admin key is in sessionStorage.
// Reuses Card + Input + Button; no key is ever written to source.

import * as React from "react";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { KeyRound, Loader2 } from "lucide-react";
import { fetchStats } from "./api";

interface KeyGateProps {
  onAuthenticated: () => void;
}

export function KeyGate({ onAuthenticated }: KeyGateProps) {
  const [key, setKey] = React.useState("");
  const [error, setError] = React.useState<string | null>(null);
  const [loading, setLoading] = React.useState(false);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!key.trim()) return;
    setLoading(true);
    setError(null);
    // Temporarily store key so fetchStats picks it up
    sessionStorage.setItem("admin_key", key.trim());
    try {
      await fetchStats(); // Will throw "unauthorized" if wrong
      onAuthenticated();
    } catch (err) {
      sessionStorage.removeItem("admin_key");
      setError(err instanceof Error && err.message === "unauthorized"
        ? "Invalid admin key"
        : "Connection error — is the server running?");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen flex items-center justify-center bg-background px-4">
      <Card className="w-full max-w-sm">
        <CardHeader className="space-y-1">
          <div className="flex items-center gap-2">
            <KeyRound className="h-5 w-5 text-muted-foreground" />
            <CardTitle className="text-lg">Admin access</CardTitle>
          </div>
          <CardDescription className="text-sm">
            Enter the admin key to view the chad dashboard.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form onSubmit={handleSubmit} className="space-y-4">
            <div className="space-y-1.5">
              <Label htmlFor="admin-key" className="text-xs text-muted-foreground uppercase tracking-wider">
                Admin key
              </Label>
              <Input
                id="admin-key"
                type="password"
                autoComplete="off"
                placeholder="chad_adm_..."
                value={key}
                onChange={(e) => setKey(e.target.value)}
                className="font-mono text-sm"
              />
            </div>
            {error && (
              <p className="text-sm text-destructive">{error}</p>
            )}
            <Button type="submit" className="w-full" disabled={loading || !key.trim()}>
              {loading ? <Loader2 className="h-4 w-4 animate-spin mr-2" /> : null}
              {loading ? "Verifying…" : "Access dashboard"}
            </Button>
          </form>
        </CardContent>
      </Card>
    </div>
  );
}
