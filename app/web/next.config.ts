import type { NextConfig } from "next";
import path from "path";

const nextConfig: NextConfig = {
  // Pin the workspace root to this directory so Next.js doesn't pick up
  // the monorepo-level lockfile by mistake.
  outputFileTracingRoot: path.join(__dirname),

  // COOP/COEP headers for multi-thread WASM (SharedArrayBuffer)
  async headers() {
    return [
      {
        source: "/(.*)",
        headers: [
          { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
          { key: "Cross-Origin-Embedder-Policy", value: "credentialless" },
        ],
      },
      {
        // Model weights are content-addressed and never change — cache hard so
        // the ~125 MB download happens once per visitor.
        source: "/models/(.*)",
        headers: [
          { key: "Cache-Control", value: "public, max-age=31536000, immutable" },
        ],
      },
    ];
  },

  // Prevent bundling node-only onnxruntime packages on the server side.
  // The inference runs in a Web Worker (client only), so these must not
  // be bundled by Next.js at all.
  serverExternalPackages: ["onnxruntime-node"],

  webpack(config, { isServer }) {
    if (!isServer) {
      // Prevent client bundle from trying to resolve node-only onnxruntime.
      // @huggingface/transformers dynamically imports onnxruntime-node on
      // the server side — we exclude it from the browser bundle entirely.
      config.resolve.alias = {
        ...config.resolve.alias,
        "onnxruntime-node": false,
        sharp: false,
      };
    }
    return config;
  },
};

export default nextConfig;
