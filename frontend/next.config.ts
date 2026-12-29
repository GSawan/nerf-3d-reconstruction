import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  distDir: process.env.NEO3D_BUILD_DIR || 'build-studio',
  experimental: { cpus: 2 },
  devIndicators: false,
};

export default nextConfig;
