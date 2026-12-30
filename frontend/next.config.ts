import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  distDir: process.env.NEO3D_BUILD_DIR || 'build-studio',
  experimental: { cpus: 2, proxyClientMaxBodySize: '132mb' },
  async rewrites() {
    const dest = process.env.NEO3D_PROXY_API;
    return dest ? ['/api/:path*','/health','/gallery/:path*'].map(source=>({source,destination:dest+source})) : [];
  },
  devIndicators: false,
};

export default nextConfig;
