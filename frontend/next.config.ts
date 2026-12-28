import type { NextConfig } from "next";

/**
 * Retrieves and normalizes the backend API URL from environment variables.
 * 
 * Falls back to http://localhost:8000 if no environment variable is set.
 * Trims whitespace and removes any trailing slashes from the resulting URL.
 * 
 * @returns The normalized base URL of the backend service.
 */
const getBackendUrl = (): string => {
  const url = process.env.BACKEND_URL || process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
  return url.trim().replace(/\/+$/, "");
};

/**
 * Next.js configuration object defining build output, compiler flags, and API rewrites.
 */
const nextConfig: NextConfig = {
  output: "standalone",
  reactCompiler: true,
  async rewrites() {
    const backendUrl = getBackendUrl();
    return [
      {
        source: "/api/:path*",
        destination: `${backendUrl}/api/:path*`,
      },
    ];
  },
};

export default nextConfig;
