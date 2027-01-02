import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
  display: "swap",
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "Archon — Enterprise API Copilot & Agent IDE",
  description: "Archon enterprise multi-service RAG retrieval engine and AI pair programmer workspace.",
  icons: {
    icon: "/aionlabs.svg",
    shortcut: "/aionlabs.svg",
    apple: "/aionlabs.svg",
  },
};

/**
 * Root layout component for the Archon application.
 *
 * Configures global HTML structure, custom font CSS variables, and layout styles.
 *
 * @param props - Component properties for the layout route.
 * @param props.children - Child nodes to render inside the document body.
 * @returns The root HTML structure wrapping the application layout.
 */
export default function RootLayout({ children }: LayoutProps<"/">) {
  const safeChildren = children ?? null;
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col">{safeChildren}</body>
    </html>
  );
}
