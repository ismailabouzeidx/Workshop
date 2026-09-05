import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { headers } from "next/headers";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

const title = "Workshop — Agentic mjlab Studio";
const description =
  "An LLM-controlled workspace for configuring mjlab tasks, preparing RSL-RL training, and evaluating Unitree G1 policies.";

export async function generateMetadata(): Promise<Metadata> {
  const requestHeaders = await headers();
  const forwardedHost = requestHeaders.get("x-forwarded-host");
  const requestHost = forwardedHost?.split(",")[0].trim()
    ?? requestHeaders.get("host")
    ?? "localhost:3000";
  const forwardedProtocol = requestHeaders.get("x-forwarded-proto");
  const protocol = forwardedProtocol?.split(",")[0].trim()
    ?? (requestHost.startsWith("localhost") || requestHost.startsWith("127.0.0.1")
      ? "http"
      : "https");
  const previewImage = `${protocol}://${requestHost}/og.png`;

  return {
    title,
    description,
    icons: {
      icon: "/workshop-icon.png",
      shortcut: "/workshop-icon.png",
    },
    openGraph: {
      title,
      description,
      type: "website",
      images: [{
        url: previewImage,
        width: 1536,
        height: 1024,
        alt: "Workshop connects agentic task design to mjlab robot training.",
      }],
    },
    twitter: {
      card: "summary_large_image",
      title,
      description,
      images: [previewImage],
    },
  };
}

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body
        className={`${geistSans.variable} ${geistMono.variable} antialiased`}
      >
        {children}
      </body>
    </html>
  );
}
