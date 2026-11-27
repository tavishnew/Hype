import type { Metadata } from "next";
import { Newsreader, Hanken_Grotesk } from "next/font/google";
import "./globals.css";

const newsreader = Newsreader({
  subsets: ["latin"],
  weight: ["300", "400", "500"],
  variable: "--font-display",
  display: "swap",
});

const hanken = Hanken_Grotesk({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-sans",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Beyond Generation — Verification-Driven Hyperspectral Anomaly Detection",
  description:
    "Reproducible minor project proof-of-concept using Low-Rank + Sparse ADMM and an Energy-Based Transformer across ABU, San Diego, HYDICE Urban, and Salinas.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${newsreader.variable} ${hanken.variable}`}>
      <body className="min-h-screen antialiased selection:bg-[var(--accent)] selection:text-[var(--accent-ink)]">
        {children}
      </body>
    </html>
  );
}

