import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "LENS · GPU infrastructure",
  description:
    "Investigate GPU activity, peer imbalance and network signals with measured evidence.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
