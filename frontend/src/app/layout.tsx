import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Neo3D | Photo reconstruction",
  description: "Build a 3D Gaussian scene from overlapping photos and explore it in your browser.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className="h-full antialiased"
    >
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
