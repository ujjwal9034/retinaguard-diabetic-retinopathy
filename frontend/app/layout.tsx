import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "RetinaGuard AI — Diabetic Retinopathy Screening & Triage",
  description:
    "Clinical decision-support system for Diabetic Retinopathy grading using a V6 5-Cohort Heterogeneous Ensemble (EfficientNetV2-S, ConvNeXt-Tiny & DenseNet-121), deterministic 4-view TTA + seeded Monte Carlo doubt estimation, and ROI-masked LayerCAM explainability.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased clinical-light`}
    >
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
