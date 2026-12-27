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
    "Clinical decision-support system for Diabetic Retinopathy grading using a 5-Cohort Dual Ensemble (EfficientNetV2-S & DenseNet-121), Monte Carlo Dropout uncertainty, and ROI-masked LayerCAM explainability.",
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
