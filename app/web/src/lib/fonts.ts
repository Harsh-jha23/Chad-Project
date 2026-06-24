import { Inter, Geist_Mono } from "next/font/google";

export const inter = Inter({ variable: "--font-sans", subsets: ["latin"] });
export const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const fontVars = `${inter.variable} ${geistMono.variable}`;
