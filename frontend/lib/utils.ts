import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function fmt(value: number | undefined | null, decimals = 4): string {
  if (value == null || isNaN(value)) return "—";
  return value.toFixed(decimals);
}

export function fmtEuro(value: number | undefined | null): string {
  if (value == null || isNaN(value)) return "—";
  return new Intl.NumberFormat("fr-FR", { style: "currency", currency: "EUR", maximumFractionDigits: 2 }).format(value);
}

export function fmtPct(value: number | undefined | null): string {
  if (value == null || isNaN(value)) return "—";
  return `${(value * 100).toFixed(2)} %`;
}

export function badgeColor(pValue: number | undefined): string {
  if (pValue == null) return "bg-gray-100 text-gray-600";
  if (pValue < 0.001) return "bg-emerald-100 text-emerald-700";
  if (pValue < 0.01)  return "bg-blue-100 text-blue-700";
  if (pValue < 0.05)  return "bg-yellow-100 text-yellow-700";
  return "bg-red-100 text-red-600";
}
