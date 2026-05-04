"use client";

import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer,
} from "recharts";
import type { GLMGini } from "@/lib/types";

export default function GiniChart({ data }: { data: GLMGini }) {
  // API returns { gini_decroissant: number } — no lorenz curve
  const giniValue = (data.gini_decroissant ?? data.gini) as number | undefined;
  const curve     = data.lorenz_curve as Array<{ x: number; y: number }> | undefined;

  if (!curve || curve.length === 0) {
    // No curve data → show a visual gauge-style card
    const pct = giniValue != null ? giniValue * 100 : null;
    return (
      <div className="flex flex-col items-center justify-center py-8 gap-4">
        <div className="relative w-40 h-40">
          {/* SVG arc gauge */}
          <svg viewBox="0 0 100 60" className="w-full">
            {/* Background arc */}
            <path
              d="M 10 55 A 40 40 0 0 1 90 55"
              fill="none" stroke="#1e293b" strokeWidth="8" strokeLinecap="round"
            />
            {/* Value arc */}
            {pct != null && (
              <path
                d="M 10 55 A 40 40 0 0 1 90 55"
                fill="none"
                stroke="#10b981"
                strokeWidth="8"
                strokeLinecap="round"
                strokeDasharray={`${pct * 1.257} 999`}
              />
            )}
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-end pb-2">
            <p className="text-3xl font-bold text-emerald-400 leading-none">
              {pct != null ? pct.toFixed(2) : "—"}
            </p>
            <p className="text-xs text-slate-500 mt-1">Gini (%)</p>
          </div>
        </div>
        <div className="text-center">
          <p className="text-sm font-semibold text-white">
            Gini décroissant = {giniValue?.toFixed(4) ?? "—"}
          </p>
          <p className="text-xs text-slate-500 mt-1 max-w-xs">
            Mesure le pouvoir discriminant du modèle GLM.
            Plus le Gini est proche de 1, meilleure est la séparation des risques.
          </p>
        </div>

        {/* Interpretation bar */}
        {pct != null && (
          <div className="w-full max-w-xs space-y-2">
            <div className="flex justify-between text-xs text-slate-500">
              <span>0 (aléatoire)</span>
              <span>1 (parfait)</span>
            </div>
            <div className="h-2 bg-slate-800 rounded-full overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-emerald-600 to-emerald-400 rounded-full transition-all"
                style={{ width: `${pct}%` }}
              />
            </div>
            <p className="text-xs text-center text-slate-400">
              {pct < 20 ? "Faible discrimination" :
               pct < 40 ? "Discrimination modérée" :
               pct < 60 ? "Bonne discrimination" : "Très bonne discrimination"}
            </p>
          </div>
        )}
      </div>
    );
  }

  // Has Lorenz curve data
  const chartData = curve.map((p) => ({ ...p, diagonal: p.x }));
  return (
    <div className="space-y-3">
      <div className="text-center">
        <p className="text-3xl font-bold text-emerald-400">{giniValue?.toFixed(4) ?? "—"}</p>
        <p className="text-xs text-slate-500">Coefficient de Gini décroissant</p>
      </div>
      <ResponsiveContainer width="100%" height={260}>
        <AreaChart data={chartData} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
          <XAxis dataKey="x" tick={{ fill: "#64748b", fontSize: 11 }} />
          <YAxis tick={{ fill: "#64748b", fontSize: 11 }} />
          <Tooltip
            contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8 }}
            labelStyle={{ color: "#94a3b8", fontSize: 11 }}
          />
          <Area type="monotone" dataKey="y" stroke="#10b981" fill="#10b981" fillOpacity={0.15} strokeWidth={2} name="Lorenz" />
          <Area type="monotone" dataKey="diagonal" stroke="#475569" fill="none" strokeDasharray="4 2" strokeWidth={1} name="Égalité" />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
