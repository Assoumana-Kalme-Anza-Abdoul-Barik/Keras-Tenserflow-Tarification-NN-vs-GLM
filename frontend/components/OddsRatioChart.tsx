"use client";

import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Cell, ReferenceLine,
} from "recharts";
import type { OddsRatioItem } from "@/lib/types";

export default function OddsRatioChart({ data }: { data: OddsRatioItem[] }) {
  const top = data
    .filter((d) => d.exp_coefficient != null && isFinite(d.exp_coefficient))
    .sort((a, b) => Math.abs(b.exp_coefficient - 1) - Math.abs(a.exp_coefficient - 1))
    .slice(0, 20)
    .map((d) => ({
      feature: String(d.feature ?? d.variable ?? "—"),
      value:   d.exp_coefficient,
    }));

  if (top.length === 0) return <p className="text-sm text-slate-500">Aucune donnée</p>;

  return (
    <ResponsiveContainer width="100%" height={Math.max(300, top.length * 28)}>
      <BarChart
        data={top}
        layout="vertical"
        margin={{ top: 4, right: 32, bottom: 4, left: 120 }}
      >
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
        <XAxis
          type="number"
          tick={{ fill: "#64748b", fontSize: 11 }}
          label={{ value: "exp(coeff) — multiplicateur prime", position: "insideBottom", offset: -2, fill: "#64748b", fontSize: 11 }}
        />
        <YAxis type="category" dataKey="feature" tick={{ fill: "#cbd5e1", fontSize: 11 }} width={115} />
        <Tooltip
          contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8 }}
          formatter={(v: number) => [`×${v.toFixed(4)}`, "Multiplicateur"]}
          labelStyle={{ color: "#94a3b8", fontSize: 11 }}
        />
        <ReferenceLine x={1} stroke="#475569" strokeDasharray="4 2" />
        <Bar dataKey="value" radius={[0, 4, 4, 0]}>
          {top.map(({ value }, i) => (
            <Cell
              key={i}
              fill={value > 1 ? "#f87171" : "#34d399"}
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
