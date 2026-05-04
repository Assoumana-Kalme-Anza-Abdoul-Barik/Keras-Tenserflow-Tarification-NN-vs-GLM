"use client";

import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer,
} from "recharts";

interface Props {
  comparableMetrics: { metric: string; nn: number; glm: number; label?: string }[];
}

export default function ComparisonBarChart({ comparableMetrics }: Props) {
  if (comparableMetrics.length === 0)
    return <p className="text-sm text-slate-500">Aucune métrique comparable disponible</p>;

  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart
        data={comparableMetrics}
        margin={{ top: 8, right: 16, bottom: 4, left: 0 }}
      >
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis dataKey="metric" tick={{ fill: "#94a3b8", fontSize: 12 }} />
        <YAxis tick={{ fill: "#64748b", fontSize: 11 }} domain={[0, "auto"]} />
        <Tooltip
          contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8 }}
          labelStyle={{ color: "#94a3b8", fontSize: 11 }}
          formatter={(v: number, name: string) => [v.toFixed(4), name]}
        />
        <Legend wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
        <Bar dataKey="nn"  name="Neural Network" fill="#818cf8" radius={[4, 4, 0, 0]} />
        <Bar dataKey="glm" name="GLM Tweedie"    fill="#34d399" radius={[4, 4, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}
