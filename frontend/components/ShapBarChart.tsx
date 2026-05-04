"use client";

import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Cell,
} from "recharts";

interface Props {
  meanAbsShap: Record<string, number>;
}

export default function ShapBarChart({ meanAbsShap }: Props) {
  const entries = Object.entries(meanAbsShap)
    .sort(([, a], [, b]) => b - a)
    .slice(0, 20);

  if (entries.length === 0) return <p className="text-sm text-slate-500">Aucune donnée SHAP</p>;

  const max = entries[0][1];
  const data = entries.map(([feature, value]) => ({ feature, value }));

  return (
    <ResponsiveContainer width="100%" height={Math.max(300, entries.length * 28)}>
      <BarChart
        data={data}
        layout="vertical"
        margin={{ top: 4, right: 16, bottom: 4, left: 120 }}
      >
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
        <XAxis
          type="number"
          tick={{ fill: "#64748b", fontSize: 11 }}
          label={{ value: "|SHAP| moyen", position: "insideBottom", offset: -2, fill: "#64748b", fontSize: 11 }}
        />
        <YAxis
          type="category"
          dataKey="feature"
          tick={{ fill: "#cbd5e1", fontSize: 11 }}
          width={115}
        />
        <Tooltip
          contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8 }}
          formatter={(v: number) => [v.toFixed(4), "|SHAP| moyen"]}
          labelStyle={{ color: "#94a3b8", fontSize: 11 }}
        />
        <Bar dataKey="value" radius={[0, 4, 4, 0]}>
          {data.map(({ value }, i) => (
            <Cell
              key={i}
              fill={`hsl(${200 + (value / max) * 60}, 70%, ${40 + (value / max) * 20}%)`}
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
