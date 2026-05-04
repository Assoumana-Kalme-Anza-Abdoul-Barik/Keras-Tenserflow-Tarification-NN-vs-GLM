"use client";

import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis,
  PolarRadiusAxis, Tooltip, Legend, ResponsiveContainer,
} from "recharts";

interface Props {
  nn:  Record<string, number>;
  glm: Record<string, number>;
}

export default function ComparisonRadarChart({ nn, glm }: Props) {
  // Normalise to [0,1] range per metric for radar
  const keys = Object.keys(nn).filter((k) => glm[k] != null && !isNaN(nn[k]) && !isNaN(glm[k]));
  if (keys.length === 0) return <p className="text-sm text-slate-500">Aucune métrique commune</p>;

  const higherBetter = new Set(["r2", "gini", "r_squared"]);

  const data = keys.map((k) => {
    const a = nn[k];
    const b = glm[k];
    const max = Math.max(Math.abs(a), Math.abs(b), 1e-9);
    // For higher-better: keep ratio; for lower-better: invert
    const hb = higherBetter.has(k.toLowerCase());
    const norm = (v: number) => hb ? (v / max) : (1 - Math.min(v / max, 1));
    return { metric: k.toUpperCase(), nn: parseFloat(norm(a).toFixed(3)), glm: parseFloat(norm(b).toFixed(3)) };
  });

  return (
    <ResponsiveContainer width="100%" height={320}>
      <RadarChart data={data}>
        <PolarGrid stroke="#1e293b" />
        <PolarAngleAxis dataKey="metric" tick={{ fill: "#64748b", fontSize: 11 }} />
        <PolarRadiusAxis domain={[0, 1]} tick={false} axisLine={false} />
        <Tooltip
          contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8 }}
          labelStyle={{ color: "#94a3b8", fontSize: 11 }}
        />
        <Legend wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
        <Radar name="Neural Network" dataKey="nn"  stroke="#818cf8" fill="#818cf8" fillOpacity={0.2} />
        <Radar name="GLM Tweedie"   dataKey="glm" stroke="#34d399" fill="#34d399" fillOpacity={0.2} />
      </RadarChart>
    </ResponsiveContainer>
  );
}
