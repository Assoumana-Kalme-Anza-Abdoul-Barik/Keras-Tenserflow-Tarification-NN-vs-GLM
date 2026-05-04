"use client";

import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  Legend, ResponsiveContainer,
} from "recharts";
import type { NNHistory, NNHistoryPoint } from "@/lib/types";

interface Props { history: NNHistory }

function normalize(raw: NNHistory): NNHistoryPoint[] {
  if (Array.isArray(raw)) return raw;
  // dict format: { loss: [...], val_loss: [...], ... }
  const keys = Object.keys(raw) as Array<keyof typeof raw>;
  if (keys.length === 0) return [];
  const n = (raw[keys[0]] as number[]).length;
  return Array.from({ length: n }, (_, i) => {
    const point = { epoch: i + 1 } as NNHistoryPoint;
    for (const k of keys) point[k] = (raw[k] as number[])[i];
    return point;
  });
}

const COLORS = {
  loss:    "#818cf8",
  val_loss:"#6366f1",
  mae:     "#34d399",
  val_mae: "#10b981",
};

export default function TrainingHistoryChart({ history }: Props) {
  const data = normalize(history);
  if (data.length === 0) return <p className="text-sm text-slate-500">Aucune donnée</p>;

  const keys = Object.keys(data[0]).filter((k) => k !== "epoch");

  return (
    <ResponsiveContainer width="100%" height={320}>
      <LineChart data={data} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis
          dataKey="epoch"
          tick={{ fill: "#64748b", fontSize: 11 }}
          label={{ value: "Époque", position: "insideBottom", offset: -2, fill: "#64748b", fontSize: 11 }}
        />
        <YAxis tick={{ fill: "#64748b", fontSize: 11 }} />
        <Tooltip
          contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8 }}
          labelStyle={{ color: "#94a3b8", fontSize: 11 }}
          itemStyle={{ fontSize: 12 }}
        />
        <Legend wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
        {keys.map((k) => (
          <Line
            key={k}
            type="monotone"
            dataKey={k}
            stroke={COLORS[k as keyof typeof COLORS] ?? "#94a3b8"}
            dot={false}
            strokeWidth={2}
            strokeDasharray={k.startsWith("val_") ? "4 2" : undefined}
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}
