"use client";

import {
  ComposedChart, Bar, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer,
} from "recharts";
import type { GLMCalibrationPoint } from "@/lib/types";

// API returns: { decile, y_true, y_pred }  (CSV columns)
export default function CalibrationChart({ data }: { data: GLMCalibrationPoint[] }) {
  if (!data || data.length === 0) return <p className="text-sm text-slate-500">Aucune donnée</p>;

  // Normalize field names: y_true/y_pred OR observed/predicted
  const normalized = data.map((d) => ({
    decile:    d.decile,
    observed:  (d.y_true  ?? d.observed)  as number | undefined,
    predicted: (d.y_pred  ?? d.predicted) as number | undefined,
  }));

  return (
    <ResponsiveContainer width="100%" height={300}>
      <ComposedChart data={normalized} margin={{ top: 4, right: 8, bottom: 16, left: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis
          dataKey="decile"
          tick={{ fill: "#64748b", fontSize: 11 }}
          label={{ value: "Décile", position: "insideBottom", offset: -8, fill: "#64748b", fontSize: 11 }}
        />
        <YAxis tick={{ fill: "#64748b", fontSize: 11 }} />
        <Tooltip
          contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8 }}
          labelStyle={{ color: "#94a3b8", fontSize: 11 }}
          formatter={(v: number) => [`${v.toFixed(2)} €`]}
        />
        <Legend wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
        <Bar dataKey="observed"  fill="#3b82f6" fillOpacity={0.7} name="Observé (€)"  />
        <Bar dataKey="predicted" fill="#10b981" fillOpacity={0.7} name="Prédit (€)"   />
        <Line
          type="monotone" dataKey="observed" stroke="#93c5fd" strokeWidth={2}
          dot={{ r: 3, fill: "#93c5fd" }} name="Observé (courbe)"
        />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
