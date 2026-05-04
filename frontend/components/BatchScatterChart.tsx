"use client";

import {
  ScatterChart, Scatter, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer, ReferenceLine,
} from "recharts";

interface Props {
  nnPreds:  number[];
  glmPreds: number[];
  yTrue:    number[];
}

export default function BatchScatterChart({ nnPreds, glmPreds, yTrue }: Props) {
  // Limit to 200 points to keep chart readable
  const max = Math.min(200, yTrue.length);
  const nnData  = yTrue.slice(0, max).map((y, i) => ({ x: y, y: nnPreds[i] }));
  const glmData = yTrue.slice(0, max).map((y, i) => ({ x: y, y: glmPreds[i] }));

  const allX = [...nnData, ...glmData].map((p) => p.x);
  const domainMax = Math.ceil(Math.max(...allX) * 1.05);

  return (
    <div>
      <ResponsiveContainer width="100%" height={320}>
        <ScatterChart margin={{ top: 4, right: 8, bottom: 16, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
          <XAxis
            type="number" dataKey="x" name="Réel (€)"
            tick={{ fill: "#64748b", fontSize: 11 }}
            label={{ value: "Réel (€)", position: "insideBottom", offset: -8, fill: "#64748b", fontSize: 11 }}
            domain={[0, domainMax]}
          />
          <YAxis
            type="number" dataKey="y" name="Prédit (€)"
            tick={{ fill: "#64748b", fontSize: 11 }}
          />
          <Tooltip
            cursor={{ strokeDasharray: "3 3" }}
            contentStyle={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8 }}
            formatter={(v: number) => [`${v.toFixed(2)} €`]}
          />
          <Legend wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
          <ReferenceLine
            segment={[{ x: 0, y: 0 }, { x: domainMax, y: domainMax }]}
            stroke="#475569" strokeDasharray="4 2" label=""
          />
          <Scatter name="Neural Network" data={nnData}  fill="#818cf8" fillOpacity={0.6} r={3} />
          <Scatter name="GLM Tweedie"   data={glmData} fill="#34d399" fillOpacity={0.6} r={3} />
        </ScatterChart>
      </ResponsiveContainer>
      <p className="text-xs text-slate-600 mt-2 text-center">
        Ligne pointillée = prédiction parfaite · Max {max} points affichés
      </p>
    </div>
  );
}
