"use client";

import { useState } from "react";
import { fetchBatch } from "@/lib/api";
import type { BatchResponse } from "@/lib/types";
import SectionCard from "@/components/SectionCard";
import LoadingSpinner from "@/components/LoadingSpinner";
import ErrorAlert from "@/components/ErrorAlert";
import BatchScatterChart from "@/components/BatchScatterChart";
import { Play, RefreshCw } from "lucide-react";
import { fmt } from "@/lib/utils";

export default function BatchClient() {
  const [n, setN]         = useState(100);
  const [seed, setSeed]   = useState(42);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData]   = useState<BatchResponse | null>(null);

  async function run() {
    setLoading(true);
    setError(null);
    try {
      const result = await fetchBatch(n, seed);
      setData(result);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      {/* Controls */}
      <div className="card space-y-5">
        <h2 className="section-title">Paramètres</h2>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="space-y-2">
            <label className="text-xs text-slate-400">
              Nombre de lignes : <span className="text-white font-mono font-semibold">{n}</span>
            </label>
            <input
              type="range" min={10} max={2000} step={10}
              value={n}
              onChange={(e) => setN(Number(e.target.value))}
              className="w-full accent-brand-500"
            />
            <div className="flex justify-between text-xs text-slate-600">
              <span>10</span><span>2 000</span>
            </div>
          </div>

          <div className="space-y-2">
            <label className="text-xs text-slate-400">
              Graine (seed) : <span className="text-white font-mono font-semibold">{seed}</span>
            </label>
            <input
              type="range" min={0} max={999} step={1}
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value))}
              className="w-full accent-brand-500"
            />
            <div className="flex justify-between text-xs text-slate-600">
              <span>0</span><span>999</span>
            </div>
          </div>
        </div>

        <div className="flex gap-3">
          <button onClick={run} disabled={loading} className="btn-primary">
            {loading ? <RefreshCw size={14} className="animate-spin" /> : <Play size={14} />}
            {loading ? "Prédiction en cours…" : "Lancer la prédiction"}
          </button>
          {data && (
            <button onClick={() => setData(null)} className="btn-secondary">
              Réinitialiser
            </button>
          )}
        </div>
      </div>

      {error && <ErrorAlert message={error} />}
      {loading && <LoadingSpinner label="Prédiction batch en cours…" />}

      {data && !loading && (
        <>
          {/* Metrics summary */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            {[
              { label: "NN — MAE",  value: data.nn.metrics?.mae,  color: "text-violet-400" },
              { label: "NN — RMSE", value: data.nn.metrics?.rmse, color: "text-blue-400"   },
              { label: "GLM — MAE", value: data.glm.metrics?.mae, color: "text-emerald-400"},
              { label: "GLM — RMSE",value: data.glm.metrics?.rmse,color: "text-amber-400"  },
            ].map(({ label, value, color }) => (
              <div key={label} className="card">
                <p className="stat-label">{label}</p>
                <p className={`stat-value mt-1 ${color}`}>{value != null ? `${fmt(value, 2)} €` : "—"}</p>
              </div>
            ))}
          </div>

          {/* Predictions table preview (first 50 rows) */}
          <SectionCard title={`Prédictions (${data.n_requested} lignes, seed=${data.seed})`}>
            {data.glm.y_true && (
              <div className="flex items-start gap-2 p-3 mb-4 rounded-lg bg-blue-500/10 border border-blue-500/20 text-blue-300 text-xs">
                <span className="shrink-0">ℹ️</span>
                <span>
                  La colonne <strong>Réel (€)</strong> correspond à la <em>prime pure GLM</em> (€/exposition).
                  ~82% des polices n'ont aucun sinistre → valeur cible = 0, ce qui est attendu.
                  La colonne NN prédit la prime brute directe (autre cible).
                </span>
              </div>
            )}
            <div className="overflow-x-auto max-h-72">
              <table className="w-full text-sm">
                <thead className="sticky top-0 bg-slate-900">
                  <tr>
                    <th className="table-header">#</th>
                    {data.glm.y_true && <th className="table-header">Réel (€)</th>}
                    <th className="table-header text-violet-400">NN (€)</th>
                    <th className="table-header text-emerald-400">GLM (€)</th>
                    {data.glm.y_true && (
                      <>
                        <th className="table-header text-slate-400">Err. NN</th>
                        <th className="table-header text-slate-400">Err. GLM</th>
                      </>
                    )}
                  </tr>
                </thead>
                <tbody>
                  {data.nn.predictions.slice(0, 50).map((nnP, i) => {
                    const glmP  = data.glm.predictions[i];
                    const yTrue = data.glm.y_true?.[i];
                    return (
                      <tr key={i} className="hover:bg-slate-800/30">
                        <td className="table-cell text-slate-500 font-mono text-xs">{i + 1}</td>
                        {yTrue != null && <td className="table-cell font-mono text-xs">{fmt(yTrue, 2)}</td>}
                        <td className="table-cell font-mono text-violet-300">{fmt(nnP, 2)}</td>
                        <td className="table-cell font-mono text-emerald-300">{fmt(glmP, 2)}</td>
                        {yTrue != null && (
                          <>
                            <td className={`table-cell font-mono text-xs ${Math.abs(nnP - yTrue) < Math.abs((glmP ?? 0) - yTrue) ? "text-emerald-400" : "text-rose-400"}`}>
                              {fmt(Math.abs(nnP - yTrue), 2)}
                            </td>
                            <td className={`table-cell font-mono text-xs ${Math.abs((glmP ?? 0) - yTrue) < Math.abs(nnP - yTrue) ? "text-emerald-400" : "text-rose-400"}`}>
                              {fmt(Math.abs((glmP ?? 0) - yTrue), 2)}
                            </td>
                          </>
                        )}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              {data.nn.predictions.length > 50 && (
                <p className="text-xs text-slate-600 p-3">… et {data.nn.predictions.length - 50} lignes supplémentaires</p>
              )}
            </div>
          </SectionCard>

          {/* Scatter chart */}
          {data.glm.y_true && (
            <SectionCard title="Prédit vs Réel">
              <BatchScatterChart
                nnPreds={data.nn.predictions}
                glmPreds={data.glm.predictions}
                yTrue={data.glm.y_true}
              />
            </SectionCard>
          )}
        </>
      )}
    </div>
  );
}
