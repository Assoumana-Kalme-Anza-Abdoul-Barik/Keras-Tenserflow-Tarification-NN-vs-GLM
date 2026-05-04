"use client";

import { useState } from "react";
import { fetchSHAP } from "@/lib/api";
import SectionCard from "@/components/SectionCard";
import LoadingSpinner from "@/components/LoadingSpinner";
import ErrorAlert from "@/components/ErrorAlert";
import ShapBarChart from "@/components/ShapBarChart";
import { Play, RefreshCw, AlertTriangle } from "lucide-react";

interface ShapRaw {
  shap_values:   number[][];
  feature_names: string[];
  base_value:    number;
  predictions?:  number[];
  y_true?:       number[];
}

function computeMeanAbsShap(sv: number[][], names: string[]): Record<string, number> {
  const n = sv.length;
  if (n === 0 || names.length === 0) return {};
  const result: Record<string, number> = {};
  for (let j = 0; j < names.length; j++) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += Math.abs(sv[i][j] ?? 0);
    result[names[j]] = sum / n;
  }
  return result;
}

export default function ShapSection() {
  const [n, setN]               = useState(20);
  const [seed, setSeed]         = useState(42);
  const [nsamples, setNsamples] = useState(100);
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState<string | null>(null);
  const [data, setData]         = useState<ShapRaw | null>(null);

  async function run() {
    setLoading(true);
    setError(null);
    try {
      const result = await fetchSHAP(n, seed, nsamples) as unknown as ShapRaw;
      setData(result);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  const meanAbsShap = data?.shap_values && data?.feature_names
    ? computeMeanAbsShap(data.shap_values, data.feature_names)
    : null;

  return (
    <SectionCard title="NN — Valeurs SHAP (interprétabilité locale → globale)">
      {/* Controls */}
      <div className="space-y-4 mb-6">
        <div className="flex items-start gap-2 p-3 rounded-lg bg-amber-500/10 border border-amber-500/20">
          <AlertTriangle size={14} className="text-amber-400 mt-0.5 shrink-0" />
          <p className="text-xs text-amber-300">
            Le calcul SHAP peut prendre <strong>10–60 secondes</strong> selon les paramètres.
            Augmenter <em>nsamples</em> améliore la précision mais rallonge le temps de calcul.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div className="space-y-2">
            <label className="text-xs text-slate-400">
              Lignes : <span className="text-white font-mono font-semibold">{n}</span>
            </label>
            <input
              type="range" min={5} max={100} step={5}
              value={n} onChange={(e) => setN(Number(e.target.value))}
              className="w-full accent-brand-500"
            />
          </div>
          <div className="space-y-2">
            <label className="text-xs text-slate-400">
              Seed : <span className="text-white font-mono font-semibold">{seed}</span>
            </label>
            <input
              type="range" min={0} max={999} step={1}
              value={seed} onChange={(e) => setSeed(Number(e.target.value))}
              className="w-full accent-brand-500"
            />
          </div>
          <div className="space-y-2">
            <label className="text-xs text-slate-400">
              nsamples : <span className="text-white font-mono font-semibold">{nsamples}</span>
            </label>
            <input
              type="range" min={10} max={300} step={10}
              value={nsamples} onChange={(e) => setNsamples(Number(e.target.value))}
              className="w-full accent-brand-500"
            />
          </div>
        </div>

        <div className="flex gap-3">
          <button onClick={run} disabled={loading} className="btn-primary">
            {loading ? <RefreshCw size={14} className="animate-spin" /> : <Play size={14} />}
            {loading ? "Calcul SHAP en cours…" : "Calculer SHAP"}
          </button>
          {data && (
            <button onClick={() => setData(null)} className="btn-secondary">Réinitialiser</button>
          )}
        </div>
      </div>

      {error && <ErrorAlert message={error} />}
      {loading && <LoadingSpinner label="Calcul SHAP en cours (peut prendre jusqu'à 60s)…" />}

      {data && !loading && meanAbsShap && (
        <div className="space-y-4">
          <div className="flex items-center gap-4 text-xs text-slate-500">
            <span>Importance globale = moyenne des |SHAP| sur {n} lignes</span>
            {data.base_value != null && (
              <span className="font-mono">Base value : {data.base_value.toFixed(2)} €</span>
            )}
          </div>
          <ShapBarChart meanAbsShap={meanAbsShap} />

          {/* Predictions vs y_true mini-table */}
          {data.predictions && data.y_true && (
            <details className="mt-4">
              <summary className="text-xs text-slate-500 cursor-pointer hover:text-slate-300">
                Voir prédictions individuelles ({data.predictions.length} lignes)
              </summary>
              <div className="mt-3 overflow-x-auto max-h-48">
                <table className="w-full text-xs">
                  <thead>
                    <tr>
                      <th className="table-header">#</th>
                      <th className="table-header">Réel (€)</th>
                      <th className="table-header text-violet-400">NN prédit (€)</th>
                      <th className="table-header">Erreur absolue</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.predictions.map((p, i) => (
                      <tr key={i}>
                        <td className="table-cell text-slate-600">{i + 1}</td>
                        <td className="table-cell font-mono">{data.y_true![i]?.toFixed(2) ?? "—"}</td>
                        <td className="table-cell font-mono text-violet-300">{p.toFixed(2)}</td>
                        <td className="table-cell font-mono text-slate-400">
                          {data.y_true![i] != null ? Math.abs(p - data.y_true![i]).toFixed(2) : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          )}
        </div>
      )}
    </SectionCard>
  );
}
