import { fetchHealth, fetchNNMetrics, fetchGLMMetrics, fetchComparison } from "@/lib/api";
import StatCard from "@/components/StatCard";
import SectionCard from "@/components/SectionCard";
import ErrorAlert from "@/components/ErrorAlert";
import { BrainCircuit, TrendingUp, Activity, CheckCircle2, XCircle, BarChart3 } from "lucide-react";
import { fmt } from "@/lib/utils";
import Link from "next/link";

export const dynamic = "force-dynamic";

// Only show scalar values; skip nested objects and arrays
function scalarEntries(obj: Record<string, unknown>): Array<[string, string]> {
  return Object.entries(obj)
    .filter(([, v]) => v !== null && typeof v !== "object" && !Array.isArray(v))
    .map(([k, v]) => [k, String(v)]);
}

// Extract test_metrics from a comparison model block if present, else return scalar fields
function modelSummary(entry: Record<string, unknown>): Array<[string, string]> {
  const testMetrics = entry.test_metrics as Record<string, unknown> | undefined;
  if (testMetrics) return scalarEntries(testMetrics);
  return scalarEntries(entry);
}

export default async function DashboardPage() {
  const [health, nnMetrics, glmMetrics, comparison] = await Promise.allSettled([
    fetchHealth(),
    fetchNNMetrics(),
    fetchGLMMetrics(),
    fetchComparison(),
  ]);

  const healthData = health.status    === "fulfilled" ? health.value    : null;
  const nnData     = nnMetrics.status === "fulfilled" ? nnMetrics.value : null;
  const glmData    = glmMetrics.status === "fulfilled" ? glmMetrics.value : null;
  const compData   = comparison.status === "fulfilled" ? comparison.value : null;

  const apiOnline    = healthData?.status === "ok";
  const modelsLoaded = healthData?.models_loaded ?? false;

  // GLM gini key varies: "gini" or "gini_decroissant"
  const glmGini = glmData
    ? ((glmData.gini ?? (glmData as Record<string, unknown>).gini_decroissant) as number | undefined)
    : undefined;

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex items-start justify-between">
        <div>
          <h1 className="text-2xl font-bold text-white">Dashboard</h1>
          <p className="text-sm text-slate-400 mt-1">Tarification automobile — DMA 2026</p>
        </div>
        <div className="flex items-center gap-2">
          {apiOnline ? (
            <span className="badge bg-emerald-500/15 text-emerald-400">
              <CheckCircle2 size={10} /> API en ligne
            </span>
          ) : (
            <span className="badge bg-rose-500/15 text-rose-400">
              <XCircle size={10} /> API hors ligne
            </span>
          )}
          {modelsLoaded && (
            <span className="badge bg-blue-500/15 text-blue-400">
              <CheckCircle2 size={10} /> Modèles chargés
            </span>
          )}
        </div>
      </div>

      {!apiOnline && (
        <ErrorAlert message="Impossible de joindre l'API. Vérifiez que le backend FastAPI tourne sur http://localhost:8000." />
      )}

      {/* Key metrics */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="NN — MAE"
          value={nnData ? `${fmt(nnData.mae as number, 2)} €` : "—"}
          sub="Erreur absolue moyenne"
          icon={BrainCircuit}
          color="violet"
        />
        <StatCard
          label="NN — RMSE"
          value={nnData ? `${fmt(nnData.rmse as number, 2)} €` : "—"}
          sub="Erreur quadratique"
          icon={Activity}
          color="blue"
        />
        <StatCard
          label="GLM — Gini"
          value={glmGini != null ? fmt(glmGini, 4) : "—"}
          sub="Pouvoir discriminant"
          icon={BarChart3}
          color="emerald"
        />
        <StatCard
          label="GLM — MAE"
          value={glmData ? `${fmt(glmData.mae as number, 2)} €` : "—"}
          sub="Erreur absolue moyenne"
          icon={TrendingUp}
          color="amber"
        />
      </div>

      {/* Models overview — scalar metrics only */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <SectionCard title="Réseau de Neurones — métriques test">
          <div className="space-y-2">
            {nnData && scalarEntries(nnData as Record<string, unknown>).map(([k, v]) => (
              <div key={k} className="flex items-center justify-between py-1.5 border-b border-slate-800/50 last:border-0">
                <span className="text-xs text-slate-400 capitalize">{k.replace(/_/g, " ")}</span>
                <span className="text-sm font-mono font-medium text-slate-200">{v}</span>
              </div>
            ))}
            {!nnData && <p className="text-sm text-slate-500">Métriques indisponibles</p>}
          </div>
          <div className="mt-4">
            <Link href="/nn" className="btn-secondary text-xs">Voir détails →</Link>
          </div>
        </SectionCard>

        <SectionCard title="GLM Tweedie — métriques test">
          <div className="space-y-2">
            {glmData && scalarEntries(glmData as Record<string, unknown>).map(([k, v]) => (
              <div key={k} className="flex items-center justify-between py-1.5 border-b border-slate-800/50 last:border-0">
                <span className="text-xs text-slate-400 capitalize">{k.replace(/_/g, " ")}</span>
                <span className="text-sm font-mono font-medium text-slate-200">{v}</span>
              </div>
            ))}
            {!glmData && <p className="text-sm text-slate-500">Métriques indisponibles</p>}
          </div>
          <div className="mt-4">
            <Link href="/glm" className="btn-secondary text-xs">Voir détails →</Link>
          </div>
        </SectionCard>
      </div>

      {/* Comparison snapshot — show test_metrics from /comparison */}
      {compData && (compData.nn || compData.glm) && (
        <SectionCard title="Comparaison rapide NN vs GLM — métriques test">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {(["nn", "glm"] as const).map((model) => {
              const entry = compData[model] as Record<string, unknown> | undefined;
              if (!entry) return null;
              const rows = modelSummary(entry);
              const label = entry.model_type as string | undefined;
              const target = entry.target as string | undefined;
              return (
                <div key={model}>
                  <div className="mb-3">
                    <p className="text-xs font-semibold text-slate-300 uppercase">
                      {model === "nn" ? "🧠 Neural Network" : "📊 GLM Tweedie"}
                    </p>
                    {label  && <p className="text-xs text-slate-500 mt-0.5">{label}</p>}
                    {target && <p className="text-xs text-blue-400 mt-0.5">Cible : {target}</p>}
                  </div>
                  <div className="space-y-1.5">
                    {rows.map(([k, v]) => (
                      <div key={k} className="flex items-center justify-between py-1 border-b border-slate-800/40 last:border-0">
                        <span className="text-xs text-slate-500">{k.replace(/_/g, " ")}</span>
                        <span className="text-xs font-mono font-medium text-slate-200">{v}</span>
                      </div>
                    ))}
                    {rows.length === 0 && (
                      <p className="text-xs text-slate-600">Aucune métrique scalaire disponible</p>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
          <div className="mt-4">
            <Link href="/comparison" className="btn-secondary text-xs">Comparaison complète →</Link>
          </div>
        </SectionCard>
      )}

      {/* Quick links */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        {[
          { href: "/batch",            label: "Batch Prédiction",    desc: "Tester n lignes" },
          { href: "/interpretability", label: "SHAP / Odds Ratios",  desc: "Interprétabilité" },
          { href: "/nn",               label: "Historique training",  desc: "Courbes loss/MAE" },
          { href: "/glm",              label: "Calibration GLM",      desc: "Décile par décile" },
        ].map(({ href, label, desc }) => (
          <Link
            key={href}
            href={href}
            className="card hover:border-brand-500/40 hover:bg-slate-800/60 transition-colors cursor-pointer"
          >
            <p className="text-sm font-medium text-slate-200">{label}</p>
            <p className="text-xs text-slate-500 mt-1">{desc}</p>
          </Link>
        ))}
      </div>
    </div>
  );
}
