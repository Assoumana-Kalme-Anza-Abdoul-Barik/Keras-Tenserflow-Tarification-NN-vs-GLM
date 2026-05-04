import { fetchComparison, fetchNNMetrics, fetchGLMMetrics } from "@/lib/api";
import SectionCard from "@/components/SectionCard";
import ErrorAlert from "@/components/ErrorAlert";
import ComparisonBarChart from "@/components/ComparisonBarChart";
import { GitCompare, Info } from "lucide-react";
import { fmt } from "@/lib/utils";
import { cn } from "@/lib/utils";

export const dynamic = "force-dynamic";

// Flatten nested object one level deep (e.g. test_metrics.mae → "test metrics · mae")
function flattenModel(obj: Record<string, unknown>, prefix = ""): Array<[string, string]> {
  const rows: Array<[string, string]> = [];
  for (const [k, v] of Object.entries(obj)) {
    const label = prefix ? `${prefix} · ${k}` : k;
    if (v !== null && typeof v === "object" && !Array.isArray(v)) {
      rows.push(...flattenModel(v as Record<string, unknown>, label));
    } else if (Array.isArray(v)) {
      rows.push([label, `[${v.length} items]`]);
    } else {
      rows.push([label, String(v)]);
    }
  }
  return rows;
}

export default async function ComparisonPage() {
  const [compRes, nnRes, glmRes] = await Promise.allSettled([
    fetchComparison(),
    fetchNNMetrics(),
    fetchGLMMetrics(),
  ]);

  const comp = compRes.status === "fulfilled" ? compRes.value  : null;
  const nn   = nnRes.status   === "fulfilled" ? nnRes.value    : null;
  const glm  = glmRes.status  === "fulfilled" ? glmRes.value   : null;

  const errors = [compRes, nnRes, glmRes]
    .filter((r) => r.status === "rejected")
    .map((r) => (r as PromiseRejectedResult).reason?.message)
    .filter(Boolean);

  // Note from /comparison endpoint (top-level string field)
  const compNote = comp?.note as string | undefined;
  // Only "nn" and "glm" blocks
  const compNN  = comp?.nn  as Record<string, unknown> | undefined;
  const compGLM = comp?.glm as Record<string, unknown> | undefined;

  // Metrics table — all keys from both endpoints
  const allKeys = Array.from(new Set([
    ...Object.keys(nn  ?? {}),
    ...Object.keys(glm ?? {}),
  ]));

  // Metrics that ARE comparable between NN and GLM (same conceptual scale)
  const comparableKeys = new Set(["r2", "gini", "r_squared"]);

  // Winner per metric
  const higherBetter = new Set(["r2", "gini", "r_squared"]);

  function winner(key: string, nnVal: number | undefined, glmVal: number | undefined): "nn" | "glm" | "tie" {
    if (nnVal == null || glmVal == null) return "tie";
    const hb = higherBetter.has(key.toLowerCase());
    if (Math.abs(nnVal - glmVal) < 1e-8) return "tie";
    return hb ? (nnVal > glmVal ? "nn" : "glm") : (nnVal < glmVal ? "nn" : "glm");
  }

  // Bar chart data — only truly comparable metrics (R², Gini)
  const barData = allKeys
    .filter((k) => comparableKeys.has(k.toLowerCase()))
    .map((k) => ({
      metric: k.toUpperCase(),
      nn:  (nn?.[k]  as number | undefined) ?? 0,
      glm: (glm?.[k] as number | undefined) ?? 0,
    }))
    .filter((d) => d.nn !== 0 || d.glm !== 0);

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold text-white flex items-center gap-2">
          <GitCompare size={22} className="text-sky-400" />
          Comparaison NN vs GLM
        </h1>
        <p className="text-sm text-slate-400 mt-1">Analyse comparative des deux approches de tarification</p>
      </div>

      {errors.length > 0 && <ErrorAlert message={errors.join(" | ")} />}

      {/* Note from /comparison */}
      {compNote && (
        <div className="flex items-start gap-3 p-4 rounded-lg bg-sky-500/10 border border-sky-500/20 text-sky-300">
          <Info size={14} className="mt-0.5 shrink-0" />
          <p className="text-sm">{compNote}</p>
        </div>
      )}

      {/* Métriques côte à côte */}
      <SectionCard title="Métriques côte à côte">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr>
                <th className="table-header">Métrique</th>
                <th className="table-header text-violet-400">Neural Network</th>
                <th className="table-header text-emerald-400">GLM Tweedie</th>
                <th className="table-header">Meilleur</th>
                <th className="table-header">Comparable ?</th>
              </tr>
            </thead>
            <tbody>
              {allKeys.map((key) => {
                const nnVal  = nn?.[key]  as number | undefined;
                const glmVal = glm?.[key] as number | undefined;
                const isComp = comparableKeys.has(key.toLowerCase());
                const w = isComp ? winner(key, nnVal, glmVal) : "tie";
                return (
                  <tr key={key} className={cn("hover:bg-slate-800/30", !isComp && "opacity-60")}>
                    <td className="table-cell uppercase text-xs text-slate-400 tracking-wide">{key.replace(/_/g, " ")}</td>
                    <td className={cn("table-cell font-mono font-semibold", w === "nn" ? "text-violet-300" : "text-slate-300")}>
                      {nnVal != null ? fmt(nnVal, 4) : "—"}
                    </td>
                    <td className={cn("table-cell font-mono font-semibold", w === "glm" ? "text-emerald-300" : "text-slate-300")}>
                      {glmVal != null ? fmt(glmVal, 4) : "—"}
                    </td>
                    <td className="table-cell">
                      {isComp && w === "nn"  && <span className="badge bg-violet-500/15 text-violet-400">NN</span>}
                      {isComp && w === "glm" && <span className="badge bg-emerald-500/15 text-emerald-400">GLM</span>}
                      {(!isComp || w === "tie") && <span className="badge bg-slate-500/15 text-slate-500">—</span>}
                    </td>
                    <td className="table-cell">
                      {isComp
                        ? <span className="badge bg-emerald-500/10 text-emerald-500">✓ oui</span>
                        : <span className="badge bg-slate-500/10 text-slate-600">unités diff.</span>
                      }
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="text-xs text-slate-600 mt-3">
          Les lignes en grisé (MAE, RMSE) ne sont pas directement comparables : NN prédit la prime brute (€), GLM prédit la prime pure (€/exposition).
        </p>
      </SectionCard>

      {/* Bar chart — métriques comparables uniquement */}
      {barData.length > 0 && (
        <SectionCard title="Comparaison visuelle — métriques comparables (R², Gini)">
          <p className="text-xs text-slate-500 mb-4">
            Seuls R² et Gini sont directement comparables entre NN et GLM (indépendants des unités).
          </p>
          <ComparisonBarChart comparableMetrics={barData} />
          <div className="grid grid-cols-2 gap-4 mt-6">
            {barData.map(({ metric, nn: nnV, glm: glmV }) => {
              const hb = higherBetter.has(metric.toLowerCase());
              const w = winner(metric.toLowerCase(), nnV, glmV);
              return (
                <div key={metric} className="p-3 rounded-lg bg-slate-800/50 space-y-2">
                  <p className="text-xs font-semibold text-slate-400 uppercase">{metric}</p>
                  <div className="flex justify-between items-center">
                    <span className={cn("text-sm font-mono font-bold", w === "nn" ? "text-violet-300" : "text-slate-300")}>
                      NN : {fmt(nnV, 4)}
                    </span>
                    <span className={cn("text-sm font-mono font-bold", w === "glm" ? "text-emerald-300" : "text-slate-300")}>
                      GLM : {fmt(glmV, 4)}
                    </span>
                  </div>
                  <p className="text-xs text-slate-500">
                    {hb ? "Plus élevé = meilleur" : "Plus bas = meilleur"} →{" "}
                    <span className={w === "nn" ? "text-violet-400" : "text-emerald-400"}>
                      {w === "nn" ? "NN gagne" : w === "glm" ? "GLM gagne" : "ex-aequo"}
                    </span>
                  </p>
                </div>
              );
            })}
          </div>
        </SectionCard>
      )}

      {/* Données brutes /comparison */}
      {(compNN || compGLM) && (
        <SectionCard title="Données brutes /comparison">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {[
              { label: "🧠 Neural Network", data: compNN },
              { label: "📊 GLM Tweedie",   data: compGLM },
            ].map(({ label, data: modelData }) => {
              if (!modelData) return null;
              const rows = flattenModel(modelData);
              return (
                <div key={label}>
                  <p className="text-xs font-semibold uppercase text-slate-400 mb-3">{label}</p>
                  <div className="space-y-1 max-h-72 overflow-y-auto pr-1">
                    {rows.map(([k, v]) => (
                      <div key={k} className="flex justify-between items-start py-1 border-b border-slate-800/40 gap-4">
                        <span className="text-xs text-slate-500 shrink-0 max-w-[55%]">{k.replace(/_/g, " ")}</span>
                        <span className="text-xs font-mono text-slate-300 text-right break-all">{v}</span>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </SectionCard>
      )}
    </div>
  );
}
