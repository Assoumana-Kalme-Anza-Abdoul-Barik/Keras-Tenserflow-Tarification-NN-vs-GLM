import { fetchNNInfo, fetchNNMetrics, fetchNNHistory } from "@/lib/api";
import SectionCard from "@/components/SectionCard";
import StatCard from "@/components/StatCard";
import ErrorAlert from "@/components/ErrorAlert";
import TrainingHistoryChart from "@/components/TrainingHistoryChart";
import { BrainCircuit, Activity, Cpu, Zap } from "lucide-react";
import { fmt } from "@/lib/utils";

export const dynamic = "force-dynamic";

export default async function NNPage() {
  const [infoRes, metricsRes, historyRes] = await Promise.allSettled([
    fetchNNInfo(),
    fetchNNMetrics(),
    fetchNNHistory(),
  ]);

  const info    = infoRes.status    === "fulfilled" ? infoRes.value    : null;
  const metrics = metricsRes.status === "fulfilled" ? metricsRes.value : null;
  const history = historyRes.status === "fulfilled" ? historyRes.value : null;

  const error = [infoRes, metricsRes, historyRes]
    .filter((r) => r.status === "rejected")
    .map((r) => (r as PromiseRejectedResult).reason?.message)
    .join(" | ");

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold text-white flex items-center gap-2">
          <BrainCircuit size={22} className="text-violet-400" />
          Réseau de Neurones
        </h1>
        <p className="text-sm text-slate-400 mt-1">Prédiction directe de la prime brute (€)</p>
      </div>

      {error && <ErrorAlert message={error} />}

      {/* Metrics row */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard label="MAE"  value={metrics ? `${fmt(metrics.mae  as number, 2)} €` : "—"} icon={Activity} color="violet" />
        <StatCard label="RMSE" value={metrics ? `${fmt(metrics.rmse as number, 2)} €` : "—"} icon={Zap}      color="blue"   />
        <StatCard label="R²"   value={metrics ? fmt(metrics.r2   as number, 4)           : "—"} icon={Cpu}     color="emerald"/>
        <StatCard label="MAPE" value={metrics ? `${fmt(metrics.mape as number, 2)} %`   : "—"} icon={Activity} color="amber" />
      </div>

      {/* Architecture */}
      {info && (
        <SectionCard title="Architecture du modèle">
          <div className="grid grid-cols-2 md:grid-cols-3 gap-4">
            {Object.entries(info)
              .filter(([, v]) => typeof v !== "object" || v === null)
              .map(([k, v]) => (
                <div key={k} className="flex flex-col gap-1 p-3 rounded-lg bg-slate-800/50">
                  <span className="text-xs text-slate-500 capitalize">{k.replace(/_/g, " ")}</span>
                  <span className="text-sm font-medium text-slate-200 font-mono">{String(v)}</span>
                </div>
              ))}
          </div>

          {/* Layers table */}
          {(info.architecture as unknown as { layers?: Array<Record<string, unknown>> })?.layers && (
            <div className="mt-6">
              <p className="section-title mb-3">Couches</p>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr>
                      {["Nom", "Type", "Units", "Activation", "Params"].map((h) => (
                        <th key={h} className="table-header">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {((info.architecture as unknown as { layers: Array<Record<string, unknown>> }).layers).map((l, i) => (
                      <tr key={i}>
                        <td className="table-cell font-mono text-xs text-slate-400">{String(l.name ?? "—")}</td>
                        <td className="table-cell">{String(l.type ?? "—")}</td>
                        <td className="table-cell">{l.units != null ? String(l.units) : "—"}</td>
                        <td className="table-cell">{l.activation != null ? String(l.activation) : "—"}</td>
                        <td className="table-cell font-mono text-xs">{l.params != null ? String(l.params) : "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </SectionCard>
      )}

      {/* Training history */}
      {history && (
        <SectionCard title="Historique d'entraînement">
          <TrainingHistoryChart history={history} />
          <p className="text-xs text-slate-500 mt-3">
            Traits pleins = train · Traits pointillés = validation
          </p>
        </SectionCard>
      )}

      {/* Raw metrics */}
      {metrics && (
        <SectionCard title="Métriques détaillées">
          <div className="overflow-x-auto">
            <table className="w-full">
              <thead>
                <tr>
                  <th className="table-header">Métrique</th>
                  <th className="table-header">Valeur</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(metrics).map(([k, v]) => (
                  <tr key={k}>
                    <td className="table-cell text-slate-400 uppercase text-xs tracking-wide">{k}</td>
                    <td className="table-cell font-mono font-semibold text-slate-200">{fmt(v as number, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      )}
    </div>
  );
}
