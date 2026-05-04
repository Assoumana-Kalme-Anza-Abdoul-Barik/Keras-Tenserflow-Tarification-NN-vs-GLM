import {
  fetchGLMInfo, fetchGLMMetrics, fetchGLMCoefficients,
  fetchGLMCalibration, fetchGLMFinancial, fetchGLMSegments, fetchGLMGini,
} from "@/lib/api";
import SectionCard from "@/components/SectionCard";
import StatCard from "@/components/StatCard";
import ErrorAlert from "@/components/ErrorAlert";
import CalibrationChart from "@/components/CalibrationChart";
import GiniChart from "@/components/GiniChart";
import { TrendingUp, BarChart3, Activity, Scale } from "lucide-react";
import { fmt, badgeColor } from "@/lib/utils";

export const dynamic = "force-dynamic";

export default async function GLMPage() {
  const results = await Promise.allSettled([
    fetchGLMInfo(),
    fetchGLMMetrics(),
    fetchGLMCoefficients(),
    fetchGLMCalibration(),
    fetchGLMFinancial(),
    fetchGLMSegments(),
    fetchGLMGini(),
  ]);

  const [infoRes, metricsRes, coefsRes, calibRes, financialRes, segmentsRes, giniRes] = results;
  const info     = infoRes.status     === "fulfilled" ? infoRes.value     : null;
  const metrics  = metricsRes.status  === "fulfilled" ? metricsRes.value  : null;
  const coefs    = coefsRes.status    === "fulfilled" ? coefsRes.value    : [];
  const calib    = calibRes.status    === "fulfilled" ? calibRes.value    : [];
  const financial= financialRes.status=== "fulfilled" ? financialRes.value: null;
  const segments = segmentsRes.status === "fulfilled" ? segmentsRes.value : [];
  const gini     = giniRes.status     === "fulfilled" ? giniRes.value     : null;

  const errors = results
    .filter((r) => r.status === "rejected")
    .map((r) => (r as PromiseRejectedResult).reason?.message)
    .filter(Boolean);

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold text-white flex items-center gap-2">
          <TrendingUp size={22} className="text-emerald-400" />
          GLM Tweedie
        </h1>
        <p className="text-sm text-slate-400 mt-1">Prime pure (€ / exposition) — Modèle linéaire généralisé</p>
      </div>

      {errors.length > 0 && <ErrorAlert message={errors.join(" | ")} />}

      {/* Key metrics */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard label="Gini"  value={metrics ? fmt((metrics.gini ?? metrics.gini_decroissant) as number, 4) : "—"} icon={BarChart3} color="emerald" />
        <StatCard label="MAE"   value={metrics ? `${fmt(metrics.mae as number, 2)} €` : "—"} icon={Activity}  color="blue"    />
        <StatCard label="RMSE"  value={metrics ? `${fmt(metrics.rmse as number, 2)} €` : "—"} icon={TrendingUp} color="violet" />
        <StatCard label="R²"    value={metrics ? fmt(metrics.r2 as number, 4) : "—"} icon={Scale}    color="amber"   />
      </div>

      {/* Model info */}
      {info && (
        <SectionCard title="Informations modèle">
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
        </SectionCard>
      )}

      {/* Coefficients */}
      {coefs.length > 0 && (
        <SectionCard title={`Coefficients (${coefs.length})`}>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr>
                  {["Variable", "Coeff.", "Std Err", "p-value", "IC 2.5%", "IC 97.5%"].map((h) => (
                    <th key={h} className="table-header">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {coefs.map((c, i) => (
                  <tr key={i} className="hover:bg-slate-800/30">
                    <td className="table-cell font-mono text-xs text-slate-300">{String(c.feature ?? c.variable ?? "—")}</td>
                    <td className={`table-cell font-mono font-semibold ${(c.coefficient ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                      {fmt(c.coefficient, 4)}
                    </td>
                    <td className="table-cell font-mono text-xs text-slate-400">{fmt(c.std_err, 4)}</td>
                    <td className="table-cell">
                      <span className={`badge ${badgeColor(c.p_value)}`}>
                        {c.p_value != null ? c.p_value.toExponential(2) : "—"}
                      </span>
                    </td>
                    <td className="table-cell font-mono text-xs text-slate-400">{fmt(c.ci_lower, 4)}</td>
                    <td className="table-cell font-mono text-xs text-slate-400">{fmt(c.ci_upper, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-slate-500 mt-3">
            Badge couleur : <span className="badge bg-emerald-100 text-emerald-700">p&lt;0.001</span>{" "}
            <span className="badge bg-blue-100 text-blue-700">p&lt;0.01</span>{" "}
            <span className="badge bg-yellow-100 text-yellow-700">p&lt;0.05</span>{" "}
            <span className="badge bg-red-100 text-red-600">NS</span>
          </p>
        </SectionCard>
      )}

      {/* Calibration + Gini side by side */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {calib.length > 0 && (
          <SectionCard title="Calibration par décile">
            <CalibrationChart data={calib} />
          </SectionCard>
        )}
        {gini && (
          <SectionCard title="Courbe de Gini (Lorenz)">
            <GiniChart data={gini} />
          </SectionCard>
        )}
      </div>

      {/* Financial balance */}
      {financial && (
        <SectionCard title="Équilibre financier">
          <div className="grid grid-cols-2 md:grid-cols-3 gap-4">
            {Object.entries(financial).map(([k, v]) => (
              <div key={k} className="flex flex-col gap-1 p-3 rounded-lg bg-slate-800/50">
                <span className="text-xs text-slate-500 capitalize">{k.replace(/_/g, " ")}</span>
                <span className="text-sm font-semibold text-slate-200 font-mono">{String(v)}</span>
              </div>
            ))}
          </div>
        </SectionCard>
      )}

      {/* Segment validation */}
      {segments.length > 0 && (
        <SectionCard title="Validation par segment (tranche d'âge)">
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr>
                  {Object.keys(segments[0]).map((h) => (
                    <th key={h} className="table-header capitalize">{h.replace(/_/g, " ")}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {segments.map((seg, i) => (
                  <tr key={i} className="hover:bg-slate-800/30">
                    {Object.values(seg).map((v, j) => (
                      <td key={j} className="table-cell font-mono text-xs">{String(v)}</td>
                    ))}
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
