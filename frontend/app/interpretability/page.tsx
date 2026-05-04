import { fetchGLMOddsRatios } from "@/lib/api";
import SectionCard from "@/components/SectionCard";
import ErrorAlert from "@/components/ErrorAlert";
import OddsRatioChart from "@/components/OddsRatioChart";
import ShapSection from "./ShapSection";
import { Microscope } from "lucide-react";

export const dynamic = "force-dynamic";

export default async function InterpretabilityPage() {
  const oddsRes = await Promise.allSettled([fetchGLMOddsRatios()]);
  const odds = oddsRes[0].status === "fulfilled" ? oddsRes[0].value : null;
  const oddsError = oddsRes[0].status === "rejected"
    ? (oddsRes[0] as PromiseRejectedResult).reason?.message
    : null;

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold text-white flex items-center gap-2">
          <Microscope size={22} className="text-rose-400" />
          Interprétabilité
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Odds Ratios (GLM) et valeurs SHAP (NN)
        </p>
      </div>

      {/* GLM Odds Ratios */}
      {oddsError && <ErrorAlert message={oddsError} />}
      {odds && (
        <SectionCard title="GLM — Odds Ratios (multiplicateurs de prime)">
          <p className="text-xs text-slate-500 mb-4">
            Rouge = hausse de prime · Vert = baisse de prime · Ligne pointillée = neutre (×1)
          </p>
          <OddsRatioChart data={odds} />

          {/* Table */}
          <div className="mt-6 overflow-x-auto max-h-72">
            <table className="w-full text-sm">
              <thead className="sticky top-0 bg-slate-900">
                <tr>
                  <th className="table-header">Variable</th>
                  <th className="table-header">exp(coeff)</th>
                  <th className="table-header">Interprétation</th>
                  <th className="table-header">Coeff.</th>
                  <th className="table-header">p-value</th>
                </tr>
              </thead>
              <tbody>
                {odds.map((row, i) => (
                  <tr key={i} className="hover:bg-slate-800/30">
                    <td className="table-cell font-mono text-xs text-slate-300">{String(row.variable ?? row.feature ?? "—")}</td>
                    <td className={`table-cell font-mono font-semibold ${row.exp_coefficient > 1 ? "text-rose-400" : "text-emerald-400"}`}>
                      ×{row.exp_coefficient?.toFixed(4) ?? "—"}
                    </td>
                    <td className="table-cell text-xs text-slate-400">
                      {row.exp_coefficient > 1
                        ? `+${((row.exp_coefficient - 1) * 100).toFixed(1)}% prime`
                        : `−${((1 - row.exp_coefficient) * 100).toFixed(1)}% prime`}
                    </td>
                    <td className="table-cell font-mono text-xs">{row.coefficient?.toFixed(4) ?? "—"}</td>
                    <td className="table-cell text-xs text-slate-400 font-mono">
                      {row.p_value != null ? row.p_value.toExponential(2) : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      )}

      {/* NN SHAP — interactive, client-side */}
      <ShapSection />
    </div>
  );
}
