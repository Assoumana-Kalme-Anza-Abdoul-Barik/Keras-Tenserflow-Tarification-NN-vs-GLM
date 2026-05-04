import BatchClient from "./BatchClient";
import { Layers } from "lucide-react";

export default function BatchPage() {
  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold text-white flex items-center gap-2">
          <Layers size={22} className="text-amber-400" />
          Batch Prédiction
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Tire n lignes du dataset test, prédit NN + GLM et compare les résultats.
        </p>
      </div>
      <BatchClient />
    </div>
  );
}
