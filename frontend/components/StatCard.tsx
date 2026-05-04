import { cn } from "@/lib/utils";
import type { LucideIcon } from "lucide-react";

interface Props {
  label: string;
  value: string;
  sub?: string;
  icon?: LucideIcon;
  color?: "blue" | "emerald" | "violet" | "amber" | "rose";
}

const colors = {
  blue:    "text-blue-400   bg-blue-400/10",
  emerald: "text-emerald-400 bg-emerald-400/10",
  violet:  "text-violet-400  bg-violet-400/10",
  amber:   "text-amber-400   bg-amber-400/10",
  rose:    "text-rose-400    bg-rose-400/10",
};

export default function StatCard({ label, value, sub, icon: Icon, color = "blue" }: Props) {
  return (
    <div className="card flex items-start gap-4">
      {Icon && (
        <div className={cn("p-2.5 rounded-lg shrink-0", colors[color])}>
          <Icon size={18} />
        </div>
      )}
      <div className="min-w-0">
        <p className="stat-label">{label}</p>
        <p className="stat-value mt-1">{value}</p>
        {sub && <p className="text-xs text-slate-500 mt-0.5">{sub}</p>}
      </div>
    </div>
  );
}
