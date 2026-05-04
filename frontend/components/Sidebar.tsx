"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  LayoutDashboard,
  BrainCircuit,
  TrendingUp,
  GitCompare,
  Layers,
  Microscope,
  ExternalLink,
} from "lucide-react";
import { cn } from "@/lib/utils";

const NAV = [
  { href: "/",                  label: "Dashboard",       icon: LayoutDashboard },
  { href: "/nn",                label: "Réseau de Neurones", icon: BrainCircuit },
  { href: "/glm",               label: "GLM Tweedie",     icon: TrendingUp },
  { href: "/comparison",        label: "Comparaison",     icon: GitCompare },
  { href: "/batch",             label: "Batch Prédiction",icon: Layers },
  { href: "/interpretability",  label: "Interprétabilité",icon: Microscope },
];

export default function Sidebar() {
  const pathname = usePathname();

  return (
    <aside className="fixed inset-y-0 left-0 w-[240px] flex flex-col bg-slate-900 border-r border-slate-800 z-30">
      {/* Logo */}
      <div className="px-5 py-5 border-b border-slate-800">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-brand-500 to-brand-700 flex items-center justify-center shrink-0">
            <span className="text-white text-xs font-bold">DMA</span>
          </div>
          <div>
            <p className="text-sm font-semibold text-white leading-none">DMA 2026</p>
            <p className="text-xs text-slate-500 mt-0.5">Auto Insurance Pricing</p>
          </div>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 px-3 py-4 space-y-0.5 overflow-y-auto">
        {NAV.map(({ href, label, icon: Icon }) => {
          const active = pathname === href;
          return (
            <Link
              key={href}
              href={href}
              className={cn(
                "flex items-center gap-3 px-3 py-2 rounded-lg text-sm transition-colors",
                active
                  ? "bg-brand-600/20 text-brand-400 font-medium"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-800"
              )}
            >
              <Icon size={16} className={active ? "text-brand-400" : "text-slate-500"} />
              {label}
            </Link>
          );
        })}
      </nav>

      {/* Footer */}
      <div className="px-4 py-4 border-t border-slate-800">
        <a
          href="http://localhost:8000/docs"
          target="_blank"
          rel="noreferrer"
          className="flex items-center gap-2 text-xs text-slate-500 hover:text-slate-300 transition-colors"
        >
          <ExternalLink size={12} />
          API Swagger Docs
        </a>
      </div>
    </aside>
  );
}
