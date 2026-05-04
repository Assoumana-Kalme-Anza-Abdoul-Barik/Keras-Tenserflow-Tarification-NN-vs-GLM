import { AlertCircle } from "lucide-react";

export default function ErrorAlert({ message }: { message: string }) {
  return (
    <div className="flex items-start gap-3 p-4 rounded-lg bg-rose-500/10 border border-rose-500/20 text-rose-400">
      <AlertCircle size={16} className="mt-0.5 shrink-0" />
      <p className="text-sm">{message}</p>
    </div>
  );
}
