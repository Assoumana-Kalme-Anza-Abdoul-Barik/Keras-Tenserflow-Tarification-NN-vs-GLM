import { cn } from "@/lib/utils";

interface Props {
  title: string;
  children: React.ReactNode;
  className?: string;
  action?: React.ReactNode;
}

export default function SectionCard({ title, children, className, action }: Props) {
  return (
    <div className={cn("card", className)}>
      <div className="flex items-center justify-between mb-4">
        <h2 className="section-title">{title}</h2>
        {action}
      </div>
      {children}
    </div>
  );
}
