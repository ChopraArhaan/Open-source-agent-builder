import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-[var(--radius-sm)] border px-1.5 py-0.5 font-mono-code text-[11px] font-medium leading-none",
  {
    variants: {
      variant: {
        default:
          "border-[var(--border-hairline)] bg-[var(--bg-elevated)] text-[var(--text-secondary)]",
        accent:
          "border-[var(--accent)]/40 bg-[var(--accent-subtle)] text-[var(--accent)]",
        ok: "border-[var(--status-ok)]/40 bg-[var(--status-ok-bg)] text-[var(--status-ok)]",
        error:
          "border-[var(--status-error)]/40 bg-[var(--status-error-bg)] text-[var(--status-error)]",
        warn: "border-[var(--status-warn)]/40 bg-[var(--status-warn-bg)] text-[var(--status-warn)]",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  },
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant, className }))} {...props} />;
}
