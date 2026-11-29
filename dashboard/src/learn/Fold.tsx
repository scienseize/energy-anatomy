import type { ReactNode } from 'react'

/** A card that keeps the deeper material folded away until the reader asks for it. */
export function Fold({ title, children, open }: { title: string; children: ReactNode; open?: boolean }) {
  return (
    <details className="fold" open={open}>
      <summary>{title}</summary>
      <div className="fold-body">{children}</div>
    </details>
  )
}

/** A displayed equation, set in the serif. */
export const Eq = ({ children }: { children: ReactNode }) => <p className="eq">{children}</p>
