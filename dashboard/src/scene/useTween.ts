import { useEffect, useRef, useState } from 'react'

const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches

/** Eases a list of numbers toward its target, so columns grow and shrink instead of jumping. */
export function useTween(target: number[], ms = 520): number[] {
  const [value, setValue] = useState(() => target.map(() => 0))
  const current = useRef(value)
  const key = target.join()

  useEffect(() => {
    const from = current.current
    const start = performance.now()
    let frame = 0
    const tick = (now: number) => {
      const t = still() ? 1 : Math.min(1, (now - start) / ms)
      const e = 1 - (1 - t) ** 3
      current.current = target.map((v, i) => (from[i] ?? 0) + (v - (from[i] ?? 0)) * e)
      setValue(current.current)
      if (t < 1) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
    // The joined key stands for the target list.
  }, [key, ms])

  return value
}
