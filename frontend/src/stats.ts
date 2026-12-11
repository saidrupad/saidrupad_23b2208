export interface Summary { n: number; mean?: number; median?: number; p95?: number; min?: number; max?: number }

export function summarize(xs: number[]): Summary {
  const v = xs.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return { n: 0 };
  const q = (p: number) => {
    const k = (v.length - 1) * p;
    const lo = Math.floor(k);
    const hi = Math.ceil(k);
    return v[lo] + (v[hi] - v[lo]) * (k - lo);
  };
  return { n: v.length, mean: v.reduce((a, b) => a + b, 0) / v.length, median: q(0.5), p95: q(0.95), min: v[0], max: v[v.length - 1] };
}

export const fmt = (x: number | null | undefined, d = 0): string =>
  x === null || x === undefined || !Number.isFinite(x) ? "–" : x.toFixed(d);
