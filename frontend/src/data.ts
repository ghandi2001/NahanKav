import { useEffect, useState } from "react";
export type Metric = {
  total: number;
  kl: number;
  reconstruction: number;
  per_dim: number[];
};
export type Row = {
  epoch: number;
  train: Metric;
  validation: Metric;
  seconds: number;
};
type Partition = {
  count: number;
  counts: number[];
  histogram: number[];
  mean: number;
  std: number;
};
export type Run = {
  id: string;
  has_report: boolean;
  best_epoch: number;
  metrics: Row[];
  config: {
    seed: number;
    latent_dim: number;
    epochs: number;
    learning_rate: number;
    batch_size: number;
  };
  parameters: number;
  checkpoint: string;
  torch: string;
  python: string;
  dataset: { train: Partition; validation: Partition; test: { count: number } };
  analysis: {
    metrics: Metric;
    explained?: number[];
    sampling_seed: number;
    reconstruction_mse: number;
    shuffled_mse: number;
    overlap: number;
    silhouette: number;
    classes: {
      center: number[];
      cov: number[][];
      variance: number[];
      count: number;
      uncertainty: number[][];
      aggregate: number[][];
      coverage: number;
      silhouette: number;
      overlap: number;
    }[];
    euclidean: number[][];
    mahalanobis: number[][];
  };
};
export type Codes = {
  mu: number[][];
  sampled: number[][];
  labels: number[];
  ids: number[];
  variance: number[][];
  pca?: number[][];
};
export type Lab = { run: Run; codes: Codes; base: string };
export const digits = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
export const colors = [
  "#43dfc0",
  "#6aa6ff",
  "#f7b941",
  "#ff7081",
  "#ad85ff",
  "#ff9148",
  "#41c7fc",
  "#eb73d2",
  "#b1de58",
  "#898dff",
];
export const fa = (n: number, precision = 0) =>
  n.toLocaleString("fa-IR", {
    maximumFractionDigits: precision,
    minimumFractionDigits: precision,
  });
export const percent = (n: number) => fa(100 * n, 1) + "٪";
export const vector = (v: number[]) =>
  "(" + v.map((a) => a.toFixed(2)).join(", ") + ")";
export function decode(base: string, z: number[]) {
  return base + "/decode?x=" + z[0] + "&y=" + z[1] + "&z=" + (z[2] ?? 0);
}
export function useData<T>(url: string) {
  const [s, set] = useState<{ url: string; data?: T; error?: boolean }>({
    url: "",
  });
  useEffect(() => {
    const ac = new AbortController();
    if (url)
      fetch(url, { signal: ac.signal })
        .then((r) => {
          if (!r.ok) throw Error();
          return r.json();
        })
        .then((data) => set({ url, data }))
        .catch(() => {
          if (!ac.signal.aborted) set({ url, error: true });
        });
    return () => ac.abort();
  }, [url]);
  return s.url === url ? s : { url };
}
