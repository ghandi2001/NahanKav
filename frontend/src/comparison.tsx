import { useState } from "react";
import { Download, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Curves, Picker } from "./charts";
import { fa, percent, digits, useData, type Metric } from "./data";

type Model = Metric & {
  d: number;
  run: string;
  parameters: number;
  best_epoch: number;
  curve: Metric[];
  mc_total: number;
  mse: number;
  mix: number;
  silhouette: number;
  coverage: number;
  axis_delta: number[];
  variance: number[];
  explained: number[];
  classes: {
    mse: number;
    mix: number;
    silhouette: number;
    coverage: number;
    spread_per_axis: number;
  }[];
};
type Pair = {
  models: [Model, Model];
  n: number;
  wins: number;
  bootstrap95: number[];
  indices: number[];
  common: {
    seed: number;
    epochs: number;
    batch_size: number;
    learning_rate: number;
  };
  ranks: number[];
  paths: { digits: number[]; length: number[]; n: number }[];
};
const rows = [
  ["total", "خطای کل", 3],
  ["reconstruction", "بازسازی (BCE)", 3],
  ["kl", "واگرایی KL", 3],
  ["mse", "خطای مربعی پیکسل", 5],
  ["silhouette", "سیلوئت", 3],
  ["mix", "اختلاط محلی", 4],
  ["coverage", "پوشش گاوسی", 4],
  ["mc_total", "خطای کل با نویز تازه", 3],
  ["best_epoch", "بهترین دوره", 0],
  ["parameters", "پارامترها", 0],
] as const;
function signed(x: number, p: number) {
  return (
    <bdi dir="ltr">
      {x > 0 ? "+" : ""}
      {fa(x, p)}
    </bdi>
  );
}
function PairedImages({ data }: { data: Pair }) {
  const [group, set] = useState(0);
  const [a, b] = data.models;
  return (
    <article className="card gallery">
      <header>
        <h2>بازسازی تصویرهای یکسان</h2>
        <Button variant="ghost" size="sm" onClick={() => set(1 - group)}>
          <RefreshCw />
          {group ? "۰ تا ۴" : "۵ تا ۹"}
        </Button>
      </header>
      {["اصلی", "دوبعدی", "سه‌بعدی"].map((label, i) => (
        <div className="images" key={label}>
          <span>{label}</span>
          {data.indices.slice(group * 5, group * 5 + 5).map((id, j) => (
            <img
              key={id}
              alt={label + " · " + fa(group * 5 + j)}
              src={
                "/api/" +
                (i === 2 ? b : a).run +
                "/image/" +
                id +
                "?kind=" +
                (i ? "mean" : "original")
              }
            />
          ))}
        </div>
      ))}
      <p>نخستین نمونهٔ هر رقم با رمزگشایی میانگین پسین</p>
    </article>
  );
}
export function Comparison() {
  const [metric, select] = useState<
    "mse" | "mix" | "coverage" | "silhouette" | "spread_per_axis"
  >("mse");
  const { data, error } = useData<Pair>("/api/comparison/comparison.json");
  if (!data)
    return (
      <article className="card empty">
        {error
          ? "گزارش منطبق برای این دو آزمایش در دسترس نیست."
          : "در حال بررسی مدل‌ها…"}
      </article>
    );
  const [a, b] = data.models,
    c = data.common;
  return (
    <>
      <section className="metrics paired">
        {(
          [
            ["خطای کل", a.total, b.total, 2],
            ["خطای مربعی پیکسل", a.mse, b.mse, 5],
            ["واگرایی KL", a.kl, b.kl, 2],
            ["سیلوئت", a.silhouette, b.silhouette, 3],
          ] as const
        ).map(([label, l, r, p]) => (
          <article key={label} className="card">
            <h3>{label}</h3>
            <div>
              <strong>{fa(l, p)}</strong>
              <span>←</span>
              <strong>{fa(r, p)}</strong>
            </div>
            <small>تغییر {signed(r - l, p)}</small>
          </article>
        ))}
      </section>
      <div className="training comparison">
        <Curves first={a.curve} second={b.curve} comparison />
        <PairedImages data={data} />
      </div>
      <article className="card">
        <header>
          <h2>نتیجهٔ مقایسهٔ جفتی</h2>
          <Button variant="outline" asChild>
            <a href="/api/comparison/paired.csv" download="paired.csv">
              <Download />
              خطای تصاویر
            </a>
          </Button>
        </header>
        <p>
          در {fa(data.wins)} تصویر از {fa(data.n)} تصویر (
          {percent(data.wins / data.n)}) خطای مربعی مدل سه‌بعدی کمتر بود. بازهٔ
          ۹۵٪ بوت‌استرپ برای تغییر میانگین خطای پیکسلی از{" "}
          {signed(data.bootstrap95[0], 5)} تا {signed(data.bootstrap95[1], 5)}{" "}
          است. این بازه فقط تفاوت بین تصویرهای همین دو مدل را می‌سنجد.
        </p>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {["سنجه", "دوبعدی", "سه‌بعدی", "تغییر"].map((t) => (
                  <th key={t}>{t}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map(([key, title, p]) => (
                <tr key={key}>
                  <td>{title}</td>
                  <td>{fa(a[key], p)}</td>
                  <td>{fa(b[key], p)}</td>
                  <td>{signed(b[key] - a[key], p)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          تغییر برابر مقدار سه‌بعدی منهای دوبعدی است. مدل‌ها با بذر {fa(c.seed)}
          ، اندازهٔ دسته {fa(c.batch_size)}، نرخ یادگیری {fa(c.learning_rate, 4)}{" "}
          و {fa(c.epochs)} دوره آموزش دیدند. برای هر بُعد یک اجرا داریم. داده‌های
          آزمون وارد مقایسه نشده‌اند.
        </p>
      </article>
      <article className="card">
        <header>
          <h2>مقایسه به تفکیک رقم</h2>
          <Picker
            label="سنجهٔ کلاس"
            value={metric}
            onChange={(v) => select(v as typeof metric)}
            options={{
              mse: "خطای پیکسل",
              mix: "اختلاط محلی",
              coverage: "پوشش گاوسی",
              silhouette: "سیلوئت",
              spread_per_axis: "واریانس هر محور",
            }}
          />
        </header>
        <div className="digit-bars">
          {digits.map((i) => {
            const x = a.classes[i][metric],
              y = b.classes[i][metric];
            const max = Math.max(
              ...data.models.flatMap((m) =>
                m.classes.map((k) => Math.abs(k[metric])),
              ),
            );
            return (
              <div key={i}>
                <b>{fa(i)}</b>
                {[x, y].map((v, j) => (
                  <div key={j}>
                    <span style={{ width: (100 * Math.abs(v)) / max + "%" }} />
                    <bdi dir="ltr">{fa(v, metric === "mse" ? 5 : 3)}</bdi>
                  </div>
                ))}
              </div>
            );
          })}
        </div>
        <div className="series">
          <span>
            <i />
            دوبعدی
          </span>
          <span>
            <i />
            سه‌بعدی
          </span>
        </div>
        <p>
          طول میله‌ها اندازهٔ مطلق سنجه را نشان می‌دهد. اختلاط محلی، سهم
          برچسب‌های متفاوت در میان ده همسایهٔ نزدیک است. واریانس هر محور، میانگین
          قطر ماتریس کوواریانس مراکز پسین است.
        </p>
      </article>
      <article className="card">
        <h2>سهم محورهای نهفته</h2>
        <p>
          برای سنجش حساسیت رمزگشا، مقادیر یک محور از میانگین‌های پسین را بین
          تصویرها جابه‌جا کردیم. افزایش خطا نشان می‌دهد رمزگشا به آن محور حساس
          است. محورهای دو مدل مستقل از هم یاد گرفته شده‌اند.
        </p>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>مدل</th>
                <th>محور</th>
                <th>واریانس</th>
                <th>KL</th>
                <th>تغییر خطای مربعی</th>
              </tr>
            </thead>
            <tbody>
              {data.models.map((m) =>
                m.axis_delta.map((v, i) => (
                  <tr key={m.d + "-" + i}>
                    <td>{m.d === 2 ? "دوبعدی" : "سه‌بعدی"}</td>
                    <td>{fa(i + 1)}</td>
                    <td>{fa(m.variance[i], 3)}</td>
                    <td>{fa(m.per_dim[i], 3)}</td>
                    <td>{signed(v, 5)}</td>
                  </tr>
                )),
              )}
            </tbody>
          </table>
        </div>
        <p>
          دو مؤلفهٔ اصلی فقط {percent(b.explained[0] + b.explained[1])} از
          واریانس مراکز پسین سه‌بعدی روی آموزش را حفظ می‌کنند. فاصله‌ها در فضای
          اصلی محاسبه شده‌اند.
        </p>
      </article>
      <article className="card">
        <header>
          <h2>هندسه و درون‌یابی</h2>
          <Button asChild variant="outline">
            <a download="distances.csv" href="/api/comparison/distances.csv">
              <Download />
              فاصله‌ها
            </a>
          </Button>
        </header>
        <p>
          همبستگی رتبه‌ای اسپیرمن برای ۴۵ فاصلهٔ بین مراکز کلاس‌ها در دو مدل، با
          معیار اقلیدسی {fa(data.ranks[0], 3)} و با معیار ماهالانوبیس{" "}
          {fa(data.ranks[1], 3)} بود. جدول، میانگین طول مسیر بازسازی‌ها را در
          فضای پیکسل‌ها با ده گام ثابت نشان می‌دهد.
        </p>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>ارقام</th>
                <th>تعداد مسیر</th>
                <th>دوبعدی</th>
                <th>سه‌بعدی</th>
              </tr>
            </thead>
            <tbody>
              {data.paths.map((p) => (
                <tr key={p.digits.join()}>
                  <td>
                    {fa(p.digits[0])} به {fa(p.digits[1])}
                  </td>
                  <td>{fa(p.n)}</td>
                  {p.length.map((v, i) => (
                    <td key={i}>{fa(v, 2)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="tabs">
          <Button asChild>
            <a
              target="_blank"
              rel="noreferrer"
              href="/api/comparison/comparison.html"
            >
              مطالعهٔ گزارش مقایسه
            </a>
          </Button>
          <Button asChild variant="outline">
            <a
              download="comparison.json"
              href="/api/comparison/comparison.json"
            >
              دریافت داده‌های مقایسه
            </a>
          </Button>
        </div>
      </article>
    </>
  );
}
