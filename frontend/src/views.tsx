import { useState } from "react";
import { RefreshCw, ArrowLeft, Download } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  colors,
  digits,
  fa,
  vector,
  percent,
  decode,
  useData,
  type Lab,
} from "./data";
import { Picker, Sample, Icon } from "./charts";

export function Interpolate({
  lab,
  compact = false,
}: {
  lab: Lab;
  compact?: boolean;
}) {
  const { codes, base } = lab;
  const [a, from] = useState(3),
    [b, to] = useState(8),
    [offset, next] = useState(0),
    [step, select] = useState(5);
  function choose(k: number) {
    const idx = codes.labels
      .map((v, i) => (v === k ? i : -1))
      .filter((i) => i >= 0);
    return idx[offset % idx.length];
  }
  const options = Object.fromEntries(digits.map((i) => [i, "رقم " + fa(i)]));
  const i = choose(a),
    j = choose(b);
  const { data, error } = useData<{ codes: number[][]; steps: number[] }>(
    base + "/path?a=" + i + "&b=" + j,
  );
  return (
    <article className="card interp">
      <header>
        <h2>درون‌یابی بین ارقام</h2>
        <div className="tools">
          <Picker
            label="رقم مبدأ"
            value={String(a)}
            options={options}
            onChange={(v) => from(+v)}
          />
          <ArrowLeft size={16} />
          <Picker
            label="رقم مقصد"
            value={String(b)}
            options={options}
            onChange={(v) => to(+v)}
          />
          <Icon name="تغییر نمونه‌ها" click={() => next(offset + 1)}>
            <RefreshCw />
          </Icon>
        </div>
      </header>
      {data ? (
        <>
          <div className="strip">
            {data.codes.map((p, t) => (
              <button
                className={step === t ? "selected" : ""}
                key={t}
                onClick={() => select(t)}
              >
                <img src={decode(base, p)} alt={"گام " + fa(t)} />
              </button>
            ))}
          </div>
          <div className="range">
            <span>مبدأ</span>
            <input
              aria-label="ضریب درون‌یابی"
              type="range"
              min={0}
              max={10}
              value={step}
              onChange={(e) => select(+e.target.value)}
            />
            <span>مقصد</span>
          </div>
          {!compact && (
            <>
              <div className="duo">
                <figure>
                  <img alt="" src={base + "/image/" + i} />
                  <figcaption>اصل مبدأ · {fa(codes.ids[i])}</figcaption>
                </figure>
                <figure>
                  <img alt="" src={decode(base, data.codes[step])} />
                  <figcaption>گام {fa(step)} از ۱۰</figcaption>
                </figure>
                <figure>
                  <img alt="" src={base + "/image/" + j} />
                  <figcaption>اصل مقصد · {fa(codes.ids[j])}</figcaption>
                </figure>
              </div>
              <p>
                در هر گام، یک دهم فاصلهٔ دو میانگین را در فضای نهفته طی می‌کنیم.
                تصاویر ابتدا و انتهای مسیر نیز خروجی رمزگشا هستند.
              </p>
              <code dir="ltr">
                z(t) = (1 − t) μ₁ + t μ₂
                <br />
                z({step / 10}) = {vector(data.codes[step])}
              </code>
              <p>
                اندازهٔ تغییر تصویر نسبت به گام قبل‌{" "}
                <b>{step ? fa(data.steps[step - 1], 3) : "—"}</b> · طول مسیر در
                فضای پیکسل‌ها{" "}
                <b>
                  {fa(
                    data.steps.reduce((s, x) => s + x, 0),
                    3,
                  )}
                </b>
              </p>
            </>
          )}
        </>
      ) : (
        <p>{error ? "خطا در محاسبهٔ مسیر" : "در حال محاسبه…"}</p>
      )}
    </article>
  );
}

export function Generate({ base, run }: Lab) {
  const [z, set] = useState(Array<number>(run.config.latent_dim).fill(0));
  const update = (j: number, x: number) =>
    set(z.map((v, i) => (i === j ? x : v)));
  function draw() {
    const normal = () =>
      Math.sqrt(-2 * Math.log(1 - Math.random())) *
      Math.cos(2 * Math.PI * Math.random());
    set(z.map(() => Math.max(-6, Math.min(6, +normal().toFixed(3)))));
  }
  return (
    <>
      <article className="card">
        <header>
          <h2>تولید ارقام</h2>
          <Button onClick={draw}>
            <RefreshCw />
            نمونه‌گیری تصادفی
          </Button>
        </header>
        <div className="generator">
          <img src={decode(base, z)} alt="تصویر تولیدشده" />
          <div>
            {z.map((v, i) => (
              <label key={i}>
                بُعد {fa(i + 1)}
                <input
                  aria-label={"بعد " + fa(i + 1)}
                  type="range"
                  dir="ltr"
                  min="-6"
                  max="6"
                  step=".001"
                  value={v}
                  onChange={(e) => update(i, +e.target.value)}
                />
                <bdi dir="ltr">{v.toFixed(3)}</bdi>
              </label>
            ))}
          </div>
        </div>
      </article>
      <article className="card">
        <h2>شبکهٔ رمزگشا</h2>
        <p>
          برای انتخاب مختصات، روی تصویر بزنید. محور اول از چپ به راست و محور دوم
          از پایین به بالا افزایش می‌یابد.
        </p>
        <div className="gridimgs" dir="ltr">
          {Array.from({ length: 81 }, (_, i) => {
            const p = [
              ((i % 9) - 4) * 0.65,
              (4 - Math.floor(i / 9)) * 0.65,
              ...z.slice(2),
            ];
            return (
              <button onClick={() => set(p)} key={i}>
                <img alt={vector(p)} src={decode(base, p)} />
              </button>
            );
          })}
        </div>
      </article>
    </>
  );
}

export function Dataset(lab: Lab) {
  const { dataset } = lab.run;
  const [part, set] = useState<"train" | "validation">("train");
  const [digit, filter] = useState(-1),
    [idx, open] = useState(-1),
    [page, go] = useState(0);
  const indices = lab.codes.labels
    .map((x, i) => (digit === -1 || x === digit ? i : -1))
    .filter((i) => i >= 0);
  const stats = dataset[part];
  return (
    <>
      <article className="card">
        <header>
          <h2>مجموعه دادهٔ MNIST</h2>
          <Picker
            label="بخش داده"
            options={{ train: "آموزش", validation: "اعتبارسنجی" }}
            value={part}
            onChange={(p) => set(p as typeof part)}
          />
        </header>
        <p>
          آموزش {fa(dataset.train.count)} · اعتبارسنجی{" "}
          {fa(dataset.validation.count)} · آزمون {fa(dataset.test.count)} (کنار
          گذاشته شده)
        </p>
        <div className="bars">
          {stats.counts.map((n, i) => (
            <span key={i}>
              {fa(n)}
              <b
                style={{
                  height: (100 * n) / Math.max(...stats.counts),
                  background: colors[i],
                }}
              />
              {fa(i)}
            </span>
          ))}
        </div>
        <h2>توزیع شدت پیکسل‌ها</h2>
        <p>
          ارتفاع میله‌ها با مقیاس لگاریتمی نمایش داده می‌شود. از چپ به راست، شدت
          از ۰ تا ۲۵۵ افزایش می‌یابد.
        </p>
        <div className="hist" dir="ltr">
          {stats.histogram.map((n, i) => (
            <span
              key={i}
              title={fa(i) + " · " + fa(n) + " پیکسل"}
              style={{
                height:
                  (100 * Math.log1p(n)) /
                    Math.log1p(Math.max(...stats.histogram)) +
                  "%",
              }}
            />
          ))}
        </div>
        <p>
          شدت پیکسل‌های ۲۸ × ۲۸ با تقسیم بر ۲۵۵ به بازهٔ صفر تا یک تبدیل شده است.
          میانگین {fa(stats.mean, 4)} و انحراف معیار {fa(stats.std, 4)} است.
        </p>
      </article>
      <article className="card">
        <header>
          <h2>نمونه‌های اعتبارسنجی</h2>
          <Picker
            label="رقم"
            options={{
              "-1": "همهٔ ارقام",
              ...Object.fromEntries(digits.map((i) => [i, fa(i)])),
            }}
            value={String(digit)}
            onChange={(v) => {
              filter(+v);
              go(0);
            }}
          />
        </header>
        <div className="examples">
          {indices.slice(page * 40, (page + 1) * 40).map((i) => (
            <button key={i} onClick={() => open(i)}>
              <img
                alt={"نمونه " + fa(lab.codes.ids[i])}
                src={lab.base + "/image/" + i}
              />
            </button>
          ))}
        </div>
        <div className="foot">
          <Button
            variant="outline"
            disabled={!page}
            onClick={() => go(page - 1)}
          >
            قبلی
          </Button>
          صفحهٔ {fa(page + 1)} از {fa(Math.ceil(indices.length / 40))}
          <Button
            variant="outline"
            disabled={(page + 1) * 40 >= indices.length}
            onClick={() => go(page + 1)}
          >
            بعدی
          </Button>
        </div>
        {idx >= 0 && <Sample lab={lab} index={idx} close={() => open(-1)} />}
      </article>
    </>
  );
}
export function Architecture({ run }: Lab) {
  const d = run.config.latent_dim;
  return (
    <>
      <article className="card">
        <h2>خودرمزگذار واریانسی</h2>
        <p>
          {fa(run.parameters)} پارامتر قابل آموزش · لایه‌های تمام‌متصل با
          فعال‌ساز ReLU
        </p>
        <div className="flow">
          {[
            ["ورودی", "28 × 28"],
            ["رمزگذار", "784 → 256 → 128"],
            ["میانگین و لگاریتم واریانس", "μ, log σ²"],
            ["فضای نهفته", "z ∈ ℝ" + (d === 2 ? "²" : "³")],
            ["رمزگشا", d + " → 128 → 256 → 784"],
            ["بازسازی", "28 × 28"],
          ].map(([t, v]) => (
            <section key={t}>
              {t}
              <code dir="ltr">{v}</code>
            </section>
          ))}
        </div>
      </article>
      <article className="card">
        <h2>بازپارامتردهی و تابع هزینه</h2>
        <p>
          رمزگذار برای هر تصویر، مرکز و عدم قطعیت توزیع پسین را می‌آموزد. هنگام
          آموزش یک نمونهٔ تصادفی به رمزگشا داده می‌شود.
        </p>
        <code dir="ltr">
          ε ~ N(0, I)
          <br />z = μ + exp(½ log σ²) ⊙ ε<br />
          KL = ½ Σ (μ² + σ² − 1 − log σ²)
        </code>
        <p>
          خطای کل، میانگین مجموع خطای بازسازی پیکسل‌ها و واگرایی از توزیع نرمال
          استاندارد برای هر تصویر است. از آنتروپی متقاطع دودویی با هدف خاکستری
          استفاده شده است.
        </p>
      </article>
    </>
  );
}

export function Analysis({ run }: Lab) {
  const [mode, set] = useState("stats"),
    [metric, change] = useState<"euclidean" | "mahalanobis">("euclidean"),
    [digit, choose] = useState(0);
  const s = run.analysis,
    rows = s.classes,
    matrix = s[metric],
    max = Math.max(...matrix.flat());
  const keys = {
    stats: "میانگین و واریانس",
    distance: "فاصله بین کلاس‌ها",
    clusters: "تحلیل خوشه‌بندی",
    fit: "برازش توزیع گاوسی",
  };
  return (
    <article className="card">
      <div className="tabs">
        {Object.entries(keys).map(([k, v]) => (
          <Button
            key={k}
            variant={mode === k ? "default" : "ghost"}
            onClick={() => set(k)}
          >
            {v}
          </Button>
        ))}
      </div>
      {mode === "distance" ? (
        <>
          <header>
            <h2>فاصلهٔ مراکز کلاس‌ها</h2>
            <Picker
              label="معیار فاصله"
              options={{ euclidean: "اقلیدسی", mahalanobis: "ماهالانوبیس" }}
              value={metric}
              onChange={(v) => change(v as typeof metric)}
            />
          </header>
          <p>
            محاسبه با مختصات اصلی میانگین‌های پسین اعتبارسنجی انجام شده است.
            فاصلهٔ ماهالانوبیس از کوواریانس تجمیعی درون‌کلاسی استفاده می‌کند.
          </p>
          <div className="scroll">
            <table className="heat" dir="ltr">
              <thead>
                <tr>
                  <th />
                  {digits.map((i) => (
                    <th key={i}>{fa(i)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {matrix.map((r, i) => (
                  <tr key={i}>
                    <th>{fa(i)}</th>
                    {r.map((x, j) => (
                      <td
                        style={{
                          background:
                            "rgba(32,175,151," + (x / max) * 0.55 + ")",
                        }}
                        key={j}
                      >
                        {fa(x, 2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <>
          <p>
            {mode === "stats"
              ? "پراکندگی میانگین‌ها و عدم قطعیت هر تصویر دو کمیت جدا هستند. برای مشاهدهٔ ماتریس‌ها، یک رقم را انتخاب کنید."
              : mode === "clusters"
                ? "میانگین ضریب سیلوئت بر اساس برچسب رقم‌ها " +
                  fa(s.silhouette, 3) +
                  " است. به‌طور میانگین " +
                  percent(s.overlap) +
                  " از ۱۰ همسایهٔ نزدیک هر تصویر برچسب متفاوتی دارند."
                : "یک گاوسی برای هر کلاس روی داده‌های آموزش برازش شده است. پوشش ناحیهٔ اسمی ۹۵٪ روی اعتبارسنجی سنجیده شده است. این سنجه به‌تنهایی نرمال بودن را اثبات نمی‌کند."}
          </p>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>رقم</th>
                  <th>تعداد</th>
                  {(mode === "stats"
                    ? ["میانگین", "واریانس نمونه‌ای"]
                    : mode === "clusters"
                      ? ["سیلوئت", "اختلاط محلی"]
                      : ["پوشش تجربی", "اختلاف با ۹۵٪"]
                  ).map((t) => (
                    <th key={t}>{t}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r, i) => (
                  <tr key={i}>
                    <td>
                      <button
                        style={{ color: colors[i] }}
                        disabled={mode !== "stats"}
                        onClick={() => choose(i)}
                      >
                        {fa(i)}
                      </button>
                    </td>
                    <td>{fa(r.count)}</td>
                    {(mode === "stats"
                      ? [vector(r.center), vector(r.variance)]
                      : mode === "clusters"
                        ? [fa(r.silhouette, 3), percent(r.overlap)]
                        : [percent(r.coverage), percent(r.coverage - 0.95)]
                    ).map((v, j) => (
                      <td key={j}>
                        <bdi dir="ltr">{v}</bdi>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {mode === "stats" && (
            <>
              <h2>ماتریس‌های رقم {fa(digit)}</h2>
              <div className="flow">
                {[
                  rows[digit].cov,
                  rows[digit].uncertainty,
                  rows[digit].aggregate,
                ].map((m, i) => (
                  <section key={i}>
                    {
                      [
                        "کوواریانس نمونه‌ای",
                        "میانگین عدم قطعیت",
                        "کوواریانس کل مخلوط",
                      ][i]
                    }
                    <code dir="ltr">
                      {m.map((row) => vector(row)).join("\n")}
                    </code>
                  </section>
                ))}
              </div>
            </>
          )}
        </>
      )}
    </article>
  );
}
export function Reports({ run, base }: Lab) {
  return (
    <>
      <article className="card">
        <header>
          <h2>تحلیل نتایج</h2>
          <Button asChild>
            <a href={base + "/report"} download={run.id + ".json"}>
              <Download />
              دانلود گزارش
            </a>
          </Button>
        </header>
        <p>
          کمترین خطای کل اعتبارسنجی در دورهٔ {fa(run.best_epoch)} برابر{" "}
          {fa(run.analysis.metrics.total, 3)} است. خطای میانگین مربعات بازسازی
          با مرکز پسین، {fa(run.analysis.reconstruction_mse, 4)} و با جابه‌جایی
          تصادفی کدها {fa(run.analysis.shuffled_mse, 4)} است.
        </p>
        <p>
          این مقایسه به یک اجرا و داده‌های اعتبارسنجی محدود است. مجموعهٔ آزمون در
          انتخاب مدل و تحلیل دخالت ندارد.
        </p>
        {run.has_report && (
          <div className="tabs">
            <Button asChild>
              <a
                href={base + "/artifacts/research.html"}
                target="_blank"
                rel="noreferrer"
              >
                مشاهدهٔ گزارش پژوهش
              </a>
            </Button>
            <Button variant="outline" asChild>
              <a href="#comparison">مقایسهٔ مدل‌ها</a>
            </Button>
            {["metrics.csv", "distances.csv", "paths.json"].map((name, i) => (
              <Button asChild variant="outline" key={name}>
                <a href={base + "/artifacts/" + name} download={name}>
                  <Download />
                  {
                    ["معیارهای هر دوره", "فاصله‌های جفتی", "مسیرهای درون‌یابی"][
                      i
                    ]
                  }
                </a>
              </Button>
            ))}
          </div>
        )}
        <code dir="ltr">
          {run.id} · Python {run.python} · PyTorch {run.torch}
          <br />
          SHA-256 {run.checkpoint}
        </code>
      </article>
      <article className="card">
        <h2>تاریخچهٔ دوره‌ها</h2>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[
                  "دوره",
                  "خطای آموزش",
                  "خطای اعتبارسنجی",
                  "بازسازی اعتبارسنجی",
                  "واگرایی KL",
                  "زمان (ثانیه)",
                ].map((t) => (
                  <th key={t}>{t}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {run.metrics.map((r) => (
                <tr
                  key={r.epoch}
                  style={{
                    color: r.epoch === run.best_epoch ? "var(--mint)" : "",
                  }}
                >
                  {[
                    r.epoch,
                    r.train.total,
                    r.validation.total,
                    r.validation.reconstruction,
                    r.validation.kl,
                    r.seconds,
                  ].map((v, i) => (
                    <td key={i}>{fa(v, i ? 3 : 0)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </article>
    </>
  );
}
