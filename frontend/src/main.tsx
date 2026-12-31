import { useState, useEffect } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/vazirmatn";
import "@fontsource-variable/jetbrains-mono";
import "./style.css";
import {
  LayoutDashboard,
  GitCompareArrows,
  Database,
  Network,
  Activity,
  ChartScatter,
  SquareSigma,
  ImagePlus,
  Waypoints,
  FileChartColumn,
  PanelRight,
  ChevronLeft,
  Download,
  Layers,
  Box,
  ChartNoAxesCombined,
  ScanLine,
  Cpu,
  BookOpen,
  X,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { fa, useData, type Lab, type Run, type Codes } from "./data";
import { Comparison } from "./comparison";
import { Scatter, Gallery, Chart, Icon, Picker } from "./charts";
import {
  Interpolate,
  Generate,
  Architecture,
  Dataset,
  Analysis,
  Reports,
} from "./views";
const nav = [
  "نمای کلی",
  "مجموعه داده",
  "معماری مدل",
  "آموزش مدل",
  "فضای نهفته",
  "تحلیل ریاضی",
  "تولید تصویر",
  "درون‌یابی",
  "گزارش آزمایش‌ها",
  "مقایسهٔ مدل‌ها",
];
const icons = [
  LayoutDashboard,
  Database,
  Network,
  Activity,
  ChartScatter,
  SquareSigma,
  ImagePlus,
  Waypoints,
  FileChartColumn,
  GitCompareArrows,
];
const urls = [
  "overview",
  "dataset",
  "architecture",
  "training",
  "latent",
  "analysis",
  "generate",
  "interpolation",
  "experiments",
  "comparison",
];
function Metrics({ run }: Lab) {
  const m = run.analysis.metrics;
  return (
    <div className="metrics">
      {[
        {
          title: "دوره‌های آموزش",
          value: fa(run.metrics.length),
          color: "#49d9b6",
          icon: Layers,
          data: run.metrics.map((r) => r.epoch),
        },
        {
          title: "خطای بازسازی",
          value: fa(m.reconstruction, 2),
          color: "#75abff",
          icon: ScanLine,
          data: run.metrics.map((r) => r.validation.reconstruction),
        },
        {
          title: "واگرایی KL",
          value: fa(m.kl, 2),
          color: "#b397ff",
          icon: ChartNoAxesCombined,
          data: run.metrics.map((r) => r.validation.kl),
        },
        {
          title: "خطای کل",
          value: fa(m.total, 2),
          color: "#ffb266",
          icon: Activity,
          data: run.metrics.map((r) => r.validation.total),
        },
      ].map(({ title, value, color, icon: Symbol, data }, i) => {
        const min = Math.min(...data),
          range = Math.max(...data) - min || 1;
        const line = data
          .map((x, j) =>
            [
              (j * 96) / (data.length - 1 || 1),
              31 - ((x - min) * 27) / range,
            ].join(","),
          )
          .join(" ");
        return (
          <div
            key={i}
            className="card metric"
            title={i ? "اعتبارسنجی در بهترین دوره" : "تعداد دوره‌های تکمیل‌شده"}
          >
            <div>
              <span style={{ color, background: color + "17" }}>
                <Symbol size={18} />
              </span>
              {title}
            </div>
            <div>
              <strong>
                {value}
                {!i && <small> / {fa(run.config.epochs)}</small>}
              </strong>
              <svg
                width="88"
                height="35"
                viewBox="0 0 98 36"
                aria-hidden="true"
              >
                <defs>
                  <linearGradient id={"g" + i} x1="0" y1="0" x2="0" y2="1">
                    <stop stopColor={color} stopOpacity=".32" />
                    <stop offset="100%" stopColor={color} stopOpacity="0" />
                  </linearGradient>
                </defs>
                {i === 0 ? (
                  data.map((x, j) => (
                    <rect
                      key={j}
                      x={(j * 98) / data.length}
                      width={Math.max(1, 98 / data.length - 2)}
                      height={(x * 30) / data.length + 4}
                      y={32 - (x * 30) / data.length}
                      rx="1.3"
                      fill={color}
                      opacity={0.25 + j * 0.035}
                    />
                  ))
                ) : (
                  <>
                    <polygon
                      points={"0,36 " + line + " 96,36"}
                      fill={"url(#g" + i + ")"}
                    />
                    <polyline
                      points={line}
                      fill="none"
                      stroke={color}
                      strokeWidth="2"
                      strokeLinejoin="round"
                    />
                  </>
                )}
              </svg>
            </div>
          </div>
        );
      })}
    </div>
  );
}
function Content({ page, lab }: { page: number; lab: Lab }) {
  const { run } = lab,
    c = run.config;
  switch (page) {
    case 1:
      return <Dataset {...lab} />;
    case 2:
      return <Architecture {...lab} />;
    case 3:
      return (
        <>
          <Metrics {...lab} />
          <article className="card">
            <h2>وضعیت آموزش · تکمیل شده</h2>
            <p>
              تعداد دوره‌ها {fa(c.epochs)} · اندازهٔ دسته {fa(c.batch_size)} ·
              نرخ یادگیری {fa(c.learning_rate, 4)} · بذر {fa(c.seed)} · بهترین
              دوره {fa(run.best_epoch)}
            </p>
            <p>
              واگرایی KL هر بُعد در بهترین دوره{" "}
              <bdi dir="ltr">
                {run.analysis.metrics.per_dim
                  .map((n) => n.toFixed(3))
                  .join(" / ")}
              </bdi>
            </p>
          </article>
          <div className="training">
            <Chart {...lab} />
            <Gallery {...lab} />
          </div>
        </>
      );
    case 4:
      return (
        <>
          <Scatter lab={lab} large />
          <article className="card">
            <h2>راهنمای نمودار</h2>
            <p>
              برای جابه‌جایی، نمودار را بکشید. با انتخاب رنگ هر رقم، فقط نقاط آن
              کلاس دیده می‌شوند. با انتخاب هر نقطه، بازسازی و تصویر اصلی را
              بررسی کنید. بیضی‌ها گسترهٔ گاوسی برازش‌شده بر میانگین‌های
              اعتبارسنجی را در دو محور اول نشان می‌دهند.
            </p>
          </article>
        </>
      );
    case 5:
      return <Analysis {...lab} />;
    case 6:
      return <Generate {...lab} />;
    case 7:
      return <Interpolate lab={lab} />;
    case 8:
      return <Reports {...lab} />;
    default:
      return (
        <>
          <Metrics {...lab} />
          <div className="panels">
            <Scatter lab={lab} />
            <div className="stack">
              <Chart {...lab} />
              <Gallery {...lab} />
            </div>
          </div>
          <Interpolate lab={lab} compact />
        </>
      );
  }
}
function App() {
  const [page, change] = useState(() =>
    Math.max(0, urls.indexOf(location.hash.slice(1))),
  );
  const [toggle, menu] = useState(false),
    [help, guide] = useState(false);
  const [choice, choose] = useState("");
  const runs = useData<string[]>("/api/runs");
  const catalog = useData<Record<string, number>>("/api/models");
  const id = choice || runs.data?.[0],
    base = id ? "/api/" + id : "";
  const result = useData<Run>(base ? base + "/report" : ""),
    points = useData<Codes>(base ? base + "/points" : "");
  const run = result.data,
    codes = points.data;
  useEffect(() => {
    const f = () => {
      change(Math.max(0, urls.indexOf(location.hash.slice(1))));
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", f);
    return () => window.removeEventListener("hashchange", f);
  }, []);
  const name = page === 0 ? "نمای کلی آزمایش" : nav[page];
  const failure = result.error || points.error || runs.error;
  const title = run ? "MNIST · VAE-" + run.config.latent_dim + "D" : "MNIST";
  return (
    <div className={"app " + (toggle ? "toggle" : "")}>
      <div className="scrim" onClick={() => menu(false)} />
      <aside>
        <a className="brand" href="#overview">
          <svg
            width="39"
            height="42"
            viewBox="0 0 40 42"
            fill="none"
            aria-hidden="true"
          >
            <path fill="#44daba" d="M20 1 39 11 20 21 1 11Z" />
            <path
              d="m2 20 18 9.5L38 20M2 29l18 9.5L38 29"
              stroke="#44daba"
              strokeWidth="3.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <path d="m20 7 8 4-8 4-8-4z" fill="#122725" />
          </svg>
          <div>
            نهان‌کاو<span>NahanKav</span>
          </div>
        </a>
        <nav>
          {nav.map((item, i) => {
            const Symbol = icons[i];
            return (
              <div key={item}>
                {[0, 4, 8].includes(i) && (
                  <h3>
                    {i === 0
                      ? "محیط کار"
                      : i === 4
                        ? "کاوش و تحلیل"
                        : "گزارش‌ها"}
                  </h3>
                )}
                <a
                  className={page === i ? "active" : ""}
                  href={"#" + urls[i]}
                  aria-current={page === i ? "page" : undefined}
                  onClick={() => {
                    if (matchMedia("(max-width: 880px)").matches) menu(false);
                  }}
                >
                  <Symbol />
                  {item}
                </a>
              </div>
            );
          })}
        </nav>
        <div className="sidefoot">
          <button onClick={() => guide(true)}>
            <BookOpen size={18} />
            راهنمای استفاده
          </button>
          <div className="device">
            <Cpu size={20} />
            <div>
              محیط اجرا
              <span dir="ltr">{run ? "CPU · PyTorch " + run.torch : "—"}</span>
            </div>
            <i className={run ? "online" : ""} />
          </div>
        </div>
      </aside>
      <section className="workspace">
        <div className="top">
          <div className="crumb">
            <Icon name="نمایش یا بستن منو" click={() => menu(!toggle)}>
              <PanelRight />
            </Icon>
            <em /> <a href="#overview">داشبورد</a>
            <ChevronLeft size={14} />
            <span>{nav[page]}</span>
          </div>
          <div className="identity">
            <span className="status">
              <i className={run ? "online" : ""} />
              {run
                ? "آموزش تکمیل شد"
                : failure
                  ? "قطع ارتباط"
                  : "در انتظار داده"}
            </span>
            <em />
            {page === 9 ? (
              <bdi className="model">VAE · 2D / 3D</bdi>
            ) : (
              <div className="model">
                <Box size={17} />
                {run ? (
                  <Picker
                    label="آزمایش فعال"
                    value={run.id}
                    options={Object.fromEntries(
                      runs.data!.map((x) => {
                        const d = catalog.data?.[x];
                        if (!d) return [x, x === id ? title : x];
                        const suffix =
                          Object.values(catalog.data!).filter((v) => v === d)
                            .length > 1
                            ? " · " + x.slice(-6)
                            : "";
                        return [x, "MNIST · VAE-" + d + "D" + suffix];
                      }),
                    )}
                    onChange={choose}
                  />
                ) : (
                  title
                )}
              </div>
            )}
          </div>
        </div>
        <main>
          <div className="heading">
            <div>
              <h1>{name}</h1>
              {page === 9 ? (
                <p>دوبعدی و سه‌بعدی · داده‌های اعتبارسنجی یکسان</p>
              ) : (
                run && (
                  <p>
                    مدل خودرمزگذار واریانسی · داده‌های MNIST · بهترین دوره{" "}
                    {fa(run.best_epoch)}
                  </p>
                )
              )}
            </div>
            {page === 9 ? (
              <Button className="export" asChild>
                <a
                  href="/api/comparison/comparison.html"
                  download="comparison.html"
                >
                  <Download />
                  گزارش مقایسه
                </a>
              </Button>
            ) : (
              run &&
              page !== 8 && (
                <Button className="export" asChild>
                  <a
                    href={
                      base +
                      (run.has_report ? "/artifacts/research.html" : "/report")
                    }
                    download={run.id + (run.has_report ? ".html" : ".json")}
                  >
                    <Download />
                    دریافت گزارش
                  </a>
                </Button>
              )
            )}
          </div>
          {page === 9 ? (
            <Comparison />
          ) : run && codes ? (
            <Content
              key={run.id + page}
              page={page}
              lab={{ run, codes, base }}
            />
          ) : (
            <article className="card empty">
              {failure
                ? "اتصال به داده‌های آزمایش برقرار نشد."
                : runs.data?.length === 0
                  ? "هنوز تحلیلی ثبت نشده است."
                  : "در حال بارگذاری آزمایش…"}
              {(failure || runs.data?.length === 0) && (
                <Button variant="outline" onClick={() => location.reload()}>
                  بررسی دوباره
                </Button>
              )}
            </article>
          )}
        </main>
      </section>
      {help && <Help close={() => guide(false)} />}
    </div>
  );
}
function Help({ close }: { close: () => void }) {
  return (
    <dialog
      className="card detail"
      ref={(el) => {
        if (el && !el.open) el.showModal();
      }}
      onClose={close}
    >
      <header>
        <h2>راهنمای نهان‌کاو</h2>
        <Icon name="بستن" click={close}>
          <X />
        </Icon>
      </header>
      <p>
        کارت‌های خطا نتیجهٔ بهترین دوره روی اعتبارسنجی هستند. نمودارها تغییرات
        همهٔ دوره‌ها را نشان می‌دهند.
      </p>
      <p>
        در فضای نهفته، رنگ هر نقطه برچسب رقم است. یک نقطه را انتخاب کنید تا
        تصویر اصلی و بازسازی‌شده را ببینید. برای جابه‌جایی نمودار آن را بکشید.
      </p>
      <p>
        درون‌یابی، مسیر مستقیم میان دو مرکز پسین را رمزگشایی می‌کند. گزارش شامل
        تنظیمات، نتایج عددی و شناسهٔ مدل است.
      </p>
    </dialog>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
