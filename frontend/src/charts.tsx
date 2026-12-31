import { useEffect, useState, useRef } from "react";
import {
  Maximize2,
  Minimize2,
  Plus,
  Minus,
  Scan,
  ChevronDown,
  Shuffle,
  X,
} from "lucide-react";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
} from "recharts";
import { Button } from "@/components/ui/button";
import { colors, digits, fa, vector, type Lab, type Metric } from "./data";

export function Picker({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: Record<string, string>;
  onChange: (s: string) => void;
}) {
  return (
    <div className="picker">
      <select
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        {Object.entries(options).map(([k, v]) => (
          <option key={k} value={k}>
            {v}
          </option>
        ))}
      </select>
      <ChevronDown size={14} />
    </div>
  );
}
export function Icon({
  name,
  click,
  children,
}: {
  name: string;
  click: () => void;
  children: React.ReactNode;
}) {
  return (
    <Button
      variant="ghost"
      size="icon-sm"
      aria-label={name}
      title={name}
      onClick={click}
    >
      {children}
    </Button>
  );
}
export function Chart({ run }: Lab) {
  return (
    <Curves
      first={run.metrics.map((r) => r.train)}
      second={run.metrics.map((r) => r.validation)}
    />
  );
}
export function Curves({
  first,
  second,
  comparison = false,
}: {
  first: Metric[];
  second: Metric[];
  comparison?: boolean;
}) {
  const names = comparison ? ["دوبعدی", "سه‌بعدی"] : ["آموزش", "اعتبارسنجی"];
  const [metric, set] = useState<Exclude<keyof Metric, "per_dim">>("total");
  const rows = first.map((r, i) => ({
    x: i + 1,
    t: r[metric],
    v: second[i][metric],
  }));
  return (
    <article className="card curve">
      <header>
        <h2>{comparison ? "روند اعتبارسنجی" : "روند آموزش"}</h2>
        <Picker
          label="معیار آموزش"
          value={metric}
          options={{
            total: "خطای کل",
            reconstruction: "بازسازی",
            kl: "واگرایی KL",
          }}
          onChange={(s) => set(s as typeof metric)}
        />
      </header>
      <div className="plot" dir="ltr">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart
            data={rows}
            margin={{ left: -24, right: 12, top: 10, bottom: -5 }}
          >
            <defs>
              {["#46dbba", "#a58aff"].map((c, i) => (
                <linearGradient
                  key={i}
                  id={"grad" + i}
                  x1="0"
                  x2="0"
                  y1="0"
                  y2="1"
                >
                  <stop offset="0%" stopColor={c} stopOpacity={0.24} />
                  <stop offset="100%" stopColor={c} stopOpacity={0.008} />
                </linearGradient>
              ))}
            </defs>
            <CartesianGrid
              stroke="#31343c"
              vertical={false}
              strokeDasharray="3 4"
            />
            <XAxis
              dataKey="x"
              axisLine={false}
              tickLine={false}
              ticks={[
                ...new Set([
                  1,
                  ...[1, 2, 3, 4].map((t) =>
                    Math.max(1, Math.round((t * rows.length) / 4)),
                  ),
                ]),
              ]}
              tickFormatter={(x) => fa(x)}
              tickMargin={8}
            />
            <YAxis
              axisLine={false}
              tickLine={false}
              domain={["auto", "auto"]}
              tickFormatter={(x) => fa(x, metric === "kl" ? 1 : 0)}
            />
            <Tooltip
              contentStyle={{
                background: "#1a1e24",
                border: "1px solid #373d46",
                borderRadius: 8,
                direction: "rtl",
              }}
              labelFormatter={(v) => "دوره " + fa(Number(v))}
              formatter={(v) => fa(Number(v), 2)}
            />
            <Area
              isAnimationActive={false}
              type="monotone"
              dataKey="t"
              name={names[0]}
              fill="url(#grad0)"
              stroke="#46dbba"
              strokeWidth={2.3}
            />
            <Area
              isAnimationActive={false}
              type="monotone"
              dataKey="v"
              name={names[1]}
              fill="url(#grad1)"
              stroke="#ac90ff"
              strokeWidth={2.1}
              strokeDasharray="5 3"
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div className="series">
        <span>
          <i />
          {names[0]}
        </span>
        <span>
          <i />
          {names[1]}
        </span>
      </div>
    </article>
  );
}

export function Sample({
  lab,
  index,
  close,
}: {
  lab: Lab;
  index: number;
  close: () => void;
}) {
  const { codes, base } = lab;
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    dialog.current?.showModal();
  }, []);
  return (
    <dialog ref={dialog} onClose={close} className="card detail">
      <header>
        <h2>
          نمونهٔ {fa(codes.ids[index])} · رقم {fa(codes.labels[index])}
        </h2>
        <Icon name="بستن" click={close}>
          <X />
        </Icon>
      </header>
      <div className="duo">
        {["original", "mean", "sampled"].map((kind, i) => (
          <figure key={kind}>
            <img alt="" src={base + "/image/" + index + "?kind=" + kind} />
            <figcaption>
              {["اصلی", "بازسازی میانگین", "بازسازی تصادفی"][i]}
            </figcaption>
          </figure>
        ))}
      </div>
      {["میانگین پسین", "واریانس پسین", "نمونهٔ پسین"].map((t, i) => (
        <p key={t}>
          {t}
          <bdi dir="ltr">
            {vector([codes.mu, codes.variance, codes.sampled][i][index])}
          </bdi>
        </p>
      ))}
    </dialog>
  );
}

export function Gallery(lab: Lab) {
  const [start, set] = useState(0),
    [index, pick] = useState(-1);
  const indices = Array.from(
    { length: 5 },
    (_, i) => (i + start) % lab.codes.ids.length,
  );
  return (
    <article className="card gallery">
      <header>
        <h2>بازسازی تصاویر</h2>
        <Icon
          name="نمایش نمونه‌های دیگر"
          click={() => set((start + 5) % lab.codes.ids.length)}
        >
          <Shuffle />
        </Icon>
      </header>
      {["original", "mean"].map((kind, j) => (
        <div key={kind} className="images">
          <span>{j ? "بازسازی" : "اصلی"}</span>
          {indices.map((i) => (
            <button key={i} onClick={() => pick(i)}>
              <img
                alt={"رقم " + fa(lab.codes.labels[i])}
                src={lab.base + "/image/" + i + "?kind=" + kind}
              />
            </button>
          ))}
        </div>
      ))}
      {index >= 0 && <Sample lab={lab} index={index} close={() => pick(-1)} />}
    </article>
  );
}

type Mode = "mu" | "sampled" | "pca" | "orbit";
const startAngle = [0.6, 0.34];
function projection([yaw, pitch]: number[]) {
  const c = Math.cos(yaw),
    s = Math.sin(yaw),
    u = Math.cos(pitch),
    v = Math.sin(pitch);
  return ([x, y, z]: number[]) => {
    const depth = -s * x + c * z;
    return [c * x + s * z, u * y - v * depth, v * y + u * depth];
  };
}
export function Scatter({ lab, large = false }: { lab: Lab; large?: boolean }) {
  const { codes, run } = lab;
  const [mode, setMode] = useState<Mode>("mu"),
    [digit, filter] = useState(-1),
    [zoom, scale] = useState(1),
    [expanded, expand] = useState(false),
    [index, pick] = useState(-1),
    [ellipse, show] = useState(false);
  const [pan, move] = useState([0, 0]);
  const [hover, tip] = useState<number[]>([]);
  const orbit = mode === "orbit";
  const [angles, rotate] = useState(startAngle);
  const points = mode === "orbit" ? codes.mu : codes[mode]!;
  const canvas = useRef<HTMLCanvasElement>(null);
  const coords = useRef<number[][]>([]);
  const drag = useRef<number[] | null>(null);
  useEffect(() => {
    const el = canvas.current!,
      ctx = el.getContext("2d")!;
    const draw = () => {
      const w = el.clientWidth,
        h = el.clientHeight,
        r = window.devicePixelRatio || 1;
      el.width = w * r;
      el.height = h * r;
      ctx.scale(r, r);
      const k = Math.min((w - 55) / 6.8, (h - 38) / 6.4) * zoom;
      const x = (n: number) => w / 2 + pan[0] + k * n + 9,
        y = (n: number) => h / 2 + pan[1] - k * n - 9;
      ctx.font = '11px "JetBrains Mono Variable",monospace';
      ctx.textAlign = "center";
      ctx.fillStyle = "#939ba8";
      ctx.lineWidth = 0.8;
      const project = projection(angles);
      if (orbit) {
        const unit = [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
        ];
        const line = (from: number[], to: number[]) => {
          const [a, b] = project(from),
            [c, d] = project(to);
          ctx.beginPath();
          ctx.moveTo(x(a), y(b));
          ctx.lineTo(x(c), y(d));
          ctx.stroke();
        };
        ctx.strokeStyle = "#393f49";
        for (let j = -2; j <= 2; j++) {
          line([j, -2, -2], [j, -2, 2]);
          line([-2, -2, j], [2, -2, j]);
        }
        for (const [idx, axis] of unit.entries()) {
          const color = ["#58dec9", "#ffbb78", "#c2aaff"][idx];
          ctx.strokeStyle = color;
          ctx.fillStyle = color;
          const end = axis.map((a) => a * 2.7);
          line([0, 0, 0], end);
          const [u, v] = project(end);
          ctx.fillText("z" + (idx + 1), x(u) + 6, y(v) - 6);
        }
      } else
        for (let j = -20; j <= 20; j++) {
          const a = x(j),
            b = y(j);
          ctx.setLineDash(j ? [3, 4] : []);
          ctx.strokeStyle = j ? "#373b42" : "#545a64";
          if (a >= 34 && a < w - 6) {
            ctx.fillText(String(j), a, h - 10);
            ctx.beginPath();
            ctx.moveTo(a, 8);
            ctx.lineTo(a, h - 30);
            ctx.stroke();
          }
          if (b > 8 && b < h - 30) {
            ctx.fillText(String(j), 16, b + 3);
            ctx.beginPath();
            ctx.moveTo(34, b);
            ctx.lineTo(w - 6, b);
            ctx.stroke();
          }
        }
      ctx.setLineDash([]);
      ctx.save();
      ctx.beginPath();
      ctx.rect(34, 8, w - 40, h - 38);
      ctx.clip();
      coords.current = points
        .map((point, i) => {
          const [a, b, c] = orbit ? project(point) : point;
          return [x(a), y(b), i, orbit ? c : 0];
        })
        .filter(
          ([a, b, i]) =>
            (digit < 0 || codes.labels[i] === digit) &&
            a > 33 &&
            a < w - 5 &&
            b > 7 &&
            b < h - 29,
        );
      if (orbit) coords.current.sort((l, r) => l[3] - r[3]);
      ctx.globalAlpha = 0.76;
      for (const [a, b, i, depth] of coords.current) {
        if (orbit)
          ctx.globalAlpha = Math.max(0.24, Math.min(0.94, 0.59 + depth * 0.14));
        ctx.fillStyle = colors[codes.labels[i]];
        ctx.beginPath();
        ctx.arc(a, b, Math.min(3, 1.7 * Math.sqrt(zoom)), 0, 2 * Math.PI);
        ctx.fill();
      }
      if (mode === "mu" && ellipse)
        run.analysis.classes.forEach(({ center, cov }, i) => {
          if (digit >= 0 && digit !== i) return;
          const [[a, b], [, c]] = cov,
            angle = Math.atan2(2 * b, a - c) / 2,
            m = (a + c) / 2,
            d = Math.hypot((a - c) / 2, b);
          ctx.strokeStyle = colors[i];
          ctx.lineWidth = 1.7;
          ctx.beginPath();
          ctx.ellipse(
            x(center[0]),
            y(center[1]),
            k * Math.sqrt(5.991 * (m + d)),
            k * Math.sqrt(5.991 * Math.max(m - d, 0)),
            -angle,
            0,
            Math.PI * 2,
          );
          ctx.stroke();
        });
      ctx.restore();
    };
    const ob = new ResizeObserver(draw);
    ob.observe(el);
    draw();
    const esc = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !document.querySelector("dialog[open]"))
        expand(false);
    };
    window.addEventListener("keydown", esc);
    return () => {
      ob.disconnect();
      window.removeEventListener("keydown", esc);
    };
  }, [
    points,
    mode,
    codes,
    digit,
    zoom,
    expanded,
    ellipse,
    run,
    pan,
    angles,
    orbit,
  ]);
  const nearest = (e: React.PointerEvent) => {
    const box = e.currentTarget.getBoundingClientRect();
    let best = 100,
      result: number[] = [];
    for (const p of coords.current) {
      const dist =
        (p[0] - e.clientX + box.left) ** 2 + (p[1] - e.clientY + box.top) ** 2;
      if (dist < best) {
        result = p;
        best = dist;
      }
    }
    return result;
  };
  const reset = () => {
    rotate(startAngle);
    scale(0.52);
    move([0, 0]);
  };
  return (
    <article
      className={
        "card scatter " + (large ? "large " : "") + (expanded ? "expanded" : "")
      }
    >
      <header>
        <h2>توزیع فضای نهفته</h2>
        <div className="tools">
          <Picker
            label="نوع مختصات"
            value={mode}
            options={{
              mu: "میانگین پسین",
              sampled: "نمونهٔ پسین",
              ...(codes.pca ? { orbit: "چرخش سه‌بعدی", pca: "PCA" } : {}),
            }}
            onChange={(s) => {
              setMode(s as Mode);
              reset();
              if (s === "orbit") scale(1);
            }}
          />
          <Icon
            name={expanded ? "خروج از تمام صفحه" : "تمام صفحه"}
            click={() => {
              expand(!expanded);
              reset();
            }}
          >
            {expanded ? <Minimize2 /> : <Maximize2 />}
          </Icon>
        </div>
      </header>
      <div className="sub">
        {fa(
          digit === -1 ? codes.ids.length : run.analysis.classes[digit].count,
        )}{" "}
        نمونهٔ اعتبارسنجی
        {orbit
          ? " · برای چرخش بکشید"
          : mode === "pca"
            ? " · واریانس حفظ‌شده در آموزش " +
              fa(100 * run.analysis.explained!.reduce((a, b) => a + b, 0), 1) +
              "٪"
            : codes.pca
              ? " · دو بُعد نخست"
              : ""}
      </div>
      <div className="space" dir="ltr">
        <canvas
          ref={canvas}
          tabIndex={orbit ? 0 : undefined}
          onKeyDown={(e) => {
            if (orbit && e.key.startsWith("Arrow")) {
              e.preventDefault();
              rotate(([a, b]) => [
                a +
                  (e.key === "ArrowLeft"
                    ? -0.1
                    : e.key === "ArrowRight"
                      ? 0.1
                      : 0),
                b +
                  (e.key === "ArrowDown"
                    ? -0.1
                    : e.key === "ArrowUp"
                      ? 0.1
                      : 0),
              ]);
            }
          }}
          aria-label={
            orbit
              ? "چرخش میانگین‌های پسین با کلیدهای جهت"
              : mode === "pca"
                ? "دو مؤلفهٔ اصلی"
                : "فضای نهفته، محور افقی بعد اول و محور عمودی بعد دوم"
          }
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            drag.current = [e.clientX, e.clientY, ...(orbit ? angles : pan)];
          }}
          onPointerMove={(e) => {
            const d = drag.current;
            if (d) {
              if (orbit)
                rotate([
                  d[2] + (e.clientX - d[0]) * 0.009,
                  d[3] + (e.clientY - d[1]) * 0.009,
                ]);
              else move([d[2] + e.clientX - d[0], d[3] + e.clientY - d[1]]);
              tip([]);
            } else tip(nearest(e));
          }}
          onPointerLeave={() => tip([])}
          onPointerCancel={() => (drag.current = null)}
          onPointerUp={(e) => {
            const d = drag.current;
            drag.current = null;
            if (d && Math.hypot(d[0] - e.clientX, d[1] - e.clientY) < 4) {
              const p = nearest(e);
              if (p.length) pick(p[2]);
            }
          }}
        />
        <div className="zoom">
          <Icon name="بزرگ‌نمایی" click={() => scale(Math.min(6, zoom * 1.35))}>
            <Plus />
          </Icon>
          <Icon
            name="کوچک‌نمایی"
            click={() => scale(Math.max(0.45, zoom / 1.35))}
          >
            <Minus />
          </Icon>
          <Icon name="نمایش همهٔ نقاط" click={reset}>
            <Scan />
          </Icon>
        </div>
        {hover.length > 0 && (
          <div className="tip" style={{ left: hover[0], top: hover[1] }}>
            <img src={lab.base + "/image/" + hover[2]} alt="" />
            {vector(points[hover[2]])}
          </div>
        )}
      </div>
      <div className="legend">
        {digits.map((i) => (
          <button
            key={i}
            aria-pressed={digit === i}
            aria-label={"رقم " + fa(i)}
            style={{ opacity: digit === -1 || digit === i ? 1 : 0.36 }}
            onClick={() => filter(digit === i ? -1 : i)}
          >
            <i style={{ background: colors[i] }} />
            {fa(i)}
          </button>
        ))}
      </div>
      {(large || expanded) && (
        <div className="foot">
          <label>
            <input
              type="checkbox"
              disabled={mode !== "mu"}
              checked={ellipse && mode === "mu"}
              onChange={() => show(!ellipse)}
            />{" "}
            بیضی گاوسی ۹۵٪
          </label>
          <Button
            variant="outline"
            size="sm"
            onClick={() => pick(digit < 0 ? 0 : codes.labels.indexOf(digit))}
          >
            بررسی نمونه
          </Button>
        </div>
      )}
      {index >= 0 && <Sample lab={lab} index={index} close={() => pick(-1)} />}
    </article>
  );
}
