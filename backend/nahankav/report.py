"""Portable scientific report from a completed and verified analysis."""

import base64
import csv
import io
import json
from itertools import combinations

import numpy as np
import torch
from PIL import Image
from scipy.stats import chi2

from .analysis import load_model
from .dataset import RUNS, datasets, digest, loader, save_json


def csv_file(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def grid(imgs, cols):
    n = len(imgs)
    sheet = Image.new("L", (cols * 30, (n // cols) * 30))
    for j, x in enumerate(imgs):
        sheet.paste(
            Image.fromarray((x.squeeze().numpy() * 255).round().astype("uint8")),
            (j % cols * 30 + 1, j // cols * 30 + 1),
        )
    b = io.BytesIO()
    sheet.save(b, format="PNG")
    return (
        '<img alt="خروجی تصویری آزمایش" src="data:image/png;base64,'
        + base64.b64encode(b.getvalue()).decode()
        + '">'
    )


def diagnostic(fit, val):
    """Squared Mahalanobis Q-Q for a Gaussian fitted to the training split."""
    residual = val - fit.mean(0)
    d2 = np.sort((residual * np.linalg.solve(np.cov(fit.T), residual.T).T).sum(1))
    probs = np.arange(1, 100) / 100
    return chi2.ppf(probs, val.shape[1]), np.quantile(d2, probs)


def qqplot(q, empirical):
    top = max(q.max(), empirical.max())
    pts = " ".join(
        f"{12 + 166 * x / top:.1f},{178 - 166 * y / top:.1f}"
        for x, y in zip(q, empirical, strict=True)
    )
    return f'<svg viewBox="0 0 190 190"><path d="M12,12V178H178 M12,178L178,12" stroke="#859292" fill="none"/><polyline fill="none" stroke="#008177" stroke-width="2.2" points="{pts}"/><text x="20" y="15" font-size="12">{top:.1f}</text></svg>'


@torch.inference_mode()
def report(path):
    meta = json.loads((path / "run.json").read_text())
    stats = json.loads((path / "analysis.json").read_text())
    if (
        stats["checkpoint"] != meta["checkpoint"]
        or digest(path / "codes.npz") != stats["codes_sha256"]
    ):
        raise ValueError("Inconsistent artifacts")
    config = meta["config"]
    torch.set_num_threads(config["threads"])
    net = load_model(path, meta)
    seed = stats["sampling_seed"]
    parts = datasets()
    with np.load(path / "codes.npz") as data:
        mu = data["mu"]
        y = data["labels"]
        ids = data["ids"]
    x, labels, index = parts["validation"].tensors
    np.testing.assert_array_equal(index.numpy(), ids)
    np.testing.assert_array_equal(labels.numpy(), y)
    train = parts["train"]
    train_mu = (
        torch.cat([net.encode(b)[0] for b, _, _ in loader(train, 512)]).double().numpy()
    )
    train_y = train.tensors[1].numpy()
    pairs = sorted(
        (stats["euclidean"][i][j], i, j, stats["mahalanobis"][i][j])
        for i, j in combinations(range(10), 2)
    )
    csv_file(
        path / "distances.csv", ["euclidean", "first", "second", "mahalanobis"], pairs
    )
    csv_file(
        path / "metrics.csv",
        ["epoch", "train_total", "validation_total", "validation_bce", "validation_kl"],
        [
            (
                m["epoch"],
                m["train"]["total"],
                m["validation"]["total"],
                m["validation"]["reconstruction"],
                m["validation"]["kl"],
            )
            for m in meta["metrics"]
        ],
    )

    def decode(z):
        return net.decode(torch.as_tensor(z, dtype=torch.float32)).sigmoid()

    v = stats["metrics"]
    html = f"""<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>گزارش پژوهش نهان‌کاو</title>
<style>body{{margin:3em auto;max-width:920px;padding:0 18px;font:16px/2 Tahoma,sans-serif;color:#212935}}h1,h2{{color:#08665c;line-height:1.55}}h2{{margin:1.7em 0 .4em}}code,bdi{{direction:ltr;unicode-bidi:isolate;overflow-wrap:anywhere}}table{{border-collapse:collapse;font-size:14px;width:100%;text-align:center;white-space:nowrap}}td,th{{padding:7px;border:1px solid #d5dadf}}th{{background:#ebf7f4}}div{{overflow:auto}}article{{break-inside:avoid}}img{{display:block;width:100%;margin:auto;border-radius:8px}}section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px}}figure{{margin:0;text-align:center}}figure svg{{display:block;width:100%}}@media print{{body{{margin:0}}}}</style>
<h1>نهان‌کاو | هندسهٔ فضای نهفتهٔ ارقام</h1>
<p>آزمایش <code>{path.name}</code> · بذر آموزش {config["seed"]} · بُعد نهفته {net.d} · بهترین دوره {meta["best_epoch"]} از {config["epochs"]}</p>
<h2>روش و مبانی ریاضی</h2>
<p>مدل با {len(train):,} تصویر و بدون استفاده از برچسب در تابع هزینه آموزش دید. از {len(y):,} تصویر اعتبارسنجی برای انتخاب دوره و تحلیل استفاده شد. داده‌های آزمون وارد محاسبات این گزارش نشدند. برچسب‌ها برای تقسیم متناسب داده و تحلیل پس از آموزش به کار رفتند.</p>
<p>رمزگذار دو لایه با ۲۵۶ و ۱۲۸ واحد و فعال‌ساز ReLU دارد. میانگین و لگاریتم واریانس از دو خروجی مستقل به دست می‌آیند. رمزگشا همین ابعاد را با ترتیب معکوس طی می‌کند. اندازهٔ دسته {config["batch_size"]} و نرخ یادگیری آدم {config["learning_rate"]} بود.</p>
<code>z = μ + exp(½ log σ²) ⊙ ε, ε ∼ N(0,I)</code>
<p>برای هر تصویر، مجموع خطای آنتروپی متقاطع دودویی پیکسل‌های خاکستری با واگرایی از پیشین نرمال استاندارد جمع شد. این هدف با داده‌های خاکستری تقریب آموزشی است. در ارزیابی، یک نمونهٔ پسین با نویز ثابت بین دوره‌ها به کار رفت.</p>
<p>خطای کل از {meta["metrics"][0]["validation"]["total"]:.3f} در دورهٔ اول به {v["total"]:.3f} در دورهٔ منتخب رسید. سهم بازسازی {v["reconstruction"]:.3f} و سهم واگرایی {v["kl"]:.3f} بود.</p>
<h2>آیا رمزگشا از کد تصویر استفاده می‌کند؟</h2>
<p>خطای میانگین مربعات پیکسلی با مرکز پسین {stats["reconstruction_mse"]:.5f} و با جابه‌جایی کدها {stats["shuffled_mse"]:.5f} بود. مقایسه با جابه‌جایی واحد برای تشخیص فروپاشی جزئی هر محور کافی نیست. ردیف بالا نخستین نمونهٔ هر رقم در ترتیب اعتبارسنجی و ردیف پایین بازسازی همان نمونه‌هاست. ارقام از چپ به راست از صفر تا نه هستند.</p>"""
    first = [np.flatnonzero(y == k)[0] for k in range(10)]
    html += grid(torch.cat([x[first], decode(mu[first])]), 10)
    html += f"""<h2>جدایی و هم‌پوشانی</h2><p>همهٔ اندازه‌گیری‌ها در مختصات اصلی میانگین‌های پسین انجام شدند. سیلوئت برچسبی {stats["silhouette"]:.3f} بود. به‌طور میانگین {100 * stats["overlap"]:.2f}٪ از ده همسایهٔ نزدیک هر نقطه برچسب دیگری داشتند. این دو عدد نشان می‌دهند که برچسب‌ها کاملاً از هم جدا نشده‌اند.</p>
<h2>پراکندگی و برازش گاوسی</h2><p>میانگین‌ها و واریانس‌های زیر متعلق به مرکزهای پسین روی اعتبارسنجی هستند. برای سنجش پوشش، گاوسی هر کلاس روی مرکزهای آموزش برازش شد. ستون آخر سهم نمونه‌های اعتبارسنجی در ناحیهٔ اسمی ۹۵٪ است.</p><div><table><tr><th>رقم</th><th>تعداد</th><th>مرکز</th><th>واریانس</th><th>سیلوئت</th><th>پوشش</th></tr>"""
    figs = []
    for k, c in enumerate(stats["classes"]):
        html += f"""<tr><td>{k}</td><td>{c["count"]}</td><td><bdi>{np.round(c["center"], 3)}</bdi></td><td><bdi>{np.round(c["variance"], 3)}</bdi></td><td><bdi>{c["silhouette"]:.3f}</bdi></td><td>{c["coverage"]:.2%}</td></tr>"""
        figs.append(
            f"<figure>رقم {k}"
            + qqplot(*diagnostic(train_mu[train_y == k], mu[y == k]))
            + "</figure>"
        )
    html += (
        "</table></div><p>محور افقی، چندک نظری کای‌دو و محور عمودی، چندک تجربی مربع فاصلهٔ ماهالانوبیس است. هر نمودار از صفر تا عدد درج‌شده مقیاس‌بندی شده است. انحراف از قطر، تفاوت توزیع شعاعی را نشان می‌دهد. انطباق شعاعی به‌تنهایی نرمال بودن چندمتغیره را ثابت نمی‌کند.</p><section>"
        + "".join(figs)
        + "</section>"
    )
    html += "<h2>فاصلهٔ مراکز</h2><p>سه جفت نزدیک و سه جفت دور بر پایهٔ فاصلهٔ اقلیدسی در جدول آمده‌اند. معیار ماهالانوبیس از کوواریانس تجمیعی درون‌کلاسی استفاده می‌کند. فاصلهٔ مراکز اندازهٔ هم‌پوشانی نیست.</p><table><tr><th>جفت رقم</th><th>اقلیدسی</th><th>ماهالانوبیس</th></tr>"
    for dist, i, j, md in pairs[:3] + pairs[-3:]:
        html += f"<tr><td>{i} و {j}</td><td>{dist:.3f}</td><td>{md:.3f}</td></tr>"
    html += "</table><h2>درون‌یابی خطی</h2><p>برای هر جفت، ۲۵ مسیر بین نخستین ۲۵ نمونهٔ هر کلاس محاسبه شد. مسیر اول از چپ به راست نمایش داده می‌شود. در هر مسیر ده گام برابر در فضای نهفته داریم. طول مسیر، مجموع نرم اقلیدسی تغییر تصویرهای متوالی در فضای ۷۸۴ پیکسلی است.</p>"
    paths = []
    for a, b in [(0, 1), (3, 8), (4, 9), (5, 6)]:
        ia, ib = [np.flatnonzero(y == q)[:25] for q in (a, b)]
        z = mu[ia, None] + np.linspace(0, 1, 11)[None, :, None] * (
            mu[ib, None] - mu[ia, None]
        )
        imgs = decode(z.reshape(-1, net.d)).reshape(25, 11, 28, 28)
        steps = imgs.flatten(2).diff(dim=1).norm(dim=2).numpy()
        length = steps.sum(1)
        paths.append(
            {
                "pair": [a, b],
                "source_ids": ids[ia].tolist(),
                "target_ids": ids[ib].tolist(),
                "pixel_steps": steps.tolist(),
            }
        )
        html += (
            f"<article><h3>از {a} به {b}</h3>"
            + grid(imgs[0], 11)
            + f"<p>میانگین طول مسیر {length.mean():.2f} با انحراف معیار {length.std(ddof=1):.2f} بود. در مسیر اول، اندازهٔ گام‌های تصویری بین {steps[0].min():.2f} و {steps[0].max():.2f} بود.</p></article>"
        )
    save_json(path / "paths.json", paths)
    html += f"<h2>نمونه‌گیری از پیشین</h2><p>۴۰ خروجی میانگین رمزگشا از نمونه‌های مستقل نرمال استاندارد با بذر {seed}، بدون گزینش تصویری. کیفیت یا هویت رقم‌ها با طبقه‌بند مستقل سنجیده نشده است.</p>"
    html += grid(
        decode(torch.randn((40, net.d), generator=torch.Generator().manual_seed(seed))),
        10,
    )
    html += f"<h2>محدودیت‌ها و ادامهٔ پژوهش</h2><p>این گزارش به یک اجرا و همان بخش اعتبارسنجی مورد استفاده برای انتخاب مدل محدود است. برای مقایسهٔ ابعاد نهفته، چند بذر مستقل و یک ارزیابی نهایی روی آزمون لازم است. طول مسیر پیکسلی معیاری مستقیم برای شباهت ادراکی نیست.</p><code>SHA-256 {meta['checkpoint']}</code></html>"
    (path / "research.html").write_text(html, encoding="utf-8")
    print(path, pairs[:1], pairs[-1:])


if __name__ == "__main__":
    report(max(p.parent for p in RUNS.glob("vae-*/analysis.json")))
