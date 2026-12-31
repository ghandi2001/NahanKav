"""Printable Persian comparison. Both exports are fully offline."""

from html import escape


def table(headers, rows):
    head = "".join(f"<th>{t}</th>" for t in headers)
    body = "".join(
        "<tr>" + "".join(f"<td><bdi>{t}</bdi></td>" for t in row) + "</tr>"
        for row in rows
    )
    return (
        f"<div><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def render(data, images):
    a, b = data["models"]
    cfg = data["common"]
    metrics = [
        ("پارامترها", "parameters", 0),
        ("بهترین دوره", "best_epoch", 0),
        ("بازسازی · BCE", "reconstruction", 3),
        ("واگرایی KL", "kl", 3),
        ("خطای کل", "total", 3),
        ("میانگین خطای کل با نمونه‌های تازه", "mc_total", 3),
        ("خطای مربعی پیکسل · MSE", "mse", 5),
        ("سیلوئت", "silhouette", 4),
        ("سهم همسایه‌های ناهم‌کلاس", "mix", 4),
        ("پوشش ناحیهٔ ۹۵٪", "coverage", 4),
    ]
    scores = table(
        ["سنجه", "دوبعدی", "سه‌بعدی", "تغییر از ۲ به ۳"],
        [
            [title, f"{a[k]:.{p}f}", f"{b[k]:.{p}f}", f"{b[k] - a[k]:+.{p}f}"]
            for title, k, p in metrics
        ],
    )
    axes = table(
        ["مدل", "محور", "واریانس مراکز", "KL", "تغییر MSE با جابه‌جایی"],
        [
            [
                m["d"],
                j + 1,
                f"{m['variance'][j]:.3f}",
                f"{kl:.3f}",
                f"{m['axis_delta'][j]:+.5f}",
            ]
            for m in (a, b)
            for j, kl in enumerate(m["per_dim"])
        ],
    )
    digits = table(
        ["رقم", "تعداد", "MSE دو بُعد", "MSE سه بُعد", "اختلاط دو بُعد", "اختلاط سه بُعد"],
        [
            [
                j,
                u["count"],
                f"{u['mse']:.5f}",
                f"{v['mse']:.5f}",
                f"{u['mix']:.2%}",
                f"{v['mix']:.2%}",
            ]
            for j, (u, v) in enumerate(zip(a["classes"], b["classes"], strict=True))
        ],
    )
    paths = table(
        ["مسیر", "تعداد", "طول دوبعدی", "طول سه‌بعدی"],
        [
            [
                f"{p['digits'][0]} → {p['digits'][1]}",
                p["n"],
                *[f"{v:.2f}" for v in p["length"]],
            ]
            for p in data["paths"]
        ],
    )
    pairs = []
    for j in (2, 3):
        ranked = sorted(data["distances"], key=lambda row: row[j])
        for title, row in [("نزدیک‌ترین", ranked[0]), ("دورترین", ranked[-1])]:
            pairs.append(
                [j, title, f"{row[0]} و {row[1]}", f"{row[j]:.3f}", f"{row[j + 2]:.3f}"]
            )
    extrema = table(["بُعد", "رتبهٔ اقلیدسی", "ارقام", "اقلیدسی", "ماهالانوبیس"], pairs)
    lo, hi = data["bootstrap95"]
    n = data["n"]
    wins = data["wins"]
    count = sum(
        v["mse"] < u["mse"] for u, v in zip(a["classes"], b["classes"], strict=True)
    )
    labels = "".join(
        f"<p><code>{escape(m['run'])} · SHA-256 {m['checkpoint']}</code></p>"
        for m in (a, b)
    )
    return f"""<h2>مقایسهٔ خودرمزگذار واریانسی دوبعدی و سه‌بعدی</h2>
<p>در این دو اجرا، خطای کل اعتبارسنجی با افزودن یک بُعد از {a["total"]:.3f} به {b["total"]:.3f} رسید. تغییر خطای بازسازی و تغییر واگرایی علامت‌دار در رابطهٔ زیر آمده‌اند.</p>
<code dir="ltr">ΔL = ΔBCE + ΔKL = {b["reconstruction"] - a["reconstruction"]:+.3f} + ({b["kl"] - a["kl"]:+.3f}) = {b["total"] - a["total"]:+.3f}</code>
<p>ترتیب {n:,} تصویر اعتبارسنجی، تقسیم داده‌ها، بذر {cfg["seed"]}، بهینه‌ساز Adam، نرخ یادگیری {cfg["learning_rate"]}، اندازهٔ دسته {cfg["batch_size"]} و {cfg["epochs"]} دورهٔ آموزش روی پردازندهٔ مرکزی یکسان بودند. با تغییر بُعد، تعداد پارامترها و شکل نویز نیز تغییر می‌کنند. بهترین دوره برای هر مدل با کمینهٔ خطای کل اعتبارسنجی انتخاب شد.</p>
{scores}
<p>بازسازی و KL بر حسب نات برای هر تصویر گزارش شده‌اند. بازسازی مجموع آنتروپی متقاطع دودویی با هدف خاکستری است. خطای کل دوره از یک نمونهٔ پسین برای هر تصویر به دست آمد. برای بررسی حساسیت به نویز، پس از انتخاب مدل، محاسبه را با {data["draws"]} برداشت تازه از پسین با بذر {data["mc_seed"]} تکرار کردیم. انحراف معیار خطای کل بین برداشت‌ها به‌ترتیب {a["mc_sd"]:.3f} و {b["mc_sd"]:.3f} بود.</p>
<h3>بازسازی همان تصویرها</h3>
<p>در {wins:,} تصویر از {n:,} تصویر ({wins / n:.1%}) و در میانگین {count} کلاس از ۱۰ کلاس، مدل سه‌بعدی خطای مربعی پیکسلی کمتری داشت. این سنجه از رمزگشایی میانگین پسین محاسبه شد. اختلاف میانگین سه‌بعدی منهای دوبعدی <bdi>{data["mse_delta"]:+.5f}</bdi> بود. بازهٔ صدکی ۹۵٪ با {data["bootstrap_reps"]} بازنمونه‌گیری جفت‌شده از تصاویر با بذر {data["bootstrap_seed"]} برابر <bdi dir="ltr">[{lo:+.5f}, {hi:+.5f}]</bdi> است. این بازه برای دو مدل ثابت است و عدم قطعیت ناشی از آموزش دوباره یا انتخاب دوره را نمی‌سنجد.</p>
<p>از بالا به پایین، تصویر اصلی، بازسازی دوبعدی و بازسازی سه‌بعدی دیده می‌شود. در هر ستون نخستین نمونهٔ آن رقم در اعتبارسنجی انتخاب شده است. ترتیب ارقام از چپ به راست صفر تا نه است.</p>
{images}{digits}
<h3>آیا رمزگشا به محور سوم حساس است؟</h3>
<p>مختصات هر محور از میانگین‌های پسین را جداگانه با یک جایگشت ثابت با بذر {data["permutation_seed"]} بین تصویرها جابه‌جا کردیم. سایر مختصات ثابت ماندند. تغییر مثبت به معنی افزایش خطاست. جایگشت ممکن است نقاط کم‌تراکم بسازد. محورهای دو مدل مستقلاً یاد گرفته شده‌اند و هم‌معنا فرض نشده‌اند.</p>
{axes}
<h3>هندسهٔ کلاس‌ها</h3>
<p>سیلوئت و سهم برچسب‌های متفاوت در میان ده همسایهٔ نزدیک بر مبنای همهٔ ابعاد میانگین‌های پسین محاسبه شدند. دو مؤلفهٔ اصلی برازش‌شده بر مراکز پسین داده‌های آموزش، {sum(b["explained"]):.2%} از واریانس سه‌بعدی را حفظ کردند. تصویر دوبعدی همهٔ هندسه را نشان نمی‌دهد.</p>
<p>همبستگی رتبه‌ای اسپیرمن بین دو مدل برای ۴۵ فاصلهٔ اقلیدسی {data["ranks"][0]:.3f} و برای فاصله‌های ماهالانوبیس {data["ranks"][1]:.3f} بود. اندازهٔ خام فاصله با بُعد و مقیاس تغییر می‌کند. ماهالانوبیس از کوواریانس تجمیعی درون‌کلاسی همان مدل استفاده می‌کند. پوشش گاوسی با ناحیهٔ اسمی ۹۵٪ برازش‌شده روی آموزش در بُعد اصلی هر مدل محاسبه شده و به‌تنهایی آزمون نرمال بودن نیست.</p>
{extrema}
<h3>درون‌یابی میان نمونه‌های یکسان</h3>
<p>در هر مسیر، ده گام برابر میان دو مرکز پسین برداشتیم. جدول میانگین مجموع اندازهٔ اقلیدسی تغییر تصویر در فضای ۷۸۴ پیکسلی را نشان می‌دهد. طول کمتر به‌تنهایی نشان‌دهندهٔ کیفیت بیشتر نیست.</p>
{paths}
<h3>دامنهٔ استنتاج</h3>
<p>برای هر بُعد فقط یک بار آموزش انجام شد. همان مجموعهٔ اعتبارسنجی برای انتخاب دوره و مقایسه استفاده شد. داده‌های آزمون وارد مقایسه نشدند. بررسی پایداری به تکرار با بذرهای دیگر و ارزیابی نهایی مستقل نیاز دارد.</p>
{labels}<code>Split SHA-256 {data["split_sha256"]}</code>"""


def standalone(fragment):
    return (
        """<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>نهان‌کاو | مقایسهٔ مدل‌ها</title>
<style>body{margin:2em auto;max-width:870px;padding:0 18px;font:16px/2 Tahoma,sans-serif;color:#142833}h2,h3{color:#08665c;line-height:1.55}h3{margin-top:2em}code,bdi{direction:ltr;unicode-bidi:isolate;overflow-wrap:anywhere}code{display:block;background:#eef7f5;padding:10px;font-size:14px}table{border-collapse:collapse;font-size:14px;width:100%;text-align:center;white-space:nowrap}td,th{padding:7px;border:1px solid #d5dadf}th{background:#e2f6f1}div{overflow:auto}img{width:100%;border-radius:8px}tr:nth-child(even){background:#f6f8f9}@media print{body{margin:0;font-size:12px}div{overflow:visible}table{font-size:11px}tr,h3{break-inside:avoid}h3{break-after:avoid}}</style>
<header>نهان‌کاو · آزمایشگاه فضای نهفته</header>"""
        + fragment
        + "</html>"
    )
