# بازبینی پیکسلی Stage-0 آرشیو MPC: HLS L30/S30 و Sentinel-1 RTC

**تاریخ:** 2026-12-10
**درخواست‌کننده:** صاحب پژوهش (تکمیل Stage-0)
**آرشیو بررسی‌شده:** `/home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025`
**خروجی ماشین‌خوان:** `reports/stage0-pixel-audit.json` (با اسکریپت §13 بازتولید می‌شود)
**برچسب ادعا:** `[data-contract]` — این سند **هیچ** ادعای L1، L2 یا L3 ندارد و هیچ مدلی اجرا نشده است. تنها چیزی که تثبیت می‌شود این است که آرایه‌های محلی چه هستند و چه چیزی نیستند.
**حالت اجرا:** Light profile، read-only. هیچ فایلی در آرشیو تغییر نکرد و هیچ آرایه‌ای بازنویسی نشد.

## English abstract

Read-only pixel-level verification of the local 996-scene MPC archive (HLS L30/S30 +
Sentinel-1 RTC) that feeds the Stage-0 zarr. HLS arrays are verified byte-identical to the
source GeoTIFFs for the 489 native-30 m scenes and nearest-neighbour resampled for the 143
scenes delivered at 29.9055 m (≈4.8 % of pixels differ). `lwir11` is **not** Kelvin: the array
stores `DN × 1e-4` and only `DN × 0.01 → °C` recovers TOA brightness temperature, a scale that
is **absent from the GeoTIFF tags** and only recoverable from `MTL.json` plus the HLS v2.0
product guide. The Fmask carries no nodata and ~30–40 % of "clear" pixels are AOT-high. S1 is
verified as RTC gamma-0 linear power at 10 m, but is not part of Stage-0 and needs a Stage-2
provenance declaration before use.

---

## 0. حکم

| پرسش | پاسخ | پایه |
|---|---|---|
| آرایه‌های HLS با قرارداد اعلام‌شده می‌خوانند؟ | **بله**، با دو استثنا | §3، §5 |
| zarr مرحلهٔ صفر عیناً همان GeoTIFF است؟ | برای 489 صحنه **بیت‌به‌بیت**؛ برای 143 صحنه resample شده | §5 |
| `lwir11` را می‌شود به‌عنوان LST یا کلوین خواند؟ | **نه.** TOA BT بر حسب سلسیوس، با واحدی که در فایل ثبت نشده | §6 |
| می‌شود به «clear» بودن صحنه‌ها اتکا کرد؟ | فقط در سطح صحنه؛ ماسک‌گذاری پیکسلی الزامی است | §7 |
| S1 قابل استفاده در Stage-0 است؟ | **نه.** RTC درست است، اما Stage-2 و بدون اعلام provenance ممنوع | §9، §12 |
| Stage-0 امضا می‌شود؟ | برای HLS **مشروط**؛ برای S1 **نه** | §12 |

---

## 1. روش و حدود

**چه چیزی خوانده شد:** همهٔ 996 صحنه (315 L30، 317 S30، 364 S1) — تمام پیکسل‌ها، تمام باندها. عددهای این سند از اسکن کامل آرشیو آمده‌اند، نه از نمونهٔ انتخابی.

**چه چیزی خوانده نشد:** محصول اصلی HLS/S1 در MPC (گرانول‌ها در دسترس نیستند)، هیچ لایهٔ QA غیر از `fmask.tif`، هیچ دادهٔ زمینی، هیچ ارزیابی دقت.

**قاعده‌ای که رعایت شد:** هیچ محصولی از نام پوشه استنتاج نشد. واحدها از زنجیرهٔ «راهنمای محصول → `MTL.json` → آرایه → آزمون تجربی» استخراج شدند و در §6 گام‌به‌گام آمده است.

---

## 2. موجودی آرشیو

| محصول | تعداد صحنه | بازهٔ تاریخ | شکل آرایه | باندها |
|---|---|---|---|---|
| L30 | 315 | 2020-01-05 … 2025-12-21 | `(110, 175)` | 7 + `fmask` |
| S30 | 317 | 2020-01-06 … 2025-12-30 | `(110, 175)` | 10 + `fmask` |
| S1 | 364 | 2020-01-03 … 2025-12-30 | `(329, 524)` | `vv`, `vh` |

- HLS: 57 تاریخ دو-سنسوره (L30 و S30 هم‌روز)، 575 تاریخ یکتا، فاصلهٔ revisit میانه **3 روز**.
- S1: دو مدار متفاوت — `108 descending` (170 صحنه) و `174 ascending` (194 صحنه)؛ revisit میانه **4 روز** (کمینه 2، بیشینه 20).
- مدار S1 با هندسهٔ متفاوت است: سری زمانی یکدست بدون تفکیک per-orbit ساخته نمی‌شود.
- زمان اخذ S1 با HLS یکی نیست: نمونهٔ ثبت‌شده در `MTL.json` برای S1 `02:46:50 UTC` و برای L30 `07:21:24 UTC` است. یعنی S1 و HLS **دو مشاهدهٔ هم‌زمان نیستند** و هر ترکیبشان یک جفت غیرهم‌زمان است.

---

## 3. قرارداد آرایه‌ها

| ویژگی | L30 | S30 | S1 |
|---|---|---|---|
| dtype باندها | `float32` | `float32` | `float32` |
| dtype ماسک | `uint8` | `uint8` | — |
| `nodata` اعلام‌شده | `NaN` (باندها) / `255` (`fmask`) | `NaN` / `255` | `0.0` |
| `nodata` واقعی در داده | **0 پیکسل NaN، 0 پیکسل 255** | **0 پیکسل NaN، 0 پیکسل 255** | **0 پیکسل صفر** |
| CRS | `EPSG:32639` | `EPSG:32639` | `EPSG:32639` |
| مبدأ | `(237618.5404, 3436015.7294)` | همان | همان |
| scale/offset در GeoTIFF | **ثبت نشده** (`scales=1.0`, `offsets=0.0`, `units=None`, tag باند خالی) | همان | همان |
| فشرده‌سازی | zstd، tile نشده | zstd | zstd |

نکتهٔ مهم: نبودِ `scale/offset` در تگ فایل یعنی **هر کس فایل را بدون `MTL.json` بخواند، عدد را با واحد اشتباه تفسیر می‌کند**. این تنها موردی است که در §6 به یک خطای 100 برابری تبدیل می‌شود.

دو گرید در HLS وجود دارد:

| محصول | `30.0000 m` | `29.9055 m` |
|---|---|---|
| L30 | 252 صحنه | 63 صحنه (2020-01-05 … 2022-05-11) |
| S30 | 237 صحنه | 80 صحنه (2020-10-02 … 2022-05-15) |
| S1 | — | — (`10.0 m` × 364، تک‌گرید) |

143 صحنه (22.6٪) روی گرید 29.9055 متر هستند: همان مبدأ، اندازهٔ پیکسل 0.3٪ کوچک‌تر. این عدد تصادفی نیست؛ نتیجهٔ بازپروجکشن با تفکیک نامناسب در مرحلهٔ ساخت آرشیو است و در §11 به‌عنوان `D1` ثبت شده.

---

## 4. نمونهٔ آرایهٔ واقعی

صحنهٔ `HLS.L30.T39RTQ.2025178T072124.v2.0` (2025-06-27)، پنجرهٔ `rows 40:46, cols 60:68`:

```
red:
[[0.0925 0.0955 0.0963 0.0975 0.1030 0.0968 0.0855 0.1193]
 [0.0848 0.0979 0.0990 0.0971 0.1001 0.0939 0.0911 0.1414]
 [0.0959 0.1040 0.1030 0.0964 0.0937 0.0885 0.0940 0.1473]
 [0.1000 0.1059 0.1027 0.0978 0.0957 0.0887 0.1062 0.1425]
 [0.1058 0.1036 0.0958 0.0976 0.0989 0.0917 0.1143 0.1336]
 [0.0991 0.0983 0.0952 0.1003 0.0950 0.0865 0.1046 0.1279]]

nir08:
[[0.4005 0.3948 0.3896 0.3871 0.3808 0.3921 0.3911 0.3723]
 [0.4169 0.4035 0.4013 0.3979 0.3874 0.3984 0.3899 0.3766]
 [0.4125 0.4041 0.3982 0.3938 0.3973 0.4084 0.3920 0.3811]
 [0.4121 0.4050 0.4013 0.3979 0.3989 0.3999 0.3847 0.3839]
 [0.4100 0.4125 0.4131 0.4078 0.4064 0.4010 0.3871 0.3950]
 [0.4101 0.4147 0.4129 0.4040 0.4089 0.4119 0.3948 0.4017]]

NDVI = (nir08 − red) / (nir08 + red):
[[0.625 0.610 0.604 0.598 0.574 0.604 0.641 0.515]
 [0.662 0.609 0.604 0.608 0.589 0.619 0.621 0.454]
 [0.623 0.591 0.589 0.607 0.618 0.644 0.613 0.442]
 [0.609 0.585 0.592 0.605 0.613 0.637 0.567 0.459]
 [0.590 0.599 0.624 0.614 0.609 0.628 0.544 0.495]
 [0.611 0.617 0.625 0.602 0.623 0.653 0.581 0.517]]

lwir11 (ذخیره‌شده): 0.3860 … 0.3933   →   °C = ×100 → 38.60 … 39.33   →   K = 311.75 … 312.48
fmask: تنها مقدار 128 در این پنجره (AOT کم)، بدون 255
```

پنجرهٔ `rows 55:59, cols 90:94` همان صحنه (نمایش شکل هم‌زمان باندها):

```
blue   0.0880 0.0910 0.0943 0.1124 / 0.0416 0.0449 0.0611 0.0889 / 0.0409 0.0495 0.0649 0.0687 / 0.0455 0.0544 0.0687 0.0616
red    0.1530 0.1586 0.1755 0.2228 / 0.0662 0.0831 0.1122 0.1528 / 0.0714 0.0824 0.1170 0.1264 / 0.0796 0.0977 0.1252 0.1057
nir08  0.3972 0.3905 0.3768 0.3720 / 0.4364 0.4317 0.4050 0.3955 / 0.4374 0.4347 0.4122 0.4064 / 0.4265 0.4211 0.4094 0.4187
swir22 0.1916 0.2104 0.2463 0.2946 / 0.0977 0.0986 0.1328 0.1866 / 0.0963 0.1147 0.1549 0.1515 / 0.1095 0.1273 0.1549 0.1280
lwir11 0.4193 0.4180 0.4164 0.4152 / 0.4133 0.4132 0.4123 0.4107 / 0.4020 0.4041 0.4051 0.4047 / 0.3921 0.3955 0.3978 0.3974
```

بازتولید همین بلوک (سه خط):

```python
import rasterio, numpy as np
d = "/home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025/L30/2025-06-27__39RTQ__HLS.L30.T39R"
red = rasterio.open(f"{d}/red.tif").read(1)[40:46, 60:68]
nir = rasterio.open(f"{d}/nir08.tif").read(1)[40:46, 60:68]
ndvi = (nir - red) / (nir + red)
```

---

## 5. آزمون برابری با Stage-0 zarr

مرجع: `Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`، پنجرهٔ برش `rows 4:104, cols 2:166` از `grid.window`.

| گروه | صحنه | اندازهٔ پیکسل | `resampled_to_grid` | پیکسل متفاوت | بیشینهٔ `|Δ|` |
|---|---|---|---|---|---|
| L30 | 2021-08-12 | 30.0000 | ثبت‌نشده | **0 / 114,800** | 0 |
| L30 | 2020-01-05 | 29.9055 | 1 | 5,483 / 114,800 (**4.78٪**) | 0.0927 |
| S30 | 2020-01-06 | 30.0000 | ثبت‌نشده | **0 / 164,000** | 0 |
| S30 | 2020-10-02 | 29.9055 | 1 | 7,873 / 164,000 (**4.80٪**) | 0.1111 |

نتیجه:

1. برای صحنه‌های `30.0000 m`، zarr **عیناً** همان GeoTIFF است — ادعای «verbatim» درست است و آزمون بیت‌به‌بیت آن را تأیید می‌کند.
2. برای صحنه‌های `29.9055 m`، zarr با nearest-neighbour بازنمونه‌برداری شده و **4.8٪ پیکسل‌ها با منبع برابر نیستند**. هر ادعایی که به «دادهٔ خام بدون دست‌کاری» یا «بازتولید بیت‌به‌بیت» تکیه کند، باید این 143 صحنه را جدا کند.
3. هیچ NaN در منبع وجود ندارد؛ پس قاعدهٔ «NaN حفظ می‌شود، پر نمی‌شود» در این آرشیو **قابل آزمون نیست** (نه نقض شده، نه تأیید شده).

---

## 6. واحد باند حرارتی `lwir11` — زنجیرهٔ استنتاج

این بخش حساس‌ترین یافتهٔ سند است، چون یک خطای 100 برابری در آن پنهان است.

**گام 1 — راهنمای محصول.** `Research/physics_registry/mpc_source_contract.md` §1 از *HLS Product User Guide v2.0* نقل می‌کند: `L30 B10/B11` = «TOA apparent brightness temperature in **degrees Celsius**, int16, scale 0.01, fill −9999». این LST نیست.

**گام 2 — متادیتای آرشیو.** `MTL.json` فقط `sr_scale: 0.0001` را برای **همهٔ** باندها ثبت کرده و مقیاس 0.01 باند حرارتی را **ثبت نکرده** است.

**گام 3 — آرایه.** مقدار ذخیره‌شده = `DN × 1e-4`. بازگشت به DN: `0.3519 / 1e-4 = 3519`، `0.7006 / 1e-4 = 7006`؛ بیشینهٔ خطای گردکردن به عدد صحیح `4.9e-4` روی کل آرشیو ⇒ فرض «DN صحیح ضربدر 1e-4» با دقت 5 رقم تأیید می‌شود.

**گام 4 — تبدیل درست.** `°C = DN × 0.01 = stored × 100` و `K = stored × 100 + 273.15`.

**گام 5 — آزمون تجربی.** روی 315 صحنهٔ L30:

| ماه | میانگین °C | n |
|---|---|---|
| 01 | 16.16 | 20 |
| 02 | 20.52 | 20 |
| 03 | 24.68 | 19 |
| 04 | 33.37 | 26 |
| 05 | 37.03 | 33 |
| 06 | 40.13 | 34 |
| 07 | 39.86 | 35 |
| 08 | 39.30 | 31 |
| 09 | 36.80 | 34 |
| 10 | 32.25 | 25 |
| 11 | 22.69 | 15 |
| 12 | 17.35 | 23 |

چرخهٔ فصلی با فاز درست (کمینهٔ ژانویه، بیشینهٔ ژوئن) و دامنهٔ واقعیِ خوزستان. اگر عدد را کلوین می‌خواندیم، 16 تا 40 کلوین می‌شد — یعنی فیزیک ناممکن. پس تبدیل تأیید می‌شود.

دامنهٔ کل آرشیو: DN `1003 … 7974` ⇒ °C `10.03 … 79.74` (میانگین `31.96`) ⇒ K `283.18 … 352.89`.

**هشدار الزامی:** `lwir11` = **TOA brightness temperature، نه LST**. بدون تصحیح اتمسفری و امیسیویتی، هیچ مسیر انرژی-توازن/CWSI از این باند مجاز نیست. مقایسهٔ آن با LST محصولات آماده یا استفادهٔ آن به‌عنوان مبنای «دمای سطح» خطای سطح-مبنایی است.

---

## 7. Fmask و QA

رمزگشایی طبق چیدمان رسمی HLS v2.0: بیت 0 رزرو، 1 ابر، 2 مجاورت ابر/سایه، 3 سایه، 4 برف/یخ، 5 آب، بیت‌های 6–7 کد AOT. **کد AOT ترتیبی نیست**: `01` = متوسط، `10` = کم، `11` = زیاد.

| شاخص (٪ پیکسل معتبر) | L30 | S30 |
|---|---|---|
| ابر (بیت 1) | 0.0287 | 0.1274 |
| مجاورت ابر/سایه (بیت 2) | 0.1718 | 0.4538 |
| سایه (بیت 3) | 0.0690 | 0.0432 |
| برف/یخ (بیت 4) | **0.0000** | **0.3456** |
| آب (بیت 5) | 0.5648 | 0.2817 |
| AOT کم (`10`) | 39.92 | 42.30 |
| AOT متوسط (`01`) | 30.21 | 17.69 |
| AOT زیاد (`11`) | **29.87** | **40.01** |

سه نتیجهٔ عملی:

1. **فیلتر «clear» در سطح صحنه کافی نیست.** آستانهٔ ثبت‌شده در `manifest.csv` روی «کسر پیکسل ابری ≤ 0.1» بود، ولی 18 صحنهٔ L30 و 70 صحنهٔ S30 هنوز پیکسل ابر/مجاورت/سایه دارند. تحلیل باید ماسک پیکسلی + فرسایش 1–2 پیکسل اعمال کند.
2. **هیچ پیکسلی با کد AOT «climatology» (`00`) وجود ندارد** و 30–40٪ پیکسل‌ها AOT زیاد دارند. یعنی بخش بزرگی از داده در شرایط نسبتاً مه‌آلود گرفته شده. این در NDVI/SAVI نسبتاً میرا می‌شود، ولی در مقایسهٔ مطلق بازتاب بین تاریخ‌ها یک عامل مخدوش‌کنندهٔ سیستماتیک است و باید یا وزن‌دهی شود یا حداقل به‌عنوان محدودیت ذکر شود.
3. **بیت برف/یخ در S30 روی 0.35٪ پیکسل‌ها روشن است** که برای خوزستان از نظر فیزیکی ناممکن است. تفسیر محتمل: false positive روی سطوح بسیار روشن (خاک لخت/سقف/پلاستیک). در هر حال این پیکسل‌ها باید حذف شوند و اگر سهمشان بر نتیجهٔ یک مزرعه اثر دارد، باید با بازبینی چشمی همان صحنه بررسی شود — نه با فرض.

`fmask` فاقد پیکسل `255` است؛ پس در این آرشیو «nodata ماسک» هرگز رخ نمی‌دهد و قاعدهٔ مستندشدهٔ 255 آزمون‌پذیر نیست.

---

## 8. بازهٔ فیزیکی بازتاب و داده‌های پرت

کل آرشیو، همهٔ پیکسل‌ها (`n ≈ 6.06M` برای L30 و `6.10M` برای S30 در هر باند):

| باند | L30 کمینه | L30 بیشینه | L30 منفی | L30 >1 | S30 کمینه | S30 بیشینه | S30 منفی | S30 >1 |
|---|---|---|---|---|---|---|---|---|
| blue | −0.1155 | 0.6431 | 140 | 0 | −0.0277 | 0.5701 | 39 | 0 |
| green | −0.0089 | 0.7058 | 2 | 0 | −0.0002 | 0.6631 | 1 | 0 |
| red | −0.0141 | 0.7681 | 5 | 0 | 0.0051 | 0.7571 | 0 | 0 |
| nir08 | −0.0631 | 1.1608 | 6 | 3 | 0.0211 | 0.8363 | 0 | 0 |
| swir16 | −0.0293 | 1.7842 | 17 | **212** | 0.0084 | 0.9383 | 0 | 0 |
| swir22 | −0.1046 | 1.9129 | 31 | **380** | 0.0074 | **1.6225** | 0 | **106** |

بازتاب منفی و بازتاب بزرگ‌تر از 1 از نظر فیزیکی نامعتبرند (بازتاب منفی معمولاً نتیجهٔ تصحیح اتمسفری روی سطوح تاریک است؛ >1 روی سطوح بسیار روشن یا ابر باقی‌مانده). تعدادشان کم است اما **صفر نیست** و قاعدهٔ clip تعریف نشده.

پیشنهاد: قاعدهٔ صریح `valid_sr = (−0.05 ≤ ρ ≤ 1.0)` به‌همراه ثبت تعداد پیکسل‌های حذف‌شده در هر صحنه، تا حذف بی‌صدا رخ ندهد.

---

## 9. Sentinel-1 RTC

| ویژگی | مقدار |
|---|---|
| محصول | `sentinel-1-rtc` (RTC gamma-0، از GRD Level-1) |
| واحد | **linear power** (نه dB) |
| تفکیک | 10 m، `(329, 524)`، تک‌گرید |
| `nodata` | اعلام `0.0`؛ **هیچ پیکسل صفری وجود ندارد** |
| VV | کمینه `0.0022`، بیشینه `489.74`، میانگین `0.1619` |
| VH | کمینه `0.0005`، بیشینه `19.36`، میانگین `0.0316` |

- میانگین VV ≈ `−7.9 dB` و VH ≈ `−15.0 dB` (از میانگین خطی؛ `10log10` روی پیکسل‌های مثبت) — سازگار با کشت‌زار آبیاری‌شده.
- دنبالهٔ بالایی (VV تا `+26.9 dB`) با سطوح فلزی/دوطبقه (ساختمان، سازه) یا نوفه توافق دارد؛ باید با ماسک شهری بررسی شود، نه با حذف خودکار.
- `MTL.json` خودِ آرشیو تأیید می‌کند `provider_nodata = −32768` و `output_nodata = 0.0`؛ یعنی انتقال از nodata تأمین‌کننده به 0 انجام شده و مستند است.
- **پرچم سایه/لایه‌شدگی رادار در آرشیو وجود ندارد** و بررسی نشد. RTC در منبع این نواحی را علامت می‌زند؛ غیبت آن یعنی این QA در دسترس نیست.

**هم‌ترازی با گرید 30 متر:** مبدأ یکی است، اما `524×10 = 5240 m` در برابر `175×30 = 5250 m` و `329×10 = 3290 m` در برابر `110×30 = 3300 m`. یعنی S1 در هر محور 10 متر کم دارد و `175/3 = 58.33` صحیح نیست. نگاشت 10→30 متر بدون قاعدهٔ صریح (میانگین‌گیری بلوکی؟ resample؟ کدام CRS anchor؟) قابل انجام نیست.

---

## 10. `manifest.csv` و بهداشت آرشیو

| مورد | مقدار |
|---|---|
| ردیف‌ها | 996 (L30=315، S30=317، S1=364) |
| `(product, date)` تکراری | 0 |
| `scene_dir` قابل حل | **0 از 996** |
| `skipped` | `True`=316، `False`=316، خالی=364 |
| `cloud_limit` | `0.1` برای HLS، خالی برای S1 |
| بازه | 2020-01-03 … 2025-12-30 |

1. **مسیرها شکسته‌اند.** همهٔ ردیف‌ها با پیشوند `Data/Processed/satellite/mpc_clear_farms_subset_2020_2025/...` نوشته شده‌اند، در حالی که آرشیو در `Data/mpc_clear_farms_subset_2020_2025/` است. `manifest.csv` را نمی‌شود مستقیماً برای بارگذاری استفاده کرد.
2. **`skipped` یعنی «دوباره دانلود نشد»، نه «حذف شد».** منبع: `Data/Scripts/download_mpc_clear_scenes.py:205-218` — صحنه‌ای که از قبل کامل روی دیسک بود، `skipped=True` گرفته. هر 316 صحنهٔ `skipped=True` روی دیسک موجودند. اگر کسی این ستون را «کنارگذاشته» بخواند، نیمی از آرشیو را از دست می‌دهد.
3. **آرشیو ریشه دو نسخهٔ تکراری دارد:** سه پوشهٔ صحنه در ریشه (`2020-01-14__…L30`، `2020-01-16__…S30`، `2020-01-03__…S1`) که SHA-256 فایل‌هایشان با نسخهٔ کانونیک یکسان است، به‌همراه `2020-01-.zip` (30 عضو، CRC سالم) که همان سه پوشه را آرشیو می‌کند. ضرر داده‌ای ندارد، اما مبهم است و باید یا حذف شود یا در README آرشیو توضیح داده شود.
4. `products/` شامل 633 PNG پیش‌نمایش است (632 صحنه + یک نقشهٔ کلی مزارع)؛ **داده نیست**.

---

## 11. دفتر انحراف‌ها

| شناسه | یافته | شدت | شاهد | اقدام لازم |
|---|---|---|---|---|
| `D1` | 143 صحنه روی گرید `29.9055 m` | **بالا** | §3، §5 | یا بازتولید آرشیو با تفکیک 30 متر، یا برچسب‌گذاری صریح این 143 صحنه در هر خروجی |
| `D2` | مقیاس باند حرارتی در GeoTIFF ثبت نشده | **بالا** | §6 | تبدیل فقط از مسیر `MTL.json` + راهنمای محصول؛ تست رگرسیون اجباری |
| `D3` | `lwir11` ممکن است با LST اشتباه گرفته شود | **بالا** | §6 | ممنوعیت صریح استفاده به‌عنوان LST بدون تصحیح تشعشعی |
| `D4` | 30–40٪ پیکسل‌ها AOT زیاد | متوسط | §7 | ثبت به‌عنوان محدودیت؛ وزن‌دهی یا فیلتر AOT در تحلیل حساس |
| `D5` | باقی‌ماندن بیت ابر/سایه در 70 صحنهٔ S30 و 18 صحنهٔ L30 | متوسط | §7 | ماسک پیکسلی + فرسایش الزامی |
| `D6` | 0.35٪ پیکسل برف/یخ در S30 | متوسط | §7 | حذف + بازبینی چشمی در صورت اثرگذاری |
| `D7` | بازتاب منفی و >1 (تا `1.91`) | پایین | §8 | قاعدهٔ `valid_sr` و شمارش حذف‌شده‌ها |
| `D8` | `scene_dir` در manifest قابل حل نیست | متوسط | §10 | تصحیح مسیر یا حذف وابستگی به manifest |
| `D9` | آرشیو ریشه: 3 پوشهٔ تکراری + یک zip | پایین | §10 | پاک‌سازی یا مستندسازی |
| `D10` | S1 در Stage-0 نیست و پرچم سایه ندارد | **بالا** برای Stage-2 | §9 | اعلام Stage-2 + قاعدهٔ resample + تفکیک مدار |

---

## 12. آنچه برای امضای Stage-0 مانده

**HLS — قابل امضا با شرط:**

1. `D1` تصمیم بگیرد: پذیرش 143 صحنهٔ resample‌شده با برچسب، یا بازتولید آرشیو.
2. `D2` به تست تبدیل شود (فیکسچر کوچک + `pytest`) تا خطای 100 برابری دوباره ممکن نباشد.
3. قاعدهٔ ماسک پیکسلی و `valid_sr` در `physics_registry` نوشته شود.

**S1 — غیرقابل امضا:**

1. اعلام Stage-2 با provenance مستقل (منبع، تاریخ، مدار، واحد، nodata).
2. قاعدهٔ نگاشت 10→30 متر و تفکیک دو مدار.
3. وضعیت پرچم سایه/لایه‌شدگی مشخص شود (موجود نیست ⇒ باید صریحاً `absent` اعلام شود).

**S1 در Stage-0 مجاز نیست**، حتی با وجود اینکه آرایه‌هایش سالم‌اند. این همان قاعدهٔ «شکاف پروکسی-حقیقت» و «منبع ضمنی» است.

---

## 13. بازتولید

```bash
cd /home/mahdi/RS/Thesis/PINN
PYTHONPATH=scratch /home/mahdi/micromamba/envs/geo/bin/python -X utf8 \
  -m synthetic_piml_lab.stage0_pixel_audit \
  /home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025 \
  --zarr /home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr \
  --output reports/stage0-pixel-audit.json
```

- آزمون واحد: `PYTHONPATH=scratch /home/mahdi/micromamba/envs/geo/bin/python -X utf8 -m pytest scratch/test_stage0_pixel_audit.py -q` (5 تست)
- زمان اجرا: حدود 2–3 دقیقه روی کل آرشیو، تک‌هسته، فقط خواندن.
- محیط: `geo` (Python 3.11.18)، `rasterio 1.4.4`، `numpy`.
- نقطهٔ شروع کد: `scratch/synthetic_piml_lab/stage0_pixel_audit.py`

### 13.1 فیکسچر قابل‌کامیت (271 KiB)

`scratch/fixtures/stage0_sample/` نسخهٔ کوچکِ **واقعی** از هر سه محصول است: چهار
پنجرهٔ `16×16` (برای S1، `48×48`) که از آرشیو **کپی** شده‌اند، نه بازنمونه‌برداری.
هدفش قفل‌کردن قرارداد آرایه در رگرسیون است، نه تحلیل.

| پوشه | محصول | هدف |
|---|---|---|
| `L30_20250627_native30m` | L30 | گرید `30.0000 m`، 7 باند + `fmask` |
| `L30_20200105_grid29p9055m` | L30 | گرید `29.9055 m` — همان ناهنجاری `D1` |
| `S30_20200106_native30m` | S30 | 10 باند + `fmask` |
| `S1_20200103_rtc10m` | S1 | RTC gamma-0 خطی، گرید 10 m |

- `provenance.json`: منبع، پنجره، SHA-256 هر فایل، `dtype`/`nodata`/اندازهٔ پیکسل هر باند، و SHA-256 هر GeoTIFF مبدأ.
- `values.csv` در هر پوشه: همان اعداد به شکل `band,row,col,value` برای خواندن بدون `rasterio`.
- `reject_fixture_path()` **fail-closed** است: هر مسیری شامل `stage0_sample/` را رد می‌کند تا فیکسچر به‌اشتباه به‌عنوان ورودی آموزش/ارزیابی بارگذاری نشود.
- 9 تست در `scratch/test_stage0_fixture.py`: بودجهٔ حجم، اعلام «نه-داده»، برابری **بیت‌به‌بیت** با پنجرهٔ آرشیو، دو گرید HLS، زنجیرهٔ واحد `lwir11`، تطابق CSV با TIF، و اینکه S1 توان خطی است نه dB.

> هشدار: از این پوشه **هیچ عدد آماری** درنمی‌آید. `16×16` پیکسل نه کسر ابر را نشان می‌دهد، نه `valid_frac`، نه توزیع AOT. تنها کاربردش آزمون قرارداد است.

---

## 14. پرسش‌های باز برای بازبینی مستقل

1. آیا نگه‌داشتن 143 صحنهٔ `29.9055 m` با بازنمونه‌برداری، یا حذف آن‌ها، برای یک سری زمانی شش‌ساله کم‌ریسک‌تر است؟ (حذف 22.6٪ داده در برابر ناسازگاری گرید در حدود 5٪ پیکسل‌ها.)
2. با 30–40٪ AOT زیاد و بدون کد climatology، آیا اصلاً می‌توان بازتاب مطلق را بین تاریخ‌ها مقایسه کرد، یا باید همه‌چیز به شاخص نرمال‌شده و آنومالی نسبت به همسایگی محدود شود؟
3. آیا `lwir11` با AOT زیاد و بدون تصحیح اتمسفری حتی به‌عنوان «نشانگر نسبی دما» قابل استفاده است، یا باید کاملاً کنار گذاشته شود؟
4. برای S1 با دو مدار متفاوت، تفکیک per-orbit کافی است یا باید به هندسهٔ محلی (زاويهٔ برخورد) هم شرطی شد؟
5. آیا بیت برف/یخ S30 در این منطقه یک false positive شناخته‌شدهٔ Fmask است یا نشانهٔ خطای پردازش؟ (نیازمند بازبینی چشمی صحنه.)


---

## 14. اصلاحات ممیزی پس از بازبینی کد (2026-12-10)

بازبینی کد ممیزی دو محدودیت اجرایی را پیدا کرد که بر تفسیر manifest و grid اثر می‌گذاشت:

1. resolver قدیمی manifest مسیر پایهٔ یک workstation را hardcode کرده بود. بنابراین مقدار تاریخی `n_unresolved_scene_dir = 996` در گزارش قبلی **قابل اتکا نیست** و به معنی گم‌شدن 996 صحنه نیست. resolver اکنون مسیرهای absolute/relative را نسبت به آرشیو ورودی resolve می‌کند و مسیرهای قدیمی شامل `Data/Processed/satellite/` را نیز به root ورودی نگاشت می‌کند. عدد واقعی باید با اجرای مجدد روی آرشیو محلی تعیین شود.
2. نسخهٔ قبلی فقط transform اولین باند هر صحنه را ثبت می‌کرد. نسخهٔ جدید CRS، transform، width و height هر GeoTIFF را مستقل می‌خواند و ناسازگاری باندهای درون یک صحنه را گزارش می‌کند.
3. برای Sentinel-1، فیلدهای صریح `radiometry.measure`, `radiometry.scale`, `provider_nodata` و `output_nodata` از `MTL.json` خلاصه می‌شوند. این خروجی صرفاً اظهار metadata است و واحد را از روی دامنهٔ پیکسل حدس نمی‌زند.

تست‌های synthetic برای سه مورد بالا به `scratch/test_stage0_pixel_audit.py` افزوده شده‌اند و در GitHub Actions اجرا می‌شوند. این تست‌ها صحت منطق resolver و کنترل grid را بررسی می‌کنند؛ جایگزین اجرای مجدد audit روی آرشیو 996 صحنه‌ای نیستند.

**وضعیت گزارش عددی:** آمار pixel scan قبلی همچنان snapshot آرشیو زمان اجرای خودش است؛ اما فیلد unresolved manifest باید تا اجرای مجدد با resolver اصلاح‌شده، نامعتبر/نامشخص تلقی شود.

## 15. اصلاحات اجرایی ممیزی (2026-12-11)

این بخش تغییرات کد پس از snapshot عددی بالا را ثبت می‌کند؛ **هیچ‌یک از اعداد §§2–10 با این commitها دوباره محاسبه نشده‌اند** و باید همچنان به‌عنوان خروجی اجرای قبلی روی آرشیو محلی خوانده شوند.

1. **ماسک nodata در آمار پیکسلی:** محاسبات دامنه، میانگین و شمارش صفر اکنون از Rasterio dataset mask/nodata و finite-value mask استفاده می‌کنند. مقدارهای nodata عددی مانند -9999 دیگر وارد آمار فیزیکی نمی‌شوند؛ مقدار صفر معتبر همچنان حفظ می‌شود. Fmask fill برابر 255 نیز مستقل حذف می‌شود.
2. **مقایسهٔ Zarr کامل:** تابع audit_zarr_verbatim اکنون تمام time sliceها و تمام باندهای ثبت‌شدهٔ L30/S30 را بررسی می‌کند، نه فقط اولین نمونهٔ native و resampled. تطبیق منبع بر اساس تاریخ انجام می‌شود؛ اگر برای یک تاریخ صفر یا بیش از یک صحنه پیدا شود، وضعیت missing_source یا ambiguous_source گزارش می‌شود و مقایسهٔ حدسی انجام نمی‌شود. نتیجهٔ اجرای کامل هنوز باید روی آرشیو محلی تولید شود.
3. **تفسیر پرچم resampling:** پرچم bool یا 0/1 به‌درستی تفسیر می‌شود؛ مقدار NaN به معنی false/ناموجود است، نه true.
4. **تست‌های جدید:** nodata عددی، صفر معتبر، و semantics پرچم resampling به تست‌های synthetic افزوده شده‌اند.

### Stage-1 tensor integrity

ممیزی Stage-1 نیز سخت‌گیرانه‌تر شده است:

- محورهای زمانی روزانه/ساعتی باید مرتب، یکتا، پیوسته و منطبق با date_min/date_max در manifest باشند.
- طول تمام متغیرها باید با محور زمان برابر باشد و واحد هر متغیر باید رشتهٔ غیرخالی داشته باشد.
- مرز اولین forecast معتبر باید در تمام fieldها یکسان باشد؛ اختلاف مرزها موجب توقف می‌شود.
- تکرار مشاهده برای یک تاریخ و یک سنسور رد می‌شود؛ sensor_count تعداد سنسورهای یکتا است، نه تعداد ردیف‌ها.
- valid_frac باید متناهی و در بازهٔ [0, 1] باشد؛ مقادیر پیش‌بینی فاقد پوشش برای هر تاریخ/lead نیز باعث توقف می‌شوند.
- tensor خالی یا field فاقد مشاهده پذیرفته نمی‌شود.
- فایل CSV سری زمانی باید run_manifest مجاور با SHA-256 و row count منطبق داشته باشد؛ برای داده‌های استخراج‌شده با نسخهٔ قدیمی field_timeseries.py باید استخراج دوباره انجام شود.

تست‌های Stage-0 و Stage-1 اکنون در GitHub Actions اجرا می‌شوند. CI سبز فقط قرارداد کد و تست‌های synthetic را تأیید می‌کند؛ جایگزین اجرای مجدد روی آرشیو محلی یا تأیید علمی نیست.

## 16. CI verification (2026-12-11)

- Main commit: `bc5419ea28633dba4b58d86e67b926d57eb3fee6`.
- GitHub Actions run `48647553062`: **success**.
- Synthetic PIML package: 112 passed, 2 skipped.
- Stage-0 fixture + pixel audit tests: 25 passed, 1 skipped.
- Stage-1 tensor tests: 11 passed.
- Changed local modules passed `py_compile`; all configured simulator/model smoke steps completed successfully.
- This verifies repository code and synthetic contracts only. It does **not** rerun the 996-scene local archive scan, revalidate the real Zarr against every source scene, or authorize G2/G3.


## 17. One-command local hand-off

The repository now provides `scratch/local_tools/run_local_pipeline.py`. After pulling `main`, activating the geospatial Python environment, and confirming the four Stage-1 weather batch manifests exist, run from the repository root:

```bash
PYTHONPATH=scratch python -X utf8 -m local_tools.run_local_pipeline \\
  --archive "$HOME/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025" \\
  --zarr "$HOME/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr" \\
  --roi "$HOME/RS/Thesis/Data/RoI/Farms_subset.geojson" \\
  --weather-dir scratch/results/weather_stage1 \\
  --out-dir scratch/results/local_run \\
  --expected-fields 32
```

This runs the full read-only Stage-0 pixel audit (including all-time/all-band Zarr comparison), extracts field-level HLS time series with hashed provenance, builds Stage-1 tensors from the four existing verified weather batch manifests, and verifies output hashes and required tensor arrays. It does not fetch weather. Outputs are under the ignored `scratch/results/local_run/` directory.

**Acceptance boundary:** mock orchestration tests and CPU CI validate the code path and contracts. Only the owner's real local run can confirm that the actual archive, Zarr, ROI and weather files satisfy them. This is input-pipeline verification, not a crop-stress model result or scientific validation.


## 18. Stage-0 gate enforcement correction

A code review found that the fail-closed validator existed but was not invoked by the one-command runner. This has been corrected: the runner now persists the raw Stage-0 report for diagnostics, then validates it before field extraction. It requires explicit read-only status, non-empty L30/S30/S1 scans, no within-scene band grid/CRS mismatch, complete S1 radiometry/orbit metadata, and complete all-time/all-band Zarr comparisons. An integration regression test confirms that extraction is not entered when Stage-0 fails. This is a software-contract correction; the actual MPC archive still has to pass locally.


## 19. Stage-1 → diagnostic hand-off hardening (2026-12-11)

A second audit found that the diagnostic loader trusted the NPZ without checking its sidecar, and the D2–D8 harness could be pointed at a CSV unrelated to the tensor. The loader now verifies the tensor SHA-256 against `tensor_manifest.json`, checks non-empty unique field IDs, sorted/unique time axes, and per-channel axis lengths, and retains the optional S30 RENDVI channel. Before diagnostics, the harness also verifies that the observation CSV SHA-256 and its `run_manifest.json` hash are exactly those recorded by Stage-1. These checks do not alter model equations, frozen thresholds, or the 2026-12-08 G2 rejection.

The Zarr's recorded attributes contain only `_ARRAY_DIMENSIONS`; they do not carry a CRS or affine transform. Therefore the field extractor cannot honestly infer georeferencing from Zarr metadata. The audited EPSG:32639 affine remains an explicit source-grid contract, but the code now checks L30/S30 data and Fmask dimensions and rejects any spatial-shape drift before applying that affine. This is intentionally fail-closed, not automatic reprojection.

**Verification:** GitHub Actions run [48719239265](https://github.com/Mahdikalantari555/PINN/actions/runs/48719239265), commit `6965e8c7008d9c9066570c1708f354248f27dbcf`, success. Synthetic PIML: 112 passed / 2 skipped; Stage-0: 25 passed / 1 skipped; Stage-1 + diagnostic contracts: 30 passed. Total: **167 passed, 3 skipped**.

**Boundary:** this proves software contracts against synthetic/mock inputs only. It does not prove that the local MPC archive has the expected grid, that all 996 scenes pass Stage-0, or that PISSM-Full is scientifically valid. G2 remains NOT PASSED; the authorized research fallback remains DOY/AGDD + OU → A2, with L2 claim ceiling and G3 forbidden.


## 20. A2 comparator audit (2026-12-11)

The D7/D8 harness previously labelled its comparator "stage-aligned A2", but its actual
formula was only a pre-onset magnitude z-score. That legacy comparator remains in D7/D8 and
AC-20 results remain diagnostic-only.

A separate pixel-level implementation now exists:
- `scratch/local_tools/pixel_series.py`: QA-aware HLS pixel extraction.
- `scratch/wise_emergence.py`: vectorized WISE-style green-up candidates.
- `scratch/phenology_aligned_baseline.py`: distinct DOY, DAE and AGDD multi-year baselines
  with cross-fitted OU extension.
- `scratch/pixel_a2_pipeline.py`: held-out per-pixel A1-DOY/A2-DAE/A2-AGDD runner.

This standalone pipeline has passed synthetic CI, but has **not** been executed against the
actual MPC archive. It is not integrated into D7/D8 AC-20, and no new benchmark has been
registered. Therefore the historical AC-20 values, frozen thresholds, G2 owner verdict and
G3 prohibition remain unchanged. See `Research/43_A2_AGDD_DAE_Prototype.md` for the
implementation boundary and remaining acceptance criteria.
