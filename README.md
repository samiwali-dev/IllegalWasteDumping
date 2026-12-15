# رصد المخلفات (WasteWatch)

منصة تكتشف رمي المخلفات في الفيديو: **متى** رُمي الشيء، **وأين**، **وما هو**، وتجهّز حزمة أدلة يراجعها إنسان. لا تتعرف على الوجوه ولا تحدد هوية الأشخاص ولا تصدر أي إجراء عقابي تلقائياً.

المشروع كله في مجلد [`wastewatch/`](wastewatch/README.md): الخادم والنماذج المدربة والموقع والاختبارات والتقارير.

## التشغيل على جهازك (ويندوز)

المطلوب: [Python 3.13](https://www.python.org/downloads/) و[Git](https://git-scm.com/). كرت NVIDIA اختياري (يسرّع التحليل)؛ بدونه يشتغل على المعالج بشكل أبطأ.

```powershell
git clone https://github.com/samiwali-dev/IllegalWasteDumping.git
cd IllegalWasteDumping
powershell -ExecutionPolicy Bypass -File .\wastewatch\setup.ps1
powershell -ExecutionPolicy Bypass -File .\wastewatch\run.ps1
```

ثم افتح **http://localhost:8100**. من نفس الجهاز ما يحتاج تسجيل دخول.

- `setup.ps1` يسوّي مرة وحدة: ينشئ `.venv` ويثبّت PyTorch (نسخة CUDA لو فيه كرت NVIDIA، وإلا نسخة المعالج) وباقي المكتبات. لفرض نسخة المعالج: `setup.ps1 -Cpu`.
- النماذج المدربة موجودة في المستودع (`wastewatch/algorithms/`) فما تحتاج تدريب.
- أول تحليل يحمّل تلقائياً مشفّر نص CLIP (حوالي 338 ميجا) لكاشف المخلفات، مرة وحدة فقط.
- حساب المدير (للدخول من جهاز ثاني): كلمة المرور الأولى تنكتب في `wastewatch/data/initial_admin.txt` عند أول تشغيل.

### الاختبارات

```powershell
cd wastewatch
..\.venv\Scripts\python -m pytest -q
```

الاختبارات اللي تحتاج بيانات MIVIA تُتخطى مع ذكر السبب إذا ما كانت البيانات موجودة.

### البيانات (غير مرفوعة)

الفيديوهات ما هي في المستودع. التحليل يشتغل على أي فيديو ترفعه من الموقع. للتدريب أو التقييم أو صفحة الوسم تحتاج تحميل مجموعة MIVIA-IWDD 500 ووضعها في `datasets/MIVIA-IWDD 500/` (التفاصيل في [`wastewatch/README.md`](wastewatch/README.md)).

## Run it on your computer (Windows)

Needs [Python 3.13](https://www.python.org/downloads/) and [Git](https://git-scm.com/). An NVIDIA GPU is optional (faster analysis); without one it runs on the CPU, more slowly.

```powershell
git clone https://github.com/samiwali-dev/IllegalWasteDumping.git
cd IllegalWasteDumping
powershell -ExecutionPolicy Bypass -File .\wastewatch\setup.ps1
powershell -ExecutionPolicy Bypass -File .\wastewatch\run.ps1
```

Then open **http://localhost:8100**. On the same computer no sign-in is needed.

- `setup.ps1` runs once: it makes `.venv` and installs PyTorch (CUDA build if an NVIDIA GPU is found, else CPU; force CPU with `-Cpu`) and the other requirements.
- The trained models are in the repository (`wastewatch/algorithms/`); no training is needed.
- The first analysis downloads the CLIP text encoder (about 338 MB) used by the waste detector, once.
- Tests: `cd wastewatch; ..\.venv\Scripts\python -m pytest -q`. Tests that need the MIVIA videos are skipped, with the reason, when the dataset is absent.
- The videos are not in the repository. Training, evaluation and the labelling page need the MIVIA-IWDD 500 dataset in `datasets/MIVIA-IWDD 500/`.

## المحتويات

```text
wastewatch/        المنصة (v4): backend، web، algorithms، training، evaluation، tests، docs، reports
third_party/       حزمة MoViNet (كود البنية فقط)
results/           مقارنة الخوارزميات ونماذج v1 إلى v3 المدربة ومخرجاتها
```

ملاحظة: مجموعة الاختبار الرسمية اطُّلع عليها في الإصدارات v1 إلى v3، فأرقام تلك الإصدارات استكشافية وليست تقديراً نظيفاً.
