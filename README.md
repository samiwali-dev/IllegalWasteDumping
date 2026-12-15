# رصد المخلفات (WasteWatch)

المشروع كله في مجلد [`wastewatch/`](wastewatch/README.md): الخادم والنماذج والموقع والاختبارات والتقارير.

```text
wastewatch/        المنصة (v4): backend، web، training، evaluation، tests، docs، reports
datasets/          البيانات (غير مرفوعة على git): MIVIA-IWDD 500، TACO، labels_v4 ...
weights/           ملفات خارجية غير مرفوعة: مشفّر نص CLIP المستخدم مع YOLO-World
third_party/       حزمة MoViNet (كود البنية فقط، بدون أوزان)
results/           مقارنة الخوارزميات ونماذج v1 إلى v3 المدربة ومخرجاتها
output/            ملفات PDF للمذاكرة والمناقشة
project-study-guide/
```

التشغيل على هذا الجهاز (كرت RTX عبر CUDA):

```powershell
powershell -ExecutionPolicy Bypass -File .\wastewatch\start-public.ps1 -LocalOnly
```

ثم افتح http://localhost:8000

كود الإصدارات القديمة (v1 إلى v3: `api.py` و`src/` و`expo-app/` و`tools/`) حُذف من المجلد وما زال في سجل git. نتائجها ونماذجها المدربة باقية في `results/`.
ملاحظة مهمة من تلك الإصدارات: مجموعة الاختبار الرسمية اطُّلع عليها في v1 إلى v3، فأرقامها استكشافية وليست تقديراً نظيفاً.
