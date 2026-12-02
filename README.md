# SpineBeam-AI

Ön-arka bel grafisinde L3, L4 ve L5 omurlarını ve her omurun yedi anatomik noktasını tek YOLO Pose modeliyle bulan araştırma projesi. Araştırma amaçlıdır, klinik karar için kullanılmaz.

- [`v3/`](v3/README.md): eğitim, değerlendirme ve tahmin kodu.
- `v3/models/normal_640_gpu/`: yayındaki web arayüzünün kullandığı eğitilmiş ağırlık ve doğrulama raporu.

## Web arayüzü

Depo Streamlit Community Cloud ile yayınlanacak şekilde hazırdır: giriş dosyası `streamlit_app.py`, Python 3.12. Kök dizindeki `requirements.txt` ve `packages.txt` sunucu kurulumunu tanımlar.

Yerelde çalıştırmak için:

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```
