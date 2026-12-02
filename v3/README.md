# V3 · L3–L5 ve yedi nokta eğitimi

Bu eğitim paketi, ön-arka bel grafisinde her L3, L4 ve L5 omurunun sınıfını, kutusunu ve yedi anatomik noktasını tek `YOLO11n-pose` modeliyle öğrenir. İlk koşu `normal` profiliyle tam görüntüler üzerinde çalışır. İkinci deney için döndürme ve ölçekleme profili ile eğitim yakın planlarını ayrı komutlar halinde kullanabilirsiniz.

## 1. Diğer bilgisayarda kurulum

Windows PowerShell'de deponun `v3` klasörüne girin. Python 3.11 veya 3.12 kullanın.

```powershell
cd SpineTargetDetection\v3
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

`py -3.12` yoksa Python 3.11 için `py -3.11` veya kurulu sürüm için `python` kullanabilirsiniz. Linux/macOS'ta `python3 -m venv .venv` ve `.venv/bin/python` kullanın. NVIDIA GPU üzerinde eğitim için [PyTorch kurulum seçicisinden](https://pytorch.org/get-started/locally/) bilgisayara uygun CUDA sürümünü aynı sanal ortama kurun. GPU denetimi `True` dönünce `--device 0` kullanın. CPU denemesi için `--device cpu` seçin.

## 2. Roboflow verisini hazırla

Roboflow'da güncel ve onaylanmış **Keypoint Detection** sürümünü **YOLOv8 Keypoint TXT** olarak dışa aktarın. Görüntülerin ve etiketlerin bulunduğu ZIP'i `v3/data/` altında açın. Örnek konum `data/roboflow/data.yaml`. ZIP'teki mevcut klasörleri `data.yaml` ile birlikte taşıyın. Yüksek çözünürlük deneyi için özgün çözünürlüğü koruyun. İlk deneyde Roboflow sürümünde veri artırmayı kapatın.

Yeni sürümü eski dışa aktarımla karışmaması için ayrı bir klasöre çıkarın. Örneğin `data/roboflow_yeni/data.yaml` kullanıyorsanız aşağıdaki komutlarda `--data` yolunu buna göre değiştirin. Tek bir yeni etiketsiz görüntüyü görmek için `preview` komutu yeterli. Doğruluk ölçümü için o görüntünün kontrol edilmiş referans etiketleri olmalı ve görüntü eğitim bölümünden ayrı tutulmalı.

`train --auto-split` hazır bölüm gerektirmez. Mevcut klasörlerdeki etiketli verileri yaklaşık %75 `train`, %12,5 `val` ve %12,5 `test` olarak ayırır. Klasörleri daha önce sabitlediyseniz `--auto-split` seçeneğini vermeden onları kullanabilirsiniz. Otomatik bölmeyi ilk deneyden önce uygulayın ve sonraki deneylerde aynı test setini koruyun.

Aynı hastaya ait birden fazla görüntü varsa `--groups data/groups.csv` verin. CSV'de `image,patient_id` sütunları yer almalı. `image` dışa aktarılmış dosyanın uzantılı adı, `patient_id` ise anonim grup kodudur. Otomatik bölmede aynı hasta tek bölümde kalır. Hasta kodu verilmezse bölme görüntü bazındadır. Kod byte düzeyindeki birebir kopyaları denetler. Kırpılarak veya yeniden sıkıştırılarak oluşturulmuş kopyaları kaynak kayıtlarından kontrol edin.

```powershell
.\.venv\Scripts\python.exe run.py check --data data/roboflow/data.yaml
```

`check` komutu hazır bölümleri denetler. Otomatik bölme yapacaksanız aşağıdaki eğitim komutu aynı denetimleri kendi akışında yürütür. Üç sınıf, `[7, 3]` şeması, görsel/etiket eşleşmesi, görünürlük sayımları ve bir karede tekrar etiketlenen seviyeler kontrol edilir. Bilerek boş bırakılan negatif örnek için boş `.txt` gerekir. Nokta sırasını görsel örneklerle doğrulayın. Önizleme ve rapor noktaları dışa aktarım sırasına göre numaralandırır.

## 3. Önce normal eğitim

```powershell
.\.venv\Scripts\python.exe run.py train --data data/roboflow/data.yaml --auto-split --profile normal --epochs 2 --batch 4 --device 0 --name smoke
.\.venv\Scripts\python.exe run.py train --data runs/smoke/split/data.yaml --profile normal --epochs 100 --batch 8 --imgsz 640 --device 0 --name normal_640
```

İlk komut veriyi böler, bölme listesini `runs/smoke/split/split_manifest.csv` dosyasına kaydeder ve iki tur eğitimle akışı kontrol eder. İkinci komut aynı bölümleri kullanarak asıl eğitimi yapar. Tek adımda asıl eğitime başlamak için ilk komutta `--epochs 100 --batch 8 --name normal_640` kullanabilirsiniz. O durumda bölümler `runs/normal_640/split/` altında olur. Başlangıç ağırlığı `yolo11n-pose.pt` ilk kullanımda indirilir. İnternetsiz çalıştırmak için ağırlığı önceden edinip `--weights weights/yolo11n-pose.pt` verin. GPU belleği yetmezse `--batch 4` deneyin. Her koşu için benzersiz `--name` kullanın.

Eğitim bitince kod `weights/best.pt` ağırlığını açar ve tam karelerde **doğrulama (`val`)** raporunu otomatik üretir. Terminalde önce 7 nokta tablosu, sonra omur tablosu görünür. Dosyalar `v3/runs/normal_640/sonuc_val.txt` ve `sonuc_val.json` altında saklanır. `results.csv` epoch sonuçlarını, `args.yaml` eğitim ayarlarını içerir. Başka bilgisayarda tahmin almak için `best.pt` dosyasını özel bir yoldan ayrıca taşıyın.

## 4. Sonra artırma ve yakın plan deneyleri

Her karşılaştırmada orijinal `yolo11n-pose.pt` başlangıç ağırlığına dönün. Bölümleri, seed değerini ve giriş boyutunu aynı tutun.

```powershell
# B · Hafif döndürme, kaydırma, ölçek ve parlaklık değişimi
.\.venv\Scripts\python.exe run.py train --data runs/normal_640/data.yaml --profile augment --device 0 --name augment_640

# C · Yalnızca eğitim bölümüne 1.25x ve 1.5x kırpımlar ekle
.\.venv\Scripts\python.exe run.py prepare-zoom --data runs/normal_640/data.yaml --out data/with_zoom --zoom 1.25 1.5
.\.venv\Scripts\python.exe run.py train --data data/with_zoom/data.yaml --profile normal --device 0 --name zoom_640
```

`prepare-zoom`, tam kareleri korur ve yalnızca train bölümüne kırpım ekler. Kırpım sırasında noktalar yeni koordinatlara taşınır, kadraj dışındaki noktalar `0` olur. Bir omur sınırda kısmen kalır ve kutu alanının %75'inden azı görünürse o kırpım eğitim kopyası olarak kullanılmaz. `%75` bir araştırma varsayılanıdır. `--groups` kullanacaksanız özgün dışa aktarımı `prepare-zoom` öncesinde denetleyin. Üretilen görüntü adları yeni olduğundan eski CSV'yi kırpılmış sete doğrudan vermeyin.

Giriş boyutunu ayrıca karşılaştırabilirsiniz. Seçtiğiniz deney komutunda `--imgsz 960` ve yeni bir koşu adı kullanın. Aynı gündeki koşuları karşılaştırırken eğitim süresini ve toplam görüntü sayısını da not edin. Kapatma, burada tanımlanan normal, artırma ve kırpım deneylerinden sonra ayrı bir deney olarak eklenebilir.

## 5. Tam kare ve yakın planı ölç

```powershell
.\.venv\Scripts\python.exe run.py evaluate --data runs/normal_640/data.yaml --weights runs/normal_640/weights/best.pt --split val --device 0 --out runs/normal_640/zoom_val.json
.\.venv\Scripts\python.exe run.py evaluate --data runs/normal_640/data.yaml --weights runs/zoom_640/weights/best.pt --split val --device 0 --out runs/zoom_640/zoom_val.json
# Model seçimi bittikten sonra sabit test seti
.\.venv\Scripts\python.exe run.py evaluate --data runs/normal_640/data.yaml --weights runs/normal_640/weights/best.pt --split test --device 0 --out runs/normal_640/sonuc_test.json
```

Her `evaluate --out ...json` komutu aynı isimle okunabilir bir `.txt` de oluşturur. Sonuç sırası şöyledir.

1. **Nokta doğruluğu.** P1–P7 için L3, L4, L5 ve genel yüzde, doğru/toplam sayısıyla gösterilir. Bir nokta, doğru omurda bulunur ve referans noktasına uzaklığı kutu genişliğinin %5'ini aşmazsa başarılıdır. Bu oran PCK@0.05'tir. Görünürlük `2` olan referanslar paydada kalır. Omur kaçırılırsa, seviye yanlışsa veya nokta güven eşiğinin altındaysa sonuç başarısız sayılır. JSON %10 eşiğini ve eşleşen noktaların piksel hatasını da içerir.
2. **Omur bulunma oranı.** Her seviyede ve genel olarak, doğru sınıfta ve kutu IoU değeri en az 0,50 ile eşleşen omurların referans omurlara oranı gösterilir.

Genel sütun doğru ve toplam sayıları birleştirir. Hiç değerlendirilebilir örneği olmayan satırda `Veri yok` görünür. Nokta adlarını doğruladığınız dışa aktarım sırasına göre `--point-names` ardından yedi ad vererek değiştirebilirsiniz. Kırpımdan dolayı ölçüm dışında kalan kısmi kutuların sayısı her ölçekte gösterilir. 960 piksel modeli değerlendiriyorsanız `--imgsz 960` verin.

Tek görüntüye tahmini çizmek için:

```powershell
.\.venv\Scripts\python.exe run.py preview --weights runs/normal_640/weights/best.pt --image "data/roboflow/test/images/ornek.jpg" --zoom 1.5 --out runs/onizleme.png
```

`ornek.jpg` yerine gerçek dosya adını yazın. Tam kare önizlemesi için `--zoom 1` kullanın. Yerel `data/`, `runs/` ve `weights/` klasörleri Git tarafından yok sayılır. Ham röntgenler, model çıktıları ve ağırlıkların paylaşımını kurumunuzun izin verdiği özel kanaldan yapın.

## 6. Web arayüzü

Eğitilmiş bir ağırlıkla tahminleri tarayıcıda görmek için:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
.\.venv\Scripts\python.exe -m streamlit run web_app.py
```

Windows'ta `start_web.bat` dosyasına çift tıklamak da yeterli. Arayüz `runs/<koşu>/weights/` altındaki ağırlıkları listeler, bir veya birden fazla görüntüde L3–L5 omurlarını ve yedi noktayı çizer, nokta güvenlerini tabloda gösterir ve sonucu PNG ile JSON olarak indirmenizi sağlar. `Model raporu` sekmesi seçili koşunun `sonuc_*.txt` raporunu ve eğitim eğrilerini gösterir. Yüklenen görüntüler diske yazılmaz.
