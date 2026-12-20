# DeskGuard AI

Windows masaüstü güvenliği ve kameraya dayalı jest kontrolü.

## Başlangıç

1. Python 3.12 sanal ortamı oluşturun:
   ```bat
   py -3.12 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Yüz profilini kaydedin:
   ```bat
   enroll.bat
   ```
3. Uygulamayı başlatın:
   ```bat
   start.bat
   ```

Önizleme için `preview.bat` kullanılabilir.

## Komut Satırı

```bat
.venv\Scripts\python.exe main.py --mode screen --timeout 3 --preview
```

Önemli seçenekler:

- `--mode screen|lock`: Kullanıcı ayrıldığında ekranı kapatma veya Windows oturumunu kilitleme.
- `--timeout SANİYE`: Kullanıcıyı ayrılmış saymadan önce beklenen süre.
- `--preview`: Kamera ve durum önizleme penceresini açar.
- `--enroll`: Beş açılı yüz kaydı başlatır.
- `--no-gestures`: Jest motorunu devre dışı bırakır.
- `--camera INDEKS`: Kamera indeksini seçer.
- `--similarity DEĞER`: Face ID benzerlik eşikleri.

Gerekli modeller [models/](models/) klasöründe bulunmalıdır. Eksik modeller uygulama tarafından indirilmeyi dener.

## Güvenlik

- Kameradan elde edilen yüz verileri yerel [models/owner_face.npz](models/owner_face.npz) dosyasında saklanır.
- Uygulama tek örnek olarak çalışır.
- Face ID yalnızca yerel karşılaştırma yapar.
- Kamera ve ekran otomasyonu Windows izinleriyle sınırlıdır.
