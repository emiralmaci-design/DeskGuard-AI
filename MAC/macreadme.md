# MacDeskGuard

macOS için `mac` ön ekli, bağımsız DeskGuard sürümü.

## Kurulum

```zsh
python3 -m venv .venv
.venv/bin/python -m pip install -r macrequirements.txt
```

Terminal’den önce kamera erişimi ve gerektiğinde Accessibility izinlerini uygulamaya verin.

## Kullanım

Yüz kaydı:

```zsh
./macenroll.bat
```

Önizlemeli çalışma:

```zsh
./macprewiew.bat
```

Arka plan benzeri çalışma:

```zsh
./macstart.bat
```

Dosya `.bat` uzantılı olsa da macOS tarafında zsh betiği olarak hazırlanmıştır; ilk çalıştırmadan önce:

```zsh
chmod +x macstart.bat macprewiew.bat macenroll.bat
```

Python doğrudan:

```zsh
.venv/bin/python macmain.py --preview --timeout 3
```

Mac sürümü, Windows’ta kullanılan Win32 API’leri yerine AppleScript ve `pmset` kullanır. Virtual Desktop tuşları macOS yerleşik kısayollarına bağlıdır ve sistem sürümüne göre değişebilir.
