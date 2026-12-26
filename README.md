<h1 align="center">🏫 ATÜ Kampüs → Minecraft</h1>

<p align="center">Açık harita verisinden, Adana Alparslan Türkeş Bilim ve Teknoloji Üniversitesi kampüsünü<br>3 kat büyütülmüş, içinde gezilebilen bir Minecraft Java dünyasına çeviren Python aracı.</p>

<p align="center">
  <a href="https://github.com/EfeTalhaDolgun/atu-kampus-minecraft/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/EfeTalhaDolgun/atu-kampus-minecraft/actions/workflows/tests.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="Lisans: MIT" src="https://img.shields.io/badge/lisans-MIT-green"></a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white">
  <img alt="SciPy" src="https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white">
  <img alt="OpenStreetMap" src="https://img.shields.io/badge/OpenStreetMap-7EBC6F?style=for-the-badge&logo=openstreetmap&logoColor=white">
</p>

<p align="center"><a href="#kurulum">Kurulum</a> · <a href="#kullanım">Kullanım</a> · <a href="#testler">Testler</a> · <a href="#veri-kaynakları-ve-lisans">Veri kaynakları</a></p>

<p align="center"><img src="docs/onizleme.png" alt="Üretilen dünyanın izometrik görünümü" width="900"></p>

> **English:** A Python pipeline that turns open map data (OpenStreetMap / Overture) into a playable Minecraft Java world of a university campus. It writes NBT and Anvil region files directly, without any Minecraft library.

## Öne çıkanlar

- 🧱 **Minecraft kütüphanesi yok:** NBT, Anvil region (`.mca`) ve Sponge schematic (`.schem`) formatları sıfırdan yazıldı.
- 🏢 **Binalar yeniden inşa edilir:** Gerçek bina sınırları blok ızgarasına oturtulur; kat, pencere, kapı ve tırmanılabilir merdiven eklenir.
- 🌳 **Gerçek çevre:** Arazi yüksekliği, yollar, ağaçlar, su, otopark, durak ve geçitler haritadan gelir.
- ✏️ **Elle düzeltme:** Kat sayıları `binalar.json` üzerinden bina bina değiştirilebilir.
- 🔍 **Doğrulama:** `verify_world.py` üretilen dünyayı diskten geri okuyup izometrik resmini çizer.

## Sayılarla

| | |
|---|---|
| Harita boyutu | 2160 × 2157 blok |
| Yazılan chunk | 18.225 |
| Girdi | 189 bina sınırı, 112 altyapı öğesi |
| Üretim süresi | yaklaşık 3,5 dakika (kendi bilgisayarımda) |
| Test | 27 |

<p align="center"><img src="docs/yakin-plan.png" alt="Kampüs merkezinin yakın plan görünümü" width="800"></p>

## Nasıl çalışır

```mermaid
flowchart LR
    A[.schem arazi] --> M[Kampüs modeli]
    B[.glb zemin, yol, ağaç] --> M
    C[GeoJSON binalar] --> M
    D[GeoJSON altyapı] --> M
    M --> E[NBT + Anvil yazıcı]
    E --> F[Minecraft dünyası]
```

| Modül | Görevi |
|---|---|
| `okul_mc/schem.py` | Sponge schematic okur |
| `okul_mc/glb.py`, `landscape.py`, `ground.py` | 3B harita modelinden zemin, yol, ağaç ve su katmanlarını çıkarır |
| `okul_mc/footprints.py` | Bina sınırlarını GeoJSON'dan ızgaraya aktarır |
| `okul_mc/infra.py` | Otopark, durak, yaya geçidi ve kapıları ekler |
| `okul_mc/campus.py` | Hepsini tek bir dünya modelinde birleştirir |
| `okul_mc/world.py`, `anvil.py`, `nbt.py` | Modeli oynanabilir dünya klasörü olarak yazar |

## Çözülen problemler

**Dünya dosyasını elle yazmak.** Minecraft her 16×16×16'lık bölümü, blok listesine işaret eden sıkıştırılmış sayılar olarak saklar. 1.16'dan beri bir sayı iki `long` arasına bölünemez. `anvil.py` bu paketlemeyi NumPy ile yapar; testler paketleyip geri açarak ve bilinen bir yerleşimle karşılaştırarak doğrular.

**Büyütünce bozulan binalar.** 1:1 modelin bloklarını 3 kat büyütmek duvarları kalınlaştırır ve kenarları basamaklı bırakır. Bu yüzden binalar kopyalanmaz, sınırlarından yeniden kurulur: tek blok kalınlığında duvar, 7 blokta bir kat, kapı ve merdiven boşluğu.

**Çapraz duvarlarda pencere aralığı.** Pencereler x veya z eksenine göre dizilince çapraz cephelerde sıklaşıp bozulur. Çözüm, bulanıklaştırılmış bina sınırının gradyanından duvarın yönünü bulup pencereleri duvar boyunca saymak. Düz, çapraz ve kavisli duvarlar aynı ritmi alır.

**Yürünebilir arazi.** Ölçek büyüyünce yamaçlar tırmanılamayan basamaklara dönüşür. `limit_slope`, komşu bloklar arasındaki fark en fazla 1 olana kadar çukurları doldurur, bina zeminlerine dokunmaz.

**Farklı kaynakları hizalamak.** Bina verisi enlem/boylam, 3B model metre, dünya ise blok kullanır. Hepsi ortak bir merkeze göre tek ızgaraya izdüşürülür.

## Kurulum

Python 3.10+ gerekir.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Kullanım

İki girdi dosyası repoda yoktur, kendin sağlaman gerekir: alanın 1:1 `.schem` dosyası ve OpenGeoWorld'den alınmış `.glb` modeli. Bina ve altyapı verisi (`*.geojson`) repodadır.

```bash
python build_world.py okul_kampus.schem "ATU Kampus x3" --glb kampus.glb --buildings kampus_binalar.geojson --infra kampus_altyapi.geojson
```

Dünyayı Minecraft'ın kayıt klasörüne kopyalamak için (Windows, aynı isimde dünya varsa önce yedekler):

```powershell
.\kur.ps1 -Name "ATU Kampus x3"
```

Üretilen dünyanın bir bölgesini resme dökmek için:

```bash
python verify_world.py "ATU Kampus x3" cikti.png --box 0 0 400 400
```

Dünya 1.20.1 formatında yazılır; daha yeni Java sürümleri açarken kendisi yükseltir.

## Testler

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Veri kaynakları ve lisans

Kod [MIT](LICENSE) lisanslıdır. Harita verisi kendi lisansıyla gelir:

- `kampus_binalar.geojson`, `kampus_altyapi.geojson` ve bunlardan türetilen `binalar.json`: [Overture Maps](https://overturemaps.org), © [OpenStreetMap katkıcıları](https://www.openstreetmap.org/copyright) ve Microsoft ML Buildings, [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
- Arazi yüksekliği: AWS Terrain Tiles (Mapzen / Tilezen).
- Zemin renkleri: Esri World Imagery'den türetildi. Uydu görüntüsünün kendisi repoda yer almaz.

Bu bir öğrenci projesidir; üniversitenin, Mojang'ın veya Microsoft'un resmî ürünü değildir.
