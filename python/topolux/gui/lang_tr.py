"""Turkish texts of the interface. Keys are the English texts in the code."""

TR: dict[str, str] = {
    # times and numbers
    "{n} s": "{n} sn",
    "{m} min {s} s": "{m} dk {s} sn",
    "{h} h {m} min": "{h} sa {m} dk",
    "just now": "az önce",
    "{n} min ago": "{n} dk önce",
    "{n} h ago": "{n} sa önce",
    "{n} days ago": "{n} gün önce",
    # navigation and window
    "Home": "Başlangıç",
    "Project": "Proje",
    "Process": "İşlem",
    "Map": "Harita",
    "3D": "3B",
    "Results": "Sonuçlar",
    "View": "Görünüm",
    "Theme and language": "Tema ve dil",
    "Theme": "Tema",
    "Language": "Dil",
    "Dark": "Koyu",
    "Light": "Açık",
    "Same as the system": "Sistemle aynı",
    "Which COLMAP is used, or download the official build": "Hangi COLMAP kullanılıyor; resmi sürümü indir",
    "Save": "Kaydet",
    "Save the settings (Ctrl+S)": "Ayarları kaydet (Ctrl+S)",
    "Run every step that is not up to date (F5)": "Güncel olmayan her adımı çalıştır (F5)",
    "Stop after the current step (Esc)": "Bu adım bitince durdur (Esc)",
    "Unsaved changes": "Kaydedilmemiş değişiklik",
    "Topolux project (*.toml)": "Topolux projesi (*.toml)",
    "Opened {p}": "Açıldı: {p}",
    "Saved {p}": "Kaydedildi: {p}",
    "Save the changed settings first?": "Değişen ayarlar önce kaydedilsin mi?",
    "Making the sample survey…": "Örnek uçuş hazırlanıyor…",
    "The sample survey is in {p}": "Örnek uçuş burada: {p}",
    "Could not make the sample:\n{e}": "Örnek hazırlanamadı:\n{e}",
    "Could not open {p}:\n{e}": "{p} açılamadı:\n{e}",
    "COLMAP is still downloading; start again when it has finished.":
        "COLMAP hâlâ iniyor; indirme bitince yeniden başlatın.",
    "Processing": "İşleme",
    "Processing started": "İşlem başladı",
    "Stopping after the current step…": "Bu adım bitince duracak…",
    "Finished in {t}": "{t} içinde bitti",
    "Stopped": "Durduruldu",
    "Failed: {e}": "Hata: {e}",
    "All done": "Hepsi tamam",
    "Processing failed": "İşlem başarısız oldu",
    "Processing failed:\n{e}\n\nThe log on the Process page has the details.":
        "İşlem başarısız oldu:\n{e}\n\nAyrıntılar İşlem sayfasındaki kayıtta.",
    "Cannot list the steps: {e}": "Adımlar listelenemiyor: {e}",
    "Processing is running. Stop it and quit?": "İşlem sürüyor. Durdurup çıkılsın mı?",
    "Process again": "Yeniden işle",
    # start page
    "New project": "Yeni proje",
    "Open project": "Proje aç",
    "Try the sample": "Örneği dene",
    "Pick a folder of photos. Topolux reads the camera, GPS and coordinate system for you.":
        "Fotoğraf klasörünü seçin. Kamerayı, GPS'i ve koordinat sistemini Topolux bulur.",
    "Open a topolux.toml made here or on the command line.":
        "Burada ya da komut satırında hazırlanmış bir topolux.toml açın.",
    "A small made-up drone survey with control points, ready in under a minute.":
        "Yer kontrol noktalı küçük, yapay bir drone uçuşu; bir dakikadan kısa sürede hazır.",
    "Photos to maps, surface models and 3D models, on your own computer.":
        "Fotoğraflardan harita, yüzey modeli ve 3B model, kendi bilgisayarınızda.",
    "Recent projects": "Son projeler",
    "Projects you open or create show here.": "Açtığınız ya da oluşturduğunuz projeler burada görünür.",
    "Documentation": "Belgeler",
    "Changed {t}": "Değişiklik: {t}",
    "not processed yet": "henüz işlenmedi",
    # project page
    "Open folder": "Klasörü aç",
    "All settings": "Tüm ayarlar",
    "Photos": "Fotoğraflar",
    "Positions": "Konumlar",
    "Coordinate system": "Koordinat sistemi",
    "Ground control": "Yer kontrol",
    "Quality": "Kalite",
    "How much detail to compute. Higher quality takes longer and needs more memory.":
        "Ne kadar ayrıntı hesaplanacağı. Yüksek kalite daha uzun sürer ve daha çok bellek ister.",
    "Custom settings": "Özel ayarlar",
    "Outputs": "Çıktılar",
    "Turn off what you don't need; processing gets faster.":
        "Gerekmeyenleri kapatın; işlem hızlanır.",
    "Coordinates and ground control": "Koordinatlar ve yer kontrol",
    "Output coordinate system": "Çıktı koordinat sistemi",
    "Control points file": "Kontrol noktası dosyası",
    "Marks on the photos": "Fotoğraflardaki işaretler",
    "CSV or TXT: name, X, Y, Z (optional)": "CSV ya da TXT: ad, X, Y, Z (isteğe bağlı)",
    "CSV: point, photo, column, row (optional)": "CSV: nokta, fotoğraf, sütun, satır (isteğe bağlı)",
    "CSV or TXT: name, X, Y, Z": "CSV ya da TXT: ad, X, Y, Z",
    "CSV: point, photo, column, row": "CSV: nokta, fotoğraf, sütun, satır",
    "Point files (*.csv *.txt);;All files (*)": "Nokta dosyaları (*.csv *.txt);;Tüm dosyalar (*)",
    "Choose a file": "Dosya seçin",
    "Browse…": "Gözat…",
    "Automatic": "Otomatik",
    "Automatic (UTM zone of the area)": "Otomatik (alanın UTM dilimi)",
    "UTM zone of the area": "Alanın UTM dilimi",
    "custom": "özel",
    "Suggested for this area: {n}": "Bu alan için önerilen: {n}",
    "Reading the photos": "Fotoğraflar okunuyor",
    "No photos in {f}": "{f} içinde fotoğraf yok",
    "Unknown camera": "Bilinmeyen kamera",
    "{n} RTK fixed": "{n} RTK fixed",
    "from the photos (GPS)": "fotoğraflardan (GPS)",
    "None": "Yok",
    "Photos have no GPS; use control points": "Fotoğraflarda GPS yok; kontrol noktası kullanın",
    "From a file": "Dosyadan",
    "GNSS processing": "GNSS çözümü",
    "Not used": "Kullanılmıyor",
    "File set": "Dosya seçili",
    "{g} control, {c} check  ·  {f}": "{g} kontrol, {c} denetim  ·  {f}",
    "Optional; improves absolute accuracy": "İsteğe bağlı; mutlak doğruluğu artırır",
    "The control points look like {g}, but they are read as {u}. Pick their system under System of the "
    "control points.": "Kontrol noktaları {g} sisteminde görünüyor ama {u} olarak okunuyor. Sistemlerini "
                       "Kontrol noktalarının sistemi alanından seçin.",
    "Back": "Geri",
    "Options": "Seçenekler",
    "Project file": "Proje dosyası",
    "The project file as it will be saved. Edit it and press Apply.":
        "Kaydedilecek haliyle proje dosyası. Düzenleyip Uygula'ya basın.",
    "Apply": "Uygula",
    "Applied": "Uygulandı",
    "Not applied: {e}": "Uygulanmadı: {e}",
    "Search options, e.g. resolution, GPU, GCP": "Seçeneklerde ara, örn. çözünürlük, GPU, GCP",
    "No option matches the search.": "Aramaya uyan seçenek yok.",
    # presets and outputs
    "Fast": "Hızlı",
    "Quick look in the field: smaller images, no geometric check in dense matching.":
        "Arazide hızlı bakış: küçük görüntüler, yoğun eşlemede geometrik denetim yok.",
    "Balanced": "Dengeli",
    "Good maps for most surveys in a fraction of the full-quality time.":
        "Çoğu iş için iyi haritalar; tam kalitenin küçük bir kısmı kadar sürede.",
    "High quality": "Yüksek kalite",
    "Full detail for final deliverables; dense matching takes several times longer.":
        "Teslim ürünleri için tam ayrıntı; yoğun eşleme birkaç kat uzun sürer.",
    "Dense point cloud": "Yoğun nokta bulutu",
    "Surface model (DSM)": "Yüzey modeli (SYM)",
    "Terrain model (DTM)": "Arazi modeli (SAM)",
    "Orthomosaic": "Ortomozaik",
    "Textured 3D mesh": "Dokulu 3B model",
    "Point classes": "Nokta sınıfları",
    "Quality report": "Kalite raporu",
    # process page
    "Ready to process": "İşlemeye hazır",
    "Some steps need processing": "Bazı adımlar işlenecek",
    "Everything is up to date": "Her şey güncel",
    "Change a setting to process again, or process everything from the start.":
        "Yeniden işlemek için bir ayarı değiştirin ya da her şeyi baştan işleyin.",
    "Start processing": "İşlemi başlat",
    "Process all again": "Hepsini yeniden işle",
    "Stop": "Durdur",
    "Log": "Kayıt",
    "Copy": "Kopyala",
    "Elapsed {t}": "Geçen süre {t}",
    "About {t} left": "Yaklaşık {t} kaldı",
    "about {t} left": "yaklaşık {t} kaldı",
    "GNSS positions": "GNSS konumları",
    "Solve the drone positions from raw GNSS data": "Drone konumlarını ham GNSS verisinden çöz",
    "Read the photos, cameras and positions": "Fotoğrafları, kameraları ve konumları oku",
    "Read GCP coordinates and image points": "YKN koordinatlarını ve görüntü noktalarını oku",
    "Alignment": "Hizalama",
    "Match photos and find the camera poses": "Fotoğrafları eşle, kamera konumlarını bul",
    "Georeferencing": "Coğrafi konumlandırma",
    "Place the model in the target coordinate system": "Modeli hedef koordinat sistemine yerleştir",
    "Bundle adjustment": "Demet dengelemesi",
    "Refine cameras and lens with positions and GCPs": "Kameraları ve merceği konumlar ve YKN'lerle iyileştir",
    "Depth maps and the fused point cloud": "Derinlik haritaları ve birleşik nokta bulutu",
    "Surface model": "Yüzey modeli",
    "Digital surface model (DSM)": "Sayısal yüzey modeli (SYM)",
    "Terrain model": "Arazi modeli",
    "Ground filter and digital terrain model (DTM)": "Zemin süzme ve sayısal arazi modeli (SAM)",
    "True orthophoto from the photos and the DSM": "Fotoğraflardan ve SYM'den gerçek ortofoto",
    "3D mesh": "3B model",
    "Textured surface mesh": "Dokulu yüzey modeli",
    "Ground, vegetation, buildings": "Zemin, bitki örtüsü, binalar",
    "Reflectance": "Yansıtım",
    "Multispectral reflectance and indices": "Multispektral yansıtım ve indeksler",
    "Temperature": "Sıcaklık",
    "Radiometric temperature map": "Radyometrik sıcaklık haritası",
    "Gaussian splats": "Gauss splat",
    "Photorealistic 3D model": "Fotogerçekçi 3B model",
    "Report": "Rapor",
    "Waiting": "Bekliyor",
    "Up to date": "Güncel",
    "Running": "Çalışıyor",
    "Done": "Bitti",
    "Failed": "Hata",
    "Off": "Kapalı",
    "Done earlier": "Daha önce bitti",
    # map
    "Cameras": "Kameralar",
    "Fit": "Sığdır",
    "Open file": "Dosyayı aç",
    "Maps show here once the orthomosaic or the surface model is ready.":
        "Ortomozaik ya da yüzey modeli hazır olunca haritalar burada görünür.",
    "Height {lo} to {hi} m": "Yükseklik {lo} – {hi} m",
    "{w} × {h} px, {res} per pixel": "{w} × {h} px, piksel başına {res}",
    "check point": "denetim noktası",
    "Classified point cloud": "Sınıflandırılmış nokta bulutu",
    "Dense point cloud (PLY)": "Yoğun nokta bulutu (PLY)",
    "Ground points": "Zemin noktaları",
    "Sparse point cloud": "Seyrek nokta bulutu",
    # 3D
    "3D view": "3B görünüm",
    "Photo colours": "Fotoğraf renkleri",
    "Height": "Yükseklik",
    "Point size": "Nokta boyutu",
    "Depth shading": "Derinlik gölgesi",
    "Reset view": "Görünümü sıfırla",
    "The 3D view opens once a point cloud is ready.": "Nokta bulutu hazır olunca 3B görünüm açılır.",
    "Drag to orbit · right-drag to pan · wheel to zoom · double-click to reset":
        "Döndürmek için sürükleyin · kaydırmak için sağ tuşla sürükleyin · yakınlaştırmak için tekerlek · "
        "sıfırlamak için çift tıklayın",
    "{n} points": "{n} nokta",
    "{m} shown": "{m} gösteriliyor",
    "Could not read {f}: {e}": "{f} okunamadı: {e}",
    # results
    "Open output folder": "Çıktı klasörünü aç",
    "Open full report": "Tam raporu aç",
    "Open PDF report": "PDF raporunu aç",
    "Results show here after the first processing run.": "Sonuçlar ilk işlemden sonra burada görünür.",
    "Processed {when} with Topolux {v}": "{when} tarihinde Topolux {v} ile işlendi",
    "Photos aligned": "Hizalanan fotoğraf",
    "All photos aligned": "Tüm fotoğraflar hizalandı",
    "{k} photos could not be aligned": "{k} fotoğraf hizalanamadı",
    "Reprojection error": "Geri izdüşüm hatası",
    "RMS on the photos; under 1 px is good": "Fotoğraflarda KOH; 1 pikselin altı iyidir",
    "Control point error": "Kontrol noktası hatası",
    "Check point error": "Denetim noktası hatası",
    "RMSE horizontal; vertical {z}  ·  {n} points": "Yatay KOH; düşey {z}  ·  {n} nokta",
    "No control points used": "Kontrol noktası kullanılmadı",
    "No check points": "Denetim noktası yok",
    "Ground sample distance": "Yer örnekleme aralığı",
    "Maps made at {r} per pixel": "Haritalar piksel başına {r}",
    "Area": "Alan",
    "Height from {a} to {b}": "Yükseklik {a} – {b}",
    "Worth a look": "Göz atmakta yarar var",
    "Control and check points": "Kontrol ve denetim noktaları",
    "Difference between the surveyed and the computed position": "Ölçülen ve hesaplanan konum arasındaki fark",
    "Point": "Nokta",
    "Use": "Kullanım",
    "control": "kontrol",
    "check": "denetim",
    "Files": "Dosyalar",
    "Double-click a file to open it": "Açmak için dosyaya çift tıklayın",
    "Processing time {t}": "İşlem süresi {t}",
    "Orthomosaic (GeoTIFF)": "Ortomozaik (GeoTIFF)",
    "Surface model, DSM (GeoTIFF)": "Yüzey modeli, SYM (GeoTIFF)",
    "Terrain model, DTM (GeoTIFF)": "Arazi modeli, SAM (GeoTIFF)",
    "Point cloud (LAS)": "Nokta bulutu (LAS)",
    "Classified point cloud (LAS)": "Sınıflandırılmış nokta bulutu (LAS)",
    "Ground points (LAS)": "Zemin noktaları (LAS)",
    "Point cloud (PLY, local)": "Nokta bulutu (PLY, yerel)",
    "Textured 3D mesh (OBJ)": "Dokulu 3B model (OBJ)",
    "3D mesh (PLY)": "3B model (PLY)",
    "Quality report (HTML)": "Kalite raporu (HTML)",
    "Quality report (PDF)": "Kalite raporu (PDF)",
    "Control points (JSON)": "Kontrol noktaları (JSON)",
    "Accuracy figures (JSON)": "Doğruluk değerleri (JSON)",
    "Accuracy before adjustment (JSON)": "Dengeleme öncesi doğruluk (JSON)",
    "Adjusted camera model": "Dengelenmiş kamera modeli",
    "Georeferenced camera model": "Konumlandırılmış kamera modeli",
    "Camera model from SfM": "SfM kamera modeli",
    # wizard
    "Location": "Konum",
    "Drop the photo folder here": "Fotoğraf klasörünü buraya bırakın",
    "or click to choose it": "ya da seçmek için tıklayın",
    "Change": "Değiştir",
    "Camera": "Kamera",
    "GPS positions": "GPS konumları",
    "Flight height": "Uçuş yüksekliği",
    "Control points": "Kontrol noktaları",
    "reading {d} of {n}": "{n} fotoğrafın {d} tanesi okundu",
    "above sea level": "deniz seviyesinden",
    "none found": "bulunamadı",
    "Coordinate system of the results": "Sonuçların koordinat sistemi",
    "Maps, surface models and point clouds come out in this system. Topolux suggests one from the photo "
    "positions; More coordinate systems lists every EPSG system.":
        "Haritalar, yüzey modelleri ve nokta bulutları bu sistemde üretilir. Topolux fotoğraf konumlarından "
        "bir öneri yapar; Diğer koordinat sistemleri tüm EPSG sistemlerini listeler.",
    "Ground control points (optional)": "Yer kontrol noktaları (isteğe bağlı)",
    "Surveyed points that are visible in the photos. They tie the results to the ground with centimetre "
    "accuracy. You can also add them later.":
        "Fotoğraflarda görünen, ölçülmüş noktalar. Sonuçları santimetre doğrulukla zemine bağlarlar. "
        "Sonra da ekleyebilirsiniz.",
    "Found in the folder: {f}": "Klasörde bulundu: {f}",
    "Suggested from the photo positions.": "Fotoğraf konumlarına göre önerildi.",
    "Your control points are in {c}, so the results use it too.":
        "Kontrol noktalarınız {c} sisteminde; sonuçlar da bu sistemde olacak.",
    "The photos have no GPS, so Topolux cannot suggest one. With control points, pick their coordinate system.":
        "Fotoğraflarda GPS yok, bu yüzden Topolux öneri yapamıyor. Kontrol noktası varsa onların koordinat "
        "sistemini seçin.",
    "You can change this later on the project page.": "Bunu sonra proje sayfasında değiştirebilirsiniz.",
    "{n} photos: Fast is a good first run.": "{n} fotoğraf: ilk deneme için Hızlı iyi bir seçim.",
    "Name": "Ad",
    "Project folder": "Proje klasörü",
    "Photo folder": "Fotoğraf klasörü",
    "Topolux writes topolux.toml and a topolux_out folder for the results here. The photos stay where they are.":
        "Topolux buraya topolux.toml dosyasını ve sonuçlar için topolux_out klasörünü yazar. Fotoğraflar "
        "yerinde kalır.",
    "Summary": "Özet",
    "{n} photos from {f}": "{f} klasöründen {n} fotoğraf",
    "Coordinate system: {c}": "Koordinat sistemi: {c}",
    "Control points: {c}": "Kontrol noktaları: {c}",
    "Quality: {q}": "Kalite: {q}",
    "Outputs: {o}": "Çıktılar: {o}",
    "none": "yok",
    "Start processing right away": "İşlemi hemen başlat",
    "Cancel": "Vazgeç",
    "Next": "İleri",
    "Create project": "Projeyi oluştur",
    "{f} already has a project. Replace it with this new one?":
        "{f} içinde zaten bir proje var. Yenisiyle değiştirilsin mi?",
    "Could not create the project:\n{e}": "Proje oluşturulamadı:\n{e}",
    # coordinate system picker
    "All": "Tümü",
    "Projected": "Projeksiyonlu",
    "Geographic": "Coğrafi",
    "Geographic 3D": "Coğrafi 3B",
    "With heights": "Yükseklikli",
    "Search by name, EPSG code or country, e.g. TUREF 30, 5254, Türkiye":
        "Ad, EPSG kodu ya da ülkeyle arayın, örn. TUREF 30, 5254, Türkiye",
    "Only systems used at the photo location": "Yalnızca fotoğrafların bulunduğu yerde kullanılan sistemler",
    "Other system (WKT or PROJ text)": "Başka bir sistem (WKT ya da PROJ metni)",
    "Use this": "Bunu kullan",
    "Select": "Seç",
    "Suggested for this area": "Bu alan için önerilenler",
    "Common systems": "Sık kullanılanlar",
    "All coordinate systems": "Tüm koordinat sistemleri",
    "Search results": "Arama sonuçları",
    "{n} coordinate systems": "{n} koordinat sistemi",
    "No coordinate system matches the search.": "Aramaya uyan koordinat sistemi yok.",
    "The list needs pyproj: pip install pyproj": "Liste için pyproj gerekir: pip install pyproj",
    "Topolux picks the UTM zone of the photo location.": "Topolux fotoğrafların bulunduğu UTM dilimini seçer.",
    "Used in: {a}": "Kullanıldığı yer: {a}",
    "The photos are outside the area of this system.": "Fotoğraflar bu sistemin kullanım alanının dışında.",
    "Heights in this system need its geoid model; PROJ downloads it when the network is enabled "
    "(PROJ_NETWORK=ON).": "Bu sistemdeki yükseklikler için jeoit modeli gerekir; ağ erişimi açıkken "
                          "(PROJ_NETWORK=ON) PROJ onu indirir.",
    "Maps in degrees are hard to measure on; a projected system is usually better.":
        "Derece cinsinden haritalarda ölçü almak zordur; genellikle projeksiyonlu bir sistem daha iyidir.",
    "Not a coordinate system: {e}": "Koordinat sistemi değil: {e}",
    "More coordinate systems…": "Diğer koordinat sistemleri…",
    "System of the control points": "Kontrol noktalarının sistemi",
    "Same as the output system": "Çıktı sistemiyle aynı",
    # survey warnings
    "Fewer than 5 photos: a 3D model needs overlapping photos of the same area.":
        "5'ten az fotoğraf: 3B model için aynı alanın örtüşen fotoğrafları gerekir.",
    "The photos carry no GPS position. Add ground control points to georeference the results, or the model "
    "has no real-world scale.":
        "Fotoğraflarda GPS konumu yok. Sonuçları konumlandırmak için yer kontrol noktası ekleyin; yoksa modelin "
        "gerçek ölçeği olmaz.",
    "{n} of {total} photos have no GPS position.": "{total} fotoğrafın {n} tanesinde GPS konumu yok.",
    "Photos from {n} cameras; each gets its own calibration.":
        "Fotoğraflar {n} farklı kameradan; her birine ayrı kalibrasyon yapılır.",
    "Could not read the folder: {e}": "Klasör okunamadı: {e}",
    # settings sections
    "Camera positions": "Kamera konumları",
    "Multispectral": "Multispektral",
    "Thermal": "Termal",
    "Point classification": "Nokta sınıflandırma",
    "Gaussian splatting": "Gauss splatting",
    "Structure from motion": "Hareketten yapı (SfM)",
    "Dense matching": "Yoğun eşleme",
    "Mesh": "3B model",
    "Compute": "Hesaplama",
    # settings fields
    "Images folder": "Görüntü klasörü",
    "Output folder": "Çıktı klasörü",
    "Image extensions": "Görüntü uzantıları",
    "Recursive": "Alt klasörler de",
    "Image list": "Görüntü listesi",
    "Target CRS": "Hedef koordinat sistemi",
    "Source": "Kaynak",
    "File": "Dosya",
    "Format": "Biçim",
    "CRS": "Koordinat sistemi",
    "Sigma h": "Yatay sigma",
    "Sigma v": "Düşey sigma",
    "Time offset (s)": "Zaman farkı (sn)",
    "Max time gap (s)": "En büyük zaman aralığı (sn)",
    "Solver": "Çözücü",
    "Executable": "Program",
    "Function": "Fonksiyon",
    "Rover observations": "Gezici gözlemleri",
    "Base observations": "Sabit istasyon gözlemleri",
    "Nav": "Yayın efemerisi",
    "Products": "Ürünler",
    "Antex": "Antex",
    "Solution": "Çözüm",
    "Config": "Yapılandırma",
    "Extra args": "Ek parametreler",
    "Events": "Çekim kayıtları",
    "Events format": "Çekim kaydı biçimi",
    "Events time": "Çekim kaydı zamanı",
    "Events week": "Çekim kaydı GPS haftası",
    "Apply offsets": "Anten farklarını uygula",
    "Enabled": "Açık",
    "Reference band": "Referans bant",
    "Bands": "Bantlar",
    "Panel images": "Panel görüntüleri",
    "Panel reflectance": "Panel yansıtımı",
    "Irradiance": "Işınım",
    "Vignetting": "Vinyetleme",
    "Align": "Hizalama",
    "Indices": "İndeksler",
    "Custom indices": "Özel indeksler",
    "Resolution": "Çözünürlük",
    "Image scale": "Görüntü ölçeği",
    "Emissivity": "Yayınım",
    "Distance": "Uzaklık",
    "Reflected temperature": "Yansıyan sıcaklık",
    "Atmosphere temperature": "Hava sıcaklığı",
    "Humidity": "Nem",
    "Tiff scale": "TIFF ölçeği",
    "Tiff offset": "TIFF ötelemesi",
    "Preview range": "Önizleme aralığı",
    "Observations": "Gözlemler",
    "Backend": "Motor",
    "COLMAP program": "COLMAP programı",
    "Auto download": "Kendiliğinden indir",
    "Mapper": "Eşleyici",
    "Camera model": "Kamera modeli",
    "Single camera": "Tek kamera",
    "Max image size": "En büyük görüntü boyutu",
    "Max num features": "En fazla öznitelik",
    "Pairing": "Eşleştirme",
    "Neighbors": "Komşu sayısı",
    "Max pair distance (m)": "En büyük çift uzaklığı (m)",
    "Sequential overlap": "Ardışık örtüşme",
    "Use GPU": "GPU kullan",
    "Method": "Yöntem",
    "RANSAC threshold (m)": "RANSAC eşiği (m)",
    "RANSAC iterations": "RANSAC yineleme",
    "Refine intrinsics": "İç parametreleri iyileştir",
    "Use positions": "Konumları kullan",
    "Observation sigma (px)": "Gözlem sigması (px)",
    "GCP sigma (px)": "YKN sigması (px)",
    "Huber": "Huber",
    "Outlier (px)": "Aykırı değer (px)",
    "Position outlier sigma": "Konum aykırılık sigması",
    "Rounds": "Tur",
    "Max iterations": "En fazla yineleme",
    "Dense max dim": "Yoğun çözüm boyut sınırı",
    "Rolling shutter correction": "Rolling shutter düzeltmesi",
    "Readout time (ms, empty = camera table)": "Okuma süresi (ms, boş = kamera tablosu)",
    "Geom consistency": "Geometrik tutarlılık",
    "Min num pixels": "En az piksel",
    "Reducer": "İndirgeme",
    "Fill iterations": "Boşluk doldurma turu",
    "Cell": "Hücre",
    "Slope": "Eğim",
    "Window": "Pencere",
    "Elevation threshold": "Yükseklik eşiği",
    "Elevation scaling": "Yükseklik ölçeklemesi",
    "Voxel": "Voksel",
    "Ground threshold": "Zemin eşiği",
    "Low vegetation max": "Alçak bitki üst sınırı",
    "Medium vegetation max": "Orta bitki üst sınırı",
    "Building min height": "Bina en az yükseklik",
    "Building min area": "Bina en az alan",
    "Linearity max": "Doğrusallık üst sınırı",
    "Scattering max": "Saçılma üst sınırı",
    "Green min": "Yeşillik alt sınırı",
    "Noise below": "Alttaki gürültü",
    "Min neighbours": "En az komşu",
    "Edge margin": "Kenar payı",
    "True ortho": "Gerçek orto",
    "Blend": "Harmanlama",
    "Occlusion tolerance": "Örtme toleransı",
    "Max faces": "En fazla yüzey",
    "Texture": "Doku",
    "Texture scale": "Doku ölçeği",
    "Page size": "Sayfa boyutu",
    "Poisson depth": "Poisson derinliği",
    "Poisson trim": "Poisson kırpma",
    "Iterations": "Yineleme",
    "Sh degree": "SH derecesi",
    "Max images": "En fazla görüntü",
    "Max points": "En fazla nokta",
    "Ssim weight": "SSIM ağırlığı",
    "Densify": "Sıklaştır",
    "Device": "Aygıt",
    "Seed": "Tohum",
    "Threads": "İş parçacığı",
    "Native": "Yerel hızlandırma",
    "Tile size": "Karo boyutu",
    # close range, phone photos and video
    "Drop the photo folder or videos here": "Fotoğraf klasörünü ya da videoları buraya bırakın",
    "or click to choose the folder. Phone photos (HEIC, RAW) and videos (MP4, MOV) work as they are.":
        "ya da klasörü seçmek için tıklayın. Telefon fotoğrafları (HEIC, RAW) ve videolar (MP4, MOV) olduğu gibi "
        "kullanılır.",
    "Choose video files…": "Video dosyalarını seç…",
    "Videos…": "Videolar…",
    "Videos": "Videolar",
    "Videos (*.mp4 *.mov *.m4v *.3gp *.avi *.mkv *.mts *.m2ts *.webm *.insv);;All files (*)":
        "Videolar (*.mp4 *.mov *.m4v *.3gp *.avi *.mkv *.mts *.m2ts *.webm *.insv);;Tüm dosyalar (*)",
    "{n} videos": "{n} video",
    "1 video": "1 video",
    "Kind of project": "Proje türü",
    "Kind of project: {m}": "Proje türü: {m}",
    "Videos: {v}": "Videolar: {v}",
    "Topolux suggests one from the photos; you can change it later.":
        "Topolux fotoğraflara bakarak birini önerir; sonra değiştirebilirsiniz.",
    "Changes the outputs and how the photos are matched and scaled.":
        "Çıktıları ve fotoğrafların nasıl eşleştirilip ölçeklendirileceğini değiştirir.",
    "Aerial survey": "Hava ölçmesi",
    "Drone or aircraft photos looking down: surface and terrain models, orthomosaic, point cloud.":
        "İHA ya da uçaktan aşağı bakan fotoğraflar: yüzey ve arazi modeli, ortomozaik, nokta bulutu.",
    "Close range": "Yersel / yakın mesafe",
    "Buildings, rooms and objects with any camera or a phone video, indoors or outdoors: a full 3D model.":
        "Herhangi bir kamera ya da telefon videosuyla binalar, odalar ve nesneler, iç ya da dış mekân: tam 3B model.",
    "No photos or videos in this folder.": "Bu klasörde fotoğraf ya da video yok.",
    "{n} photos in HEIC or RAW format are converted to JPEG when the project runs.":
        "HEIC ya da RAW biçimindeki {n} fotoğraf, proje çalışırken JPEG'e dönüştürülür.",
    "Key frames become the photos when the project runs": "Proje çalışırken anahtar kareler fotoğraf olarak kullanılır",
    "Video key frames (JSON)": "Video anahtar kareleri (JSON)",
    "Key frames from video": "Videodan anahtar kareler",
    "Sharp frames Topolux picked as the camera moved; they are used like photos.":
        "Kamera ilerledikçe Topolux'un seçtiği net kareler; fotoğraf gibi kullanılır.",
    "{v}: {n} key frames from {t}": "{v}: {t} uzunluğundaki videodan {n} anahtar kare",
    "Open frames": "Kareleri aç",
    # control points page
    "Points": "Noktalar",
    "Ground control points": "Yer kontrol noktaları",
    "After the last run": "Son çalıştırmadan sonra",
    "Align again with the marks made since, for closer expected positions":
        "Beklenen konumların daha yakın çıkması için yeni işaretlerle yeniden hizala",
    "Align the photos (the steps up to georeferencing) so the points can be shown in every photo":
        "Noktaların her fotoğrafta gösterilebilmesi için fotoğrafları hizala (jeoreferanslamaya kadarki adımlar)",
    "All photos": "Tüm fotoğraflar",
    "CSV (*.csv)": "CSV (*.csv)",
    "Check": "Denetim",
    "Check points": "Denetim noktaları",
    "Click the centre of the target to mark it. Drag to move, scroll to zoom, right click to remove the mark. "
    "The dashed circle shows where the point is expected.":
        "İşaretlemek için hedefin merkezine tıklayın. Kaydırmak için sürükleyin, yakınlaştırmak için tekerleği "
        "çevirin, işareti kaldırmak için sağ tıklayın. Kesikli daire noktanın beklendiği yeri gösterir.",
    "Control": "YKN",
    "Could not read the control points: {e}": "Kontrol noktaları okunamadı: {e}",
    "Could not read the points:\n{e}": "Noktalar okunamadı:\n{e}",
    "Could not save the control points:\n{e}": "Kontrol noktaları kaydedilemedi:\n{e}",
    "Error XY": "Hata XY",
    "Error Z": "Hata Z",
    "Expected position {s}": "Beklenen konum ({s})",
    "Find the points again": "Noktaları yeniden bul",
    "Find the points in the photos": "Noktaları fotoğraflarda bul",
    "Import points": "Noktaları içe aktar",
    "Import points…": "Noktaları içe aktar…",
    "New tie point": "Yeni bağlama noktası",
    "A point without coordinates that you mark in several photos to tie them together (MTP), for photos the "
    "matching left loose": "Koordinatı olmayan, birkaç fotoğrafta işaretleyerek onları birbirine bağladığınız nokta "
    "(MTP); eşleştirmenin zayıf bıraktığı fotoğraflar için",
    "Tie point": "Bağlama noktası",
    "No coordinates: a tie point that only ties the photos": "Koordinat yok: yalnızca fotoğrafları bağlayan nokta",
    "{t} tie points.": "{t} bağlama noktası.",
    "Import the surveyed points to start, or choose a points file on the Project page.":
        "Başlamak için ölçülmüş noktaları içe aktarın ya da Proje sayfasında bir nokta dosyası seçin.",
    "Largest mark error {e} px": "En büyük işaret hatası {e} px",
    "Last run": "Son çalıştırma",
    "Mark ground control and check points in the photos.":
        "Yer kontrol ve denetim noktalarını fotoğraflarda işaretleyin.",
    "Mark the point in at least two photos": "Noktayı en az iki fotoğrafta işaretleyin",
    "Marked": "İşaretlendi",
    "Next photo (N)": "Sonraki fotoğraf (N)",
    "Photos of the point": "Noktanın fotoğrafları",
    "Previous photo (P)": "Önceki fotoğraf (P)",
    "Read surveyed points from a CSV or TXT file": "Ölçülmüş noktaları CSV ya da TXT dosyasından oku",
    "Remove mark": "İşareti kaldır",
    "Remove point {p}": "{p} noktasını kaldır",
    "Residuals of every point and the RMSE, as CSV": "Her noktanın artık hataları ve RMSE, CSV olarak",
    "Right click or Delete": "Sağ tık ya da Delete",
    "Role": "Görev",
    "Save accuracy table": "Doğruluk tablosunu kaydet",
    "Save accuracy table…": "Doğruluk tablosunu kaydet…",
    "The errors show here after processing.": "Hatalar işlemden sonra burada görünür.",
    "Whole photo (F)": "Fotoğrafın tamamı (F)",
    "from the aligned model": "hizalanmış modelden",
    "from the photo GPS": "fotoğraf GPS'inden",
    "from your marks": "işaretlerinizden",
    "{g} control and {c} check points; {u} marked in two or more photos, {m} marks in all.":
        "{g} yer kontrol ve {c} denetim noktası; {u} nokta iki ya da daha çok fotoğrafta işaretli, toplam {m} işaret.",
    "{n} points read from {f}.": "{f} dosyasından {n} nokta okundu.",
    "{t}: RMSE XY {xy}, Z {z} ({n} points)": "{t}: RMSE XY {xy}, Z {z} ({n} nokta)",
    'From the photos (GPS or RTK)': 'Fotoğraflardan (GPS ya da RTK)',
    'From a file (RTK/PPK)': 'Dosyadan (RTK/PPK)',
    'Computed from raw GNSS data': 'Ham GNSS verisinden hesaplanır',
    "Precise RTK/PPK positions with their accuracies steady the model and can replace most control points.":
        "Doğrulukları ile birlikte hassas RTK/PPK konumları modeli sağlamlaştırır ve kontrol noktalarının çoğunun "
        "yerini tutabilir.",
    "CSV or TXT: photo, position, accuracy; or a trajectory with times":
        "CSV ya da TXT: fotoğraf, konum, doğruluk; ya da zamanlı bir yörünge",
    'Position files (*.csv *.txt *.pos);;All files (*)': 'Konum dosyaları (*.csv *.txt *.pos);;Tüm dosyalar (*)',
    'System of the positions': 'Konumların koordinat sistemi',
    'Latitude, longitude, ellipsoidal height (WGS 84)': 'Enlem, boylam, elipsoit yüksekliği (WGS 84)',
    'Antenna offset (m)': 'Anten kaçıklığı (m)',
    "x, y, z from the camera to the antenna; empty when the positions refer to the camera":
        "Kameradan antene x, y, z; konumlar kameraya aitse boş bırakın",
    "In the camera frame: x to the right of the image, y down the image, z along the view. DJI RTK photos need no "
    "offset.":
        "Kamera eksenlerinde: x görüntünün sağına, y görüntünün aşağısına, z bakış yönüne. DJI RTK fotoğrafları "
        "kaçıklık gerektirmez.",
    'Find the timing offset': 'Zaman kaymasını bul',
    'Find the antenna offset': 'Anten kaçıklığını bul',
    'Enter three numbers: x, y, z in metres': 'Üç sayı girin: metre cinsinden x, y, z',
    "Positions file": "Konum dosyası",
    "Receiver observations": "Alıcı gözlemleri",
    "RINEX observation file of the aircraft's GNSS receiver": "Hava aracındaki GNSS alıcısının RINEX gözlem dosyası",
    "RINEX observations (*.obs *.??o *.rnx *.crx *.??d);;All files (*)":
        "RINEX gözlemleri (*.obs *.??o *.rnx *.crx *.??d);;Tüm dosyalar (*)",
    "Navigation file": "Navigasyon dosyası",
    "RINEX navigation file (optional; downloaded when empty)":
        "RINEX navigasyon dosyası (isteğe bağlı; boşsa indirilir)",
    "RINEX navigation (*.nav *.??n *.??p *.??g *.rnx);;All files (*)":
        "RINEX navigasyon (*.nav *.??n *.??p *.??g *.rnx);;Tüm dosyalar (*)",
    "Photo times": "Çekim zamanları",
    "Exposure file of the flight, e.g. DJI *_Timestamp.MRK": "Uçuşun çekim dosyası, örneğin DJI *_Timestamp.MRK",
    "Exposure files (*.MRK *.mrk);;All files (*)": "Çekim dosyaları (*.MRK *.mrk);;Tüm dosyalar (*)",
    "Topolux computes the antenna track with PRIDE PPP-AR (precise point positioning, no base station needed) "
    "and installs it the first time.":
        "Topolux anten yörüngesini PRIDE PPP-AR ile hesaplar (hassas nokta konumlama, baz istasyonu gerekmez) "
        "ve ilk kullanımda onu kendisi kurar.",
    # contour lines and volume
    "Contour lines": "Eş yükselti eğrileri",
    "Contours from the terrain model (GeoPackage, DXF)": "Arazi modelinden eş yükselti eğrileri (GeoPackage, DXF)",
    "Contour lines (GeoPackage)": "Eş yükselti eğrileri (GeoPackage)",
    "Contour lines (DXF)": "Eş yükselti eğrileri (DXF)",
    "Processing area": "İşleme alanı",
    "Masks": "Maskeler",
    "Interval": "Aralık",
    "Major every": "Ana eğri sıklığı",
    "Smooth": "Yumuşatma",
    "Min length": "En kısa uzunluk",
    "Volume": "Hacim",
    "Cut and fill inside polygons from a GeoPackage, GeoJSON, KML or DXF file":
        "GeoPackage, GeoJSON, KML veya DXF dosyasındaki poligonların içinde kazı ve dolgu",
    "Polygon file": "Poligon dosyası",
    "Polygons": "Poligonlar",
    "Polygons (*.gpkg *.geojson *.json *.kml *.kmz *.dxf)": "Poligonlar (*.gpkg *.geojson *.json *.kml *.kmz *.dxf)",
    "Measured surface": "Ölçülen yüzey",
    "Base": "Taban",
    "Base height (m)": "Taban yüksekliği (m)",
    "Surface through the polygon corners": "Poligon köşelerinden geçen yüzey",
    "Lowest height on the boundary": "Sınırdaki en düşük yükseklik",
    "Mean height on the boundary": "Sınırdaki ortalama yükseklik",
    "Fixed height": "Sabit yükseklik",
    "Another surface (GeoTIFF)": "Başka bir yüzey (GeoTIFF)",
    "Other surface": "Diğer yüzey",
    "Height GeoTIFF, e.g. the DSM of another date": "Yükseklik GeoTIFF'i, örneğin başka bir tarihin SYM'si",
    "Calculate": "Hesapla",
    "Choose a polygon file first.": "Önce bir poligon dosyası seçin.",
    "Choose the other surface first.": "Önce diğer yüzeyi seçin.",
    "Could not calculate: {err}": "Hesaplanamadı: {err}",
    "{n} polygons": "{n} poligon",
    "Polygon": "Poligon",
    "Area (m²)": "Alan (m²)",
    "Cut (m³)": "Kazı (m³)",
    "Fill (m³)": "Dolgu (m³)",
    "Net (m³)": "Net (m³)",
    "± (m³)": "± (m³)",
    # photo check
    "Photo check": "Fotoğraf kontrolü",
    "Finds blurred, badly exposed and repeated photos and estimates the overlap before processing. Nothing is "
    "left out unless you tick it.":
        "İşlemeden önce bulanık, pozlaması bozuk ve tekrarlanan fotoğrafları bulur, örtüşmeyi tahmin eder. "
        "Siz işaretlemedikçe hiçbir fotoğraf dışarıda bırakılmaz.",
    "Leave out all photos with warnings": "Uyarılı tüm fotoğrafları dışarıda bırak",
    "Check again": "Yeniden kontrol et",
    "Photos over each spot, estimated from the GPS positions: red 1, orange 2, yellow 3 or 4, green 5 or more; "
    "gaps in magenta.":
        "Her noktayı gören fotoğraf sayısı, GPS konumlarından tahmin: kırmızı 1, turuncu 2, sarı 3 veya 4, "
        "yeşil 5 ve üzeri; boşluklar eflatun.",
    "Coverage: red 1 photo, green 5 or more": "Kapsama: kırmızı 1 fotoğraf, yeşil 5 ve üzeri",
    "Leave out": "Dışarıda bırak",
    "Photo": "Fotoğraf",
    "Warning": "Uyarı",
    "Left out": "Dışarıda bırakıldı",
    "Checking the photos…": "Fotoğraflar kontrol ediliyor…",
    "Checking the photos… {pct} %": "Fotoğraflar kontrol ediliyor… %{pct}",
    "The photo check failed: {err}": "Fotoğraf kontrolü yapılamadı: {err}",
    "No photos to check.": "Kontrol edilecek fotoğraf yok.",
    "{n} of {total} photos have a warning.": "{total} fotoğraftan {n} tanesinde uyarı var.",
    "All {total} photos look fine.": "{total} fotoğrafın hepsi iyi görünüyor.",
    "{n} warnings": "{n} uyarı",
    "1 warning": "1 uyarı",
    "No warnings": "Uyarı yok",
    "Ground pixel {gsd} cm at {h} m": "{h} m'de yer piksel boyutu {gsd} cm",
    "overlap {f} % forward, {s} % side": "örtüşme ileri %{f}, yan %{s}",
    "{n} left out": "{n} fotoğraf dışarıda",
    "Left-out photos": "Dışarıda bırakılan fotoğraflar",
    "Min sharpness": "En düşük netlik",
    "Max clipped": "En çok kırpılmış piksel",
    "Max exposure difference (EV)": "En büyük pozlama farkı (EV)",
    "Min forward overlap": "En düşük ileri örtüşme",
    "Min side overlap": "En düşük yan örtüşme",
    "Flight height (m, 0 = from the photos)": "Uçuş yüksekliği (m, 0 = fotoğraflardan)",
    "Cannot be read: {error}": "Okunamıyor: {error}",
    "Blurred: {pct} % of the sharpness of the photos around it":
        "Bulanık: netliği çevresindeki fotoğrafların %{pct} kadarı",
    "Overexposed: {pct} % of the pixels are pure white": "Aşırı pozlanmış: piksellerin yüzde {pct} kadarı tam beyaz",
    "Underexposed: {pct} % of the pixels are pure black": "Az pozlanmış: piksellerin yüzde {pct} kadarı tam siyah",
    "Brightness differs from the photos around it by {ev} EV":
        "Parlaklığı çevresindeki fotoğraflardan {ev} EV farklı",
    "Same file as {other}": "{other} ile aynı dosya",
    "Nearly the same photo as {other}": "{other} ile neredeyse aynı fotoğraf",
    "No GPS position, unlike the other photos": "Diğer fotoğrafların aksine GPS konumu yok",
    "Focal length {f} mm, the other photos have {main} mm": "Odak uzaklığı {f} mm, diğer fotoğraflarda {main} mm",
    "Taken with another camera ({camera})": "Başka bir kamerayla çekilmiş ({camera})",
    "Taken {minutes} min after the photo before": "Bir önceki fotoğraftan {minutes} dk sonra çekilmiş",
    "Taken {h} m above the take-off point, near the ground": "Kalkış noktasının {h} m üstünde, yere yakın çekilmiş",
    "Position is {d} m away from all other photos": "Konumu diğer tüm fotoğraflardan {d} m uzakta",
    "Forward overlap with the next photo is {pct} %": "Sonraki fotoğrafla ileri örtüşme %{pct}",
    "Side overlap with the neighbouring flight line is {pct} %": "Komşu uçuş hattıyla yan örtüşme %{pct}",
    "{n} gaps in the coverage with no photo, {area} m² in all": "Kapsamada fotoğrafsız {n} boşluk, toplam {area} m²",
    "Overlap not estimated: the photos have no GPS positions": "Örtüşme tahmin edilmedi: fotoğraflarda GPS konumu yok",
    "Overlap not estimated: the photos do not store their height above the take-off point; set [check] "
    "flight_height":
        "Örtüşme tahmin edilmedi: fotoğraflar kalkış noktasına göre yüksekliklerini içermiyor; "
        "[check] flight_height değerini girin",
    "Overlap not estimated: no photo looks down": "Örtüşme tahmin edilmedi: aşağıya bakan fotoğraf yok",
    # measuring tools (1.14.0)
    '3D area': '3B alan',
    '3D length': '3B uzunluk',
    '3D length {d} m · horizontal {h} m · height difference {z} m':
        '3B uzunluk {d} m · yatay {h} m · yükseklik farkı {z} m',
    'Along the surface': 'Yüzey boyunca',
    'Backspace removes the last point, Esc starts again, right-drag moves the map.':
        'Geri tuşu son noktayı siler, Esc baştan başlatır, sağ tuşla sürükleme haritayı kaydırır.',
    'Base height': 'Taban yüksekliği',
    'Choose a tool, then click on the map.': 'Bir araç seçin, sonra haritaya tıklayın.',
    'Clear': 'Temizle',
    'Click a point on the cloud.': 'Bulut üzerinde bir noktaya tıklayın.',
    'Click a point.': 'Bir noktaya tıklayın.',
    'Click along the line, double-click the last point.': 'Çizgi boyunca tıklayın, son noktaya çift tıklayın.',
    'Click points on the cloud to measure · drag to orbit · wheel to zoom':
        'Ölçmek için buluttaki noktalara tıklayın · döndürmek için sürükleyin · yakınlaştırmak için tekerlek',
    'Click the axis, double-click its last point.': 'Ekseni çizin, son noktasına çift tıklayın.',
    'Click the corners around the pile or pit, double-click the last one.':
        'Yığının veya çukurun çevresindeki köşelere tıklayın, sonuncusuna çift tıklayın.',
    'Click the corners, double-click the last one.': 'Köşelere tıklayın, sonuncusuna çift tıklayın.',
    'Climb': 'Toplam çıkış',
    'Could not measure: {err}': 'Ölçülemedi: {err}',
    'Could not save: {err}': 'Kaydedilemedi: {err}',
    'Cross-sections': 'Enkesitler',
    'Cut': 'Kazı',
    'DSM height': 'SYM yüksekliği',
    'DTM height': 'SAM yüksekliği',
    'Delete': 'Sil',
    'Descent': 'Toplam iniş',
    'Distances, areas, profiles, cross-sections and volumes': 'Mesafe, alan, profil, enkesit ve hacim',
    'Export measurements': 'Ölçümleri dışa aktar',
    'Export…': 'Dışa aktar…',
    'Fill': 'Dolgu',
    'Height difference': 'Yükseklik farkı',
    'Highest': 'En yüksek',
    'Horizontal area': 'Yatay alan',
    'Horizontal length': 'Yatay uzunluk',
    'Interval (m)': 'Aralık (m)',
    'Length': 'Uzunluk',
    'Lowest': 'En düşük',
    'Mean height': 'Ortalama yükseklik',
    'Measure': 'Ölç',
    'Measure distance': 'Mesafe ölç',
    'Measuring opens once the surface model (DSM) is ready.': 'Ölçüm, yüzey modeli (SYM) hazır olunca açılır.',
    'Net': 'Net',
    'No heights here': 'Burada yükseklik yok',
    'No measurement chosen.': 'Ölçüm seçilmedi.',
    'Perimeter': 'Çevre',
    'Pick points on the cloud; the distance between them is shown':
        'Buluttan noktalar seçin; aralarındaki mesafe gösterilir',
    'Profile': 'Profil',
    'Save CSV': 'CSV kaydet',
    'Save DXF': 'DXF kaydet',
    'Save measurement': 'Ölçümü kaydet',
    'Saved as {name}': '{name} olarak kaydedildi',
    'Saved measurements': 'Kayıtlı ölçümler',
    'Saved {f}': '{f} kaydedildi',
    'Saved {f} and the flat drawing next to it': '{f} ve yanındaki düz çizim kaydedildi',
    'Sections': 'Enkesitler',
    'Station {st} ({i} of {n})': 'İstasyon {st} ({i}/{n})',
    'Surface': 'Yüzey',
    'Surface area': 'Yüzey alanı',
    'Undo point': 'Noktayı geri al',
    'Volume between DSM and DTM': 'SYM ile SAM arasındaki hacim',
    'Width': 'Genişlik',
    'Width (m)': 'Genişlik (m)',
    'Without data': 'Verisiz',
    'X': 'X',
    'Y': 'Y',
    'Z (picked)': 'Z (seçilen)',
    'distance (m)': 'mesafe (m)',
    'offset from the axis (m)': 'eksenden uzaklık (m)',
    '±': '±',
    'Add': 'Ekle',
    'Add shapes to the layer by clicking on the map': 'Haritaya tıklayarak katmana şekil ekleyin',
    'Added shape {n} to {layer}': '{layer} katmanına {n} numaralı şekil eklendi',
    'Amber': 'Kehribar',
    'Application map': 'Uygulama haritası',
    'Blue': 'Mavi',
    'Cell size (m)': 'Hücre boyutu (m)',
    'Choose Draw to add shapes, or a row to work on one.':
        'Şekil eklemek için Çiz’i, bir şekil üzerinde çalışmak için tablodan bir satırı seçin.',
    'Click to place a point.': 'Nokta koymak için tıklayın.',
    'Could not add the field: {err}': 'Alan eklenemedi: {err}',
    'Could not add the shape: {err}': 'Şekil eklenemedi: {err}',
    'Could not change the shape: {err}': 'Şekil değiştirilemedi: {err}',
    'Could not compute: {err}': 'Hesaplanamadı: {err}',
    'Could not import: {err}': 'İçe aktarılamadı: {err}',
    'Could not make the layer: {err}': 'Katman oluşturulamadı: {err}',
    'Could not make the map: {err}': 'Harita oluşturulamadı: {err}',
    'Create layer': 'Katmanı oluştur',
    'Decimal number': 'Ondalık sayı',
    'Delete layer': 'Katmanı sil',
    'Delete the chosen shape': 'Seçili şekli sil',
    'Deleted layer {name}': '{name} katmanı silindi',
    'Deleted shape {n}': '{n} numaralı şekil silindi',
    'Digitize': 'Sayısallaştır',
    'Drag a vertex to move it, click an edge to add one, right-click a vertex to remove it. Esc ends editing.':
        'Taşımak için bir köşeyi sürükleyin, köşe eklemek için bir kenara tıklayın, silmek için köşeye sağ '
        'tıklayın. Esc düzenlemeyi bitirir.',
    'Drag a vertex to move it, click an edge to add one, right-click to remove one':
        'Köşeyi sürükleyerek taşıyın, kenara tıklayarak köşe ekleyin, sağ tıklayarak silin',
    'Draw': 'Çiz',
    'Draw points, lines and polygons with attributes; import and export GIS files':
        'Öznitelikli nokta, çizgi ve poligon çizin; CBS dosyalarını içe ve dışa aktarın',
    'Drawing opens once the project has a map.': 'Projenin haritası hazır olunca çizim açılır.',
    'Edit vertices': 'Köşeleri düzenle',
    'Equal areas': 'Eşit alanlar',
    'Equal index ranges': 'Eşit indeks aralıkları',
    'Export layer': 'Katmanı dışa aktar',
    'Green': 'Yeşil',
    'Grid cells over the polygons, grouped into zones by their mean index':
        'Poligonları kaplayan hücreler, ortalama indekslerine göre bölgelere ayrılır',
    'Heights': 'Yükseklikler',
    'Import vector file': 'Vektör dosyası içe aktar',
    'Imported {names}': 'İçe aktarıldı: {names}',
    'Import…': 'İçe aktar…',
    'Layer': 'Katman',
    'Layer name': 'Katman adı',
    'Lines': 'Çizgiler',
    'Made {layer}; Export… saves it for the machine.': '{layer} oluşturuldu; makine için Dışa aktar… ile kaydedin.',
    'Make a layer, then draw on the map.': 'Bir katman oluşturun, sonra haritada çizin.',
    'Make map': 'Harita oluştur',
    'Mean {lo} to {hi}': 'Ortalama {lo} ile {hi} arası',
    'Mean, lowest, highest and spread inside each polygon, saved in the table':
        'Her poligonun içinde ortalama, en düşük, en yüksek ve yayılım; tabloya kaydedilir',
    'New field': 'Yeni alan',
    'New layer': 'Yeni katman',
    'None (2D)': 'Yok (2B)',
    'Pink': 'Pembe',
    'Purple': 'Mor',
    'Rates': 'Dozlar',
    'Rates: give one number per zone, e.g. 120, 100, 80': 'Dozlar: her bölge için bir sayı girin, ör. 120, 100, 80',
    'Rates: give {n} numbers, one per zone': 'Dozlar: her bölge için bir tane olmak üzere {n} sayı girin',
    'Red': 'Kırmızı',
    'Snap to vertices and edges': 'Köşelere ve kenarlara yakala',
    'Statistics per polygon': 'Poligon başına istatistik',
    'Teal': 'Turkuaz',
    'Text': 'Metin',
    'Vector files (*.gpkg *.geojson *.json *.kml *.kmz *.dxf *.shp)':
        'Vektör dosyaları (*.gpkg *.geojson *.json *.kml *.kmz *.dxf *.shp)',
    'Vertices get their height from this model and are saved in 3D':
        'Köşeler yüksekliğini bu modelden alır ve 3B kaydedilir',
    'White': 'Beyaz',
    'Whole number': 'Tam sayı',
    'Yellow': 'Sarı',
    'Zone {z}: {ha} ha, mean {m}': 'Bölge {z}: {ha} ha, ortalama {m}',
    'Zones': 'Bölgeler',
    'Zoning': 'Bölgeleme',
    'e.g. 120, 100, 80 (lowest index first)': 'ör. 120, 100, 80 (en düşük indeks önce)',
    'rate {r}, total {t}': 'doz {r}, toplam {t}',
    '{field}: {err}': '{field}: {err}',
    '{layer} application map': '{layer} uygulama haritası',
    '{name}: saved in the table for {n} polygons': '{name}: {n} poligon için tabloya kaydedildi',
    "Camera rig (oblique heads)": "Kamera düzeni (eğik başlıklar)",
    "Camera rig": "Kamera düzeni",
    "Rig preset": "Düzen ön ayarı",
    "Photos of one moment by": "Aynı andaki fotoğrafları eşle",
    "Time tolerance (s)": "Zaman toleransı (s)",
    "Reference camera": "Referans kamera",
    "Rig constants": "Düzen sabitleri",
    "Rotation sigma (deg)": "Dönüklük sigması (derece)",
    "Offset sigma (m)": "Kayıklık sigması (m)",
    "Cameras of the rig": "Düzendeki kameralar",
    # 3D drawing
    "Draw 3D": "3B çizim",
    "3D drawing": "3B çizim",
    "3D drawing opens once the 3D mesh is ready.": "3B çizim, 3B mesh hazır olunca açılır.",
    "This needs at least {n} points.": "Bunun için en az {n} nokta gerekir.",
    "Add a layer first (Cadastre layers, or on the Map page).":
        "Önce bir katman ekleyin (Kadastro katmanları ya da Harita sayfası).",
    "Add building, parcel, wall, fence, road and point layers":
        "Bina, parsel, duvar, çit, yol ve nokta katmanlarını ekler",
    "Added layers: {names}": "Eklenen katmanlar: {names}",
    "Added to {layer}: {n} points.": "{layer} katmanına eklendi: {n} nokta.",
    "Area in view": "Görünen alan",
    "Cadastre layers": "Kadastro katmanları",
    "Click on the mesh or in a photo to place a point; Enter finishes.":
        "Nokta koymak için mesh'e ya da bir fotoğrafa tıklayın; Enter çizimi bitirir.",
    "Corners near a neighbouring polygon of the layer take its corner":
        "Katmandaki komşu poligona yakın köşeler onun köşesini alır",
    "Could not open the mesh: {e}": "Mesh açılamadı: {e}",
    "Could not read {f}": "{f} okunamadı",
    "DTM (ground)": "DTM (zemin)",
    "Draw by clicks": "Tıklayarak çiz",
    "Each new corner makes a right angle with the last edge": "Her yeni köşe son kenarla dik açı yapar",
    "Finish": "Bitir",
    "From the mesh": "Mesh'ten",
    "Line": "Çizgi",
    "Nothing of the mesh under the click.": "Tıklanan yerde mesh yok.",
    "Open": "Aç",
    "Photos that see the last point": "Son noktayı gören fotoğraflar",
    "Rectangle (edge + width)": "Dikdörtgen (kenar + genişlik)",
    "Right angle": "Dik açı",
    "Shared walls": "Ortak duvar",
    "Snap": "Yakala",
    "Snap to drawn vertices, mesh corners and edges near the click":
        "Tıklamaya yakın çizim noktalarını, mesh köşelerini ve kenarlarını yakalar",
    "Square corners on finish": "Bitirirken köşeleri dik yap",
    "The cadastre layers are already there.": "Kadastro katmanları zaten var.",
    "Which part of the mesh to open; a smaller part turns faster":
        "Mesh'in hangi kısmı açılsın; küçük kısım daha akıcı döner",
    "Whole mesh": "Tüm mesh",
    "no oriented photos": "yöneltilmiş fotoğraf yok",
    "on a drawn line": "çizilmiş çizgide",
    "on a drawn point": "çizilmiş noktada",
    "on a mesh corner": "mesh köşesinde",
    "on a mesh edge": "mesh kenarında",
    "{n} faces": "{n} yüzey",
    # building extraction
    "Buildings": "Binalar",
    "Find buildings": "Binaları bul",
    "Footprints from the DSM, DTM and classes; facade points from oblique photos move each edge onto its wall":
        "Taban izleri DSM, DTM ve sınıflardan; eğik fotoğraflardaki cephe noktaları her kenarı duvarına taşır",
    "Accept": "Kabul et",
    "Reject": "Reddet",
    "Accept all with score at least": "Puanı en az şu olanların hepsini kabul et",
    "Write LOD2": "LOD2 yaz",
    "Accepted buildings to CityJSON, OBJ or 3D DXF": "Kabul edilen binalar CityJSON, OBJ ya da 3B DXF olarak",
    "walls {a}/{b}": "duvar {a}/{b}",
    "Flat roof": "Düz çatı",
    "Shed roof": "Tek eğimli çatı",
    "Gable roof": "Beşik çatı",
    "Hip roof": "Kırma çatı",
    "Block (LOD1)": "Blok (LOD1)",
    "Roof not recognised": "Çatı tanınmadı",
    "waiting": "bekliyor",
    "accepted": "kabul edildi",
    "rejected": "reddedildi",
    "No candidates yet. Find buildings to start.": "Henüz aday yok. Başlamak için binaları bulun.",
    "Height {h} m, eaves {e} m above the ground, LOD{lod}": "Yükseklik {h} m, saçak zeminden {e} m yukarıda, LOD{lod}",
    "Eaves taken off: {m} m on average": "Saçak payı çıkarıldı: ortalama {m} m",
    "{n} edges follow the roof outline (no facade points); check them":
        "{n} kenar çatı sınırını izliyor (cephe noktası yok); kontrol edin",
    "Roof shape not recognised: drawn as a block": "Çatı biçimi tanınmadı: blok olarak çizildi",
    "Could not find buildings: {e}": "Binalar bulunamadı: {e}",
    "{n} new building candidates": "{n} yeni bina adayı",
    "{n} buildings accepted": "{n} bina kabul edildi",
    "Could not write the buildings: {e}": "Binalar yazılamadı: {e}",
    "Written: {f}": "Yazıldı: {f}",
    "More photo folders": "Diğer fotoğraf klasörleri",
    "Include sub folders": "Alt klasörleri dahil et",
    "Leave out second copies": "İkinci kopyaları atla",
    "Stop after alignment for marking": "İşaretleme için hizalamadan sonra dur",
    "Photo folders": "Fotoğraf klasörleri",
    "Add the folder of each flight; a photo that is in two folders is used once.":
        "Her uçuşun klasörünü ekleyin; iki klasörde bulunan bir fotoğraf bir kez kullanılır.",
    "Add folder…": "Klasör ekle…",
    "Photos of another flight or camera, processed together with these":
        "Başka bir uçuşun veya kameranın fotoğrafları, bunlarla birlikte işlenir",
    "Also take the photos in the sub folders of each folder": "Her klasörün alt klasörlerindeki fotoğrafları da al",
    "This folder does not exist": "Bu klasör yok",
    "Main folder": "Ana klasör",
    "Remove": "Kaldır",
    "Leave the photos of this folder out of the project": "Bu klasörün fotoğraflarını projeden çıkar",
    "Choose a photo folder": "Bir fotoğraf klasörü seçin",
    "{n} photos are second copies of photos in another folder and are left out (e.g. {f}).":
        (
            "{n} fotoğraf başka bir klasördeki fotoğrafların ikinci kopyası; bunlar atlanıyor (örneğin "
            "{f})."
        ),
    (
        "The photos are aligned and processing has stopped here. Mark the control and check points "
        "in the photos, then continue: the model is adjusted on the points and the remaining steps "
        "follow, without aligning again."
    ):
        (
            "Fotoğraflar hizalandı ve işlem burada durdu. Kontrol ve denetim noktalarını fotoğraflarda "
            "işaretleyin, sonra devam edin: model noktalara göre yeniden dengelenir ve kalan adımlar "
            "yeniden hizalama yapılmadan sürer."
        ),
    "Continue processing": "İşlemeye devam et",
    "Adjust the model on the marked points and run the remaining steps":
        "Modeli işaretlenen noktalara göre dengele ve kalan adımları çalıştır",
    "The control points are not marked yet: processing stops after the alignment so you can mark them.":
        (
            "Kontrol noktaları henüz işaretlenmedi: işaretleyebilmeniz için işlem hizalamadan sonra "
            "duracak."
        ),
    "Mark the control points": "Kontrol noktalarını işaretleyin",
    "Aligned; waiting for the control point marks": "Hizalandı; kontrol noktası işaretleri bekleniyor",
    # large blocks in parts, memory, point cloud files (1.20.0)
    "Cloud files": "Bulut dosyaları",
    "COPC and LAZ copies of the point clouds": "Nokta bulutlarının COPC ve LAZ kopyaları",
    "Split into parts": "Parçalara bölme",
    "The block needs more memory than allowed: cut it into overlapping parts":
        "Blok izin verilenden fazla bellek istiyor: örtüşen parçalara bölünür",
    "Process the parts": "Parçaları işleme",

    "Merge": "Birleştirme",
    "One DSM, DTM, orthomosaic and point cloud from all parts":
        "Tüm parçalardan tek DSM, DTM, ortofoto ve nokta bulutu",
    "Part {k} of {n}": "Parça {k}/{n}",
    "The block needs about {e} GB of memory, {b} GB are allowed: it is processed in parts of about {n} photos.":
        "Blok yaklaşık {e} GB bellek istiyor, izin verilen {b} GB: yaklaşık {n} fotoğraflık parçalar halinde "
        "işleniyor.",
    "Memory limit (GB, 0 = 75 % of the RAM)": "Bellek sınırı (GB, 0 = belleğin %75'i)",
    "Large blocks in parts": "Büyük blokları parçalara böl",
    "Photos per part (0 = from the memory)": "Parça başına fotoğraf (0 = bellekten)",
    "Overlap of the parts (m)": "Parçaların örtüşmesi (m)",
    "SGM matcher": "SGM eşleştirici",
    "Cloud formats": "Bulut biçimleri",
    "COPC points per node": "COPC düğüm başına nokta",
    "Point cloud files": "Nokta bulutu dosyaları",
    "Automatic (graphics card when it works)": "Otomatik (çalışıyorsa ekran kartı)",
    "Automatic (on with the graphics card)": "Otomatik (ekran kartıyla açık)",
    "Coarser far away and while moving": "Uzakta ve hareket ederken daha kaba",
    "Detail": "Ayrıntı",
    "Drawing": "Çizim",
    "Drawing on the graphics card or the processor, detail, budget, shading":
        "Ekran kartında ya da işlemcide çizim, ayrıntı, bütçe, gölgelendirme",
    "Faces at most": "En çok yüz",
    "Fine": "İnce",
    "Graphics card": "Ekran kartı",
    "Graphics memory": "Ekran kartı belleği",
    "Level of detail": "Ayrıntı düzeyi",
    "Levels of detail could not be made ({e}); showing a thinned cloud.":
        "Ayrıntı düzeyleri hazırlanamadı ({e}); seyreltilmiş bulut gösteriliyor.",
    "On": "Açık",
    "Points at most": "En çok nokta",
    "Processor": "İşlemci",
    "Round points": "Yuvarlak noktalar",
    "Shading": "Gölgelendirme",
    "Show the texture": "Dokuyu göster",
    "View settings": "Görünüm ayarları",
    "graphics card": "ekran kartı",
    "million": "milyon",
    "preparing levels of detail {p} %": "ayrıntı düzeyleri hazırlanıyor %{p}",
    "processor": "işlemci",
    "{m} drawn": "{m} çizildi",
    "A ready setup for a kind of work: which steps run and with which settings. Save your own settings as a "
    "scenario to use them in other projects.":
        "Bir iş türü için hazır kurulum: hangi adımların hangi ayarlarla çalışacağı. Kendi ayarlarınızı senaryo "
        "olarak kaydedip başka projelerde kullanabilirsiniz.",
    "A scenario sets which steps run and with which settings. Everything can still be changed later.":
        "Senaryo, hangi adımların hangi ayarlarla çalışacağını belirler. Her şey sonradan da değiştirilebilir.",
    "Add a scenario file to your scenarios": "Bir senaryo dosyasını senaryolarınıza ekler",
    "Apply again": "Yeniden uygula",
    "Could not read the scenario:\n{e}": "Senaryo okunamadı:\n{e}",
    "Could not save the scenario:\n{e}": "Senaryo kaydedilemedi:\n{e}",
    "For {k} cameras only.": "Yalnızca {k} kameralar için.",
    "Name of the scenario": "Senaryonun adı",
    "Open a scenario file…": "Senaryo dosyası aç…",
    "Save as scenario…": "Senaryo olarak kaydet…",
    "Saved as a scenario in {f}": "Senaryo olarak kaydedildi: {f}",
    "Scenario": "Senaryo",
    "Scenario: {s}": "Senaryo: {s}",
    "Scenarios (*.toml);;All files (*)": "Senaryolar (*.toml);;Tüm dosyalar (*)",
    "Set the changed settings back to the scenario's": "Değiştirilen ayarları senaryodaki değerlere döndürür",
    "The photos look like a {m} project; the scenario sets its own kind. Change it here if the photos are right.":
        "Fotoğraflar {m} projesine benziyor; senaryo kendi türünü kullanıyor. Fotoğraflar doğruysa türü buradan "
        "değiştirin.",
    "There is already a scenario called {s}. Replace it?": "{s} adında bir senaryo zaten var. Yerine yazılsın mı?",
    "This scenario is not on this computer.": "Bu senaryo bu bilgisayarda yok.",
    "Topolux picks the kind of project from the photos. Good when the work fits none of the others.":
        "Proje türünü Topolux fotoğraflara bakarak seçer. İş diğerlerinin hiçbirine uymadığında uygundur.",
    "What is the project for?": "Proje ne için?",
    "Your scenario": "Sizin senaryonuz",
    "{n} settings changed": "{n} ayar değişti",
    "{s} (not found)": "{s} (bulunamadı)",
    "{s} was added to your scenarios.": "{s} senaryolarınıza eklendi.",
    "Orthophoto and map": "Ortofoto ve harita",
    "Topographic survey": "Topoğrafik ölçme",
    "Nadir and oblique": "Nadir ve eğik çekim",
    "Volume calculation": "Hacim hesabı",
    "Corridor": "Koridor",
    "Buildings and heritage": "Yapı ve tarihi eser",
    "Interior": "İç mekân",
    "Facade and structure inspection": "Cephe ve yapı denetimi",
    "Close-range object": "Yakın mesafe nesne",
    "Agriculture": "Tarım",
    "multispectral": "multispektral",
    "thermal": "termal",
    "A nadir flight to a true orthophoto and a surface model: the shortest way to an up-to-date map.":
        "Nadir uçuştan gerçek ortofoto ve yüzey modeli: güncel haritaya en kısa yol.",
    "Terrain model, contour lines and classified points for mapping, design and earthworks.":
        "Haritacılık, proje ve hafriyat için arazi modeli, eş yükselti eğrileri ve sınıflandırılmış noktalar.",
    "Nadir and oblique flights, or a multi-camera head, in one block: textured 3D model of buildings together "
    "with the orthophoto.":
        "Nadir ve eğik uçuşlar ya da çok kameralı başlık tek blokta: ortofotoyla birlikte yapıların dokulu 3B modeli.",
    "Stockpiles, excavations and fills: surface and terrain models for cut and fill, contour lines and an "
    "orthophoto to draw the base on.":
        "Stok yığınları, kazı ve dolgular: kazı-dolgu için yüzey ve arazi modelleri, eş yükselti eğrileri ve tabanın "
        "çizileceği ortofoto.",
    "Roads, railways, rivers, pipelines and power lines: long, narrow flights processed in overlapping parts "
    "when they are large.":
        "Yol, demiryolu, akarsu, boru hattı ve enerji hatları: uzun ve dar uçuşlar, büyük olduklarında örtüşen "
        "parçalar hâlinde işlenir.",
    "Drone and ground photos of a building, monument or ruin in one model: detailed textured mesh and dense "
    "point cloud.":
        "Bir yapının, anıtın ya da kalıntının İHA ve yer fotoğrafları tek modelde: ayrıntılı dokulu ağ ve yoğun "
        "nokta bulutu.",
    "Rooms, corridors, stairs and underground spaces from photos or a phone video: 3D mesh and point cloud, "
    "scaled with targets or a known distance.":
        "Fotoğraflardan ya da telefon videosundan odalar, koridorlar, merdivenler ve yer altı mekânları: hedeflerle "
        "ya da bilinen bir uzunlukla ölçeklenen 3B ağ ve nokta bulutu.",
    "Close views of walls, bridges, towers and other structures for cracks and damage: full-resolution texture "
    "and dense points.":
        "Çatlak ve hasar için duvar, köprü, kule ve diğer yapıların yakın görüntüleri: tam çözünürlüklü doku ve "
        "yoğun noktalar.",
    "Small objects and finds on a table or turntable: one camera, photos from all sides, masks to hide the "
    "background.":
        "Masada ya da döner tablada küçük nesneler ve buluntular: tek kamera, her yönden fotoğraf, arka planı "
        "gizleyen maskeler.",
    "Multispectral cameras: reflectance maps of each band and plant indices such as NDVI over the fields.":
        "Multispektral kameralar: her bandın yansıtım haritası ve tarlalar için NDVI gibi bitki indeksleri.",
    "Radiometric thermal cameras: a temperature map for roofs, solar panels, pipelines and fields.":
        "Radyometrik termal kameralar: çatılar, güneş panelleri, boru hatları ve tarlalar için sıcaklık haritası.",
    "Fly with at least 70 % forward and 60 % side overlap.": "En az %70 ileri ve %60 yan bindirmeyle uçun.",
    "Spread control points over the whole area and keep a few as check points for the report.":
        "Kontrol noktalarını tüm alana yayın ve birkaçını rapor için denetim noktası olarak ayırın.",
    "Processing stops after the alignment so the control points can be marked.":
        "Kontrol noktaları işaretlenebilsin diye işlem yöneltmeden sonra durur.",
    "Put the photos of each camera or flight in their own folder; flights at different heights can be mixed.":
        "Her kameranın ya da uçuşun fotoğraflarını kendi klasörüne koyun; farklı yükseklikteki uçuşlar birlikte "
        "kullanılabilir.",
    "After processing, draw the base polygon on the map and choose how the base surface is made.":
        "İşlemden sonra taban poligonunu haritada çizin ve taban yüzeyinin nasıl oluşturulacağını seçin.",
    "For volumes compared over time, use the same control points in every survey.":
        "Zaman içinde karşılaştırılan hacimler için her ölçmede aynı kontrol noktalarını kullanın.",
    "Place control points along the whole route, in pairs on both sides, not only at its ends.":
        "Kontrol noktalarını yalnızca uçlara değil, güzergâh boyunca iki yanda çiftler hâlinde yerleştirin.",
    "Two parallel lines of photos hold the shape of a long strip far better than one.":
        "İki paralel fotoğraf hattı uzun bir şeridin biçimini tek hattan çok daha iyi korur.",
    "Keep drone and ground photos in their own folders; interior photos may sit in a third.":
        "İHA ve yer fotoğraflarını ayrı klasörlerde tutun; iç mekân fotoğrafları üçüncü bir klasörde olabilir.",
    "Control points on the facades put the ground photos in the same datum as an RTK flight.":
        "Cephelerdeki kontrol noktaları yer fotoğraflarını RTK uçuşuyla aynı datuma getirir.",
    "Walk slowly and keep doorways in view while moving from one room to the next.":
        "Bir odadan diğerine geçerken yavaş yürüyün ve kapı aralıklarını görüntüde tutun.",
    "Place printed targets or measure one known distance to give the model its scale.":
        "Modelin ölçeği için basılı hedefler yerleştirin ya da bilinen bir uzunluğu ölçün.",
    "Keep the same distance to the surface and overlap each view by about two thirds.":
        "Yüzeye aynı uzaklıkta kalın ve her görüntüyü yaklaşık üçte iki bindirin.",
    "Photograph in two or three rings at different heights, then turn the object over for its base.":
        "Farklı yüksekliklerde iki ya da üç halka hâlinde çekin, sonra tabanı için nesneyi ters çevirin.",
    "A scale bar or printed targets next to the object give true dimensions.":
        "Nesnenin yanına konan ölçek çubuğu ya da basılı hedefler gerçek boyutları verir.",
    "Photograph the calibration panel before and after the flight.":
        "Kalibrasyon panelini uçuştan önce ve sonra çekin.",
    "Fly with more overlap than for colour photos (80 % forward, 70 % side): thermal images show less detail.":
        "Renkli fotoğraflardan daha fazla bindirmeyle uçun (%80 ileri, %70 yan): termal görüntüler daha az ayrıntı "
        "gösterir.",
    "Faces per tile": "Döşeme başına yüz",
    "Mesh as 3D Tiles": "Model 3D Tiles olarak",
    "Mesh as one glTF file (GLB)": "Model tek glTF dosyası olarak (GLB)",
    "Point cloud as 3D Tiles": "Nokta bulutu 3D Tiles olarak",
    "Point cloud for the tiles": "Döşemeler için nokta bulutu",
    "Tile texture JPEG quality": "Döşeme dokusu JPEG kalitesi",
    "Tile texture size (px)": "Döşeme dokusu boyutu (px)",
    "Web 3D files": "Web 3B dosyaları",
    "Web 3D files (glTF, 3D Tiles)": "Web 3B dosyaları (glTF, 3D Tiles)",
    "glTF model and 3D Tiles of the mesh and the point cloud":
        "Model ve nokta bulutunun glTF dosyası ve 3D Tiles döşemeleri",
    "Web 3D files: GLB and 3D Tiles (list)": "Web 3B dosyaları: GLB ve 3D Tiles (liste)",
    "A point named {p} exists.": "{p} adında bir nokta zaten var.",
    "A tie point has no coordinates; use Edit point to give it some":
        "Bağlama noktasının koordinatı yok; koordinat vermek için Noktayı düzenle'yi kullanın",
    "Accuracies are positive numbers in metres.": "Doğruluklar metre cinsinden pozitif sayılardır.",
    "Accuracy X {x}, Y {y}, Z {z}": "Doğruluk X {x}, Y {y}, Z {z}",
    "Accuracy X, Y, Z": "Doğruluk X, Y, Z",
    "Check point (only measures the error)": "Denetim noktası (yalnızca hatayı ölçer)",
    "Click the centre of the target of {p} in this photo to mark it.":
        "{p} noktasını işaretlemek için bu fotoğrafta hedefin merkezine tıklayın.",
    "Click the same spot of tie point {p} in this photo to mark it.":
        "{p} bağlama noktasını işaretlemek için bu fotoğrafta aynı yere tıklayın.",
    "Control point (used in the adjustment)": "YKN (dengelemede kullanılır)",
    "Coordinates in the system of the control points, accuracies in metres.":
        "Koordinatlar kontrol noktalarının sisteminde, doğruluklar metre cinsinden.",
    "Coordinates in {crs}, accuracies in metres.": "Koordinatlar {crs} sisteminde, doğruluklar metre cinsinden.",
    "Double-click a name or a coordinate to change it; right click a point for more.":
        "Değiştirmek için ada ya da koordinata çift tıklayın; diğer işlemler için noktaya sağ tıklayın.",
    "Double-click to change": "Değiştirmek için çift tıklayın",
    "Edit point": "Noktayı düzenle",
    "Edit point {p}…": "{p} noktasını düzenle…",
    "Give the point a name.": "Noktaya bir ad verin.",
    "Marking is paused while processing runs.": "İşleme sürerken işaretleme duraklatıldı.",
    "New control point": "Yeni kontrol noktası",
    "New control point…": "Yeni kontrol noktası…",
    "No photo to show for {p}.": "{p} için gösterilecek fotoğraf yok.",
    "Remove point {p}…": "{p} noktasını kaldır…",
    "Remove {p} and its marks in {n} photos?": "{p} noktası ve {n} fotoğraftaki işaretleri kaldırılsın mı?",
    "Remove {p}?": "{p} kaldırılsın mı?",
    "Select a point in the table to mark it in the photos.": "Fotoğraflarda işaretlemek için tablodan bir nokta seçin.",
    "The dashed circle shows where it is expected.": "Kesikli çember noktanın beklenen yerini gösterir.",
    "Tie point (no coordinates)": "Bağlama noktası (koordinatsız)",
    "Type a number for {a} of {p}.": "{p} noktasının {a} değeri için bir sayı yazın.",
    "Type a number for {a}.": "{a} için bir sayı yazın.",
    "Type in a surveyed point (control or check point) with its coordinates":
        "Ölçülmüş bir noktayı (YKN ya da denetim noktası) koordinatlarıyla elle girin",
    "X (easting)": "X (sağa)",
    "Y (northing)": "Y (yukarı)",
    "Z (height)": "Z (yükseklik)",
    "e.g. GCP7": "ör. YKN7",
    "{p} is marked in this photo. Click again to move the mark, right click to remove it.":
        "{p} bu fotoğrafta işaretli. İşareti taşımak için yeniden tıklayın, kaldırmak için sağ tıklayın.",
    "Builds again only the parts of the orthomosaic the edits change":
        "Ortofotonun yalnızca düzenlemelerin değiştirdiği kısımlarını yeniden üretir",
    "Click the corners of the area, double-click the last one.": "Alanın köşelerine tıklayın, sonuncuya çift tıklayın.",
    "Colour each photo's area": "Her fotoğrafın alanını renklendir",
    "Draw area": "Alan çiz",
    "Edited areas": "Düzenlenen alanlar",
    "New area": "Yeni alan",
    "No photo here": "Burada fotoğraf yok",
    "No photo sees this area.": "Bu alanı gören fotoğraf yok.",
    "Photo here: {name}": "Buradaki fotoğraf: {name}",
    "Photos that see the middle of the area, nearest to their centre first:":
        "Alanın ortasını gören fotoğraflar, merkezine en yakın olan önce:",
    "Seamlines": "Dikiş çizgileri",
    "Seamlines show once the orthomosaic is ready.": "Dikiş çizgileri ortofoto hazır olunca görünür.",
    "Show seamlines": "Dikiş çizgilerini göster",
    "Take an area from another photo": "Bir alanı başka fotoğraftan al",
    "The edits apply when the orthomosaic is updated.": "Düzenlemeler ortofoto güncellenince uygulanır.",
    "The orthomosaic is up to date with the edits.": "Ortofoto düzenlemelerle güncel.",
    "Update orthomosaic": "Ortofotoyu güncelle",
    "Update the orthomosaic once to see which photo each area comes from.":
        "Her alanın hangi fotoğraftan geldiğini görmek için ortofotoyu bir kez güncelleyin.",
    "Use this photo": "Bu fotoğrafı kullan",
    "Which photo each area of the orthomosaic comes from; take an area from another photo":
        "Ortofotonun her alanının hangi fotoğraftan geldiği; bir alanı başka fotoğraftan alma",
    "now": "şu an",
    "{d} from the photo centre": "fotoğraf merkezinden {d}",
    "Photo of each orthomosaic cell (GeoTIFF)": "Ortofoto hücrelerinin kaynak fotoğrafı (GeoTIFF)",
    "Point name": "Nokta adı",
    "X / Easting": "X / Doğu",
    "Y / Northing": "Y / Kuzey",
    "Z / Height": "Z / Yükseklik",
    "Latitude": "Enlem",
    "Longitude": "Boylam",
    "Accuracy X": "X doğruluğu",
    "Accuracy Y": "Y doğruluğu",
    "Accuracy Z": "Z doğruluğu",
    "Role (GCP, check point)": "Görev (YKN, denetim noktası)",
    "A first row with column names is skipped by itself.": "Sütun adlarını taşıyan ilk satır kendiliğinden atlanır.",
    "Choose columns…": "Sütunları seç…",
    "Choose the columns of X, Y and Z (or latitude, longitude and height).":
        "X, Y ve Z sütunlarını (ya da enlem, boylam ve yüksekliği) seçin.",
    "Columns of the points file": "Nokta dosyasının sütunları",
    "Could not read the control points:\n{e}": "Kontrol noktaları okunamadı:\n{e}",
    "Each choice can be used once: {c}": "Her seçenek bir kez kullanılabilir: {c}",
    "Say which column of the points file holds the name and each coordinate":
        "Nokta dosyasında adın ve her koordinatın hangi sütunda olduğunu belirtin",
    "Topolux could not tell the columns of {f} apart from their names. Choose what each column holds; the first "
    "rows of the file are shown below.":
        "Topolux, {f} dosyasının sütunlarını adlarından ayırt edemedi. Her sütunda ne olduğunu seçin; dosyanın ilk "
        "satırları aşağıda gösteriliyor.",
    "Topolux could not tell the columns of {f} apart. Choose which column holds the name and each coordinate.":
        "Topolux, {f} dosyasının sütunlarını ayırt edemedi. Adın ve her koordinatın hangi sütunda olduğunu seçin.",
    "Use these columns": "Bu sütunları kullan",
    "Which column holds what?": "Hangi sütunda ne var?",
    "A mark of this point disagrees with the others: {i}": "Bu noktanın bir işareti diğerleriyle uyuşmuyor: {i}",
    "Drag to move the photo, scroll to zoom, right click to remove the mark. N and P open the next and previous "
    "photo, F the whole photo, O the overview.":
        "Kaydırmak için sürükleyin, yakınlaştırmak için tekerleği çevirin, işareti kaldırmak için sağ tıklayın. N ve "
        "P sonraki ve önceki fotoğrafı, F tüm fotoğrafı, O genel görünümü açar.",
    "Overview of the whole photo (O)": "Tüm fotoğrafın genel görünümü (O)",
    "Part of the photo in view; click to move there": "Fotoğrafın görünen kısmı; oraya gitmek için tıklayın",
    "The dashed cross is only an estimate from the photo positions; the point should be inside the shaded "
    "circle. Look for the target there.":
        "Kesikli artı yalnızca fotoğraf konumlarından yapılan bir tahmindir; nokta gölgeli dairenin içinde olmalı. "
        "Hedefi orada arayın.",
    "The dashed cross is where your marks put it; it should be inside the shaded circle.":
        "Kesikli artı, işaretlerinizin noktayı koyduğu yerdir; nokta gölgeli dairenin içinde olmalı.",
    "The dashed line is the line of sight through your first mark: the point lies on it.":
        "Kesikli çizgi, ilk işaretinizden geçen bakış doğrultusudur: nokta bu çizginin üzerindedir.",
    "This mark is {d} px from the expected position, outside the shaded circle; check that it is on the right "
    "target.":
        "Bu işaret beklenen konumdan {d} piksel uzakta, gölgeli dairenin dışında; doğru hedefte olduğunu kontrol "
        "edin.",
    "This mark is {d} px from where the other marks put the point; one of them is probably on another target.":
        "Bu işaret, diğer işaretlerin noktayı koyduğu yerden {d} piksel uzakta; işaretlerden biri büyük olasılıkla "
        "başka bir hedefte.",
    "within {r} px": "{r} piksel içinde",
    "{d} px from the expected position": "beklenen konumdan {d} piksel uzakta",
    "Before any mark, the model's ground is {d} higher than the surveyed heights; the predicted places allow for "
    "this.":
        "İşaretlemeden önce modelin zemini ölçülen yüksekliklerden {d} yukarıda; tahmin edilen yerler bunu hesaba "
        "katıyor.",
    "Before any mark, the model's ground is {d} lower than the surveyed heights; the predicted places allow for "
    "this.":
        "İşaretlemeden önce modelin zemini ölçülen yüksekliklerden {d} aşağıda; tahmin edilen yerler bunu hesaba "
        "katıyor.",
    "Some points do not fit the others: {p}. Until their marks are right, the errors above are spread over all "
    "points.":
        "Bazı noktalar ötekilerle uyuşmuyor: {p}. İşaretleri düzelene kadar yukarıdaki hatalar tüm noktalara dağılır.",
    "The marked points do not agree with each other. Check that each point is marked on its own target, in every "
    "photo.":
        "İşaretli noktalar birbiriyle uyuşmuyor. Her noktanın her fotoğrafta kendi hedefinde işaretli olduğunu "
        "kontrol edin.",
    "This point does not fit the other marked points: they place it {d} away. Its marks may be on another target "
    "or under another point's name.":
        "Bu nokta öteki işaretli noktalarla uyuşmuyor: onlara göre {d} uzakta. İşaretleri başka bir hedefte ya da "
        "başka bir noktanın adı altında olabilir.",
    "from your first mark": "ilk işaretinizden",
    "Whole block": "Bütün blok",
    "Alignment, georeferencing and adjustment of all photos on every control point":
        "Bütün fotoğrafların bütün kontrol noktalarıyla hizalanması, jeoreferansı ve dengelenmesi",
    "Every part to its products, one after another": "Her parça, ürünlerine kadar, sırayla işlenir",
    "Clouds written": "Yazılan bulutlar",
    "Keep working files of finished steps": "Biten adımların ara dosyalarını sakla",
    "Photos aligned at once (0 = from the memory)": "Tek seferde hizalanan fotoğraf (0 = belleğe göre)",
    "Before the alignment the photos are found from their GPS positions only, nearest first, and the dashed "
    "cross is a rough estimate.":
        "Hizalamadan önce fotoğraflar yalnızca GPS konumlarından bulunur, en yakını önce gelir; kesikli artı kaba "
        "bir tahmindir.",
    "No photo position is near {p}: check its coordinates and their coordinate system. All photos are listed.":
        "{p} noktasının yakınında fotoğraf konumu yok: koordinatlarını ve koordinat sistemini denetleyin. Tüm "
        "fotoğraflar listelendi.",
    "Processing stops after the alignment so you can mark the points with close expected positions; \"Find the "
    "points in the photos\" aligns them now.":
        "İşlem hizalamadan sonra durur ve noktaları yakın tahminlerle işaretleyebilirsiniz; \"Noktaları "
        "fotoğraflarda bul\" hizalamayı şimdi yapar.",
    "Reading the positions of the {n} photos…": "{n} fotoğrafın konumları okunuyor…",
    "The coordinate system of the points is not set, so the photo positions cannot place {p}. All photos are "
    "listed.":
        "Noktaların koordinat sistemi belirtilmemiş, bu yüzden fotoğraf konumları {p} noktasını yerleştiremiyor. Tüm "
        "fotoğraflar listelendi.",
    "The photos have no GPS positions, so they cannot be ranked for {p}. All photos are listed.":
        "Fotoğrafların GPS konumu yok, bu yüzden {p} için sıralanamıyor. Tüm fotoğraflar listelendi.",
    "{p} has no coordinates, so the photos that show it are found only after the alignment and your first mark. "
    "All photos are listed.":
        "{p} noktasının koordinatı yok, bu yüzden onu gösteren fotoğraflar ancak hizalamadan ve ilk işaretinizden "
        "sonra bulunur. Tüm fotoğraflar listelendi.",
    "Most Gaussians (0 = from the GPU memory)": "En çok Gauss sayısı (0 = GPU belleğinden)",
    "Texture pixel size (m, 0 = ortho resolution)": "Doku piksel boyutu (m, 0 = ortofoto çözünürlüğü)",
    "Training image scale (0 = automatic)": "Eğitim görüntü ölçeği (0 = otomatik)",
    "control, not held": "kontrol, dengelemede kullanılmadı",
    "the files of the project's 3D mesh were not found in its output folder":
        "projenin 3B mesh dosyaları çıktı klasöründe bulunamadı",
    "the mesh step is turned off in the project settings; turn it on and run the project":
        "mesh adımı proje ayarlarında kapalı; açıp projeyi çalıştırın",
    "the project has no 3D mesh yet; it is made when the project runs with the mesh step on":
        "projenin henüz 3B mesh'i yok; mesh adımı açıkken proje çalıştırıldığında oluşur",
    "the project's mesh is made once every part of the block has finished":
        "projenin mesh'i bloğun bütün parçaları bitince oluşur",
}
