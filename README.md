# Clasificare fină pe Imagewoof cu Transfer Learning în PyTorch

Proiect de Computer Vision realizat în **Google Colab** (GPU T4) pentru compararea a trei arhitecturi CNN preantrenate — **`resnet18`**, **`efficientnet_b0`** și **`mobilenet_v3_large`** — sub două strategii de transfer learning: **`feature_extraction`** și **`fine_tuning`**.

## Despre setul de date (Imagewoof)

**Imagewoof** (`imagewoof2-320`) este un subset al setului de date **ImageNet**, alcătuit din **10 rase de câini**, organizat în foldere de antrenare (`train`) și validare (`val`). Este un reper de **clasificare fină** (*fine-grained classification*) deoarece rasele de câini au asemănări vizuale pronunțate, ceea ce face ca diferențierea dintre clase să fie mai dificilă decât pe seturi cu obiecte foarte diferite între ele.

## Metodologie și configurare

* **Mediu de rulare:** Google Colab (GPU T4) cu PyTorch.
* **Arhitecturi testate:** `resnet18`, `efficientnet_b0`, `mobilenet_v3_large`.
* **Strategii de transfer:**
  * `feature_extraction`: straturile convoluționale preantrenate sunt înghețate și se antrenează stratul final adaptat la numărul de clase.
  * `fine_tuning`: se deblochează straturile rețelei pentru a adapta reprezentările vizuale pe detaliile fine ale setului de date.
* **Durată antrenare:** 5 epoci per experiment, cu măsurarea acurateței pe setul de validare și a timpului total de rulare.

## Rezultate experimentale

| Set date | Arhitectură | Strategie | Epoci | Acuratețe validare | Timp antrenare |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `imagewoof2-320` | `resnet18` | `feature_extraction` | 5 | 91.7% | 393.3s |
| `imagewoof2-320` | `resnet18` | `fine_tuning` | 5 | 90.3% | 467.2s |
| `imagewoof2-320` | `efficientnet_b0` | `feature_extraction` | 5 | 88.0% | 454.6s |
| `imagewoof2-320` | `efficientnet_b0` | `fine_tuning` | 5 | **93.5%** | 567.1s |
| `imagewoof2-320` | `mobilenet_v3_large` | `feature_extraction` | 5 | 93.1% | **359.0s** |
| `imagewoof2-320` | `mobilenet_v3_large` | `fine_tuning` | 5 | 93.2% | 432.5s |

## Concluzii și alegerea arhitecturii

* **Acuratețe maximă:** `efficientnet_b0` cu `fine_tuning` obține cel mai bun scor (**93.5%** în `567.1s`), arătând că ajustarea straturilor profunde este esențială pentru această arhitectură pe Imagewoof (față de `88.0%` la `feature_extraction`).
* **Cel mai bun compromis viteză–acuratețe:** `mobilenet_v3_large` cu `feature_extraction` atinge **93.1%** în doar **359.0s**, fiind cel mai rapid experiment din comparație și oferind un raport excelent între precizie și timp de rulare.
* **Comparație cu `resnet18`:** `resnet18` oferă un *baseline* solid (`91.7%` în `393.3s` la `feature_extraction`), însă în `fine_tuning` scade la **90.3%** (`467.2s`) pe 5 epoci.

**Recomandare pentru acest proiect:** **`mobilenet_v3_large` (`feature_extraction`)** pentru iterații rapide și eficiență ridicată (**93.1%** în **359.0s**), sau **`efficientnet_b0` (`fine_tuning`)** atunci când prioritatea absolută este acuratețea maximă (**93.5%**).

## Cum rulezi notebook-ul

1. Deschide fișierul `.ipynb` din repository în **Google Colab** și selectează un runtime cu **GPU** (ex. T4).
2. Rulează celulele de configurare și verificare a setului de date (`CALE_DATE` setat pe `imagewoof2-320`).
3. Alege `ARHITECTURA` și `STRATEGIE`, apoi rulează celulele de construire a modelului, antrenare, evaluare și actualizare a tabelului comparativ (re-rulezi de la pasul de construire a modelului ori de câte ori schimbi `STRATEGIE` sau `ARHITECTURA`).

## Structura repository-ului

```text
├── notebook.ipynb   # Notebook-ul Google Colab cu pașii de antrenare și tabelul de rezultate
└── README.md        # Documentația proiectului și sinteza rezultatelor
