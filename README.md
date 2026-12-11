# Generación de imágenes sintéticas de iguanas camufladas (BIOS, solo RGB)

Avance del proyecto de Aprendizaje Profundo. Dataset: [BIOS en Kaggle](https://www.kaggle.com/datasets/hvelesaca/iguanadataset) (`hvelesaca/iguanadataset`), solo las fotos RGB y sus máscaras.

**Idea:** entrenar un modelo generativo que produzca recortes de escenas con iguana **junto con su máscara**, para tener más datos etiquetados (BIOS solo tiene 148 fotos).

## Cómo usarlo en Google Colab

1. Sube la carpeta `imagenes_sinteticas` completa a **Mi unidad** de Google Drive (debe quedar en `Mi unidad/imagenes_sinteticas`).
2. Abre los notebooks con Google Colab **en orden** (01 → 02 → 03). Cada uno monta Drive y trabaja dentro de esta carpeta.
3. Para el 03 activa la GPU: *Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4*.

Si pones la carpeta en otro lugar de Drive, cambia la ruta en la primera celda de cada notebook y en `CARPETA_DRIVE` de `iguanas_utils.py`.

## Contenido

| Archivo / carpeta | Qué es |
|---|---|
| `01_analisis_datos.ipynb` | Análisis de la base de datos: inventario, lugares, tamaño y posición de la iguana, camuflaje (ΔE), bordes negros |
| `02_preprocesado_aumento.ipynb` | Recortes 64×64 centrados en la iguana + máscara, con aumento de datos (32 vistas por foto) |
| `03_baseline_dcgan.ipynb` | Modelo baseline: DCGAN + DiffAugment que genera imagen + máscara; evaluación con KID/FID |
| `iguanas_utils.py` | Funciones comunes (lectura del dataset, lugares, división sin fuga, recortes) |
| `presentacion/` | Presentación del avance (3 diapositivas) |
| `datos/` | Recortes pre-procesados (`.npz`). Los crea el notebook 02 |
| `resultados/figuras/` | Todas las figuras de los notebooks |
| `resultados/tablas/` | Tablas del análisis y del pre-procesado |
| `resultados/baseline_dcgan/` | Pesos del generador, métricas, progreso del entrenamiento y 1000 imágenes sintéticas con máscara |

## División de los datos

Se usa la división **por lugar físico** del análisis anterior (sin fuga entre lugares):
- **dev** (12 lugares, 129 fotos): se usa para entrenar el generador.
- **test** (4 lugares: L11, L12, L15, L16; 19 fotos): no se usa para entrenar; sirve de referencia.

## Requisitos

Colab ya trae casi todo. El notebook 03 instala `torch-fidelity` (para KID/FID).
