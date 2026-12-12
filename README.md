# Análisis PCA — Sectores Censales (SC2022 RMSPO)

Análisis de Componentes Principales (PCA) aplicado a los datos censales de `SC2022_RMSPO_CEM_V1.xlsx` (Censo 2022, Región Metropolitana de São Paulo) en Python usando el entorno Conda `dscience`.

## Estructura del proyecto

- [`pca.py`](pca.py): Script principal de carga, limpieza, estandarización, ajuste de PCA y generación de gráficas y tablas.
- `SC2022_RMSPO_CEM_V1.xlsx`: Archivo de entrada con la hoja de datos `SC2022_RMSPO_CEM_V1` (`47,299` filas × `263` columnas) y el diccionario de variables `Dicionário`.
- `output/`: Carpeta con los resultados generados por [`pca.py`](pca.py):
  - [`output/pca_varianza_explicada.png`](output/pca_varianza_explicada.png): Gráfica de proporción de varianza explicada individual (primeros 25 componentes) y curva acumulada del espectro completo (`233` componentes).
  - [`output/pca_pc1_pc2_proyeccion.png`](output/pca_pc1_pc2_proyeccion.png): Proyección de los sectores censales en `PC1` vs `PC2` diferenciando sectores urbanos y rurales.
  - [`output/pca_varianza_componentes.csv`](output/pca_varianza_componentes.csv): Autovalores, proporción de varianza y varianza acumulada por componente.
  - [`output/pca_cargas_componentes.csv`](output/pca_cargas_componentes.csv): Cargas (*loadings*) de las variables en `PC1`–`PC10` junto con su descripción del `Dicionário`.
  - [`output/pca_resumen.txt`](output/pca_resumen.txt): Resumen en texto con varianza explicada y principales variables por carga.

## Requisitos y ejecución

Dependencias principales (instaladas en el entorno Conda `dscience`):
- Python 3
- `numpy`, `pandas`, `openpyxl`, `scikit-learn`, `matplotlib`

Para ejecutar el análisis:

```powershell
conda activate dscience
python pca.py
```

O ejecutando directamente el intérprete del entorno:

```powershell
C:\Users\Equipo\miniconda3\envs\dscience\python.exe pca.py
```

## Metodología implementada

1. **Carga de datos**: Lectura de las hojas `SC2022_RMSPO_CEM_V1` y `Dicionário` con `openpyxl` en modo `read_only`.
2. **Selección y limpieza de variables**:
   - Se incluyen `AREA_KM2` y las `233` variables censales (`v0001`..`V06004`), excluyendo las columnas de códigos/nombres geográficos.
   - Se convierten decimales con coma (`V06004`) a formato numérico y se tratan los marcadores de sigilo estadístico (`'X'`) y celdas vacías como `NaN`.
   - Se descartan sectores con más de 50% de variables faltantes (`1,324` descartados, quedando `45,975` sectores válidos) y columnas sin varianza (`V00051`, quedando `233` variables activas).
3. **Imputación y estandarización**: Imputación por la mediana (`SimpleImputer`) y estandarización z-score (`StandardScaler`).
4. **PCA**: Ajuste completo con `sklearn.decomposition.PCA` sobre las `233` variables estandarizadas.

## Resumen de resultados

- **Sectores analizados**: `45,975` (`45,014` urbanos y `961` rurales)
- **Variables activas / componentes**: `233`
- **Varianza explicada por los primeros componentes**:
  - `PC1`: `36.89%` ($\lambda = 85.956$)
  - `PC2`: `8.68%` (acumulado `45.57%`, $\lambda = 20.233$)
  - `PC3`: `3.59%` (acumulado `49.16%`, $\lambda = 8.362$)
- **Umbrales de varianza acumulada**:
  - `80%`: `37` componentes
  - `90%`: `63` componentes
  - `95%`: `84` componentes
  - Criterio de Kaiser ($\lambda \ge 1$): `34` componentes
