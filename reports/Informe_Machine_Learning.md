# Inteligencia musical y predicción de popularidad de canciones

**Spotify Tracks · Evaluación Final Transversal · MLY1101 · Caso C · Duoc UC · 2026**

[Colab unificado](http://Spotify_EFT.ipynb) · [Presentación de defensa](http://Defensa_Spotify_EFT_v2.pptx) · [CSV de referencia](http://data/Spotify_Tracks_Dataset.csv) · [Repositorio del proyecto](https://github.com/Zevk4/Ev3-ml-spotify)

> **Resumen.** Este proyecto aplica la metodología **CRISP-DM** al conjunto de datos Spotify Tracks para estudiar perfiles acústicos de canciones, clasificar sus niveles de popularidad y estimar su puntaje de popularidad. Combina aprendizaje no supervisado (**K-Means**) y supervisado (**Decision Tree, Random Forest e HistGradientBoosting**), con comparación de modelos, optimización y evaluación de generalización. Sus resultados son herramientas de **apoyo al análisis**, no una garantía de éxito comercial futuro.

| Pistas únicas analizadas | Clasificación: F1 macro en prueba | Regresión: MAE en prueba | Segmentación |
| :---: | :---: | :---: | :---: |
| **89.741** | **0,6435** | **11,15 puntos** | **4 perfiles acústicos** |
| Tras deduplicación por `track_id` | Árbol optimizado | HistGradientBoosting optimizado | K-Means con variables estandarizadas |

**Decisión ejecutiva.** Usar el árbol de decisión optimizado como clasificador inicial en producción, con revisión editorial, para proponer candidatas, ordenar la revisión con el puntaje de regresión y probar playlists según perfil acústico. La evidencia corresponde a las ejecuciones de referencia del proyecto. Los efectos sobre guardados, diversidad y costos deben medirse en un piloto.

## Contenido

- [1\. Contexto del negocio y objetivos](#1-contexto-del-negocio-y-objetivos)  
- [2\. Indicadores de desempeño](#2-indicadores-de-desempeño)  
- [3\. Datos y análisis exploratorio](#3-datos-y-análisis-exploratorio)  
- [4\. Preparación y transformaciones](#4-preparación-y-transformaciones)  
- [5\. Metodología CRISP-DM](#5-metodología-crisp-dm)  
- [6\. Desarrollo y resultados de los modelos](#6-desarrollo-y-resultados-de-los-modelos)  
- [7\. Optimización, ensambles y generalización](#7-optimización-ensambles-y-generalización)  
- [8\. Selección de modelos y conclusiones](#8-selección-de-modelos-y-conclusiones)  
- [9\. Limitaciones, sesgos y uso responsable](#9-limitaciones-sesgos-y-uso-responsable)  
- [10\. Recomendaciones para el negocio](#10-recomendaciones-para-el-negocio)  
- [11\. Stack tecnológico](#11-stack-tecnológico)  
- [12\. Organización y ejecución del repositorio](#12-organización-y-ejecución-del-repositorio)  
- [13\. Matriz de responsabilidades](#13-matriz-de-responsabilidades)  
- [14\. Trazabilidad y mejoras futuras](#14-trazabilidad-y-mejoras-futuras)

---

## 1\. Contexto del negocio y objetivos

### Problema de negocio

En un catálogo musical amplio, identificar patrones de consumo potencial y priorizar el análisis de canciones únicamente mediante revisión manual resulta difícil de escalar. Las características acústicas —como tempo, bailabilidad, sonoridad y valencia— pueden aportar señales sobre el contenido, pero por sí solas no explican toda su popularidad.

Este proyecto aborda tres preguntas complementarias:

1. **Segmentación:** ¿qué perfiles acústicos se distinguen dentro del catálogo?  
2. **Clasificación:** ¿es posible identificar canciones de popularidad **baja, media o alta** a partir de sus características?  
3. **Regresión:** ¿con qué error se puede estimar el valor de `popularity` en una escala de **0 a 100**?

La variable `popularity` representa un indicador disponible en el dataset. No equivale a una predicción causal de reproducciones futuras, a una medida de calidad artística ni a una evaluación del impacto de campañas.

### Objetivo general

Identificar perfiles acústicos mediante técnicas no supervisadas y desarrollar, optimizar y comparar modelos supervisados bajo la metodología CRISP-DM, con el propósito de generar información útil para el análisis, la curaduría y la priorización de contenidos musicales.

### Objetivos específicos

1. Verificar la integridad del dataset, analizar su calidad y depurar registros duplicados por canción.  
2. Identificar segmentos mediante K-Means y caracterizar sus diferencias acústicas.  
3. Evaluar **Decision Tree** y **Random Forest** para clasificar niveles de popularidad.  
4. Comparar **Decision Tree Regressor** y **HistGradientBoosting Regressor** para estimar la popularidad continua.  
5. Examinar el efecto de la optimización de hiperparámetros, las técnicas de ensamble y el comportamiento de los modelos fuera de entrenamiento.  
6. Formular recomendaciones de negocio fundamentadas, reconociendo la incertidumbre, los sesgos y los límites de inferencia.

## 2\. Indicadores de desempeño

| Área | Indicador | Interpretación | Uso analítico |
| :---- | :---- | :---- | :---- |
| Clasificación | **F1 macro, Recall y precisión** | El F1 macro promedia el rendimiento de cada clase sin ponderar por frecuencia (mayor es mejor). Recall y precisión miden la tasa de detección y acierto en la clase de popularidad alta. | Comparar modelos multiclase de forma equilibrada y evaluar el compromiso entre oportunidades detectadas y falsas alarmas al ajustar políticas de decisión. |
| Regresión | **MAE y R²** | El **MAE** mide el promedio de errores absolutos en puntos de popularidad **(menor es mejor)**, mientras que el R² indica la proporción de variabilidad explicada **(mayor es mejor)**. | Cuantificar la distancia habitual entre el valor real y el estimado, complementando la magnitud del error con la capacidad explicativa del modelo. |
| Segmentación | **Silueta e inercia** | Miden, respectivamente, separación relativa de grupos y compactación interna. | Contrastar soluciones de agrupamiento y justificar la granularidad elegida. |

**KPIs del piloto.** Comparar guardados por escucha, tasa de salto, artistas distintos por mil exposiciones y costo por candidata aceptada con las playlists actuales, bajo igual presupuesto y número de plazas. Se propone asignación aleatoria de audiencias y revisión por género antes de escalar.

La elección de un modelo considera tanto sus métricas como su capacidad de generalización y la utilidad práctica de sus resultados. **Una métrica de clasificación no es directamente comparable con una de regresión**, porque resuelven tareas distintas.

## 3\. Datos y análisis exploratorio

### Fuente y calidad de los datos

- **Dataset:** [`Spotify_Tracks_Dataset.csv`](http://data/Spotify_Tracks_Dataset.csv), con aproximadamente **114.000 registros y 21 atributos** en su versión original.  
- **Integridad:** el cuaderno incorpora una comprobación **SHA-256** para contrastar el archivo cargado con la versión prevista.  
- **Deduplicación:** se eliminaron **24.259 filas repetidas** según `track_id` y se conservó la primera aparición, obteniendo **89.741 canciones únicas**.  
- **Trazabilidad y colaboración.** GitHub identifica la versión compartida y permite revisar cambios. Colab conserva el análisis y sus salidas en un documento accesible a los tres integrantes. El SHA-256 de referencia es `b202fa49909b2d5cef71a04b1d21243cfeb36414535f2ca9272aa646721177bd`.

La deduplicación evita que una misma pista esté repetida bajo varios registros, aunque también implica que **se conserva una sola de sus posibles asociaciones de género**. Esto debe considerarse al interpretar `track_genre`.

### Variables examinadas

La exploración contempla características acústicas (`danceability`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `loudness`, `speechiness`, `tempo`, `duration_ms`), atributos musicales/categóricos (`key`, `mode`, `time_signature`, `explicit`, `track_genre`) y la variable objetivo `popularity`.

Se revisaron distribuciones, correlaciones, calidad de registros, valores faltantes y posibles observaciones extremas. La popularidad presenta una distribución heterogénea, mientras que las relaciones individuales entre atributos acústicos y popularidad son limitadas; de ahí el interés en métodos multivariados y no lineales.

**Valores extremos.** El EDA estudia distintas decisiones de preparación. Los modelos principales conservan observaciones acústicas plausibles que podrían corresponder a canciones de duración inusual, grabaciones en vivo u otros contenidos legítimos, en lugar de eliminar automáticamente estos casos.

Una pista presenta nulos en artista, álbum y título. Se conserva porque estos campos se excluyen del ajuste. La duración mediana es 3,55 minutos y la máxima 87,29. Energía y volumen tienen una correlación de Spearman de 0,753. Se excluyó energía por redundancia. La asociación de instrumentalidad con popularidad es débil (−0,124), lo que limita su uso como criterio individual de curaduría.

## 4\. Preparación y transformaciones

| Decisión | Aplicación |
| :---- | :---- |
| Depuración | Eliminación de `Unnamed: 0` cuando existe y deduplicación por `track_id`. |
| Identificadores y texto | `track_id`, `artists`, `album_name` y `track_name` se excluyen de los predictores principales para limitar la memorización de entidades. |
| Selección de variables | Se omite `energy` del conjunto predictor supervisado, conforme a la decisión de redundancia documentada en el análisis. |
| Segmentación | Imputación de atributos acústicos y estandarización mediante `StandardScaler`, necesarias para el enfoque de distancias de K-Means. |
| Clasificación | `OneHotEncoder` para categorías de baja cardinalidad y `TargetEncoder` para `track_genre`, integrado dentro del pipeline. |
| Regresión | Imputación y codificación `OneHotEncoder` dentro del pipeline; los modelos basados en árboles no exigen escalado numérico como requisito general. |
| Separación de datos | División de entrenamiento/prueba y procedimientos de validación para evaluar capacidad de generalización. |

En clasificación, `popularity` se transforma en tres categorías: **baja (0–24)**, **media (25–49)** y **alta (50–100)**. En regresión, se conserva el objetivo continuo.

**Consideración de comparabilidad:** las particiones de clasificación y regresión no deben asumirse idénticas solo por compartir una semilla aleatoria. La clasificación multiclase utiliza estratificación; antes de un experimento conjunto es necesario comprobar los identificadores de cada conjunto. Asimismo, las transformaciones que aprenden parámetros de los datos deben ajustarse dentro del entrenamiento y de cada pliegue de validación.

## 5\. Metodología CRISP-DM

```mermaid
flowchart LR
    A[Comprensión del negocio] --> B[Comprensión de los datos]
    B --> C[Preparación]
    C --> D[Modelado]
    D --> E[Evaluación]
    E --> F[Entrega y documentación]
    E -. Revisión iterativa .-> C
```

&nbsp;

| Fase | Actividades y evidencias |
| :---- | :---- |
| **Comprensión del negocio** | Delimitación del problema, usos previstos, objetivos y métricas relevantes. |
| **Comprensión de los datos** | Revisión de distribución, calidad, duplicados, características y asociaciones con popularidad. |
| **Preparación** | Deduplicación, definición de variables objetivo, selección de predictores, particiones y transformaciones. |
| **Modelado** | K-Means, Decision Tree, Random Forest e HistGradientBoosting, con pipelines y búsqueda de hiperparámetros. |
| **Evaluación** | Silueta, F1 macro, recall, precisión, matrices de confusión, MAE, R², validación cruzada y residuos. |
| **Entrega y documentación** | Colab unificado, CSV de métricas, modelos serializados, gráficos, informe y presentación. **No se declara despliegue productivo.** |

## 6\. Desarrollo y resultados de los modelos

### 6.1. Segmentación de canciones — K-Means

El agrupamiento utiliza **nueve variables acústicas** imputadas y estandarizadas, **sin incluir `popularity`** como característica. Se contrastaron valores de K mediante inercia y coeficiente de silueta.

- **K=2:** Silhouette Score **0,2456**, mejor valor de silueta registrado.  
- **K=4:** Silhouette Score **0,1613**, seleccionado para describir un catálogo con cuatro perfiles diferenciados operativamente.  
- **Interpretación:** la elección de K=4 prioriza granularidad descriptiva sobre la máxima separación geométrica; el puntaje de silueta exige evitar afirmaciones de separación fuerte.

**Caracterización de los cuatro perfiles**

![Mapa de calor de centroides acústicos](images/modelo_segmentacion/heatmap_centroides.png)

| Cluster | Canciones | Participación | Caracterización exploratoria |
| :---- | ----: | ----: | :---- |
| **0** | 13.870 | 15,46 % | Mayor presencia de características acústicas/instrumentales y sonidos suaves. |
| **1** | 7.277 | 8,11 % | Mayor presencia de voz hablada, grabaciones en vivo o contenido atípico. |
| **2** | 29.505 | 32,88 % | Sonidos intensos, tempo elevado y géneros de carácter enérgico. |
| **3** | 39.089 | 43,56 % | Alta bailabilidad y valencia más positiva, vinculadas a contextos sociales. |

Los nombres de los perfiles son interpretaciones del análisis, no categorías oficiales de Spotify. Al reentrenar K-Means, el número asignado a un perfil puede cambiar.

### 6.2. Clasificación de popularidad — Decision Tree y Random Forest

Se compararon árboles individuales y un ensamble **Random Forest (bagging)** para clasificar las canciones en tres rangos de popularidad.

| Modelo | Técnica | F1 macro en test |
| :---- | :---- | ----: |
| Decision Tree base | Árbol individual | 0,6114 |
| Decision Tree optimizado | Árbol con ajuste de hiperparámetros | 0,6435 |
| Random Forest base | Ensamble tipo bagging | 0,6977 |
| **Random Forest optimizado** | **Ensamble con ajuste de hiperparámetros** | **0,7007** |

El ensamble supera a los árboles individuales en los experimentos registrados. La optimización del Random Forest incrementa el F1 macro de **0,6977 a 0,7007**, una **mejora pequeña** que no debe exagerarse.

Además, se estudió una política alternativa de selección de canciones de popularidad alta:

| Política | Recall de clase alta | Precisión de clase alta | Falsos positivos |
| :---- | ----: | ----: | ----: |
| Predicción estándar (`argmax`) | 60,44 % | 64,62 % | 1.404 |
| Umbral elegido en validación | 77,35 % | 54,59 % | 2.729 |

El umbral alternativo detecta más casos de popularidad alta, **a costa de un mayor número de falsos positivos**. Esta opción puede interesar en tareas de cribado inicial, pero no equivale automáticamente a una mejora global del clasificador.

![Random Forest: Multiclase](images/modelos_clasificacion/matriz_confusion_multiclase.png)

Comportamiento base (Original — argmax): La diagonal principal concentra la mayor proporción de aciertos, destacando especialmente en las clases Baja (5.424 aciertos) y Media (4.807 aciertos). La mayoría de los errores ocurre entre categorías adyacentes —por ejemplo, canciones de popularidad Media clasificadas como Baja (1.246 casos) o Alta (977 casos), y canciones de clase Alta subestimadas como Media (1.082 casos)—, algo esperable al discretizar una variable continua. Las confusiones extremas entre Baja y Alta (427 y 596 casos, respectivamente) se mantienen relativamente acotadas.

Efecto del umbral ajustado (Umbral elegido sin usar test): Reducir la exigencia para asignar la etiqueta Alta incrementa los verdaderos positivos de esa categoría de 2.564 a 3.281 (+717 canciones recuperadas), disminuyendo de forma importante sus falsos negativos hacia Media (de 1.082 a 559\) y hacia Baja (de 596 a 402).

Compensación entre clases: Esta mayor cobertura sobre la clase Alta se obtiene absorbiendo casos limítrofes de las otras categorías. En particular, las canciones de popularidad Media etiquetadas erróneamente como Alta se duplican (pasando de 977 a 1.965), mientras que las de clase Baja confundidas como Alta suben de 427 a 764, lo que reduce los aciertos en la diagonal de Media (de 4.807 a 3.895) y de Baja (de 5.424 a 5.202).

**Costo de la decisión.** Bajo los supuestos de \$50.000 CLP por verdadero positivo y \$20.000 por selección, el neto simulado es \$48,84 millones con la política estándar y \$43,85 millones con el umbral 0,295. Las 717 detecciones adicionales exigen 2.042 revisiones más. Con ese costo unitario, cada alta adicional tendría que aportar aproximadamente \$56.960 CLP para igualar los netos.

#### Árbol elegido para producción

![Matriz del árbol optimizado en las 17.949 pistas de prueba](images/modelos_clasificacion/matriz_confusion_arbol_base_vs_optimizado.png)

Entre las 4.242 pistas realmente altas, el árbol acierta 2.106. Asigna 1.472 a media y 664 a baja. Entre las 3.586 selecciones, 1.480 son falsas alertas.

| Política estándar | Altas detectadas | Falsas alertas | Altas omitidas | Selecciones | Beneficio bruto | Costo | Neto simulado |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| Árbol optimizado | 2.106 | 1.480 | 2.136 | 3.586 | \$105,30 M | \$71,72 M | **\$33,58 M** |
| Random Forest optimizado | 2.564 | 1.404 | 1.678 | 3.968 | \$128,20 M | \$79,36 M | **\$48,84 M** |

Montos en millones de CLP sobre las mismas 17.949 pistas. El escenario asigna \$50.000 por alta detectada y descuenta \$20.000 por cada selección, acertada o fallida. El árbol requiere 382 selecciones menos y ahorra \$7,64 millones en promociones. También detecta 458 altas menos y pierde $22,90millonesdebeneficiobruto.Ladiferencianetaes**$15,26 millones a favor del bosque\*\*. Para justificar el árbol solo en términos monetarios, su ventaja operativa adicional tendría que cubrir esa diferencia en un volumen comparable. Los costos de auditoría y mantenimiento aún deben medirse.

**Criterio de producción.** El equipo elige el árbol optimizado de profundidad 8 como clasificador inicial. Su F1 macro pasa de 0,6561 en entrenamiento a 0,6435 en prueba (brecha 0,0126). En tres pliegues estratificados obtiene 0,6406, 0,6361 y 0,6374 (media 0,6380). El bosque alcanza 0,9504 en entrenamiento, 0,7007 en prueba y 0,6885 en validación cruzada. La menor brecha del árbol y sus rutas de decisión inspeccionables favorecen el seguimiento editorial. El bosque conserva la ventaja en rendimiento observado. Estos datos respaldan un piloto del árbol; un catálogo futuro podría cambiar la comparación.

### 6.3. Regresión continua — Decision Tree e HistGradientBoosting

Se entrenaron modelos para estimar directamente `popularity` entre 0 y 100\. Se incluyó una referencia sencilla (`DummyRegressor`, mediana) para contextualizar la mejora predictiva.

| Modelo | MAE en test ↓ | R² en test ↑ |
| :---- | ----: | ----: |
| DummyRegressor (mediana) | 17,12 | ≈ 0,0000 |
| Decision Tree base | 15,81 | 0,1011 |
| Decision Tree optimizado | 11,82 | 0,3059 |
| HistGradientBoosting base | 11,78 | 0,3707 |
| **HistGradientBoosting optimizado** | **11,15** | **0,4030** |

![Comparación de modelos de regresión](images/modelos_regresion/comparativa_metricas_regresion.png)

**HistGradientBoosting**, ensamble basado en boosting, alcanza el MAE más bajo y el R² más alto entre las alternativas registradas. Frente a `DummyRegressor`, reduce el MAE en aproximadamente **5,97 puntos**.

El análisis de **importancia por permutación** identifica a `track_genre` como la variable con mayor contribución predictiva para este modelo: al permutarla, el MAE aumenta aproximadamente **6,92 puntos**. Esta importancia **no demuestra causalidad**.

En prueba, el MAE por rango es 12,34 puntos en popularidad baja, 6,17 en media y 17,77 en alta. El sesgo medio en alta es −17,50 puntos (predicción menos valor real). Entre las 1.000 pistas mejor puntuadas por el modelo, 78,1 % tiene popularidad real alta, frente al 23,01 % en la prueba de regresión. Esta concentración favorece la revisión de una lista corta, con espacio para explorar candidatas que el modelo subestima.

## 7\. Optimización, ensambles y generalización

### Optimización de hiperparámetros

El proyecto emplea procedimientos de búsqueda como **`GridSearchCV`** y **`RandomizedSearchCV`** para explorar configuraciones de los modelos; el ajuste se realiza sobre datos de entrenamiento, conservando el conjunto de prueba para la evaluación final.

La optimización incluyó parámetros estructurales de árboles, tamaño y diversidad del ensamble, regularización y tasa de aprendizaje. Las configuraciones seleccionadas en las ejecuciones guardadas se resumen a continuación:

| Modelo optimizado | Parámetros seleccionados | Sentido de la decisión |
| :---- | :---- | :---- |
| **Decision Tree (clasificación)** | `criterion=entropy`, `max_depth=8`, `min_samples_leaf=1`, `min_samples_split=2` | Limitar complejidad del árbol frente a la versión sin ajuste. |
| **Random Forest** | `n_estimators=150`, `max_features=0.5`, `min_samples_leaf=2`, `class_weight=balanced`, `max_depth=None` | Combinar múltiples árboles y ajustar la capacidad para las distintas clases. |
| **Decision Tree (regresión)** | `min_samples_split=50`, `min_samples_leaf=10`, `max_features=0.5`, `max_depth=None` | Regularizar el ajuste a las observaciones de entrenamiento. |
| **HistGradientBoosting** | `max_iter=300`, `learning_rate=0.1`, `max_depth=10`, `min_samples_leaf=20`, `l2_regularization=0.1` | Controlar aprendizaje, complejidad y regularización del ensamble. |

El árbol clasificador se ajustó por grilla con cuatro pliegues estratificados. Para el bosque se probaron diez configuraciones con tres pliegues y F1 macro. En regresión se probaron 30 configuraciones del árbol con cinco pliegues y 12 del boosting con tres, minimizando MAE.

Los parámetros son los reportados en las salidas almacenadas del proyecto. La selección final debe justificarse por las métricas observadas y por la generalización, no por disponer de más hiperparámetros.

### Aporte de las técnicas de ensamble

- **Random Forest:** combina múltiples árboles (bagging) y consigue un F1 macro superior a los árboles individuales en clasificación.  
- **HistGradientBoosting:** construye modelos de forma secuencial (boosting) y mejora el MAE y R² frente a los árboles de regresión individuales en estos experimentos.

Los resultados respaldan la utilidad de los ensambles **para este dataset y estas configuraciones**, sin establecer que siempre sean superiores en otros contextos.

### Validación cruzada y sobreajuste

| Experimento | Métrica media en validación cruzada | Desempeño de test | Diagnóstico |
| :---- | ----: | ----: | :---- |
| Árbol optimizado | F1 macro **0,6380** | F1 macro **0,6435** | Rendimiento similar entre pliegues y prueba. |
| Random Forest base | F1 macro **0,6853** | F1 macro **0,6977** | Elevada brecha entre entrenamiento y validación. |
| Random Forest optimizado | F1 macro **0,6885** | F1 macro **0,7007** | Brecha menor que el modelo base, pero todavía relevante. |
| Decision Tree regresión optimizado | MAE **12,10** | MAE **11,82** | Generaliza peor que el boosting optimizado. |
| HistGradientBoosting optimizado | MAE **11,33** | MAE **11,15** | Error de validación y test relativamente próximos. |

Para clasificación, el F1 medio de entrenamiento de Random Forest optimizado en validación cruzada es **0,9493**, frente a **0,6885** en los pliegues de validación. La diferencia de **0,2608** indica que aún existe sobreajuste significativo. Para regresión, HistGradientBoosting presenta un MAE medio en validación de **11,33** y en test de **11,15**, lo que ofrece una señal más favorable de estabilidad.

La CV realizada después de elegir hiperparámetros comparte datos con la búsqueda. La reserva para elegir el umbral también procede del entrenamiento empleado en el ajuste. La prueba se mantuvo aparte. Una evaluación temporal o por artista permitiría estudiar el cambio de catálogo.

## 8\. Selección de modelos y conclusiones

| Problema | Solución elegida | Fundamento | Condición de uso |
| :---- | :---- | :---- | :---- |
| **Segmentación** | K-Means con **K=4** | Proporciona cuatro perfiles interpretables, aunque con separación moderada/baja. | Describir segmentos, no inferir popularidad a partir del cluster por sí solo. |
| **Clasificación** | **Árbol optimizado** | F1 macro de prueba 0,6435 y brecha entrenamiento–prueba 0,0126. Profundidad 8 para revisar reglas y errores. | Piloto con el bosque como referencia de rendimiento y neto económico. |
| **Regresión** | **HistGradientBoosting optimizado** | Mejor MAE (**11,15**) y R² (**0,4030**) en test; supera a la referencia `DummyRegressor`. | Interpretar la estimación como aproximación con incertidumbre considerable. |

### Conclusión de negocio · de la pista a la decisión editorial

1. **El árbol define qué revisar.** Un editor puede seguir la ruta de una candidata y comprobar qué atributos determinaron su clase. Detectó 2.106 de 4.242 pistas altas; dejar fuera a las demás excluiría 2.136 oportunidades históricas. Por eso se reservan plazas de exploración fuera de la lista priorizada.  
2. **La regresión ordena la cola de revisión.** Cuando faltan plazas, el puntaje de HistGradientBoosting permite decidir qué escuchar primero. Su error medio fue 11,15 puntos y llegó a 17,77 en las pistas altas. El editor revisa también las candidatas cercanas al corte. El rendimiento del ranking combinado con el filtro del árbol debe medirse en el piloto.  
3. **K-Means orienta dónde probar cada pista.** Sus cuatro perfiles sugieren contextos como estudio, ejercicio o fiesta. Las playlists por perfil permiten comprobar si mejora el descubrimiento, incluso para canciones con baja popularidad histórica. La silueta de 0,1613 aconseja permitir que el editor cambie una pista de grupo.

**Cómo sabremos si genera valor.** Comparar la curaduría habitual, la asistida por el árbol y la asistida por el bosque con igual número de plazas y presupuesto. Mantener iguales la ordenación y los contextos en las dos ramas asistidas. Medir tiempo de revisión, costo por candidata aceptada, guardados por escucha, saltos y diversidad de artistas por mil exposiciones. Revisar errores por género y en artistas nuevos. Si la trazabilidad del árbol acorta la revisión y el piloto sostiene la experiencia y la diversidad, se justifica ampliar su uso. Si el bosque mantiene una ventaja neta mayor al incorporar costos reales, reconsiderar el clasificador.

## 9\. Limitaciones, sesgos y uso responsable

1. **No causalidad.** Una asociación entre atributos y popularidad no garantiza que modificar una característica o realizar una campaña cambie el éxito comercial.  
2. **Variables externas ausentes.** El dataset no recoge directamente inversión publicitaria, exposición en redes, historial del artista, recomendaciones efectivas de la plataforma o cambios temporales en tendencias.  
3. **Sesgo de representación.** La distribución por género y popularidad puede favorecer patrones mayoritarios; las decisiones automáticas de exclusión podrían perjudicar contenidos de nicho.  
4. **Información temporal limitada.** La evaluación sobre una partición aleatoria del mismo dataset no demuestra capacidad de anticipar nuevos lanzamientos en períodos futuros.  
5. **Etiquetado y deduplicación.** Conservar la primera aparición de `track_id` resuelve duplicados de pista, pero puede simplificar asignaciones múltiples de género.  
6. **Incertidumbre residual.** Un MAE aproximado de 11 puntos y un R² de 0,4030 dejan margen importante de error. El bosque presenta una brecha de ajuste mayor que el árbol elegido.  
7. **Reproducibilidad.** El hash identifica el CSV exacto. Versiones distintas de las bibliotecas pueden variar el resultado del entrenamiento.  
8. **Seguridad de artefactos.** Los archivos `joblib` deben cargarse únicamente desde fuentes confiables, ya que la deserialización puede ejecutar código.

El CSV describe pistas y artistas y carece de historiales individuales de escucha. Un piloto con oyentes requiere verificar permisos y licencias, limitar la recolección a las métricas necesarias y comunicar resultados agregados. Registrar la exposición por género permite detectar si la recomendación concentra visibilidad en los artistas ya conocidos.

Las predicciones deben usarse como **apoyo para análisis humano**, no como criterio único para excluir o valorar obras musicales.

## 10\. Recomendaciones para el negocio

**Priorización de catálogo:** Utilizar la agrupación por niveles de popularidad (baja, media o alta) como un primer filtro para detectar canciones con potencial que merezcan revisión del equipo editorial. Si el objetivo es no dejar pasar posibles éxitos, conviene aplicar un criterio de selección más amplio, asumiendo que también se revisarán algunas canciones de desempeño moderado.

**Referencia para evaluar potencial:** Utilizar el puntaje estimado (de 0 a 100\) como guía para comparar canciones entre sí, considerando su margen habitual de variación (cercano a 11 puntos) y sin interpretarlo como un pronóstico exacto de éxito comercial.

**Selección temática de playlists:** Aprovechar los cuatro perfiles musicales identificados (acústico y tranquilo, en vivo y hablado, rápido e intenso, y bailable y alegre) para armar listas según el momento de escucha. Antes de extenderlo a todo el catálogo, conviene validar si mejora la respuesta del público midiendo canciones guardadas, omisiones o reproducciones completas.

**Validación antes de invertir:** Realizar pruebas piloto con grupos acotados de oyentes antes de vincular estas herramientas con mejoras en retención o inversión publicitaria, ya que los beneficios estimados en este estudio son escenarios proyectados y no retornos comprobados.

## 11\. Stack tecnológico

| Capa | Herramientas utilizadas | Función en el proyecto |
| :---- | :---- | :---- |
| **Lenguaje y entorno** | **Python**, Jupyter Notebook y **Google Colab** | Exploración, experimentación y documentación ejecutable. |
| **Datos** | `pandas`, `numpy` | Carga de CSV, depuración, estadísticas y transformaciones tabulares. |
| **Visualización** | `matplotlib`, `seaborn` | Distribuciones, curvas, matrices de confusión, mapas de calor y residuos. |
| **Preprocesamiento** | `scikit-learn`: `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `TargetEncoder` | Transformaciones organizadas dentro de los experimentos. |
| **Modelos supervisados** | `DecisionTreeClassifier`, `RandomForestClassifier`, `DecisionTreeRegressor`, `HistGradientBoostingRegressor`, `DummyRegressor` | Clasificación, regresión, ensambles y referencia base. |
| **Aprendizaje no supervisado** | `KMeans`, `PCA` | Agrupamiento de perfiles acústicos y visualización/reducción dimensional. |
| **Optimización y evaluación** | `GridSearchCV`, `RandomizedSearchCV`, `StratifiedKFold`, `cross_validate`, métricas de `sklearn.metrics`, `permutation_importance` | Búsqueda, validación y evaluación comparativa. |
| **Archivos e integridad** | `joblib`, `json`, `hashlib`, `io`, `pathlib`, `requests` | Exportación de resultados, comprobación SHA-256 y carga local/remota. |
| **Control de versiones** | **Git, GitHub y Git LFS** | Historial del código y almacenamiento de los archivos ZIP de modelos. |

**Versión de referencia.** La clasificación se ejecutó originalmente con scikit-learn 1.6.1. El codificador de género usa soporte multiclase y cinco pliegues internos. Las particiones supervisadas se forman antes de ajustar transformadores.

## 12\. Organización y ejecución del repositorio

### Estructura actual

```text
Ev3-ml-spotify/
│
├── README.md                      # Documentación técnica general del proyecto.
├── .gitattributes                 # Configuración de Git LFS.
│
├── data/                          # Datos y resultados experimentales.
│   ├── raw/                       # Dataset original sin modificaciones.
│   ├── processed/                 # Datos depurados y conjuntos de entrenamiento y prueba.
│   ├── segmentation/              # Variables acústicas, centroides, métricas y perfiles K-Means.
│   ├── clasificacion/             # Métricas, validación cruzada y escenarios de clasificación.
│   └── regression/                # Métricas, predicciones, validación y análisis de errores.
│
├── images/                        # Evidencias visuales del análisis y modelado.
│   ├── extras/                    # Infografías ejecutivas y matriz de responsabilidades.
│   ├── modelo_segmentacion/       # Gráficos de K-Means, PCA y caracterización de clusters.
│   ├── modelos_clasificacion/     # Matrices de confusión, comparaciones y curvas de evaluación.
│   └── modelos_regresion/         # Comparativas, árboles, residuos e importancia de variables.
│
├── models/                        # Modelos entrenados y artefactos serializados.
│   │
│   ├── Segmentacion_modelo/       # Modelo K-Means, preprocesador y transformadores PCA.
│   │
│   ├── Clasificacion_modelos/     # Modelos de clasificación base y optimizados.
│   │   ├── Clasificacion_decision_tree/   # Árboles de decisión multiclase.
│   │   └── Clasificacion_RandomForest/    # Ensambles Random Forest.
│   │
│   └── Regresion_modelos/         # Pipelines y configuraciones de regresión.
│       ├── decision_tree/         # Árbol de regresión optimizado e hiperparámetros.
│       └── histgradient_boosting/ # Modelo de boosting optimizado e hiperparámetros.
│
├── notebooks/                     # Desarrollo analítico y experimental en Jupyter.
│   ├── Spotify_EFT.ipynb
│
└── reports/                       # Documentación y entregables del proyecto.
    ├── Informe_Machine_Learning.md
    └── Defensa_Spotify_EFT_v2.pptx
```

1. Descomprimir el proyecto y abrir [Spotify\_EFT.ipynb](http://Spotify_EFT.ipynb) en Google Colab o Jupyter.  
2. En Colab, ejecutar **Entorno de ejecución → Ejecutar todas**. El cuaderno busca `Spotify_Tracks_Dataset.csv` en el directorio de trabajo o en `data/`. Si no está, intenta descargar la versión documentada desde GitHub y comprueba su hash. Para trabajar sin esa descarga, copiar el CSV incluido al directorio de trabajo del entorno.  
3. Para Jupyter local, instalar las dependencias en un entorno Python 3.12 con `python -m pip install jupyter scikit-learn==1.6.1 "pandas<3" numpy matplotlib seaborn requests joblib`. Abrir Jupyter desde la carpeta del proyecto y ejecutar desde la primera celda.  
4. Revisar las tablas de prueba y diagnósticos en la fase 5\. La fase 6 guarda los estimadores y comparaciones en `archivos_segmentacion/`, `modelos_clasificacion_spotify/` y `archivos_regresion/`. En Colab, descargar los resultados que se deseen conservar antes de cerrar la sesión.

Las carpetas `data/` e `images/` contienen el CSV y las figuras del informe. La presentación y el cuaderno están junto a este README.

## 13\. Matriz de responsabilidades

| Integrante | Contribución al proyecto original |
| :---- | :---- |
| Diego Améstica | EDA, ingeniería de atributos y segmentación con K-Means y PCA. |
| Gino Andrades | EDA, pipelines de regresión, optimización y diagnóstico de residuos. |
| Agustín Cáceres | EDA, clasificación estratificada, comparación de árboles y evaluación de la clase alta. |
![Matriz de responsabilidades del equipo](images/extras/matriz_de_responsabilidades.png)

## 14\. Trazabilidad y mejoras futuras

Fuentes de las cifras principales:

* Clustering: [`data/segmentation/`](https://github.com/Zevk4/Ev3-ml-spotify/blob/main/data/segmentation), especialmente los archivos de evaluación de K-Means y resumen de perfiles.  
* Clasificación: [`data/clasificacion/`](https://github.com/Zevk4/Ev3-ml-spotify/blob/main/data/clasificacion), que contiene comparaciones de modelos, validación cruzada y resultados de umbral.  
* Regresión: [`data/regression/`](https://github.com/Zevk4/Ev3-ml-spotify/blob/main/data/regression), con comparativas, referencia Dummy, validación cruzada y evaluación de predicciones.  
* Visualizaciones: [`images/`](https://github.com/Zevk4/Ev3-ml-spotify/blob/main/images); El notebook contiene los procedimientos de análisis correspondientes.

Las siguientes tareas se proponen como mejoras futuras, no como funcionalidades ya realizadas:

1. Centralizar rutas de entrada/salida y validar una ejecución completa desde una copia limpia del repositorio.  
2. Incorporar `requirements.txt` o un entorno con versiones fijadas, además de controles automáticos de integridad.

&nbsp;
