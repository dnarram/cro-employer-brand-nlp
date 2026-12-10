<p align="center">
  <img src="docs/img/dnr-banner.png" alt="DNR · Marca empleadora de IQVIA frente a las grandes CRO. NLP sobre reseñas de Glassdoor. David Naranjo Ramírez, Máster de Data Science e IA, Evolve." width="100%">
</p>

# Marca empleadora de IQVIA frente a las grandes CRO

**¿Qué puede ofrecer IQVIA como empleador y dónde pierde frente a las otras grandes organizaciones de investigación por contrato?**
Un diagnóstico de NLP sobre reseñas de Glassdoor: sentimiento con un transformer como control de calidad, topic modeling con BERTopic sobre las frases de las reseñas y comparación con cuatro competidores directos, con intervalos de confianza por bootstrap.

| | |
|---|---|
| **Autor** | David Naranjo Ramírez (DNR) |
| **Programa** | Máster de Data Science e IA, Evolve — caso práctico de NLP |
| **Empresa y peers** | IQVIA frente a ICON, PPD, Syneos Health y Parexel |
| **Datos** | 15 261 reseñas de Glassdoor de las cinco empresas, del 27 de julio de 2018 al 16 de junio de 2023; 8994 en la muestra de NLP |
| **Herramientas** | Python, pandas, Hugging Face Transformers (DistilBERT), sentence-transformers, BERTopic (UMAP + HDBSCAN), matplotlib |

> **[English version → README.md](README.md)**

## Entregables

| Fichero | Qué es |
|---|---|
| [`employer_brand_iqvia_vs_cros.ipynb`](employer_brand_iqvia_vs_cros.ipynb) | Notebook único, ya ejecutado: auditoría del dato, EDA, control de calidad del sentimiento, temas y categorías, comparación con peers, actuales frente a antiguos, priorización, recomendaciones y conclusiones. Empieza explicando cómo ejecutarlo y cómo leerlo. |
| [`slides/marca-empleadora-iqvia-vs-cro.pdf`](slides/marca-empleadora-iqvia-vs-cro.pdf) | Presentación de 10 diapositivas, para verla en el navegador. |

## Resultados

Un problema solo es prioritario para RRHH si la empresa está peor que el mercado, así que cada resultado se lee frente a la media de los cuatro peers.

![Gap de balance neto de IQVIA frente a la media de sus cuatro peers, por categoría. Concluyentes: carrera, formación y desarrollo +6.5; estabilidad +2.3; organización +1.7; compensación y beneficios −6.2. Las otras cinco categorías no son concluyentes.](docs/img/gap_vs_peers.png)

*Barras: gap de balance neto (porcentaje de reseñas que elogian una categoría menos porcentaje que la critican), IQVIA menos la media simple de sus peers, en puntos porcentuales. Líneas: intervalo de confianza del 95 % por bootstrap. Las categorías marcadas con \* quedaron por debajo del 70 % de precisión en la validación manual.*

1. **Un buen punto de partida.** IQVIA tiene el rating medio más alto de las cinco (3.83, con PPD muy cerca, 3.79) y el más alto entre antiguos empleados (3.48). Su rating subió de 3.52 a 3.97 entre 2019 y 2022, pero el de los peers también (de 3.31 a 3.78): mejoró el sector, IQVIA no se despegó. Su ventaja sobre la media de los peers ronda los 0.2 puntos la mayoría de los años y se queda en 0.04 en 2021.
2. **Una desventaja concluyente: compensación y beneficios (−6.2 puntos, IC del 95 % de −9.2 a −3.2).** No se critica más que en los peers; se elogia menos (21 % de las reseñas frente a 27 %).
3. **Una fortaleza clara: carrera, formación y desarrollo (+6.5 puntos, IC del 95 % de 3.7 a 9.3).** Se elogia más y se critica menos (14 % frente a 18 %).
4. **Un riesgo de salida que comparte todo el sector: la dirección.** Es la queja que más crece al salir: la critica el 7 % de los empleados actuales frente al 18 % de los antiguos, y entre los antiguos de los peers llega al 20 %. Quienes la mencionan puntúan a la empresa con un 2.69 y, de los que opinan, el 61 % no la recomienda. Compensación sigue siendo la queja más citada por los antiguos empleados (22 %), pero baja al salir en lugar de crecer.

![Porcentaje de reseñas de IQVIA que critican cada categoría, empleados actuales frente a antiguos.](docs/img/current_vs_former.png)

Las ventajas en estabilidad y en organización solo significan «se critica menos»: en esta ejecución esas dos categorías no tienen temas de elogio. Además, estabilidad es una queja que crece al salir, así que el notebook la clasifica como riesgo de salida y no como fortaleza.

De aquí salen tres recomendaciones para RRHH, cada una con responsable e indicador: comparar salarios y días libres por país antes de cualquier subida general, medir la calidad de los mandos directos en las entrevistas de salida y en las encuestas de equipo, y construir el mensaje de marca empleadora sobre la carrera y el aprendizaje.

## Método

| Paso | Qué | Por qué |
|---|---|---|
| 0. Auditoría del dato | Ventana temporal real, volumen por empresa y por celda de actuales y antiguos, marcas antiguas y operaciones corporativas contrastadas con documentos de la SEC y notas de prensa | Cada celda empresa × situación (empleados actuales o antiguos) debe tener al menos 300 reseñas; las diez lo cumplen |
| 1. EDA | Ratings, recomendación, actuales frente a antiguos, evolución anual frente a los peers | Responde si hay un problema general de reputación (no lo hay) |
| 2. Sentimiento | `distilbert-base-uncased-finetuned-sst-2-english` sobre pros y cons por separado | Es un control de calidad, porque el campo ya dice si el texto es un pro o un con: entre los textos con contenido coincide en el 93 % de los pros y el 85 % de los cons (un léxico, VADER, solo en el 42 % de los cons) |
| 3. Temas | BERTopic sobre frases con `all-MiniLM-L6-v2`, un único modelo para las cinco empresas, con los nombres de empresa enmascarados | Una reseña suele hablar de varios asuntos; la configuración vista en clase metía el 75 % de las frases de pros en un solo tema |
| 4. Categorías | 43 temas en cons y 45 en pros asignados a nueve categorías de negocio con una regla de vocabulario, y validados después a mano | Pros y cons necesitan una taxonomía común para calcular un balance neto; la precisión por categoría va del 61 % al 100 % |
| 5. Comparación | Balance neto y gap frente a los peers, actuales frente a antiguos, antes y después de marzo de 2020 (esto último con menos de 300 reseñas anteriores a 2020 por peer, así que se lee como tendencia) | Separa lo que es de todo el sector de lo que es propio de IQVIA |

**Denominador.** Cada porcentaje es el número de reseñas de la empresa que mencionan una categoría dividido entre *todas* las reseñas de esa empresa, incluido el 10 % cuyo campo de cons dice que no hay nada que criticar. Una empresa donde mucha gente no tiene quejas debe salir con menos quejas.

**Cuándo una diferencia es concluyente.** Tres condiciones a la vez: el intervalo por bootstrap (2000 remuestreos de reseñas completas) excluye el cero, el signo se mantiene con cinco semillas del modelo de temas, y se mantiene con dos tratamientos opuestos de las frases outlier.

## Limitaciones

- **Glassdoor no es la plantilla.** Las reseñas son de quien decide escribir, y el 36 % de las de IQVIA no dice si recomienda la empresa.
- **No es una foto actual.** Los datos acaban el 16 de junio de 2023 (el 13 de abril de 2023 para IQVIA) y solo 325 reseñas de IQVIA en la muestra son anteriores a marzo de 2020.
- **El fichero no trae país ni puesto.** Parte del gap en compensación es una queja concreta, las subidas anuales, escrita con vocabulario del inglés de la India («hike»). Sin las reseñas que usan ese vocabulario el gap se reduce de −6.2 a −3.9 puntos y sigue siendo concluyente, pero al quitarlas se quita la propia queja, así que los datos no permiten separar un efecto de país de la queja en sí.
- **Precisión de los temas.** Tres categorías quedan por debajo del 70 % de precisión en la revisión manual (unas 20 frases leídas por categoría, de modo que cada cifra tiene un margen de unos ±20 puntos). Van marcadas con \* y nunca sostienen por sí solas una recomendación; cuando alguna se usa como pista de apoyo, el notebook lo dice.
- **Inestabilidad del modelo.** El intervalo solo mide el error de muestreo. El análisis se repitió con cinco semillas y en dos máquinas; la ventaja en contenido del trabajo aparece en una de ellas y no se da por establecida.
- **Asociación, no causa.** Quien critica a la dirección puntúa peor a la empresa; eso no demuestra que mejorar la dirección suba el rating.

## Repositorio

```
employer_brand_iqvia_vs_cros.ipynb   Notebook ejecutado: el análisis completo, de arriba abajo
scripts/phase0_data_audit.py         Auditoría del dato, previa a cualquier modelo
scripts/slide_charts.py              Dibuja los gráficos de las diapositivas a partir de las tablas del notebook ejecutado
reports/                             Salidas de la auditoría: ventanas temporales, tamaño de las celdas, operaciones corporativas con sus fuentes
slides/                              Presentación (PDF) y sus gráficos
docs/img/                            Imágenes de este README
assets/brand/                        Logotipo DNR
```

## Cómo reproducirlo

Las reseñas **no** están en este repositorio. El curso entregó `glassdoor_reviews_hr.parquet`, una unión filtrada de dos datasets públicos de Kaggle (ver Datos y créditos).

**Google Colab (GPU), tal como se entregó**

1. Abre [colab.research.google.com](https://colab.research.google.com), elige *Archivo › Subir cuaderno* y sube `employer_brand_iqvia_vs_cros.ipynb`.
2. Elige *Entorno de ejecución › Cambiar tipo de entorno de ejecución* y selecciona una GPU.
3. Pon `glassdoor_reviews_hr.parquet` en la raíz de tu Google Drive («Mi unidad») o súbelo con el panel de archivos de la izquierda.
4. Elige *Entorno de ejecución › Ejecutar todas*. La primera celda de código instala BERTopic si falta; la segunda monta tu Drive y pide permiso para leerlo. No hay que editar ninguna celda.
5. Al terminar, cada sección acaba con un recuadro **«Conclusión para RRHH»**; la sección 7 reúne la matriz de priorización, las tres recomendaciones, las limitaciones y las conclusiones.

**En local (basta con CPU)**

```bash
git clone https://github.com/dnarram/cro-employer-brand-nlp.git
cd cro-employer-brand-nlp
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# coloca glassdoor_reviews_hr.parquet junto al notebook o una carpeta por encima
jupyter nbconvert --to notebook --execute --inplace employer_brand_iqvia_vs_cros.ipynb
python scripts/slide_charts.py employer_brand_iqvia_vs_cros.ipynb ruta/a/glassdoor_reviews_hr.parquet
```

Los pasos lentos (sentimiento y embeddings) se guardan en `cache/` y se reutilizan en la siguiente ejecución. Los modelos de temas dependen del hardware y de las versiones de las librerías, así que una ejecución local da temas y cifras algo distintos de los de Colab. Las conclusiones sobre compensación, dirección y carrera se mantienen en las dos.

### Cómo leer el notebook

| Sección | Pregunta que responde |
|---|---|
| 0 | ¿Qué dato tenemos realmente? Ventana temporal, muestra, operaciones corporativas |
| 1 | ¿Hay un problema general de reputación? Ratings, recomendación, evolución frente a los peers |
| 2 | ¿Se puede confiar en el texto? El sentimiento como control de calidad, y las reseñas que dicen «no cons» |
| 3 | ¿De qué hablan las reseñas? Temas, las nueve categorías de negocio y su validación manual |
| 4 | ¿Dónde está IQVIA mejor o peor que sus peers? Balance neto, gap y sus tres comprobaciones |
| 5 | ¿De qué se quejan los que se fueron, frente a los que siguen y frente a los que se fueron de los peers? |
| 6 | ¿Ha cambiado la posición desde 2020? ¿Qué distingue a quienes no recomiendan la empresa? ¿Qué hay dentro de cada categoría clave? |
| 7 | ¿Qué debe hacer RRHH primero? Matriz, tres recomendaciones, limitaciones, conclusiones |

Tres términos se repiten. **Balance neto** de una categoría: porcentaje de reseñas que la elogian menos porcentaje que la critican. **Gap**: balance neto de IQVIA menos la media simple del de sus cuatro peers (negativo significa que IQVIA está peor). **Concluyente**: la diferencia supera las tres comprobaciones descritas en Método; todo lo demás se trata como ruido.

## Datos y créditos

- Gauthier, D. *Glassdoor Job Reviews* y *Glassdoor Job Reviews 2* [datasets]. Kaggle. Unidos y filtrados por el profesor del curso para este caso práctico.
- Grootendorst, M. (2022). *BERTopic: Neural topic modeling with a class-based TF-IDF procedure.* arXiv:2203.05794.
- Sanh, V., Debut, L., Chaumond, J. y Wolf, T. (2019). *DistilBERT, a distilled version of BERT.* arXiv:1910.01108.
- Operaciones corporativas de las cinco empresas: documentos de la SEC y notas de prensa recogidos en `reports/phase0_corporate_events.csv`.

## Aviso

Este es un ejercicio académico basado en reseñas públicas de Glassdoor fechadas entre el 27 de julio de 2018 y el 16 de junio de 2023. Refleja lo que escribió en ese periodo un grupo de personas que decidió opinar, no la situación actual de ninguna empresa, y no tiene relación con IQVIA, ICON, PPD, Syneos Health, Parexel ni Glassdoor, ni cuenta con su aval. Los nombres y marcas de las empresas pertenecen a sus titulares.

## Licencia

Código: [MIT](LICENSE). El logotipo DNR y los ficheros de `assets/brand/` son la marca personal de David Naranjo Ramírez y no están cubiertos por la licencia MIT; ver [NOTICE](NOTICE.md).

---

<p align="center">David Naranjo Ramírez · DNR · Máster de Data Science e IA, Evolve</p>
