# Pendientes para el grupo antes de entregar

Fechas: **presentación miércoles 2 de diciembre, 5:30 pm** (subir el .pptx al padlet antes de empezar) y
**artículo a más tardar el viernes 4 de diciembre** (link de entrega + padlet).

## A. Imprescindible

### 1. Ejecutar la app localmente (el despliegue vale 25 %)
Decidimos no publicarla en internet: el enunciado pide una aplicación utilizable por un usuario final, no una
URL pública. El artículo y la presentación ya dicen que se ejecuta localmente o con Docker, y no quedan
marcadores en amarillo. Para correrla (la primera vez, crear el entorno con `python -m venv .venv` y
`.venv\Scripts\python -m pip install -r app\requirements.txt`):
```
.venv\Scripts\python app\app.py
```
y abrir http://127.0.0.1:7860. Con Docker: `docker build -t sij-app app` y `docker run -p 7860:7860 sij-app`.

### 2. Repositorio en GitHub — hecho
https://github.com/YefranC/segmentacion-asi-rm (el artículo y la presentación ya lo citan).

### 3. Opcional: publicar en Hugging Face Spaces
Si al final quieren un enlace público: `.venv\Scripts\hf auth login` y
`.venv\Scripts\python scripts\09_deploy_hf.py --space <usuario>/segmentacion-asi-rm`. En ese caso hay que
volver a mencionar el Space en `build_article.py` (sección III-G, IV-C y Tabla V) y en `build_slides.py`
(diapositiva 8), y regenerar los documentos.

### 4. Artículo: revisar tres puntos antes de entregar
El artículo se adaptó a la rúbrica (10 páginas de cuerpo y referencias; el límite es 12, y la declaración de uso de
IAG y los anexos no cuentan). Antes de entregar:
- **Declaración de uso de IA generativa** (última página): hay dos frases en amarillo. Confirmen el nombre de la
  herramienta que usaron y que la frase «Los autores revisaron el código, los resultados y el texto…» es cierta;
  ajústenlas en `docs/articulo/build_article.py` (buscar «Declaración de uso») y quiten el resaltado `[[ ]]`.
- **Ajuste de hiperparámetros** (sección III-D): el texto dice que no hubo búsqueda sistemática y que los valores
  se fijaron de antemano. Si probaron otras configuraciones, corríjanlo.
- **Referencias nuevas**: [16] SAM 2 y [20] Zhao et al. (retraso diagnóstico de 6,7 años); conviene abrirlas una vez.

### 4b. Bloque Neón
Revisar las instrucciones de formato y de nombre de archivo de la entrega (en el Taller 1 descontaron 0,2 por
no seguirlas). El archivo sigue el patrón de la Etapa 1 (`ADL_202620_Etapa2_Grupo09.docx`); exportar a PDF
desde Word si piden PDF.

### 5. Ensayar la presentación (12 minutos según la rúbrica)
La rúbrica de la sustentación pide ajustarse a **12 minutos** (el enunciado decía 10; confirmen con el profesor
cuál aplica) y evalúa: problema 20 %, solución 25 %, resultados y análisis 25 %, **demo de la aplicación 20 %** y
presentación y tiempo 10 % (hablar con fluidez, **sin leer las diapositivas**).

`docs/presentacion/ADL_202620_Presentacion_Grupo09.pptx`: 9 diapositivas con notas del orador (≈ 2,5 min por persona).
- Cristian: diapositivas 1–2 (problema). David: 3–4 (propuesta y anotación asistida).
  Andrés: 5–6 (modelo y resultados). Yefran: 7–9 (qué aprende la red, app y conclusiones).
  (Repártanlo como prefieran.)
- Demo en vivo en la diapositiva 8 (vale 20 %: «la aplicación funcionando con casos realistas»), con la app
  corriendo localmente en el portátil y abierta antes de empezar. Guion sugerido, unos 2 minutos:
  1. Cargar un estudio real desde un archivo (por ejemplo `app/examples/SIJ_9_400_400_22_2_.raw`, tal como
     viene del conjunto público) y pulsar **Analizar estudio**.
  2. Leer la **lectura rápida** y las tarjetas (cortes con articulación, confianza, tamaño por lado).
  3. Recorrer dos o tres cortes con *Siguiente*, mostrar el **mapa de confianza** y un corte de los extremos,
     donde la confianza baja (conecta con las limitaciones).
  4. Pulsar **Descargar resumen (imagen)** y abrirlo.
  5. Si sobra tiempo: cargar un archivo que no sirve (un PDF) para mostrar el mensaje de error claro.
  Si algo falla, la diapositiva trae una animación de la app funcionando.
- La rúbrica del despliegue es 50 % funcionalidad (recibe entradas, usa el modelo y entrega resultados sin
  errores) y 50 % interfaz orientada al usuario final (su lenguaje, resultados comprensibles y **autocontenida**:
  se usa sin explicaciones del equipo). Comprobaciones: `python -m pytest tests -q` (entradas válidas e
  inválidas) y `python scripts/tools/test_app_ui.py` (recorrido de un usuario en el navegador).
- Preguntas probables:
  - ¿Por qué 2.5D y no 3D? Solo CPU, 9 pacientes, cortes gruesos; la 2.5D da contexto a bajo costo.
  - ¿Qué tan confiable es la referencia? Estándar de plata, sin radiólogo (trabajo futuro con la FSFB).
  - ¿Por qué no usar MedSAM directamente? Necesita una caja por articulación y corte; la U-Net es automática.
  - ¿Por qué cajas y no clics? Con un clic, SAM baja de 0,75 a 0,68 y MedSAM colapsa de 0,96 a 0,16–0,20.
  - ¿Sirvió el preentrenamiento? Sí: sin ImageNet el Dice cae de 0,64 a 0,50 (mejor en 8 de 9 pacientes,
    Wilcoxon p = 0,012).
  - ¿Por qué el Dice es moderado (0,64)? Estructura delgada, extremos ambiguos (allí se concentran los errores)
    y solo 5 pacientes de entrenamiento por partición. En el tercio medio el Dice por corte es 0,73.
  - ¿Generaliza a otros hospitales? No se pudo evaluar: la FSFB no entregó la cohorte (era un objetivo opcional).

## B. Opcional

### 6. Revisión humana de las máscaras (15–20 min)
Las máscaras de referencia se corrigieron con apoyo de IA y ningún integrante las ha revisado. Si alguno las
revisa en `results/figures/qa/SIJ_k_qa.png` (verde = referencia) y llena `docs/revision_mascaras.csv`
(S = correcta, N = requiere ajuste), al regenerar el artículo se agrega sola una frase con el porcentaje aceptado.
Si no la hacen, el artículo ya está completo sin ella.

### 7. Comentarios de la Etapa 1
Si el profesor dejó comentarios sobre la Etapa 1, conviene atenderlos (la Fase 2 debe incluir "las modificaciones").

### 8. Dos datos de Li et al. (2024) que venían de la Etapa 1
No se pudieron verificar "103 pacientes para segmentación" ni la "corrección iterativa por radiólogos"; en el
artículo quedaron solo datos verificados. Si los confirman en el PDF del artículo, pueden volver a incluirlos.

## C. Cómo regenerar los documentos
- Artículo: `python docs/articulo/build_article.py` (toma las cifras de `results/tables/`).
- Presentación: `python docs/presentacion/build_slides.py`.
- **Ojo:** regenerar sobrescribe lo editado a mano en Word o PowerPoint; los cambios de texto conviene hacerlos
  en los scripts. Cerrar el .docx/.pptx en Office antes de regenerar (si está abierto, Windows lo bloquea).
