# Pendientes para el grupo antes de entregar

Fechas: **presentación miércoles 2 de diciembre, 5:30 pm** (subir el .pptx al padlet antes de empezar) y
**artículo a más tardar el viernes 4 de diciembre** (link de entrega + padlet).

## A. Imprescindible

### 1. Publicar la app en Hugging Face Spaces (el despliegue vale 25 %) — 15 min
1. Crear una cuenta en https://huggingface.co (una persona del grupo) y un token con permiso de escritura en
   https://huggingface.co/settings/tokens.
2. En una terminal, dentro de la carpeta del proyecto:
   ```
   .venv\Scripts\hf auth login
   .venv\Scripts\python scripts\09_deploy_hf.py --space <usuario>/segmentacion-asi-rm
   ```
   El script crea el Space (SDK Gradio, CPU gratuita), sube `app/` sin `__pycache__` e imprime la URL.
3. Esperar el primer arranque (~5 min), abrir la URL y probar un ejemplo. En la CPU gratuita la segmentación
   tarda más que en el portátil (unos 15–30 s por volumen).

### 2. Repositorio en GitHub (requisito del proyecto) — 10 min
Crear un repositorio vacío en GitHub y, desde la carpeta del proyecto:
```
git init
git add .
git commit -m "Proyecto ADL Grupo 09: segmentación de la articulación sacroilíaca"
git branch -M main
git remote add origin https://github.com/<usuario>/<repo>.git
git push -u origin main
```
El `.gitignore` excluye el entorno virtual y los datos descargables (se bajan con `scripts/01_download_data.py`).
Los pesos de la app (3 archivos de ~24 MB) entran sin Git LFS.

### 3. Pegar las 3 URL en el artículo y la presentación
En `docs/articulo/ADL_202620_Etapa2_Grupo09.docx` quedan solo 3 marcadores en amarillo, todos URL:
- Sección 4.3: URL del Space de Hugging Face y URL del repositorio de GitHub.
- Tabla 5, fila (vi): URL del Space.

En la presentación, diapositiva 8: «[URL del Space] · [URL del repositorio]».
(Autores, correos y afiliación ya están completos.)

### 4. Bloque Neón
Revisar las instrucciones de formato y de nombre de archivo de la entrega (en el Taller 1 descontaron 0,2 por
no seguirlas). El archivo sigue el patrón de la Etapa 1 (`ADL_202620_Etapa2_Grupo09.docx`); exportar a PDF
desde Word si piden PDF.

### 5. Ensayar la presentación (10 min + 5 de preguntas)
`docs/presentacion/ADL_202620_Presentacion_Grupo09.pptx`: 9 diapositivas con notas del orador (≈ 2,5 min por persona).
- Cristian: diapositivas 1–2 (problema). David: 3–4 (propuesta y anotación asistida).
  Andrés: 5–6 (modelo y resultados). Yefran: 7–9 (qué aprende la red, app y conclusiones).
  (Repártanlo como prefieran.)
- Demo en vivo en la diapositiva 8 (tener la app abierta con un ejemplo cargado). Si falla la conexión, la
  diapositiva trae una animación de la app funcionando.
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
- **Ojo:** regenerar sobrescribe lo editado a mano en Word o PowerPoint. Pegar las URL al final, o editarlas en los
  scripts (buscar «URL del Space»).
