---
title: Segmentación ASI en RM
emoji: 🦴
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
license: cc-by-4.0
short_description: U-Net 2.5D para la articulación sacroilíaca en RM
---

# Segmentación de la articulación sacroilíaca en RM (demo)

Aplicación de demostración del proyecto del curso MINE-4210 *Análisis con Deep Learning*
(Universidad de los Andes). Recibe un volumen de RM coronal oblicua STIR de la pelvis y devuelve la
región articular sacroilíaca segmentada por una U-Net 2.5D, corte a corte, con estadísticas por lado y
descarga de la máscara en NIfTI.

**No es un dispositivo médico.** Herramienta académica; no reemplaza la valoración de un especialista.

- Modelo: U-Net 2.5D (3 cortes adyacentes como canales), codificador ResNet18 preentrenado en ImageNet.
- Entrenamiento: 9 volúmenes del dataset público *Knee and sacroiliac joints MRI scans* (Gut, 2022,
  Mendeley Data, CC BY 4.0, doi:10.17632/425fcppvkn.1) con máscaras generadas con MedSAM y corregidas.
- Ejemplos incluidos: volúmenes del mismo dataset (redistribuidos bajo CC BY 4.0).

## Ejecutar localmente

```bash
pip install -r requirements.txt
python app.py
```

## Docker

```bash
docker build -t sij-app .
docker run -p 7860:7860 sij-app
```
