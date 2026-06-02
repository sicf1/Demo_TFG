# Detección precoz de retinopatía por hidroxicloroquina — Demo Módulo 1

Aplicación interactiva desarrollada como parte del TFG *Modelo multimodal para la detección precoz de la retinopatía por hidroxicloroquina mediante fusión de datos OCT, OCTA y clínicos* (Grado en Ingeniería Biomédica, Universidad de Alicante).

El clasificador recibe las 17 características de densidad vascular y grosor macular obtenidas mediante OCTA (Topcon Triton) y estima la probabilidad de pertenencia al grupo de pacientes en tratamiento con hidroxicloroquina. La predicción va acompañada de una explicación SHAP por caso, que muestra qué variables empujan la decisión y en qué dirección.

**Modelo:** MLP 32×32 con imputación MICE y estandarización  
**Validación:** StratifiedGroupKFold (k=10), agrupado por paciente — AUC = 0,774  
**Selección de características:** Leshy (ARFS)

> ⚠️ Herramienta demostrativa. No predice toxicidad confirmada sino pertenencia al grupo de tratamiento como aproximación subclínica. No tiene uso diagnóstico.

---

Desarrollado con [Streamlit](https://streamlit.io) · Python · scikit-learn · SHAP

## Características

- 17 características OCTA tabulares (plexos superficial, medio y profundo; coroides; grosor macular)
- Pipeline scikit-learn: imputación por mediana + escalado estándar + MLP (32×32, ReLU)
- Umbral de decisión configurable: Youden (equilibrado) o estándar 0,50
- Explicabilidad por predicción con `shap.KernelExplainer`
- Métricas de referencia de validación cruzada agrupada por paciente (`StratifiedGroupKFold`)

---

## Puesta en marcha

### Requisitos

- Python 3.10 o superior
- Conda recomendado (ver pasos)

### Instalación

```bash
# 1. Crear entorno
conda create -n tfg python=3.10
conda activate tfg

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Lanzar la app
streamlit run app.py
```

La app se abre en `http://localhost:8501`.

### Contenido del repositorio

```
├── app.py                        # Aplicación Streamlit
├── modulo1_octa_demo.joblib      # Artefacto del modelo (pipeline + metadatos)
└── requirements.txt              # Dependencias Python
```

---

## Rendimiento de referencia

| Métrica | Valor |
|---|---|
| AUC | 0,774 |
| Esquema de validación | StratifiedGroupKFold agrupado por paciente |

Las métricas corresponden a validación cruzada, no al artefacto servido (entrenado sobre las 166 observaciones completas).

---

## Despliegue en Streamlit Community Cloud

1. Haz un fork o sube el repositorio a GitHub (incluyendo `modulo1_octa_demo.joblib`).
2. Conecta el repositorio en [share.streamlit.io](https://share.streamlit.io).
3. Establece `app.py` como punto de entrada.

---

## Contexto

Desarrollado como parte del Trabajo de Fin de Grado. El objetivo del módulo es detectar cambios subclínicos en la microvasculatura retiniana de pacientes tratados con HCQ antes de que aparezcan signos de toxicidad visibles en el campo visual o en la autofluorescencia.
