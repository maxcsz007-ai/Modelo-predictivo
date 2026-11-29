

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import joblib

app = FastAPI(title="API de Predicción Turística")

# ============================================================
# CONFIGURACION CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# CARGAR MODELOS ENTRENADOS
# ============================================================

modelo_riesgo = joblib.load("modelo_riesgo.pkl")
modelo_estrategia = joblib.load("modelo_estrategia.pkl")
modelo_visitantes = joblib.load("modelo_visitantes.pkl")

columnas_modelo = joblib.load("columnas_modelo.pkl")
columnas_gradient = joblib.load("columnas_gradient.pkl")

# ============================================================
# VALIDACION DE DATOS DE ENTRADA
# ============================================================

class DatosTuristicos(BaseModel):

    mes: int = Field(ge=1, le=12)
    fin_semana: int = Field(ge=0, le=1)
    evento: int = Field(ge=0, le=1)
    ocupacion: float = Field(ge=0, le=100)
    interes: float = Field(ge=0, le=100)
    capacidad: int = Field(gt=0)


# ============================================================
# PAGINA PRINCIPAL
# ============================================================

@app.get("/")
def inicio():

    return {
        "mensaje": "API turística funcionando correctamente",
        "modelos": [
            "Regresión logística",
            "Árbol de decisión",
            "Gradient Boosting Regressor"
        ]
    }


# ============================================================
# PREDICCION TURISTICA
# ============================================================

@app.post("/predecir")
def predecir(datos: DatosTuristicos):

    # Convertir datos recibidos en una tabla
    entrada = pd.DataFrame([datos.model_dump()])

    # --------------------------------------------------------
    # 1. PREDICCION DE RIESGO
    # --------------------------------------------------------

    riesgo_modelo = modelo_riesgo.predict(
        entrada[columnas_modelo]
    )[0]

    # --------------------------------------------------------
    # 2. PREDICCION DE ESTRATEGIA
    # --------------------------------------------------------

    estrategia_modelo = modelo_estrategia.predict(
        entrada[columnas_modelo]
    )[0]

    # --------------------------------------------------------
    # 3. PREDICCION DE VISITANTES
    # --------------------------------------------------------

    visitantes = modelo_visitantes.predict(
        entrada[columnas_gradient]
    )[0]

    visitantes = max(0, round(float(visitantes)))

    # --------------------------------------------------------
    # 4. VALIDACION DE CAPACIDAD TURISTICA
    # --------------------------------------------------------

    capacidad = datos.capacidad

    porcentaje_capacidad = (
        visitantes / capacidad
    ) * 100

    dentro_de_capacidad = visitantes <= capacidad

    # --------------------------------------------------------
    # 5. INTEGRACION DE RESULTADOS
    # --------------------------------------------------------

    if visitantes > capacidad:

        riesgo_final = "ALTO"
        estrategia_final = "Reducir promoción"

    elif visitantes >= capacidad * 0.85:

        riesgo_final = "MEDIO"
        estrategia_final = "Promover alternativa"

    else:

        riesgo_final = (
            "ALTO" if riesgo_modelo == 1 else "BAJO"
        )

        estrategia_final = str(estrategia_modelo)

    # --------------------------------------------------------
    # 6. RESPUESTA DE LA API
    # --------------------------------------------------------

    return {

        "riesgo": riesgo_final,

        "riesgo_modelo": (
            "ALTO" if riesgo_modelo == 1 else "BAJO"
        ),

        "estrategia": estrategia_final,

        "estrategia_modelo": str(estrategia_modelo),

        "visitantes_estimados": visitantes,

        "capacidad": capacidad,

        "porcentaje_capacidad": round(
            porcentaje_capacidad, 2
        ),

        "dentro_de_capacidad": dentro_de_capacidad

    }
