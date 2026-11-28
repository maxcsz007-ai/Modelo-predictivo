
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import joblib

app = FastAPI(title="API de Predicción Turística")

# Permitir conexión con la página web.
# En producción cambia "*" por el dominio de tu página.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cargar modelos entrenados
modelo_riesgo = joblib.load("modelo_riesgo.pkl")
modelo_estrategia = joblib.load("modelo_estrategia.pkl")
modelo_visitantes = joblib.load("modelo_visitantes.pkl")

# Cargar columnas correspondientes
columnas_modelo = joblib.load("columnas_modelo.pkl")
columnas_gradient = joblib.load("columnas_gradient.pkl")


# Datos que recibirá la API
class DatosTuristicos(BaseModel):
    mes: int = Field(ge=1, le=12)
    fin_semana: int = Field(ge=0, le=1)
    evento: int = Field(ge=0, le=1)
    ocupacion: float = Field(ge=0, le=100)
    interes: float = Field(ge=0, le=100)
    capacidad: int = Field(gt=0)


@app.get("/")
def inicio():
    return {
        "mensaje": "API turística funcionando correctamente"
    }


@app.post("/predecir")
def predecir(datos: DatosTuristicos):

    # Convertir datos recibidos en una tabla
    entrada = pd.DataFrame([datos.model_dump()])

    # Predicción de riesgo
    riesgo = modelo_riesgo.predict(
        entrada[columnas_modelo]
    )[0]

    # Predicción de estrategia
    estrategia = modelo_estrategia.predict(
        entrada[columnas_modelo]
    )[0]

    # Predicción de visitantes con Gradient Boosting
    visitantes = modelo_visitantes.predict(
        entrada[columnas_gradient]
    )[0]

    visitantes = max(0, round(float(visitantes)))

    return {
        "riesgo": "ALTO" if riesgo == 1 else "BAJO",
        "estrategia": str(estrategia),
        "visitantes_estimados": visitantes,
        "capacidad": datos.capacidad,
        "dentro_de_capacidad": visitantes <= datos.capacidad
    }
