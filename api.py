# -*- coding: utf-8 -*-
"""API V2: inferencia de demanda turística; no entrena modelos al iniciar."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')
import sys
from pathlib import Path
from contextlib import asynccontextmanager
import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from entrenar_modelos_v2 import COLUMNAS, NOMBRES, RIESGOS, ESTRATEGIAS, AVISO, validar_caso, predecir_caso

BASE = Path(__file__).resolve().parent
RUTA_MODELOS = Path(os.getenv('RUTA_MODELOS', str(BASE / 'modelos_v2.pkl')))
GRAFICAS_EVALUACION = ['evaluacion_confusion_riesgo','evaluacion_confusion_estrategia','evaluacion_arbol',
                       'evaluacion_regresion','evaluacion_residuos','evaluacion_calibracion_mc']

class Entrada(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    mes: int = Field(ge=1, le=12, strict=True, description='Mes del día pronosticado')
    fin_semana: int = Field(ge=0, le=1, strict=True, description='Si mañana cae en fin de semana')
    evento: int = Field(ge=0, le=1, strict=True, description='Si mañana hay evento')
    ocupacion: float = Field(ge=0, le=100, strict=True, description='Ocupación actual (%)')
    interes: float = Field(ge=0, le=100, strict=True, description='Interés actual (0–100)')
    capacidad: int = Field(ge=10, le=100000, strict=True, description='Capacidad diaria')

@asynccontextmanager
async def lifespan(app):
    # Solo cargar archivos PKL propios/de confianza: joblib no es seguro para datos no confiables.
    paquete = joblib.load(RUTA_MODELOS)
    if paquete['version_esquema'] != 2 or paquete['columnas'] != COLUMNAS or paquete['objetivo'] != 'presion_futura_pct':
        raise RuntimeError('El paquete no corresponde a la API V2.')
    versiones = {'python':f'{sys.version_info.major}.{sys.version_info.minor}', 'sklearn':sklearn.__version__,
                 'numpy':np.__version__, 'pandas':pd.__version__, 'joblib':joblib.__version__}
    if paquete['versiones'] != versiones:
        raise RuntimeError(f'Versiones incompatibles. Entrenamiento: {paquete["versiones"]}; API: {versiones}')
    if set(paquete['modelos']) != {'riesgo','estrategia','arbol_regresion','gradient'}:
        raise RuntimeError('Faltan modelos en el paquete.')
    # Prueba de arranque: verifica columnas y que el paquete realmente predice.
    predecir_caso(paquete['modelos'],paquete['banco_residuos'],validar_caso([8,1,0,25,42,60]),1000)
    app.state.paquete = paquete
    yield

app = FastAPI(title='Predicción turística V2', version='2.0.0', lifespan=lifespan,
              description='Demanda del siguiente día. Prototipo entrenado con datos sintéticos.')
orig = os.getenv('CORS_ORIGINS','*')
app.add_middleware(CORSMiddleware, allow_origins=[x.strip() for x in orig.split(',') if x.strip()],
                   allow_credentials=False, allow_methods=['GET','POST','OPTIONS'], allow_headers=['*'])

@app.get('/')
def inicio():
    return {'mensaje':'API turística V2 activa','version':'2.0.0','docs':'/docs','aviso':AVISO}

@app.get('/salud')
def salud(request: Request):
    return {'estado':'ok','version':'2.0.0','modelos_cargados':list(request.app.state.paquete['modelos'])}

@app.get('/metricas')
def metricas(request: Request):
    return request.app.state.paquete['informe']

@app.get('/evaluacion')
def evaluacion():
    return {'graficas':[{'id':n,'url':f'/evaluacion/{n}.png'} for n in GRAFICAS_EVALUACION if (BASE/'evaluacion'/f'{n}.png').is_file()], 'aviso':AVISO}

@app.get('/evaluacion/{nombre}.png',response_class=FileResponse)
def imagen_evaluacion(nombre: str):
    ruta=BASE/'evaluacion'/f'{nombre}.png'
    if nombre not in GRAFICAS_EVALUACION or not ruta.is_file():
        raise HTTPException(404,'Gráfica no disponible.')
    return FileResponse(ruta,media_type='image/png')

def datos_graficas(r,m):
    c=r['capacidad']; mc=r['monte_carlo']; orden=np.sort(m)
    # En destinos pequeños, usar intervalos de ancho >= 1; no inventar datos.
    ancho=max(1,int(np.ceil((int(orden[-1])-int(orden[0])+1)/40)))
    bordes=np.arange(int(orden[0]),int(orden[-1])+ancho+1,ancho,dtype=np.int64)
    if len(bordes)<2: bordes=np.array([int(orden[0]),int(orden[0])+1])
    frecuencias, bordes=np.histogram(m,bins=bordes)
    niveles=np.arange(0,301,5)
    excedencia=(len(orden)-np.searchsorted(orden,niveles*c/100,side='right'))/len(orden)
    return {
        'riesgo':[{'nivel':a,'probabilidad':r['probabilidades_riesgo'][a]} for a in RIESGOS],
        'estrategias':[{'codigo':a,'nombre':NOMBRES[a],'probabilidad':r['probabilidades_estrategia'][a]} for a in ESTRATEGIAS],
        'comparacion_visitantes':[{'modelo':'Actual','visitantes':r['visitantes_actuales']},
            {'modelo':'Árbol de regresión','visitantes':r['visitantes_arbol']},
            {'modelo':'Gradient Boosting','visitantes':r['visitantes_estimados']}],
        'histograma':[{'desde':int(a),'hasta_exclusivo':int(b),'frecuencia':int(f)} for a,b,f in zip(bordes[:-1],bordes[1:],frecuencias)],
        'intervalos':{k:mc[k] for k in ['p2_5','p5','p50','p95','p97_5']},
        'excedencia':[{'umbral_capacidad_pct':int(t),'probabilidad':float(p)} for t,p in zip(niveles,excedencia)],
        'riesgo_monte_carlo':[{'nivel':a,'probabilidad':mc['prob_riesgo'][a]} for a in RIESGOS],
    }

@app.post('/predecir')
def predecir(entrada: Entrada, request: Request):
    paquete=request.app.state.paquete
    caso=validar_caso([getattr(entrada,k) for k in COLUMNAS])
    r,m=predecir_caso(paquete['modelos'],paquete['banco_residuos'],caso)
    r['graficas']=datos_graficas(r,m)
    # Alias legibles para el formulario anterior; códigos estables en campos explícitos.
    r['riesgo_codigo']=r['riesgo']; r['riesgo']=r['riesgo'].upper()
    r['riesgo_modelo_codigo']=r['riesgo_modelo']; r['riesgo_modelo']=r['riesgo_modelo'].upper()
    r['estrategia_codigo']=r['estrategia']; r['estrategia']=r['estrategia_texto']
    r['estrategia_modelo_codigo']=r['estrategia_modelo']; r['estrategia_modelo']=NOMBRES[r['estrategia_modelo']]
    r['version']='2.0.0'
    return r
