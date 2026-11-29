# -*- coding: utf-8 -*-
"""Proyecto turístico V2: demanda del siguiente día. Datos SINTÉTICOS.
Python 3.10+, scikit-learn >=1.6, numpy, pandas, matplotlib.
Terminal: python entrenar_modelos_v2.py --mostrar
Colab: %run entrenar_modelos_v2.py --mostrar
--max-registros 0 usa todo el CSV. No modifica los PKL de producción.
"""
import argparse
import sys
import os
import joblib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import __version__ as sklearn_version
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay,
                             log_loss, mean_absolute_error, mean_squared_error, r2_score)
from threadpoolctl import threadpool_limits

SEMILLA = 42
COLUMNAS = ['mes','fin_semana','evento','ocupacion','interes','capacidad']
RIESGOS = ['bajo','medio','alto']
ESTRATEGIAS = ['campana_de_promocion','convertir_interes_en_visitas','monitoreo_y_promocion_selectiva',
               'control_aforo_y_refuerzo_operativo','reservaciones_y_limite_de_aforo','promover_destinos_alternativos']
NOMBRES = dict(zip(ESTRATEGIAS,['Campaña de promoción','Convertir interés en visitas','Monitoreo y promoción selectiva',
    'Control de aforo y refuerzo operativo','Reservaciones y límite de aforo','Promover destinos alternativos']))
BANDAS = [100,1000,10000,50000]
ETIQUETAS_BANDAS = ['10–99','100–999','1000–9999','10000–49999','50000–100000']
CORTES = [25,45,60,85,100,130,180]
AVISO = 'Datos sintéticos: resultados no validados con observaciones turísticas reales.'

# 0. Carga y particiones comunes, sin fuga de información.
def riesgo_regla(p):
    return np.select([p>=85,p>=60],['alto','medio'],default='bajo')

def estrategia_regla(p,e,i):
    return np.select([p>=130,(p>=85)&(e==1),p>=85,p>=60,i>=55],
                     [ESTRATEGIAS[5],ESTRATEGIAS[3],ESTRATEGIAS[4],ESTRATEGIAS[2],ESTRATEGIAS[1]],default=ESTRATEGIAS[0])

def cargar_datos(ruta,max_registros):
    df=pd.read_csv(ruta,usecols=COLUMNAS+['visitantes','visitantes_futuros','ocupacion_futura','riesgo','estrategia','tipo_caso'])
    if df.isna().any().any(): raise ValueError('Hay valores nulos en el CSV.')
    for c in COLUMNAS+['visitantes','visitantes_futuros','ocupacion_futura']:
        df[c]=pd.to_numeric(df[c],errors='raise')
        if not np.isfinite(df[c]).all(): raise ValueError(f'Valores no finitos en {c}')
    for c,lo,hi in [('mes',1,12),('fin_semana',0,1),('evento',0,1),('capacidad',10,100000)]:
        if not (df[c].between(lo,hi)&(df[c]%1==0)).all(): raise ValueError(f'Rango o tipo inválido: {c}')
    for c,lo,hi in [('ocupacion',0,100),('interes',0,100),('ocupacion_futura',0,300)]:
        if not df[c].between(lo,hi).all(): raise ValueError(f'Rango inválido: {c}')
    if not ((df.visitantes>=0)&(df.visitantes%1==0)&(df.visitantes==df.visitantes_futuros)).all(): raise ValueError('Visitantes futuros inválidos.')
    if not np.allclose(df.ocupacion_futura,100*df.visitantes/df.capacidad,atol=.0051,rtol=0): raise ValueError('Presión y demanda incompatibles.')
    if set(df.riesgo)!=set(RIESGOS) or set(df.estrategia)!=set(ESTRATEGIAS): raise ValueError('Clases V2 incompletas.')
    if not (df.riesgo==riesgo_regla(df.ocupacion_futura)).all() or not (df.estrategia==estrategia_regla(df.ocupacion_futura,df.evento,df.interes)).all(): raise ValueError('Etiquetas incompatibles con reglas V2.')
    if df.duplicated(COLUMNAS).any(): raise ValueError('Entradas duplicadas: corregir antes de dividir.')
    total=len(df)
    if max_registros and max_registros<total:
        df,_=train_test_split(df,train_size=max_registros,stratify=df.estrategia,random_state=SEMILLA)
    df=df.reset_index(drop=True)
    # Estrategia preserva también la distribución de riesgo: 60/15/15/10.
    ent,resto=train_test_split(np.arange(len(df)),test_size=.40,stratify=df.estrategia,random_state=SEMILLA)
    val,resto=train_test_split(resto,train_size=.375,stratify=df.estrategia.iloc[resto],random_state=SEMILLA)
    cal,test=train_test_split(resto,train_size=.60,stratify=df.estrategia.iloc[resto],random_state=SEMILLA)
    partes={k:df.iloc[i].reset_index(drop=True) for k,i in [('entrenamiento',ent),('validacion',val),('calibracion',cal),('prueba',test)]}
    print(f'CSV validado: {total:,} filas; utilizadas: {len(df):,}.',flush=True)
    print({k:len(v) for k,v in partes.items()},flush=True)
    return partes,total

def X(d): return d[COLUMNAS]

# 1. Regresión logística multiclase: capacidad logarítmica, mes categórico e interacciones.
def crear_logistica(peso):
    num=['fin_semana','evento','ocupacion','interes']
    trans=ColumnTransformer([('num','passthrough',num),('log',FunctionTransformer(np.log1p),['capacidad'])])
    pre=ColumnTransformer([('interacciones',make_pipeline(trans,StandardScaler(),PolynomialFeatures(2,include_bias=False)),num+['capacidad']),
                           ('mes',OneHotEncoder(categories=[list(range(1,13))],sparse_output=False),['mes'])])
    return make_pipeline(pre,StandardScaler(),LogisticRegression(C=1,class_weight=peso,max_iter=1000,random_state=SEMILLA))

def elegir_clasificador(candidatos,partes,objetivo,nombre,registro):
    ent,val,cal=[partes[k] for k in ('entrenamiento','validacion','calibracion')]
    mejor_f1=-1
    for etiqueta,m in candidatos:
        m.fit(X(ent),ent[objetivo]); p=m.predict(X(val))
        f1=f1_score(val[objetivo],p,average='macro',zero_division=0)
        registro.append([nombre,etiqueta,'F1 macro validación',f1])
        if f1>mejor_f1: mejor,mejor_f1,elegida=m,f1,etiqueta
    # Modelo congelado: calibración en un conjunto independiente.
    calibrado=CalibratedClassifierCV(FrozenEstimator(mejor),method='sigmoid')
    calibrado.fit(X(cal),cal[objetivo])
    print(f'{nombre}: {elegida}; F1 macro validación={mejor_f1:.4f}',flush=True)
    return calibrado,mejor,elegida

# 2. Árbol de decisión: profundidad y pesos elegidos en validación.
def candidatos_arbol():
    for d in (6,10,14):
        for p in (None,'balanced'):
            yield f'profundidad={d}, peso={p}',DecisionTreeClassifier(max_depth=d,min_samples_leaf=100,class_weight=p,random_state=SEMILLA)

# 3. Árbol de regresión y 4. Gradient Boosting por histogramas.
# Predicen presión futura, para no favorecer a destinos de gran capacidad.
def presion(m,x): return np.clip(m.predict(x),0,300)
def visitantes(p,c): return np.rint(np.clip(p,0,300)*np.asarray(c)/100).astype(np.int64)

def elegir_regresor(candidatos,partes,nombre,registro):
    ent,val=partes['entrenamiento'],partes['validacion']; mejor_error=np.inf
    for etiqueta,m in candidatos:
        m.fit(X(ent),ent.ocupacion_futura)
        error=mean_squared_error(val.ocupacion_futura,presion(m,X(val)))**.5
        registro.append([nombre,etiqueta,'RMSE presión validación',error])
        if error<mejor_error: mejor,mejor_error,elegida=m,error,etiqueta
    print(f'{nombre}: {elegida}; RMSE validación={mejor_error:.3f} pp',flush=True)
    return mejor,elegida

def entrenar(partes):
    reg=[]
    log,log_base,c1=elegir_clasificador(((str(p),crear_logistica(p)) for p in (None,'balanced')),partes,'riesgo','Regresión logística',reg)
    arb,arb_base,c2=elegir_clasificador(candidatos_arbol(),partes,'estrategia','Árbol de decisión',reg)
    ar,c3=elegir_regresor(((f'profundidad={d}',DecisionTreeRegressor(max_depth=d,min_samples_leaf=100,random_state=SEMILLA)) for d in (6,10,14)),partes,'Árbol de regresión',reg)
    gb,c4=elegir_regresor(((f'hojas={h}',HistGradientBoostingRegressor(max_iter=250,learning_rate=.08,max_leaf_nodes=h,min_samples_leaf=100,l2_regularization=1,early_stopping=True,validation_fraction=.10,n_iter_no_change=15,random_state=SEMILLA)) for h in (15,31,63)),partes,'Gradient Boosting',reg)
    return {'riesgo':log,'riesgo_base':log_base,'estrategia':arb,'estrategia_base':arb_base,'arbol_regresion':ar,'gradient':gb,
            'configuraciones':dict(zip(['riesgo','estrategia','arbol_regresion','gradient'],[c1,c2,c3,c4]))},pd.DataFrame(reg,columns=['modelo','configuracion','metrica','valor'])

# 5. Monte Carlo: remuestreo de residuos en calibración, condicionado por
# presión estimada, capacidad y evento. Alternativas de un día, no una serie temporal.
def claves(p,c,e): return np.column_stack([np.digitize(p,CORTES),np.digitize(c,BANDAS),np.asarray(e,dtype=int)])

def preparar_residuos(m,cal,minimo=100):
    p=presion(m,X(cal)); k=claves(p,cal.capacidad,cal.evento); errores=cal.ocupacion_futura.to_numpy()-p; grupos={}
    for cols in [(0,1,2),(0,2),(0,)]:
        a=k[:,cols]
        for fila in np.unique(a,axis=0):
            r=errores[np.all(a==fila,axis=1)]
            if len(r)>=minimo: grupos[(cols,tuple(fila))]=np.sort(r)
    return {'grupos':grupos,'global':np.sort(errores)}

def residuos_caso(banco,clave):
    for cols in [(0,1,2),(0,2),(0,)]:
        r=banco['grupos'].get((cols,tuple(clave[i] for i in cols)))
        if r is not None: return r,{3:'presión, capacidad y evento',2:'presión y evento',1:'presión'}[len(cols)]
    return banco['global'],'global'

def monte_carlo(p,c,e,banco,n=20000):
    r,grupo=residuos_caso(banco,claves([p],[c],[e])[0])
    muestras=visitantes(p+np.random.default_rng(SEMILLA).choice(r,n,replace=True),c)
    niveles=riesgo_regla(np.round(100*muestras/c,2)); q=np.percentile(muestras,[2.5,5,50,95,97.5])
    resumen={'p2_5':int(np.floor(q[0])),'p5':int(round(q[1])),'p50':int(round(q[2])),'p95':int(round(q[3])),'p97_5':int(np.ceil(q[4])),
       'prob_superar_capacidad':float(np.mean(muestras>c)), 'prob_riesgo':{a:float(np.mean(niveles==a)) for a in RIESGOS},
       'n_simulaciones':n,'n_residuos':len(r),'grupo_residuos':grupo}
    return resumen,muestras

def evaluar_mc(m,banco,d):
    p=presion(m,X(d)); c=d.capacidad.to_numpy(); y=d.visitantes.to_numpy(); k=claves(p,c,d.evento)
    lo=np.empty(len(d)); hi=lo.copy(); prob=lo.copy()
    for clave in np.unique(k,axis=0):
        mask=np.all(k==clave,axis=1); r,_=residuos_caso(banco,clave); q=np.quantile(r,[.025,.975])
        lo[mask]=np.floor(np.clip(p[mask]+q[0],0,300)*c[mask]/100); hi[mask]=np.ceil(np.clip(p[mask]+q[1],0,300)*c[mask]/100)
        # Probabilidad empírica: umbral de redondeo de visitantes.
        u=100*(c[mask]+.5)/c[mask]-p[mask]; a=np.searchsorted(r,u,'left'); b=np.searchsorted(r,u,'right')
        prob[mask]=(len(r)-b+(b-a)*(c[mask]%2==1))/len(r)
    return {'cobertura_intervalo_95':float(np.mean((y>=lo)&(y<=hi))), 'brier_sobrecapacidad':float(np.mean((prob-(y>c))**2)),
            'frecuencia_observada_sobrecapacidad':float(np.mean(y>c)),'prob_media_sobrecapacidad':float(prob.mean())},prob

# 6. Evaluación en prueba, predicción interactiva y gráficas.
def evaluar(modelos,banco,partes,carpeta):
    d=partes['prueba']; x=X(d); resultados={}; pred={}; bandas=[]
    for n,clases in [('riesgo',RIESGOS),('estrategia',ESTRATEGIAS)]:
        m=modelos[n]; p=m.predict(x); pred[n]=p; informe=classification_report(d[n],p,labels=clases,output_dict=True,zero_division=0)
        pd.DataFrame(informe).T.to_csv(carpeta/f'reporte_{n}.csv')
        resultados[n]={'accuracy':accuracy_score(d[n],p),'f1_macro':f1_score(d[n],p,average='macro'),
           'log_loss':log_loss(d[n],m.predict_proba(x),labels=m.classes_), 'accuracy_base_mayoritaria':float(d[n].value_counts(normalize=True).max()),
           'recall_por_clase':{c:informe[c]['recall'] for c in clases},'f1_macro_sin_calibrar':f1_score(d[n],modelos[n+'_base'].predict(x),average='macro')}
    for n in ['arbol_regresion','gradient']:
        p=presion(modelos[n],x); v=visitantes(p,d.capacidad); pred[n]=p
        resultados[n]={'mae_presion_pp':mean_absolute_error(d.ocupacion_futura,p),'rmse_presion_pp':mean_squared_error(d.ocupacion_futura,p)**.5,
            'r2_presion':r2_score(d.ocupacion_futura,p),'mae_visitantes':mean_absolute_error(d.visitantes,v),'r2_visitantes':r2_score(d.visitantes,v)}
        for j,b in enumerate(ETIQUETAS_BANDAS):
            mask=np.digitize(d.capacidad,BANDAS)==j
            if mask.any(): bandas.append([n,b,int(mask.sum()),mean_absolute_error(d.visitantes[mask],v[mask]),mean_absolute_error(d.ocupacion_futura[mask],p[mask])])
    pd.DataFrame(bandas,columns=['modelo','capacidad','n','mae_visitantes','mae_presion_pp']).to_csv(carpeta/'errores_por_capacidad.csv',index=False)
    resultados['referencia_persistencia']={'mae_presion_pp':mean_absolute_error(d.ocupacion_futura,d.ocupacion),'mae_visitantes':mean_absolute_error(d.visitantes,visitantes(d.ocupacion,d.capacidad))}
    resultados['monte_carlo'],pred['prob_sobrecapacidad']=evaluar_mc(modelos['gradient'],banco,d)
    return resultados,pred

def validar_caso(valores):
    a=np.asarray(valores,dtype=float)
    if a.shape!=(6,) or not np.isfinite(a).all(): raise ValueError('Se requieren seis números finitos.')
    for j,lo,hi in [(0,1,12),(1,0,1),(2,0,1),(5,10,100000)]:
        if not (lo<=a[j]<=hi and a[j]%1==0): raise ValueError(f'{COLUMNAS[j]}: entero entre {lo} y {hi}.')
    if not (0<=a[3]<=100 and 0<=a[4]<=100): raise ValueError('Ocupación e interés entre 0 y 100.')
    return pd.DataFrame([dict(zip(COLUMNAS,[int(a[0]),int(a[1]),int(a[2]),float(a[3]),float(a[4]),int(a[5])]))])

def pedir_caso():
    while True:
        try: return validar_caso([float(input(p)) for p in ['Mes de mañana (1–12): ','¿Mañana es fin de semana? (0/1): ','¿Mañana hay evento? (0/1): ','Ocupación actual (0–100): ','Interés actual (0–100): ','Capacidad diaria (10–100000): ']])
        except ValueError as e: print(f'Entrada inválida: {e}. Intenta de nuevo.')
        except (EOFError,KeyboardInterrupt): return None

def predecir_caso(modelos,banco,caso,n=20000):
    c=int(caso.capacidad.iloc[0]); e=int(caso.evento.iloc[0]); i=float(caso.interes.iloc[0])
    pa=float(presion(modelos['arbol_regresion'],caso)[0]); pg=float(presion(modelos['gradient'],caso)[0])
    va=int(visitantes(pa,c)); vg=int(visitantes(pg,c)); pf=round(100*vg/c,2)
    mc,muestras=monte_carlo(pg,c,e,banco,n)
    pr={str(a):float(b) for a,b in zip(modelos['riesgo'].classes_,modelos['riesgo'].predict_proba(caso)[0])}
    pe={str(a):float(b) for a,b in zip(modelos['estrategia'].classes_,modelos['estrategia'].predict_proba(caso)[0])}
    estrategia=estrategia_regla(pf,e,i).item()
    return {'horizonte':'siguiente día','origen':'sintetico','entradas':caso.to_dict('records')[0],
        'riesgo':riesgo_regla(pf).item(),'riesgo_modelo':max(pr,key=pr.get),'probabilidades_riesgo':pr,
        'estrategia':estrategia,'estrategia_texto':NOMBRES[estrategia],'estrategia_modelo':max(pe,key=pe.get),'probabilidades_estrategia':pe,
        'visitantes_actuales':int(visitantes(float(caso.ocupacion.iloc[0]),c)),'visitantes_arbol':va,'visitantes_estimados':vg,
        'porcentaje_capacidad':pf,'capacidad':c,'dentro_de_capacidad':vg<=c,'monte_carlo':mc,
        'criterio_final':'Reglas V2 sobre estimación central de Gradient Boosting; clasificadores separados.', 'aviso':AVISO},muestras

def guardar_json(obj,ruta): ruta.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def guardar_fig(fig,carpeta,nombre,mostrar):
    fig.text(.01,.01,'Datos sintéticos · horizonte de un día',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,1]); fig.savefig(carpeta/f'{nombre}.png',dpi=130,bbox_inches='tight')
    if mostrar: plt.show()
    plt.close(fig)

def graficas_evaluacion(modelos,partes,pred,carpeta,mostrar):
    d=partes['prueba']
    for n,clases in [('riesgo',RIESGOS),('estrategia',ESTRATEGIAS)]:
        fig,ax=plt.subplots(figsize=(8,6)); ConfusionMatrixDisplay.from_predictions(d[n],pred[n],labels=clases,
            display_labels=clases if n=='riesgo' else ['Promoción','Convertir','Monitoreo','Control','Reservas','Alternativos'],normalize='true',values_format='.2f',ax=ax,xticks_rotation=35,colorbar=False)
        ax.set_title('Matriz de confusión por clase: '+n); guardar_fig(fig,carpeta,'evaluacion_confusion_'+n,mostrar)
    fig,ax=plt.subplots(figsize=(16,8)); plot_tree(modelos['estrategia_base'],feature_names=COLUMNAS,class_names=list(modelos['estrategia_base'].classes_),max_depth=2,filled=True,rounded=True,fontsize=7,ax=ax)
    ax.set_title('Árbol de decisión: primeros tres niveles'); guardar_fig(fig,carpeta,'evaluacion_arbol',mostrar)
    fig,ax=plt.subplots(figsize=(8,5)); idx=np.random.default_rng(SEMILLA).choice(len(d),min(6000,len(d)),replace=False)
    ax.scatter(d.ocupacion_futura.iloc[idx],pred['gradient'][idx],s=7,alpha=.18); ax.plot([0,300],[0,300],'--',label='Ideal')
    ax.set(xlabel='Presión sintética observada (%)',ylabel='Presión estimada (%)',title='Gradient Boosting: observado vs estimado'); ax.legend(); guardar_fig(fig,carpeta,'evaluacion_regresion',mostrar)
    fig,ax=plt.subplots(figsize=(8,5)); ax.hist(d.ocupacion_futura-pred['gradient'],bins=70); ax.axvline(0,ls='--'); ax.set(xlabel='Error de presión (pp)',ylabel='Frecuencia',title='Residuos independientes de prueba'); guardar_fig(fig,carpeta,'evaluacion_residuos',mostrar)
    fig,ax=plt.subplots(figsize=(7,5)); p=pred['prob_sobrecapacidad']; obs=(d.visitantes>d.capacidad).to_numpy(); b=np.minimum((p*10).astype(int),9)
    medias=[]; frecuencias=[]
    for j in np.unique(b): medias.append(p[b==j].mean()); frecuencias.append(obs[b==j].mean())
    ax.plot([0,1],[0,1],'--',label='Ideal'); ax.plot(medias,frecuencias,'o-',label='Monte Carlo'); ax.set(xlabel='Probabilidad estimada',ylabel='Frecuencia sintética',title='Calibración de sobrecapacidad',xlim=(0,1),ylim=(0,1)); ax.legend(); guardar_fig(fig,carpeta,'evaluacion_calibracion_mc',mostrar)

def graficas_caso(r,m,carpeta,mostrar):
    c=r['capacidad']; mc=r['monte_carlo']
    fig,ax=plt.subplots(figsize=(7,4)); ax.bar(RIESGOS,[100*r['probabilidades_riesgo'][a] for a in RIESGOS]); ax.set(ylabel='Probabilidad (%)',ylim=(0,100),title='Regresión logística: riesgo'); guardar_fig(fig,carpeta,'caso_01_riesgo',mostrar)
    fig,ax=plt.subplots(figsize=(9,5)); ax.barh([NOMBRES[a] for a in ESTRATEGIAS],[100*r['probabilidades_estrategia'][a] for a in ESTRATEGIAS]); ax.set(xlabel='Probabilidad (%)',xlim=(0,100),title='Árbol de decisión: estrategias'); guardar_fig(fig,carpeta,'caso_02_estrategias',mostrar)
    fig,ax=plt.subplots(figsize=(8,5)); ax.bar(['Actual','Árbol de regresión','Gradient Boosting'],[r['visitantes_actuales'],r['visitantes_arbol'],r['visitantes_estimados']]); ax.axhline(c,ls='--',label='Capacidad'); ax.set(ylabel='Visitantes / demanda',title='Afluencia actual y demanda de mañana'); ax.legend(); guardar_fig(fig,carpeta,'caso_03_comparacion',mostrar)
    fig,ax=plt.subplots(figsize=(8,5)); ax.hist(m,bins=45); ax.axvline(c,ls='--',label='Capacidad'); ax.axvline(mc['p50'],ls=':',label='Mediana'); ax.set(xlabel='Demanda futura',ylabel='Frecuencia',title='Monte Carlo: distribución de visitantes'); ax.legend(); guardar_fig(fig,carpeta,'caso_04_distribucion',mostrar)
    fig,ax=plt.subplots(figsize=(8,4)); ax.hlines(0,mc['p2_5'],mc['p97_5'],lw=4,label='Intervalo central 95%'); ax.hlines(0,mc['p5'],mc['p95'],lw=9,label='Intervalo central 90%'); ax.scatter(mc['p50'],0,marker='D',zorder=3,label='Mediana'); ax.axvline(c,ls='--',label='Capacidad'); ax.set(xlabel='Visitantes',yticks=[],title='Intervalos de demanda simulada'); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.20),ncol=2); guardar_fig(fig,carpeta,'caso_05_intervalos',mostrar)
    fig,ax=plt.subplots(figsize=(8,5)); orden=np.sort(m); niveles=np.arange(0,301,5); prob=100*(len(orden)-np.searchsorted(orden,niveles*c/100,'right'))/len(orden)
    ax.plot(niveles,prob); ax.scatter([100],[100*mc['prob_superar_capacidad']],label=f"Sobre aforo: {100*mc['prob_superar_capacidad']:.1f}%"); ax.axvline(100,ls='--'); ax.set(xlabel='Umbral (% de capacidad)',ylabel='Probabilidad de superar umbral (%)',ylim=(0,100),title='Monte Carlo: curva de excedencia (no temporal)'); ax.legend(); guardar_fig(fig,carpeta,'caso_06_excedencia',mostrar)
    fig,ax=plt.subplots(figsize=(7,4)); ax.bar(RIESGOS,[100*mc['prob_riesgo'][a] for a in RIESGOS]); ax.set(ylabel='Probabilidad simulada (%)',ylim=(0,100),title='Monte Carlo: niveles de riesgo'); guardar_fig(fig,carpeta,'caso_07_riesgo_mc',mostrar)

# 7. Exportación opcional en un paquete independiente de producción.
def exportar_modelos(modelos,banco,informe,ruta):
    ruta=Path(ruta); ruta.parent.mkdir(parents=True,exist_ok=True)
    paquete={'version_esquema':2,'columnas':COLUMNAS,'objetivo':'presion_futura_pct',
        'versiones':{'python':f'{sys.version_info.major}.{sys.version_info.minor}',
                     'sklearn':sklearn_version,'numpy':np.__version__,'pandas':pd.__version__,'joblib':joblib.__version__},
        'modelos':{k:modelos[k] for k in ('riesgo','estrategia','arbol_regresion','gradient')},
        'banco_residuos':banco,'informe':informe}
    temporal=ruta.with_name(ruta.name+'.tmp')
    joblib.dump(paquete,temporal,compress=3)
    os.replace(temporal,ruta)
    print(f'Paquete V2 exportado: {ruta.resolve()}',flush=True)

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',default='datos_sinteticos_tlaxcala_v2.csv'); ap.add_argument('--salida',default='resultados_v2')
    ap.add_argument('--max-registros',type=int,default=300000,help='0 usa todo el CSV'); ap.add_argument('--simulaciones',type=int,default=20000); ap.add_argument('--hilos',type=int,default=4)
    ap.add_argument('--caso',nargs=6,type=float); ap.add_argument('--sin-caso',action='store_true'); ap.add_argument('--mostrar',action='store_true'); ap.add_argument('--sin-graficas',action='store_true')
    ap.add_argument('--exportar',metavar='RUTA_PKL',help='Guarda los cuatro modelos y residuos en un único paquete V2')
    a=ap.parse_args(argv)
    if a.max_registros and a.max_registros<10000: ap.error('--max-registros: 0 o al menos 10000')
    if a.simulaciones<1000 or a.hilos<1: ap.error('Al menos 1000 simulaciones y 1 hilo')
    if a.caso and a.sin_caso: ap.error('--caso y --sin-caso incompatibles')
    caso=validar_caso(a.caso) if a.caso else None; carpeta=Path(a.salida); carpeta.mkdir(parents=True,exist_ok=True)
    if not a.mostrar: plt.switch_backend('Agg')
    print(AVISO,flush=True)
    with threadpool_limits(limits=a.hilos):
        partes,total=cargar_datos(a.dataset,a.max_registros); modelos,registro=entrenar(partes); registro.to_csv(carpeta/'seleccion_modelos.csv',index=False)
        banco=preparar_residuos(modelos['gradient'],partes['calibracion']); metricas,pred=evaluar(modelos,banco,partes,carpeta)
        informe={'dataset_filas':total,'particiones':{k:len(v) for k,v in partes.items()},'sklearn':sklearn_version,'configuraciones':modelos['configuraciones'],'metricas':metricas,'aviso':AVISO}
        guardar_json(informe,carpeta/'metricas.json'); print(json.dumps(informe,ensure_ascii=False,indent=2),flush=True)
        if a.exportar: exportar_modelos(modelos,banco,informe,a.exportar)
        if not a.sin_graficas: graficas_evaluacion(modelos,partes,pred,carpeta,a.mostrar)
        if caso is None and not a.sin_caso: caso=pedir_caso()
        if caso is not None:
            r,m=predecir_caso(modelos,banco,caso,a.simulaciones); guardar_json(r,carpeta/'prediccion_caso.json'); print(json.dumps(r,ensure_ascii=False,indent=2),flush=True)
            if not a.sin_graficas: graficas_caso(r,m,carpeta,a.mostrar)
    print(f'Resultados guardados en {carpeta.resolve()}. No se modificaron los PKL anteriores ni la API desplegada.',flush=True)
    return modelos,banco,metricas

if __name__=='__main__':
    MODELOS,BANCO_RESIDUOS,METRICAS=main()
