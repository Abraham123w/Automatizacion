import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import pandas as pd
from typing import Dict, List, Tuple, Optional
import warnings

# --- CONFIGURACIÓN GLOBAL ---
plt.style.use('seaborn-v0_8-whitegrid')
CONFIG = {
    'K_plant': 1,
    'tau': 1,
    'theta': 0.01,
    'amplitud_escalon': 2.0,
    'tiempo_sim': 120,
    'orden_pade': 3,
    'tolerancia_est': 0.02,
}

# --- FUNCIONES DE CÁLCULO (sin cambios) ---
def aproximacion_pade(retardo: float, orden: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Aproximación de Padé para retardo puro."""
    if orden == 3:
        num = [-retardo**3, 12*retardo**2, -60*retardo, 120]
        den = [retardo**3, 12*retardo**2, 60*retardo, 120]
    else:
        num, den = signal.pade(retardo, orden)
    return np.array(num), np.array(den)

def crear_planta(params: Dict) -> signal.TransferFunction:
    """Crea la función de transferencia de la planta FOPDT con retardo."""
    num_plant = np.array([params['K_plant']])
    den_plant = np.array([params['tau'], 1])
    num_pade, den_pade = aproximacion_pade(params['theta'], params['orden_pade'])
    num_total = np.convolve(num_plant, num_pade)
    den_total = np.convolve(den_plant, den_pade)
    return signal.TransferFunction(num_total, den_total)

def crear_controlador(Kp: float, Ki: float) -> signal.TransferFunction:
    """Crea el controlador PI en forma paralela."""
    return signal.TransferFunction([Kp, Ki], [1, 0])

def calcular_lazo_cerrado(planta: signal.TransferFunction, 
                         controlador: signal.TransferFunction) -> signal.TransferFunction:
    """Calcula la función de transferencia de lazo cerrado."""
    num_open = np.convolve(controlador.num, planta.num)
    den_open = np.convolve(controlador.den, planta.den)
    len_diff = len(den_open) - len(num_open)
    if len_diff > 0:
        num_open = np.pad(num_open, (len_diff, 0), 'constant')
    else:
        den_open = np.pad(den_open, (-len_diff, 0), 'constant')
    return signal.TransferFunction(num_open, den_open + num_open)

def calcular_metricas(t: np.ndarray, y: np.ndarray, setpoint: float, 
                     tolerancia: float = 0.02) -> Dict[str, float]:
    """Calcula métricas de desempeño detalladas."""
    valor_final = y[-1]
    eee = abs(setpoint - valor_final)
    pico = np.max(y)
    sobrelímite = ((pico - setpoint) / setpoint) * 100 if pico > setpoint else 0.0
    banda = tolerancia * setpoint
    indices_fuera = np.where((y > setpoint + banda) | (y < setpoint - banda))[0]
    tiempo_est = t[indices_fuera[-1]] if len(indices_fuera) > 0 else 0.0
    error = setpoint - y
    iae = np.trapz(np.abs(error), t)
    ise = np.trapz(error**2, t)
    
    return {
        'EEE': eee,
        'Sobrelímite (%)': sobrelímite,
        'T_estable (min)': tiempo_est,
        'IAE': iae,
        'ISE': ise,
    }

def simular_sistema_senior(planta: signal.TransferFunction, 
                          Kp: float, Ki: float, 
                          params: Dict) -> Optional[Tuple[np.ndarray, np.ndarray, Dict]]:
    """Simula un escenario y retorna tiempo, salida y métricas."""
    try:
        controlador = crear_controlador(Kp, Ki)
        sistema_cl = calcular_lazo_cerrado(planta, controlador)
        t = np.linspace(0, params['tiempo_sim'], 2000)
        t_out, y_out = signal.step(sistema_cl, T=t)
        y_out = y_out * params['amplitud_escalon']
        metricas = calcular_metricas(t_out, y_out, params['amplitud_escalon'], 
                                   params['tolerancia_est'])
        return t_out, y_out, metricas
    except Exception as e:
        warnings.warn(f"Error simulando Kp={Kp}, Ki={Ki}: {e}")
        return None

# --- VISUALIZACIÓN PROFESIONAL ---
def graficar_resultados(todos_resultados: List[Dict], params: Dict, 
                       escenarios: List[Dict], filename: str = 'simulacion_profesional.png'):
    """Genera gráfico profesional con todos los parámetros visibles."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), 
                                   gridspec_kw={'height_ratios': [3, 1]})
    
    colores_profesionales = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
        '#9467bd', '#8c564b', '#e377c2', '#7f7f7f'
    ]
    
    # Gráfico principal
    for i, caso in enumerate(todos_resultados):
        if caso is None:
            continue
            
        t_out, y_out, metricas = caso
        Kp, Ki = escenarios[i]['Kp'], escenarios[i]['Ki']
        
        sobrelímite_str = f", OS={metricas['Sobrelímite (%)']:.1f}%" if metricas['Sobrelímite (%)'] > 0.1 else ""
        label = (f"C{i+1}: Kp={Kp:.2f}, Ki={Ki:.3f} | "
                f"EEE={metricas['EEE']:.4f}, "
                f"T_est={metricas['T_estable (min)']:.2f} min"
                f"{sobrelímite_str}")
        
        ax1.plot(t_out, y_out, color=colores_profesionales[i], linewidth=2.5, 
                label=label, alpha=1.0, solid_capstyle='round')
        
        if metricas['Sobrelímite (%)'] > 0.1:
            idx_pico = np.argmax(y_out)
            ax1.plot(t_out[idx_pico], y_out[idx_pico], 'r*', 
                    markersize=12, markeredgewidth=2, zorder=10)
    
    ax1.axhline(params['amplitud_escalon'], color='#333333', linewidth=2.5, linestyle='--')
    banda = params['tolerancia_est'] * params['amplitud_escalon']
    ax1.axhspan(params['amplitud_escalon'] - banda, params['amplitud_escalon'] + banda, 
                color='#2ca02c', alpha=0.15)
    
    ax1.set_title(f'Respuesta al Escalón de amplitud 2 - Planta FOPDT\n'
                 f'K={params["K_plant"]}, τ={params["tau"]} min, L={params["theta"]} min, Tol={params["tolerancia_est"]*100:.0f}%\n'
                 f'Controlador PI con {len(escenarios)} escenarios',
                 fontsize=15, fontweight='bold', pad=15)
    
    ax1.set_xlabel('Tiempo (minutos)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Salida del Proceso', fontsize=12, fontweight='bold')
    ax1.set_xlim(0, params['tiempo_sim'])
    ax1.legend(loc='lower right', fontsize=9, ncol=1, frameon=True, 
               fancybox=True, shadow=True, framealpha=0.95)
    ax1.grid(True, alpha=0.3, linewidth=0.8)
    ax1.set_facecolor('white')
    
    # Gráfico de error
    for i, caso in enumerate(todos_resultados):
        if caso is None:
            continue
        t_out, y_out, _ = caso
        error = params['amplitud_escalon'] - y_out
        ax2.plot(t_out, error, color=colores_profesionales[i], linewidth=2, 
                alpha=0.95, solid_capstyle='round')
    
    ax2.axhline(0, color='#333333', linewidth=2, linestyle='--')
    ax2.set_title('Error de Seguimiento', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Tiempo (minutos)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Error', fontsize=12, fontweight='bold')
    ax2.set_xlim(0, params['tiempo_sim'])
    ax2.grid(True, alpha=0.3, linewidth=0.8)
    ax2.set_facecolor('white')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n  Gráfico guardado: {filename}")
    plt.show()

# --- FUNCIÓN PRINCIPAL ---
def ejecutar_simulacion_completa():
    """Ejecuta simulación completa con todos los escenarios."""
    print("="*60)
    print(" INICIANDO SIMULACION DE CONTROL PI")
    print("="*60)
    
    escenarios = [
        {"Kp": 0.10, "Ki": 0.05, "Desc": "Muy Lento"},
        {"Kp": 0.15, "Ki": 0.08, "Desc": "Lento"},
        {"Kp": 0.20, "Ki": 0.12, "Desc": "Lento-Medio"},
        {"Kp": 0.25, "Ki": 0.18, "Desc": "Medio"},
        {"Kp": 0.30, "Ki": 0.25, "Desc": "Medio-Rápido"},
        {"Kp": 0.35, "Ki": 0.35, "Desc": "Rápido"},
        {"Kp": 0.40, "Ki": 0.50, "Desc": "Muy Rápido"},
        {"Kp": 0.50, "Ki": 0.70, "Desc": "Agresivo"}
    ]
    
    planta = crear_planta(CONFIG)
    resultados = []
    for escenario in escenarios:
        caso = simular_sistema_senior(planta, escenario['Kp'], 
                                     escenario['Ki'], CONFIG)
        resultados.append(caso)
    
    # PREPARAR TABLA CON FORMATO WINDOWS-FRIENDLY
    tabla_datos = []
    for i, (caso, esc) in enumerate(zip(resultados, escenarios)):
        if caso is None:
            continue
        _, _, metricas = caso
        tabla_datos.append({
            'Caso': f"C{i+1}",
            'Kp': f"{esc['Kp']:.2f}",
            'Ki': f"{esc['Ki']:.3f}",
            'EEE': f"{metricas['EEE']:.4f}",
            'OS(%)': f"{metricas['Sobrelímite (%)']:.2f}",
            'Test(min)': f"{metricas['T_estable (min)']:.2f}",
            'IAE': f"{metricas['IAE']:.3f}",
            'ISE': f"{metricas['ISE']:.4f}",
            'Descripcion': esc['Desc']
        })
    
    # MOSTRAR TABLA EN CONSOLA
    df = pd.DataFrame(tabla_datos)
    print("\n" + "="*60)
    print(" TABLA RESUMEN DE METRICAS")
    print("="*60)
    # Formato compacto para consola de Windows
    print(df.to_string(index=False))
    
    # GUARDAR CSV OPTIMIZADO PARA WINDOWS/EXCEL
    try:
        # UTF-8 con BOM para compatibilidad con Excel
        df.to_csv('resultados_simulacion.csv', index=False, sep=';', encoding='utf-8-sig')
        print("\n  Tabla guardada como: resultados_simulacion.csv")
        print("  (Delimitador: ; | Encoding: UTF-8 con BOM)")
    except Exception as e:
        print(f"\n  Error guardando CSV: {e}")
    
    print("="*60)
    
    graficar_resultados(resultados, CONFIG, escenarios)
    print("\n✅ Simulación completada exitosamente")

if __name__ == "__main__":
    ejecutar_simulacion_completa()
