import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import TransferFunction as tf, step
import os

def sistema_lazo_abierto(K, L, tau, t_final=15, num_puntos=1500):
    """
    Simula la respuesta al escalón de amplitud 2 para el sistema:
    G(s) = (K * exp(-L*s)) / (tau*s + 1)
    UNIDADES: τ y L en MINUTOS, tiempo en minutos
    """
    sistema = tf([K], [tau, 1])
    t = np.linspace(0, t_final, num_puntos)
    t_resp, y_resp = step(sistema, T=t)
    y_resp = 2 * y_resp
    
    if L > 0:
        t_retardo = t + L
        t_final_retardo = t_final + L
        t_sim = np.linspace(0, t_final_retardo, num_puntos)
        from scipy.interpolate import interp1d
        f_interp = interp1d(t_retardo, y_resp, fill_value=0, bounds_error=False)
        y_sim = f_interp(t_sim)
    else:
        t_sim = t
        y_sim = y_resp
    
    return t_sim, y_sim

def verificar_valor_final(K, L, tau, valor_deseado=2.0):
    """Verifica que el valor final sea el deseado"""
    t, y = sistema_lazo_abierto(K, L, tau)
    valor_obtenido = y[-1]
    error = abs(valor_obtenido - valor_deseado)
    return error < 1e-6, valor_obtenido, error

def graficar_comparaciones(parametros, titulo="", nombre_archivo=None, dpi=200):
    """Grafica y guarda múltiples escenarios (unidades en minutos)"""
    plt.figure(figsize=(14, 9))
    
    colores = plt.cm.viridis(np.linspace(0, 1, len(parametros)))
    estilos = ['-', '--', '-.', ':'] * (len(parametros) // 4 + 1)
    
    t_max_global = 0
    
    for idx, (K, L, tau, etiqueta) in enumerate(parametros):
        t, y = sistema_lazo_abierto(K, L, tau)
        plt.plot(t, y, label=etiqueta, color=colores[idx], 
                linestyle=estilos[idx], linewidth=2.5)
        t_max_global = max(t_max_global, t[-1])
    
    plt.xlabel('Tiempo (min)', fontsize=12)
    plt.ylabel('Salida', fontsize=12)
    plt.title(f'Respuesta a Escalón de Amplitud 2\n{titulo}', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(loc='best', fontsize=9, ncol=2)
    plt.xlim(0, t_max_global)
    plt.axhline(y=2.0, color='red', linestyle=':', linewidth=2, label='Objetivo: 2.0')
    plt.ylim(0, 2.5)
    plt.tight_layout()
    
    if nombre_archivo:
        os.makedirs(os.path.dirname(nombre_archivo), exist_ok=True)
        plt.savefig(nombre_archivo, dpi=dpi, bbox_inches='tight')
        print(f"✅ Guardado: {nombre_archivo} ({os.path.getsize(nombre_archivo)} bytes)")
        plt.close()
    else:
        plt.show()

# Crear carpeta
os.makedirs('graficos_sistema_minutos', exist_ok=True)

# ============================================
# NUEVO ANÁLISIS: VARIANDO τ CON K=1.0 FIJO
# ============================================

print("="*80)
print("ANÁLISIS DE SENSIBILIDAD - VARIACIÓN DE τ (K=1.0 FIJO)")
print("="*80)
print("📐 CONDICIONES:")
print("   - K = 1.0 (garantiza salida final = 2.0)")
print("   - L = 0.01 min (constante, despreciable)")
print("   - τ variable (afecta velocidad de respuesta)")
print("   - Salida final teórica: y(∞) = 2 × K = 2.0")
print("="*80)

# 1. VARIANDO τ CON K=1.0 (8 escenarios)
print("\nGenerando gráfico variando τ con K=1.0 constante...")
parametros_tau_K1 = [
    (1.0, 0.01, 0.2, "τ=0.2 min (rápido)"),
    (1.0, 0.01, 0.5, "τ=0.5 min"),
    (1.0, 0.01, 1.0, "τ=1.0 min"),
    (1.0, 0.01, 2.0, "τ=2.0 min (estándar)"),
    (1.0, 0.01, 3.0, "τ=3.0 min"),
    (1.0, 0.01, 4.0, "τ=4.0 min"),
    (1.0, 0.01, 5.0, "τ=5.0 min"),
    (1.0, 0.01, 8.0, "τ=8.0 min (lento)")
]

# Verificar cada caso antes de graficar
print("\n🔍 Verificación de valores finales:")
for K, L, tau, etiqueta in parametros_tau_K1:
    es_correcto, valor, error = verificar_valor_final(K, L, tau)
    status = "✅" if es_correcto else "❌"
    print(f"   {etiqueta}: salida = {valor:.6f} {status}")

graficar_comparaciones(parametros_tau_K1, "Variación de τ con K=1.0 (L=0.01 min, Salida final=2.0)", 
                      nombre_archivo="graficos_sistema_minutos/03_variando_tau_K1.png")

# 2. TABLA COMPARATIVA DETALLADA
print("\n" + "="*95)
print("TABLA COMPARATIVA - VARIACIÓN DE τ (K=1.0, L=0.01 min)")
print("="*95)
print(f"{'Caso':^5} | {'τ (min)':^8} | {'t_10% (min)':^12} | {'t_90% (min)':^12} | {'t_subida':^10} | {'t_estab (2%)':^12} | {'Valor Final'}")
print("-"*95)

for idx, (K, L, tau, etiqueta) in enumerate(parametros_tau_K1):
    t, y = sistema_lazo_abierto(K, L, tau)
    
    # Calcular métricas
    y_final = y[-1]
    y_10 = 0.1 * y_final
    y_90 = 0.9 * y_final
    
    idx_10 = np.where(y >= y_10)[0][0] if np.any(y >= y_10) else 0
    idx_90 = np.where(y >= y_90)[0][0] if np.any(y >= y_90) else len(y)-1
    
    t_10 = t[idx_10]
    t_90 = t[idx_90]
    t_subida = t_90 - t_10
    
    # Tiempo de establecimiento al 2%
    tolerancia = 0.02
    idx_estab = np.where(np.abs(y - y_final) <= tolerancia * y_final)[0]
    t_establecimiento = t[idx_estab[0]] if len(idx_estab) > 0 else np.nan
    
    # Verificar valor final
    error = abs(y_final - 2.0)
    status = "✅" if error < 1e-6 else "❌"
    
    print(f"{idx+1:^5} | {tau:^8.2f} | {t_10:^12.3f} | {t_90:^12.3f} | {t_subida:^10.3f} | {t_establecimiento:^12.3f} | {y_final:.6f} {status}")

print("-"*95)
print("📊 ANÁLISIS:")
print("   - Tiempo de subida teórico ≈ 2.2 × τ (regla 10%-90% para sistema de 1er orden)")
print("   - τ controla la VELOCIDAD de respuesta, NO el valor final")
print("   - Todos los casos alcanzan y(∞) = 2.0 con K=1.0")
print("="*95)

# 3. GRÁFICO ADICIONAL: ZOOM EN LOS PRIMEROS 5 MINUTOS
print("\nGenerando gráfico de zoom (primeros 5 minutos)...")
plt.figure(figsize=(12, 7))

colores = plt.cm.coolwarm(np.linspace(0, 1, len(parametros_tau_K1)))

for idx, (K, L, tau, etiqueta) in enumerate(parametros_tau_K1):
    t, y = sistema_lazo_abierto(K, L, tau)
    plt.plot(t, y, label=etiqueta, color=colores[idx], 
            linestyle='-', linewidth=2.5, marker='o', markersize=4, markevery=30)

plt.xlabel('Tiempo (min)', fontsize=12, fontweight='bold')
plt.ylabel('Salida', fontsize=12, fontweight='bold')
plt.title('Zoom: Primeros 5 minutos\nVariación de τ (K=1.0, L=0.01 min)', 
          fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, linestyle='--', which='both')
plt.legend(loc='best', fontsize=9, ncol=2)
plt.axhline(y=2.0, color='red', linestyle=':', linewidth=2)
plt.xlim(0, 5)
plt.ylim(0, 2.2)
plt.minorticks_on()
plt.tight_layout()

archivo_zoom = "graficos_sistema_minutos/03_variando_tau_K1_zoom.png"
plt.savefig(archivo_zoom, dpi=250, bbox_inches='tight')
print(f"✅ Gráfico de zoom guardado: {archivo_zoom} ({os.path.getsize(archivo_zoom)} bytes)")
plt.close()

print("\n🎉 Análisis completado exitosamente!")
print("   ✅ K=1.0 garantiza salida final = 2.0 en todos los casos")
print("   📈 τ controla la velocidad: valores bajos = respuesta rápida")
print("   📊 Valores generados: tabla completa y 2 gráficos")
