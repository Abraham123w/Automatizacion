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

def graficar_comparaciones(parametros, titulo="", nombre_archivo=None, dpi=200):
    """Grafica y guarda múltiples escenarios (unidades en minutos)"""
    plt.figure(figsize=(14, 9))
    
    colores = plt.cm.viridis(np.linspace(0, 1, len(parametros)))
    estilos = ['-', '--', '-.', ':'] * (len(parametros) // 4 + 1)
    
    t_max_global = 0  # Variable para almacenar el tiempo máximo
    
    for idx, (K, L, tau, etiqueta) in enumerate(parametros):
        t, y = sistema_lazo_abierto(K, L, tau)
        plt.plot(t, y, label=etiqueta, color=colores[idx], 
                linestyle=estilos[idx], linewidth=2.5)
        t_max_global = max(t_max_global, t[-1])  # Actualizar tiempo máximo
    
    plt.xlabel('Tiempo (min)', fontsize=12)
    plt.ylabel('Salida', fontsize=12)
    plt.title(f'Respuesta a Escalón de Amplitud 2\n{titulo}', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(loc='best', fontsize=9, ncol=2)
    plt.xlim(0, t_max_global)  # Usar la variable correcta
    plt.axhline(y=2.0, color='red', linestyle=':', linewidth=2, label='Objetivo: 2.0')
    plt.ylim(0, max([p[0] for p in parametros])*2.5)
    plt.tight_layout()
    
    if nombre_archivo:
        # Verificar que la carpeta existe
        os.makedirs(os.path.dirname(nombre_archivo), exist_ok=True)
        plt.savefig(nombre_archivo, dpi=dpi, bbox_inches='tight')
        print(f"✅ Gráfico guardado: {nombre_archivo}")
        print(f"   - Archivo existe: {os.path.exists(nombre_archivo)}")
        print(f"   - Tamaño: {os.path.getsize(nombre_archivo)} bytes")
        plt.close()
    else:
        plt.show()

def verificar_y_graficar_K_objetivo():
    """Función principal que ejecuta todo el análisis"""
    print("="*70)
    print("INICIANDO ANÁLISIS DE CONTROL - SALIDA FINAL OBJETIVO = 2.0")
    print("="*70)
    
    # Crear carpeta con verificación
    carpeta = 'graficos_sistema_minutos'
    os.makedirs(carpeta, exist_ok=True)
    print(f"📁 Carpeta de salida: {carpeta}")
    print(f"   - Carpeta existe: {os.path.exists(carpeta)}")
    print(f"   - Permisos de escritura: {os.access(carpeta, os.W_OK)}")
    
    # 1. VARIACIÓN DE K
    print("\n" + "="*50)
    print("ESCENARIO 1: Variación de K alrededor de 1.0")
    print("="*50)
    
    parametros_K = [
        (0.4, 0.01, 2.0, "K=0.4 (salida=0.8)"),
        (0.6, 0.01, 2.0, "K=0.6 (salida=1.2)"),
        (0.8, 0.01, 2.0, "K=0.8 (salida=1.6)"),
        (1.0, 0.01, 2.0, "K=1.0 (salida=2.0) ← OBJETIVO"),
        (1.2, 0.01, 2.0, "K=1.2 (salida=2.4)"),
        (1.4, 0.01, 2.0, "K=1.4 (salida=2.8)"),
        (1.6, 0.01, 2.0, "K=1.6 (salida=3.2)")
    ]
    
    archivo1 = os.path.join(carpeta, "02_variando_K_objetivo2.png")
    graficar_comparaciones(parametros_K, "Variación de K con objetivo en 2 (τ=2.0 min, L=0.01 min)", 
                          nombre_archivo=archivo1)
    
    # 2. VALIDACIÓN ESPECÍFICA
    print("\n" + "="*50)
    print("ESCENARIO 2: Validación para K=1.0")
    print("="*50)
    
    parametros_K_validacion = [
        (1.0, 0.01, 2.0, "K=1.0 → Salida Final = 2.0")
    ]
    
    archivo2 = os.path.join(carpeta, "validacion_K1_objetivo2.png")
    graficar_comparaciones(parametros_K_validacion, "Validación: Salida Final Exacta = 2.0", 
                          nombre_archivo=archivo2)
    
    # 3. VERIFICACIÓN NUMÉRICA
    print("\n" + "="*50)
    print("VERIFICACIÓN NUMÉRICA")
    print("="*50)
    
    K_objetivo = 1.0
    t_verif, y_verif = sistema_lazo_abierto(K_objetivo, 0.01, 2.0)
    
    print(f"Parámetros: K={K_objetivo}, L=0.01 min, τ=2.0 min")
    print(f"   Valor final obtenido: {y_verif[-1]:.10f}")
    print(f"   Valor objetivo: 2.0000000000")
    print(f"   Error absoluto: {abs(y_verif[-1] - 2.0):.12f}")
    print(f"   ¿Es exactamente 2.0? {np.isclose(y_verif[-1], 2.0, atol=1e-10)}")
    print(f"   Muestras en respuesta: {len(y_verif)}")
    
    # Listar archivos generados
    print("\n" + "="*50)
    print("ARCHIVOS GENERADOS")
    print("="*50)
    archivos = os.listdir(carpeta)
    for archivo in sorted(archivos):
        if archivo.endswith('.png'):
            ruta_completa = os.path.join(carpeta, archivo)
            print(f"   📄 {archivo} ({os.path.getsize(ruta_completa)} bytes)")
    
    print("\n🎉 Proceso completado con éxito")
    print("   Para obtener salida final exacta = 2.0, usar K = 1.0")

# Ejecutar la función principal
if __name__ == "__main__":
    verificar_y_graficar_K_objetivo()
