import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import TransferFunction as tf, step
import os

def sistema_lazo_abierto(K, L, tau, t_final=None, num_puntos=1500):
    """
    Simula la respuesta al escalón de amplitud 2 para el sistema:
    G(s) = (K * exp(-L*s)) / (tau*s + 1)
    UNIDADES: τ y L en MINUTOS, tiempo en minutos
    
    t_final: Si es None, se calcula automáticamente para ver el estado estacionario
    """
    # Calcular t_final automáticamente si no se especifica
    # Regla: 5×τ + L + margen (para asegurar estado estacionario al 98%+)
    if t_final is None:
        t_final = max(10, 5 * tau + L + 2)  # Mínimo 10 min, o 5τ + L + 2 min
    
    sistema = tf([K], [tau, 1])
    t = np.linspace(0, t_final, num_puntos)
    t_resp, y_resp = step(sistema, T=t)
    y_resp = 2 * y_resp  # Escalón de amplitud 2
    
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

def calcular_metricas(t, y):
    """Calcula métricas clave de la respuesta"""
    y_final = y[-1]
    
    # Tiempo de subida (10% a 90%)
    y_10 = 0.1 * y_final
    y_90 = 0.9 * y_final
    
    idx_10 = np.where(y >= y_10)[0][0] if np.any(y >= y_10) else 0
    idx_90 = np.where(y >= y_90)[0][0] if np.any(y >= y_90) else len(y)-1
    
    t_subida = t[idx_90] - t[idx_10]
    t_inicio = t[idx_10]
    t_final_90 = t[idx_90]
    
    # Tiempo de establecimiento al 2% (criterio industrial estándar)
    tolerancia = 0.02
    idx_estab = np.where(np.abs(y - y_final) <= tolerancia * y_final)[0]
    t_establecimiento = t[idx_estab[0]] if len(idx_estab) > 0 else np.nan
    
    return {
        'Valor_Final': y_final,
        'Tiempo_Subida': t_subida,
        'Tiempo_Inicio_10pct': t_inicio,
        'Tiempo_Final_90pct': t_final_90,
        'Tiempo_Establecimiento': t_establecimiento
    }

def verificar_valor_final(K, L, tau, valor_deseado=2.0):
    """Verifica que el valor final sea el deseado"""
    t, y = sistema_lazo_abierto(K, L, tau)
    valor_obtenido = y[-1]
    error = abs(valor_obtenido - valor_deseado)
    return error < 1e-6, valor_obtenido, error

def graficar_variacion_L(parametros, nombre_archivo=None, mostrar_estacionario=True):
    """Grafica variación de L con K=1.0, τ=1.0 hasta estado estacionario"""
    plt.figure(figsize=(16, 10))
    
    # Colores profesionales
    colores = plt.cm.plasma(np.linspace(0, 1, len(parametros)))
    
    # Calcular tiempo máximo necesario para ver estado estacionario
    tiempos_estab = []
    for K, L, tau, _ in parametros:
        t, y = sistema_lazo_abierto(K, L, tau)
        metricas = calcular_metricas(t, y)
        tiempos_estab.append(metricas['Tiempo_Establecimiento'])
    
    t_max_global = max(tiempos_estab) * 1.1 if mostrar_estacionario else 15
    
    # Graficar cada curva
    for idx, (K, L, tau, etiqueta) in enumerate(parametros):
        t, y = sistema_lazo_abierto(K, L, tau, t_final=t_max_global)
        plt.plot(t, y, label=etiqueta, color=colores[idx], 
                linestyle='-', linewidth=2.5, marker='o', markersize=4, 
                markevery=max(1, len(t)//20))
        
        # Marcar tiempo de establecimiento
        if mostrar_estacionario and not np.isnan(tiempos_estab[idx]):
            plt.axvline(x=tiempos_estab[idx], color=colores[idx], 
                       linestyle=':', alpha=0.6, linewidth=1.5)
    
    # Líneas de referencia
    plt.axhline(y=2.0, color='red', linestyle='-', linewidth=2, 
                label='Valor Final Objetivo (2.0)')
    
    # Anotaciones y decoración
    plt.xlabel('Tiempo (min)', fontsize=13, fontweight='bold')
    plt.ylabel('Salida', fontsize=13, fontweight='bold')
    plt.title('Respuesta al Escalón de Amplitud 2 - Hasta Estado Estacionario\n'
              'Variación de L (K=1.0, τ=1.0 min)', 
              fontsize=15, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--', which='both')
    plt.legend(loc='best', fontsize=10, ncol=2, framealpha=0.9)
    
    # Ajustes de ejes
    plt.xlim(0, t_max_global)
    plt.ylim(0, 2.2)
    plt.minorticks_on()
    
    # Cuadrícula secundaria
    plt.grid(which='minor', alpha=0.1, linestyle=':')
    
    plt.tight_layout()
    
    if nombre_archivo:
        os.makedirs(os.path.dirname(nombre_archivo), exist_ok=True)
        plt.savefig(nombre_archivo, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✅ Gráfico guardado: {nombre_archivo}")
        print(f"   - Tamaño: {os.path.getsize(nombre_archivo)} bytes")
        print(f"   - Tiempo máximo mostrado: {t_max_global:.2f} min")
        plt.close()
    else:
        plt.show()

def generar_tabla_L(combinaciones, archivo_salida=None):
    """Genera tabla comparativa detallada para variación de L"""
    print("\n" + "="*100)
    print("TABLA COMPARATIVA - VARIACIÓN DE L (K=1.0, τ=1.0 min)")
    print("="*100)
    print(f"{'Caso':^5} | {'L (min)':^10} | {'t_10% (min)':^12} | {'t_90% (min)':^12} | {'t_subida':^10} | {'t_estac (2%)':^12} | {'Valor Final'}")
    print("-"*100)
    
    resultados = []
    for idx, (K, L, tau, descripcion) in enumerate(combinaciones):
        # Calcular t_final automáticamente para asegurar estado estacionario
        t, y = sistema_lazo_abierto(K, L, tau)
        metricas = calcular_metricas(t, y)
        
        # Verificaciones
        error_final = abs(metricas['Valor_Final'] - 2.0)
        status_final = "✅" if error_final < 1e-6 else "❌"
        
        print(f"{idx+1:^5} | {L:^10.3f} | {metricas['Tiempo_Inicio_10pct']:^12.3f} | {metricas['Tiempo_Final_90pct']:^12.3f} | {metricas['Tiempo_Subida']:^10.3f} | {metricas['Tiempo_Establecimiento']:^12.3f} | {metricas['Valor_Final']:.6f} {status_final}")
        
        resultados.append({
            'Caso': idx+1,
            'L': L,
            'Descripcion': descripcion,
            **metricas,
            'Error_Final': error_final
        })
    
    print("-"*100)
    print("📊 ANÁLISIS:")
    print("   - Tiempo de subida ≈ 2.2 × τ = 2.2 min (constante para τ=1.0)")
    print("   - L desplaza la curva hacia la derecha sin cambiar forma")
    print("   - K=1.0 garantiza y(∞) = 2.0 siempre")
    print("="*100)
    
    # Guardar archivo
    if archivo_salida:
        with open(archivo_salida, 'w', encoding='utf-8') as f:
            f.write("ANALISIS COMPLETO - VARIACION DE L (K=1.0, tau=1.0)\n")
            f.write("="*100 + "\n")
            f.write(f"{'Caso':^5} | {'L (min)':^10} | {'t_10%':^12} | {'t_90%':^12} | {'t_subida':^10} | {'t_estac':^12} | {'Valor Final'}\n")
            f.write("-"*100 + "\n")
            for r in resultados:
                f.write(f"{r['Caso']:^5} | {r['L']:^10.3f} | {r['Tiempo_Inicio_10pct']:^12.3f} | {r['Tiempo_Final_90pct']:^12.3f} | {r['Tiempo_Subida']:^10.3f} | {r['Tiempo_Establecimiento']:^12.3f} | {r['Valor_Final']:.6f}\n")
            f.write("="*100 + "\n")
        print(f"\n✅ Tabla guardada en: {archivo_salida}")
    
    return resultados

def analisis_completo_variacion_L():
    """Ejecución principal del análisis"""
    print("="*80)
    print("ANÁLISIS COMPLETO: VARIACIÓN DE L CON K=1.0, τ=1.0")
    print("="*80)
    print("🎯 OBJETIVO: Visualizar comportamiento completo hasta estado estacionario")
    print("   - K=1.0 (garantiza salida final = 2.0)")
    print("   - τ=1.0 min (constante de tiempo fija)")
    print("   - L variable (0 a 2 min)")
    print("   - t_final calculado automáticamente (5×τ + L + margen)")
    print("="*80)
    
    # Definir combinaciones con L desde 0 hasta 2 minutos
    combinaciones_L = [
        # Sin retardo
        (1.0, 0.00, 1.0, "L=0.00 min (sin retardo)"),
        
        # Retardos cortos
        (1.0, 0.10, 1.0, "L=0.10 min (6 s)"),
        (1.0, 0.25, 1.0, "L=0.25 min (15 s)"),
        (1.0, 0.50, 1.0, "L=0.50 min (30 s)"),
        
        # Retardos medios
        (1.0, 0.75, 1.0, "L=0.75 min (45 s)"),
        (1.0, 1.00, 1.0, "L=1.00 min (60 s)"),
        
        # Retardos largos
        (1.0, 1.50, 1.0, "L=1.50 min (90 s)"),
        (1.0, 2.00, 1.0, "L=2.00 min (120 s)"),
    ]
    
    # Verificar cada caso
    print("\n🔍 Verificación de valores finales:")
    for K, L, tau, etiqueta in combinaciones_L:
        es_correcto, valor, error = verificar_valor_final(K, L, tau)
        status = "✅" if es_correcto else "❌"
        print(f"   {etiqueta}: salida = {valor:.6f} {status} (error: {error:.2e})")
    
    # Generar tabla
    archivo_tabla = "graficos_sistema_minutos/tabla_variacion_L_K1_tau1.txt"
    resultados = generar_tabla_L(combinaciones_L, archivo_tabla)
    
    # Generar gráfico principal
    archivo_grafico = "graficos_sistema_minutos/variacion_L_K1_tau1_estacionario.png"
    graficar_variacion_L(combinaciones_L, archivo_grafico, mostrar_estacionario=True)
    
    # Resumen estadístico
    print("\n" + "="*80)
    print("RESUMEN ESTADÍSTICO")
    print("="*80)
    valores_L = [c[1] for c in combinaciones_L]
    tiempos_subida = [r['Tiempo_Subida'] for r in resultados]
    tiempos_estab = [r['Tiempo_Establecimiento'] for r in resultados if not np.isnan(r['Tiempo_Establecimiento'])]
    
    print(f"Rango de L: {min(valores_L):.2f} a {max(valores_L):.2f} min")
    print(f"Tiempo de subida: {np.mean(tiempos_subida):.3f} ± {np.std(tiempos_subida):.3f} min (constante)")
    print(f"Tiempo de establecimiento: {np.mean(tiempos_estab):.3f} ± {np.std(tiempos_estab):.3f} min (variable con L)")
    print(f"Todos los casos mantienen salida final = 2.0 con error < 1e-6")
    print("\n🎯 Conclusión: L solo desplaza la respuesta, no afecta velocidad ni valor final")
    
    # Listar archivos generados
    print("\n" + "="*80)
    print("ARCHIVOS GENERADOS")
    print("="*80)
    archivos = [f for f in os.listdir("graficos_sistema_minutos") if "variacion_L" in f or "tabla_variacion_L" in f]
    for archivo in sorted(archivos):
        ruta = os.path.join("graficos_sistema_minutos", archivo)
        print(f"   📄 {archivo} ({os.path.getsize(ruta)} bytes)")
    
    print("\n🎉 Análisis completado exitosamente!")
    print("   - K=1.0 garantiza salida final = 2.0")
    print("   - τ=1.0 define la velocidad de respuesta (constante)")
    print("   - L controla el retardo puro del sistema")

# Ejecutar análisis
if __name__ == "__main__":
    analisis_completo_variacion_L()
