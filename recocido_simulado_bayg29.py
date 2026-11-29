"""
Resolución del problema TSP 'bayg29' (29 ciudades de Baviera)
mediante la metaheurística de Recocido Simulado (Simulated Annealing).

Óptimo global conocido (TSPLIB): 1610
"""

import json
import math
import random
import sys
import time
from pathlib import Path


def obtener_directorio_base() -> Path:
    """
    Devuelve la carpeta real del programa, ya sea ejecutado como script .py
    o empaquetado como ejecutable .exe con PyInstaller.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).parent


def cargar_parametros(ruta_json: Path) -> dict:
    """
    Lee los parámetros externos desde parametros.json para poder modificarlos
    sin recompilar el ejecutable.
    """
    if not ruta_json.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de parámetros: {ruta_json}"
        )
    with ruta_json.open("r", encoding="utf-8") as archivo:
        return json.load(archivo)


# =============================================================================
# 1. LECTURA DEL ARCHIVO TSPLIB (FORMATO UPPER_ROW)
# =============================================================================
def cargar_instancia_tsp(ruta_archivo: Path) -> tuple[str, list[list[int]]]:
    """
    Lee un archivo .tsp con EDGE_WEIGHT_FORMAT: UPPER_ROW y construye
    la matriz simétrica completa de distancias N x N.
    """
    nombre = "Desconocido"
    dimension = 0
    pesos_planos: list[int] = []
    leyendo_pesos = False

    with ruta_archivo.open("r", encoding="utf-8") as archivo:
        for linea in archivo:
            texto = linea.strip()
            if not texto:
                continue

            if texto.startswith("NAME"):
                nombre = texto.split(":")[1].strip()
            elif texto.startswith("DIMENSION"):
                dimension = int(texto.split(":")[1].strip())
            elif texto == "EDGE_WEIGHT_SECTION":
                leyendo_pesos = True
            elif texto in ("DISPLAY_DATA_SECTION", "EOF"):
                leyendo_pesos = False
            elif leyendo_pesos:
                pesos_planos.extend(int(valor) for valor in texto.split())

    esperados = dimension * (dimension - 1) // 2
    if len(pesos_planos) != esperados:
        raise ValueError(
            f"Se esperaban {esperados} distancias en UPPER_ROW, "
            f"pero se leyeron {len(pesos_planos)}."
        )

    # Construir matriz simétrica N x N
    matriz = [[0] * dimension for _ in range(dimension)]
    idx = 0
    for i in range(dimension):
        for j in range(i + 1, dimension):
            distancia = pesos_planos[idx]
            matriz[i][j] = distancia
            matriz[j][i] = distancia
            idx += 1

    return nombre, matriz


# =============================================================================
# 2. FUNCIÓN OBJETIVO (EVALUACIÓN DE UNA RUTA)
# =============================================================================
def calcular_costo(ruta: list[int], matriz: list[list[int]]) -> int:
    """
    Calcula la distancia total del recorrido cerrado (regresando al inicio).
    """
    total = 0
    n = len(ruta)
    for k in range(n):
        ciudad_actual = ruta[k]
        ciudad_siguiente = ruta[(k + 1) % n]
        total += matriz[ciudad_actual][ciudad_siguiente]
    return total


# =============================================================================
# 3. GENERADOR DE SOLUCIÓN INICIAL
# =============================================================================
def generar_solucion_inicial_aleatoria(n: int) -> list[int]:
    """
    Genera una permutación aleatoria de las n ciudades (índices 0..n-1).
    """
    ruta = list(range(n))
    random.shuffle(ruta)
    return ruta


# =============================================================================
# 4. GENERADOR DE VECINOS (OPERADORES 2-OPT E INSERCIÓN)
# =============================================================================
def generar_vecino(ruta: list[int], prob_2opt: float = 0.8) -> tuple[list[int], str]:
    """
    Genera una solución vecina combinando dos operadores clásicos del TSP:
    - 2-opt (prob_2opt): elige dos posiciones i < j e invierte el subsegmento ruta[i:j+1].
      Equivale a descruzar dos aristas del recorrido.
    - Inserción (1 - prob_2opt): saca una ciudad de la posición i y la inserta en la posición j.
      Permite reubicar ciudades individuales que quedaron mal colocadas.
    """
    n = len(ruta)
    if random.random() < prob_2opt:
        i, j = sorted(random.sample(range(n), 2))
        if i == 0 and j == n - 1:
            j -= 1
        vecino = ruta[:i] + list(reversed(ruta[i : j + 1])) + ruta[j + 1 :]
        return vecino, f"2-opt({i:>2},{j:>2})"
    else:
        i, j = random.sample(range(n), 2)
        vecino = ruta[:]
        ciudad = vecino.pop(i)
        vecino.insert(j, ciudad)
        return vecino, f"ins  ({i:>2}->{j:>2})"


# =============================================================================
# 5. ALGORITMO DE RECOCIDO SIMULADO (SIMULATED ANNEALING)
# =============================================================================
def recocido_simulado(
    matriz: list[list[int]],
    t_inicial: float = 1000.0,
    t_minima: float = 0.01,
    alpha: float = 0.99,
    iteraciones_por_temp: int = 300,
    prob_2opt: float = 0.8,
    mostrar_traza_detallada: int = 8,
    frecuencia_tabla: int = 40,
) -> dict:
    """
    Ejecuta Recocido Simulado e imprime el proceso en consola para su análisis.
    """
    n = len(matriz)
    inicio_tiempo = time.perf_counter()

    # Paso 1: Solución inicial
    solucion_actual = generar_solucion_inicial_aleatoria(n)
    costo_actual = calcular_costo(solucion_actual, matriz)

    mejor_solucion = solucion_actual[:]
    mejor_costo = costo_actual

    print("=" * 86)
    print("FASE 1: SOLUCIÓN INICIAL GENERADA (ALEATORIA)")
    print("=" * 86)
    print(f"Ruta inicial (1..29): {[c + 1 for c in solucion_actual]}")
    print(f"Costo inicial       : {costo_actual}")
    print(
        f"Parámetros          : T0={t_inicial}, Tmin={t_minima}, "
        f"alpha={alpha}, L={iteraciones_por_temp}, prob_2opt={prob_2opt}"
    )

    if mostrar_traza_detallada > 0:
        print("\n" + "=" * 86)
        print(
            f"FASE 2: TRAZA PASO A PASO (PRIMERAS {mostrar_traza_detallada} "
            f"ITERACIONES EN T={t_inicial:.2f})"
        )
        print("=" * 86)
        print(
            f"{'Iter':>4} | {'Movimiento':>12} | {'Actual':>6} | {'Vecino':>6} | "
            f"{'Delta':>6} | {'P=e^(-d/T)':>10} | {'r':>6} | Decisión"
        )
        print("-" * 88)

    temperatura = t_inicial
    nivel_temp = 0
    evaluaciones_totales = 1
    mejoras_globales = [(0, t_inicial, costo_actual)]
    tabla_mostrada = False

    # Paso 2: Ciclo principal de enfriamiento
    while temperatura > t_minima:
        nivel_temp += 1
        aceptados_mejores = 0
        aceptados_peores = 0
        rechazados = 0

        for iter_cadena in range(1, iteraciones_por_temp + 1):
            vecino, movimiento = generar_vecino(solucion_actual, prob_2opt)
            costo_vecino = calcular_costo(vecino, matriz)
            evaluaciones_totales += 1

            delta = costo_vecino - costo_actual

            # Criterio de aceptación de Metrópolis
            if delta < 0:
                probabilidad = 1.0
                aleatorio = 0.0
                aceptado = True
                motivo = "ACEPTADO (mejora)"
                aceptados_mejores += 1
            elif delta == 0:
                probabilidad = 1.0
                aleatorio = 0.0
                aceptado = True
                motivo = "ACEPTADO (igual costo)"
            else:
                probabilidad = math.exp(-delta / temperatura)
                aleatorio = random.random()
                if aleatorio < probabilidad:
                    aceptado = True
                    motivo = "ACEPTADO (Metrópolis)"
                    aceptados_peores += 1
                else:
                    aceptado = False
                    motivo = "RECHAZADO"
                    rechazados += 1

            # Mostrar detalle de las primeras iteraciones para explicar el criterio
            if nivel_temp == 1 and iter_cadena <= mostrar_traza_detallada:
                prob_txt = "1.0000" if delta <= 0 else f"{probabilidad:.4f}"
                r_txt = "  --  " if delta <= 0 else f"{aleatorio:.4f}"
                print(
                    f"{iter_cadena:>4} | {movimiento:>12} | {costo_actual:>6} | "
                    f"{costo_vecino:>6} | {delta:>+6} | {prob_txt:>10} | "
                    f"{r_txt:>6} | {motivo}"
                )

            if aceptado:
                solucion_actual = vecino
                costo_actual = costo_vecino

                if costo_actual < mejor_costo:
                    mejor_solucion = solucion_actual[:]
                    mejor_costo = costo_actual
                    mejoras_globales.append(
                        (evaluaciones_totales, temperatura, mejor_costo)
                    )

        # Imprimir encabezado de tabla resumen una vez terminada la traza inicial
        if not tabla_mostrada:
            print("\n" + "=" * 86)
            print("FASE 3: EVOLUCIÓN DEL ENFRIAMIENTO (RESUMEN POR NIVEL DE TEMPERATURA)")
            print("=" * 86)
            print(
                f"{'Nivel':>5} | {'Temp (T)':>10} | {'Actual':>6} | {'Mejor':>6} | "
                f"{'Mejoras':>7} | {'Peores Ac.':>10} | {'Rechaz.':>7} | {'% Peores Ac.':>12}"
            )
            print("-" * 86)
            tabla_mostrada = True

        # Mostrar primera fila, cada 'frecuencia_tabla' niveles y última fila
        tasa_peores = (
            (aceptados_peores / (aceptados_peores + rechazados)) * 100
            if (aceptados_peores + rechazados) > 0
            else 0.0
        )
        siguiente_temp = temperatura * alpha
        es_ultimo_nivel = siguiente_temp <= t_minima

        if nivel_temp == 1 or nivel_temp % frecuencia_tabla == 0 or es_ultimo_nivel:
            print(
                f"{nivel_temp:>5} | {temperatura:>10.4f} | {costo_actual:>6} | "
                f"{mejor_costo:>6} | {aceptados_mejores:>7} | "
                f"{aceptados_peores:>10} | {rechazados:>7} | {tasa_peores:>11.2f}%"
            )

        # Paso 3: Enfriamiento geométrico
        temperatura = siguiente_temp

    tiempo_total = time.perf_counter() - inicio_tiempo

    return {
        "mejor_solucion": mejor_solucion,
        "mejor_costo": mejor_costo,
        "evaluaciones": evaluaciones_totales,
        "niveles_temperatura": nivel_temp,
        "mejoras_globales": mejoras_globales,
        "tiempo_segundos": tiempo_total,
    }


# =============================================================================
# 6. VERIFICACIÓN Y REPORTE FINAL
# =============================================================================
def verificar_y_mostrar_resultado(
    nombre: str, matriz: list[list[int]], resultado: dict, optimo_conocido: int = 1610
) -> None:
    ruta = resultado["mejor_solucion"]
    costo = resultado["mejor_costo"]
    n = len(matriz)

    # Validar que sea una permutación válida de todas las ciudades
    es_valida = len(ruta) == n and set(ruta) == set(range(n))
    costo_recalculado = calcular_costo(ruta, matriz)
    gap = ((costo - optimo_conocido) / optimo_conocido) * 100

    # Normalizar la ruta para que empiece en la ciudad 1 (índice 0) para lectura fácil
    pos_inicio = ruta.index(0)
    ruta_normalizada = ruta[pos_inicio:] + ruta[:pos_inicio]
    ruta_1_indexada = [c + 1 for c in ruta_normalizada]

    print("\n" + "=" * 86)
    print(f"FASE 4: RESULTADO FINAL - INSTANCIA {nombre}")
    print("=" * 86)
    print(f"Solución válida (29 ciudades sin repetir): {'SÍ' if es_valida else 'NO'}")
    print(f"Costo encontrado                         : {costo} (verificado: {costo_recalculado})")
    print(f"Óptimo global conocido (TSPLIB)          : {optimo_conocido}")
    print(f"Diferencia (Gap)                         : {gap:.2f}%")
    print(f"Niveles de temperatura recorridos        : {resultado['niveles_temperatura']}")
    print(f"Evaluaciones totales de función objetivo : {resultado['evaluaciones']:,}")
    print(f"Tiempo de ejecución                      : {resultado['tiempo_segundos']:.3f} s")

    print("\nMejor recorrido encontrado (iniciando y terminando en ciudad 1):")
    print(" -> ".join(str(c) for c in ruta_1_indexada) + " -> 1")

    print("\nDesglose de aristas del mejor recorrido:")
    suma_parcial = 0
    for k in range(n):
        u = ruta_normalizada[k]
        v = ruta_normalizada[(k + 1) % n]
        d = matriz[u][v]
        suma_parcial += d
        print(f"  {k + 1:>2}. Ciudad {u + 1:>2} -> Ciudad {v + 1:>2} : distancia = {d:>3} (acumulado: {suma_parcial:>4})")

    print("\nHitos de mejora del mejor costo global:")
    for eval_num, temp, c_mejor in resultado["mejoras_globales"][-10:]:
        print(f"  Eval {eval_num:>7,} | T = {temp:>9.4f} | Nuevo mejor costo = {c_mejor}")


# =============================================================================
# PUNTO DE ENTRADA
# =============================================================================
def validar_parametros(cfg: dict) -> None:
    """Verifica que los parámetros numéricos estén en rangos válidos."""
    if cfg["t_inicial"] <= 0:
        raise ValueError("t_inicial debe ser mayor que 0.")
    if cfg["t_minima"] <= 0:
        raise ValueError("t_minima debe ser mayor que 0.")
    if not (0 < cfg["alpha"] < 1):
        raise ValueError("alpha debe estar estrictamente entre 0 y 1 (ej. 0.99).")
    if cfg["iteraciones_por_temp"] <= 0:
        raise ValueError("iteraciones_por_temp debe ser un entero positivo.")
    if not (0 <= cfg["prob_2opt"] <= 1):
        raise ValueError("prob_2opt debe estar entre 0.0 y 1.0.")


if __name__ == "__main__":
    try:
        directorio_base = obtener_directorio_base()
        ruta_parametros = directorio_base / "parametros.json"
        cfg = cargar_parametros(ruta_parametros)
        validar_parametros(cfg)

        if cfg.get("semilla") is not None:
            random.seed(cfg["semilla"])

        ruta_tsp = directorio_base / cfg["archivo_instancia"]
        nombre_instancia, matriz_distancias = cargar_instancia_tsp(ruta_tsp)

        print(f"Parámetros cargados desde: {ruta_parametros.name}")
        print(f"Instancia cargada        : {nombre_instancia} ({len(matriz_distancias)} ciudades)")
        print(
            f"Comprobación de matriz   -> d(1,2)={matriz_distancias[0][1]}, "
            f"d(2,1)={matriz_distancias[1][0]}, "
            f"d(28,29)={matriz_distancias[27][28]}\n"
        )

        resultado_sa = recocido_simulado(
            matriz=matriz_distancias,
            t_inicial=cfg["t_inicial"],
            t_minima=cfg["t_minima"],
            alpha=cfg["alpha"],
            iteraciones_por_temp=cfg["iteraciones_por_temp"],
            prob_2opt=cfg["prob_2opt"],
            mostrar_traza_detallada=cfg["mostrar_traza_detallada"],
            frecuencia_tabla=cfg["frecuencia_tabla"],
        )

        verificar_y_mostrar_resultado(
            nombre=nombre_instancia,
            matriz=matriz_distancias,
            resultado=resultado_sa,
            optimo_conocido=cfg["optimo_conocido"],
        )
    except Exception as error:
        print("\n" + "=" * 86)
        print("ERROR DURANTE LA EJECUCIÓN")
        print("=" * 86)
        print(f"{type(error).__name__}: {error}")
        print(
            "\nVerifica que 'parametros.json' y el archivo '.tsp' estén en la misma "
            "carpeta y tengan un formato válido."
        )
    finally:
        # Mantener abierta la consola del .exe tanto si terminó bien como si hubo error
        if getattr(sys, "frozen", False):
            input("\nPresiona Enter para salir...")
