"""
Módulo 04 - Processos de Wiener
===============================
Geração de processos de Wiener (movimento Browniano) padrão e correlacionados.

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Tuple, Optional
from scipy.linalg import cholesky

from .modulo_01_configuracao import SEMENTE_ALEATORIA, configurar_semente

# =============================================================================
# PROCESSO DE WIENER PADRÃO
# =============================================================================

def gerar_incrementos_wiener(
    n_passos: int,
    n_caminhos: int = 1,
    dt: float = 1/252,
    semente: Optional[int] = None
) -> np.ndarray:
    """
    Gera incrementos do processo de Wiener.
    
    dW_t ~ N(0, dt)
    
    Parâmetros:
    -----------
    n_passos : int
        Número de passos de tempo
    n_caminhos : int
        Número de trajetórias a gerar
    dt : float
        Intervalo de tempo
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    np.ndarray
        Array de shape (n_caminhos, n_passos) com incrementos
    """
    if semente is not None:
        configurar_semente(semente)
    
    # dW = sqrt(dt) * Z, onde Z ~ N(0, 1)
    dW = np.sqrt(dt) * np.random.randn(n_caminhos, n_passos)
    
    return dW

def gerar_processo_wiener(
    n_passos: int,
    n_caminhos: int = 1,
    dt: float = 1/252,
    W0: float = 0.0,
    semente: Optional[int] = None
) -> np.ndarray:
    """
    Gera trajetórias do processo de Wiener.
    
    W_t = W_0 + Σ dW_i
    
    Parâmetros:
    -----------
    n_passos : int
        Número de passos de tempo
    n_caminhos : int
        Número de trajetórias
    dt : float
        Intervalo de tempo
    W0 : float
        Valor inicial
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    np.ndarray
        Array de shape (n_caminhos, n_passos + 1) com trajetórias
    """
    dW = gerar_incrementos_wiener(n_passos, n_caminhos, dt, semente)
    
    # Construir trajetória via soma cumulativa
    W = np.zeros((n_caminhos, n_passos + 1))
    W[:, 0] = W0
    W[:, 1:] = np.cumsum(dW, axis=1)
    
    return W

# =============================================================================
# PROCESSOS DE WIENER CORRELACIONADOS
# =============================================================================

def gerar_processos_correlacionados(
    n_passos: int,
    n_caminhos: int = 1,
    rho: float = -0.7,
    dt: float = 1/252,
    semente: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gera dois processos de Wiener correlacionados.
    
    Usa decomposição de Cholesky:
    dW1_t ~ N(0, dt)
    dW2_t = rho * dW1_t + sqrt(1 - rho²) * dZ_t
    
    onde dZ_t ~ N(0, dt) independente de dW1_t
    
    Parâmetros:
    -----------
    n_passos : int
        Número de passos de tempo
    n_caminhos : int
        Número de trajetórias
    rho : float
        Correlação entre os processos (-1 <= rho <= 1)
    dt : float
        Intervalo de tempo
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    Tuple[np.ndarray, np.ndarray]
        Dois arrays de incrementos correlacionados
    """
    if not -1 <= rho <= 1:
        raise ValueError(f"Correlação deve estar em [-1, 1], recebido: {rho}")
    
    if semente is not None:
        configurar_semente(semente)
    
    # Gerar incrementos independentes
    dZ1 = np.sqrt(dt) * np.random.randn(n_caminhos, n_passos)
    dZ2 = np.sqrt(dt) * np.random.randn(n_caminhos, n_passos)
    
    # Aplicar correlação via Cholesky
    dW1 = dZ1
    dW2 = rho * dZ1 + np.sqrt(1 - rho**2) * dZ2
    
    return dW1, dW2

def gerar_processos_multidimensionais(
    n_passos: int,
    n_caminhos: int = 1,
    matriz_correlacao: np.ndarray = None,
    dt: float = 1/252,
    semente: Optional[int] = None
) -> np.ndarray:
    """
    Gera múltiplos processos de Wiener correlacionados.
    
    Usa decomposição de Cholesky da matriz de correlação.
    
    Parâmetros:
    -----------
    n_passos : int
        Número de passos de tempo
    n_caminhos : int
        Número de trajetórias
    matriz_correlacao : np.ndarray
        Matriz de correlação (d x d)
    dt : float
        Intervalo de tempo
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    np.ndarray
        Array de shape (n_caminhos, n_passos, d) com incrementos
    """
    if matriz_correlacao is None:
        # Matriz identidade (processos independentes)
        d = 2
        matriz_correlacao = np.eye(d)
    else:
        d = matriz_correlacao.shape[0]
    
    if semente is not None:
        configurar_semente(semente)
    
    # Verificar se matriz é positiva semi-definida
    try:
        L = cholesky(matriz_correlacao, lower=True)
    except Exception:
        raise ValueError("Matriz de correlação deve ser positiva semi-definida")
    
    # Gerar incrementos independentes
    dZ = np.sqrt(dt) * np.random.randn(n_caminhos, n_passos, d)
    
    # Aplicar transformação de Cholesky
    dW = np.einsum('ijk,lk->ijl', dZ, L)
    
    return dW

# =============================================================================
# PONTE BROWNIANA
# =============================================================================

def gerar_ponte_browniana(
    n_passos: int,
    n_caminhos: int = 1,
    inicio: float = 0.0,
    fim: float = 0.0,
    T: float = 1.0,
    semente: Optional[int] = None
) -> np.ndarray:
    """
    Gera trajetórias de ponte Browniana.
    
    Ponte Browniana: processo de Wiener condicionado a terminar em valor específico.
    
    B_t = W_t - (t/T) * W_T + (t/T) * (fim - inicio) + inicio
    
    Parâmetros:
    -----------
    n_passos : int
        Número de passos de tempo
    n_caminhos : int
        Número de trajetórias
    inicio : float
        Valor inicial (B_0)
    fim : float
        Valor final (B_T)
    T : float
        Tempo final
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    np.ndarray
        Trajetórias da ponte Browniana
    """
    dt = T / n_passos
    
    # Gerar processo de Wiener
    W = gerar_processo_wiener(n_passos, n_caminhos, dt, 0.0, semente)
    
    # Converter para ponte Browniana
    t = np.linspace(0, T, n_passos + 1)
    W_T = W[:, -1:]  # Valor final de W
    
    B = W - (t / T) * W_T + (t / T) * (fim - inicio) + inicio
    
    return B

# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================

def calcular_variancia_teorica(t: float) -> float:
    """Calcula variância teórica do processo de Wiener no tempo t."""
    return t

def calcular_covariancia_teorica(s: float, t: float) -> float:
    """Calcula covariância teórica entre W_s e W_t."""
    return min(s, t)

def verificar_propriedades_wiener(
    W: np.ndarray,
    dt: float,
    tolerancia: float = 0.1
) -> dict:
    """
    Verifica propriedades estatísticas do processo de Wiener simulado.
    
    Retorna:
    --------
    dict com resultados da verificação
    """
    n_passos = W.shape[1] - 1
    n_caminhos = W.shape[0]
    
    # Calcular incrementos
    dW = np.diff(W, axis=1)
    
    # Propriedade 1: E[dW] = 0
    media_incrementos = np.mean(dW)
    
    # Propriedade 2: Var[dW] = dt
    variancia_incrementos = np.var(dW)
    
    # Propriedade 3: E[W_T] = 0
    media_final = np.mean(W[:, -1])
    
    # Propriedade 4: Var[W_T] = T
    T = n_passos * dt
    variancia_final = np.var(W[:, -1])
    
    resultados = {
        'media_incrementos': media_incrementos,
        'media_incrementos_ok': abs(media_incrementos) < tolerancia,
        'variancia_incrementos': variancia_incrementos,
        'variancia_incrementos_esperada': dt,
        'variancia_incrementos_ok': abs(variancia_incrementos - dt) < tolerancia * dt,
        'media_final': media_final,
        'media_final_ok': abs(media_final) < tolerancia,
        'variancia_final': variancia_final,
        'variancia_final_esperada': T,
        'variancia_final_ok': abs(variancia_final - T) < tolerancia * T
    }
    
    return resultados

print("✓ Módulo 04 - Processos de Wiener carregado com sucesso")
