"""
Módulo 15 - Métodos Numéricos
=============================
Implementação de métodos numéricos para resolução de SDEs.

Autor: Luiz Tiago Wilcke

Métodos implementados:
1. Euler-Maruyama
2. Milstein
3. θ-Scheme (inclui Crank-Nicolson)
"""

import numpy as np
from typing import Callable, Optional, Tuple
from enum import Enum

from .modulo_01_configuracao import ConfiguracaoNumerica, CONFIGURACAO_NUMERICA

# =============================================================================
# ENUMERAÇÃO DE MÉTODOS
# =============================================================================

class MetodoNumerico(Enum):
    EULER_MARUYAMA = "euler"
    MILSTEIN = "milstein"
    THETA = "theta"
    RUNGE_KUTTA = "rk"

# =============================================================================
# EULER-MARUYAMA
# =============================================================================

def euler_maruyama(
    drift: Callable[[float, float], float],
    difusao: Callable[[float, float], float],
    X0: float,
    T: float,
    n_passos: int,
    n_caminhos: int = 1,
    semente: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Método de Euler-Maruyama para SDEs.
    
    dX_t = a(t, X_t)dt + b(t, X_t)dW_t
    
    Discretização:
    X_{n+1} = X_n + a(t_n, X_n)Δt + b(t_n, X_n)ΔW_n
    
    Parâmetros:
    -----------
    drift : Callable
        Função de drift a(t, x)
    difusao : Callable
        Função de difusão b(t, x)
    X0 : float
        Condição inicial
    T : float
        Tempo final
    n_passos : int
        Número de passos
    n_caminhos : int
        Número de trajetórias
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    Tuple[np.ndarray, np.ndarray]
        (tempos, trajetórias)
    """
    if semente is not None:
        np.random.seed(semente)
    
    dt = T / n_passos
    sqrt_dt = np.sqrt(dt)
    
    tempos = np.linspace(0, T, n_passos + 1)
    X = np.zeros((n_caminhos, n_passos + 1))
    X[:, 0] = X0
    
    for n in range(n_passos):
        t = tempos[n]
        dW = sqrt_dt * np.random.randn(n_caminhos)
        
        X[:, n+1] = (X[:, n] + 
                    drift(t, X[:, n]) * dt + 
                    difusao(t, X[:, n]) * dW)
    
    return tempos, X

# =============================================================================
# MILSTEIN
# =============================================================================

def milstein(
    drift: Callable[[float, float], float],
    difusao: Callable[[float, float], float],
    d_difusao: Callable[[float, float], float],  # Derivada de b em relação a x
    X0: float,
    T: float,
    n_passos: int,
    n_caminhos: int = 1,
    semente: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Método de Milstein para SDEs.
    
    Discretização:
    X_{n+1} = X_n + a(t_n, X_n)Δt + b(t_n, X_n)ΔW_n 
              + 0.5 * b(t_n, X_n) * b'(t_n, X_n) * (ΔW_n² - Δt)
    
    Oferece convergência forte de ordem 1.0 (vs 0.5 do Euler).
    
    Parâmetros:
    -----------
    drift : Callable
        Função de drift a(t, x)
    difusao : Callable
        Função de difusão b(t, x)
    d_difusao : Callable
        Derivada de b em x: ∂b/∂x(t, x)
    X0 : float
        Condição inicial
    T : float
        Tempo final
    n_passos : int
        Número de passos
    n_caminhos : int
        Número de trajetórias
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    Tuple[np.ndarray, np.ndarray]
        (tempos, trajetórias)
    """
    if semente is not None:
        np.random.seed(semente)
    
    dt = T / n_passos
    sqrt_dt = np.sqrt(dt)
    
    tempos = np.linspace(0, T, n_passos + 1)
    X = np.zeros((n_caminhos, n_passos + 1))
    X[:, 0] = X0
    
    for n in range(n_passos):
        t = tempos[n]
        dW = sqrt_dt * np.random.randn(n_caminhos)
        
        a = drift(t, X[:, n])
        b = difusao(t, X[:, n])
        db = d_difusao(t, X[:, n])
        
        # Termo de correção de Milstein
        correcao = 0.5 * b * db * (dW**2 - dt)
        
        X[:, n+1] = X[:, n] + a * dt + b * dW + correcao
    
    return tempos, X

# =============================================================================
# θ-SCHEME
# =============================================================================

def theta_scheme(
    drift: Callable[[float, float], float],
    difusao: Callable[[float, float], float],
    X0: float,
    T: float,
    n_passos: int,
    n_caminhos: int = 1,
    theta: float = 0.5,
    semente: Optional[int] = None,
    max_iter: int = 100,
    tolerancia: float = 1e-8
) -> Tuple[np.ndarray, np.ndarray]:
    """
    θ-Scheme para SDEs.
    
    Discretização implícita parcial:
    X_{n+1} = X_n + [(1-θ)a(t_n, X_n) + θa(t_{n+1}, X_{n+1})]Δt + b(t_n, X_n)ΔW_n
    
    Casos especiais:
    - θ = 0: Euler-Maruyama explícito
    - θ = 0.5: Crank-Nicolson (segunda ordem em drift)
    - θ = 1: Totalmente implícito
    
    Parâmetros:
    -----------
    drift : Callable
        Função de drift a(t, x)
    difusao : Callable
        Função de difusão b(t, x)
    X0 : float
        Condição inicial
    T : float
        Tempo final
    n_passos : int
        Número de passos
    n_caminhos : int
        Número de trajetórias
    theta : float
        Parâmetro de implicitação [0, 1]
    semente : int, opcional
        Semente aleatória
    max_iter : int
        Máximo de iterações para solver implícito
    tolerancia : float
        Tolerância para convergência
        
    Retorna:
    --------
    Tuple[np.ndarray, np.ndarray]
        (tempos, trajetórias)
    """
    if semente is not None:
        np.random.seed(semente)
    
    dt = T / n_passos
    sqrt_dt = np.sqrt(dt)
    
    tempos = np.linspace(0, T, n_passos + 1)
    X = np.zeros((n_caminhos, n_passos + 1))
    X[:, 0] = X0
    
    for n in range(n_passos):
        t_n = tempos[n]
        t_n1 = tempos[n + 1]
        dW = sqrt_dt * np.random.randn(n_caminhos)
        
        X_n = X[:, n]
        b_n = difusao(t_n, X_n)
        
        # Parte explícita
        rhs = X_n + (1 - theta) * drift(t_n, X_n) * dt + b_n * dW
        
        if theta == 0:
            # Totalmente explícito
            X[:, n+1] = rhs
        else:
            # Resolver implicitamente via iteração de ponto fixo
            X_guess = rhs  # Estimativa inicial
            
            for _ in range(max_iter):
                X_novo = rhs + theta * drift(t_n1, X_guess) * dt
                
                if np.max(np.abs(X_novo - X_guess)) < tolerancia:
                    break
                
                X_guess = X_novo
            
            X[:, n+1] = X_novo
    
    return tempos, X

# =============================================================================
# FUNÇÕES PARA MODELOS ESPECÍFICOS
# =============================================================================

def resolver_gbm(
    S0: float,
    mu: float,
    sigma: float,
    T: float,
    n_passos: int,
    n_caminhos: int = 1,
    metodo: str = "milstein",
    semente: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resolve GBM usando método especificado.
    
    dS_t = μS_t dt + σS_t dW_t
    """
    def drift(t, S):
        return mu * S
    
    def difusao(t, S):
        return sigma * S
    
    def d_difusao(t, S):
        return sigma  # ∂(σS)/∂S = σ
    
    if metodo == "euler":
        return euler_maruyama(drift, difusao, S0, T, n_passos, n_caminhos, semente)
    elif metodo == "milstein":
        return milstein(drift, difusao, d_difusao, S0, T, n_passos, n_caminhos, semente)
    elif metodo == "theta":
        return theta_scheme(drift, difusao, S0, T, n_passos, n_caminhos, 0.5, semente)
    else:
        raise ValueError(f"Método desconhecido: {metodo}")

def comparar_metodos(
    S0: float,
    mu: float,
    sigma: float,
    T: float,
    n_passos: int,
    n_caminhos: int = 1000,
    semente: int = 42
) -> dict:
    """
    Compara diferentes métodos numéricos para GBM.
    
    Retorna:
    --------
    dict com resultados de cada método
    """
    resultados = {}
    
    # Solução analítica (para comparação)
    np.random.seed(semente)
    dt = T / n_passos
    
    # Euler
    np.random.seed(semente)
    t_e, S_e = resolver_gbm(S0, mu, sigma, T, n_passos, n_caminhos, "euler", semente)
    resultados['euler'] = {
        'media_final': np.mean(S_e[:, -1]),
        'std_final': np.std(S_e[:, -1])
    }
    
    # Milstein
    np.random.seed(semente)
    t_m, S_m = resolver_gbm(S0, mu, sigma, T, n_passos, n_caminhos, "milstein", semente)
    resultados['milstein'] = {
        'media_final': np.mean(S_m[:, -1]),
        'std_final': np.std(S_m[:, -1])
    }
    
    # Theta (Crank-Nicolson)
    np.random.seed(semente)
    t_t, S_t = resolver_gbm(S0, mu, sigma, T, n_passos, n_caminhos, "theta", semente)
    resultados['theta'] = {
        'media_final': np.mean(S_t[:, -1]),
        'std_final': np.std(S_t[:, -1])
    }
    
    # Média teórica
    media_teorica = S0 * np.exp(mu * T)
    resultados['teorico'] = {
        'media_esperada': media_teorica
    }
    
    return resultados

# =============================================================================
# ANÁLISE DE CONVERGÊNCIA
# =============================================================================

def analise_convergencia(
    S0: float,
    mu: float,
    sigma: float,
    T: float,
    lista_n_passos: list = [10, 20, 50, 100, 200, 500],
    n_caminhos: int = 1000,
    semente: int = 42
) -> dict:
    """
    Analisa convergência dos métodos numéricos.
    """
    erros_euler = []
    erros_milstein = []
    
    # Referência: muitos passos
    np.random.seed(semente)
    _, S_ref = resolver_gbm(S0, mu, sigma, T, 2000, n_caminhos, "milstein", semente)
    media_ref = np.mean(S_ref[:, -1])
    
    for n in lista_n_passos:
        np.random.seed(semente)
        _, S_e = resolver_gbm(S0, mu, sigma, T, n, n_caminhos, "euler", semente)
        
        np.random.seed(semente)
        _, S_m = resolver_gbm(S0, mu, sigma, T, n, n_caminhos, "milstein", semente)
        
        erros_euler.append(abs(np.mean(S_e[:, -1]) - media_ref))
        erros_milstein.append(abs(np.mean(S_m[:, -1]) - media_ref))
    
    return {
        'n_passos': lista_n_passos,
        'erros_euler': erros_euler,
        'erros_milstein': erros_milstein
    }

print("✓ Módulo 15 - Métodos Numéricos carregado com sucesso")
