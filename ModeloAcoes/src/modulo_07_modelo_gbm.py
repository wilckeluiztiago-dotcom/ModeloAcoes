"""
Módulo 07 - Modelo GBM (Geometric Brownian Motion)
==================================================
Implementação do modelo clássico de Black-Scholes como baseline.

Autor: Luiz Tiago Wilcke

Equação Diferencial Estocástica:
dS_t = μ S_t dt + σ S_t dW_t

Solução Analítica:
S_t = S_0 * exp((μ - σ²/2)t + σW_t)
"""

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass

from .modulo_01_configuracao import (
    ParametrosGBM, 
    PARAMETROS_GBM,
    configurar_semente
)
from .modulo_04_processos_wiener import gerar_incrementos_wiener

# =============================================================================
# CLASSE DO MODELO GBM
# =============================================================================

@dataclass
class ResultadoSimulacaoGBM:
    """Resultado da simulação GBM."""
    trajetorias: np.ndarray      # Shape: (n_caminhos, n_passos + 1)
    tempos: np.ndarray           # Shape: (n_passos + 1,)
    preco_inicial: float
    parametros: ParametrosGBM
    
class ModeloGBM:
    """
    Modelo de Geometric Brownian Motion.
    
    dS_t = μ S_t dt + σ S_t dW_t
    """
    
    def __init__(self, parametros: Optional[ParametrosGBM] = None):
        """
        Inicializa o modelo GBM.
        
        Parâmetros:
        -----------
        parametros : ParametrosGBM, opcional
            Parâmetros do modelo (usa padrão se não fornecido)
        """
        self.parametros = parametros or ParametrosGBM()
        self.nome = "GBM (Geometric Brownian Motion)"
        
    def simular(
        self,
        S0: float,
        n_passos: int = 252,
        n_caminhos: int = 1000,
        T: float = 1.0,
        semente: Optional[int] = None
    ) -> ResultadoSimulacaoGBM:
        """
        Simula trajetórias do modelo GBM.
        
        Usa a solução exata (não Euler-Maruyama).
        
        Parâmetros:
        -----------
        S0 : float
            Preço inicial
        n_passos : int
            Número de passos de tempo
        n_caminhos : int
            Número de trajetórias
        T : float
            Tempo final (em anos)
        semente : int, opcional
            Semente aleatória
            
        Retorna:
        --------
        ResultadoSimulacaoGBM
        """
        if semente is not None:
            configurar_semente(semente)
            
        dt = T / n_passos
        mu = self.parametros.mu
        sigma = self.parametros.sigma
        
        # Gerar incrementos de Wiener
        dW = gerar_incrementos_wiener(n_passos, n_caminhos, dt)
        
        # Solução exata: S_t = S_0 * exp((μ - σ²/2)t + σW_t)
        # Incremental: S_{t+dt} = S_t * exp((μ - σ²/2)dt + σ*dW_t)
        
        drift = (mu - 0.5 * sigma**2) * dt
        difusao = sigma * dW
        
        # Log-retornos incrementais
        log_incrementos = drift + difusao
        
        # Soma cumulativa para log-preços
        log_precos = np.zeros((n_caminhos, n_passos + 1))
        log_precos[:, 0] = np.log(S0)
        log_precos[:, 1:] = np.log(S0) + np.cumsum(log_incrementos, axis=1)
        
        # Converter para preços
        trajetorias = np.exp(log_precos)
        
        # Vetor de tempos
        tempos = np.linspace(0, T, n_passos + 1)
        
        return ResultadoSimulacaoGBM(
            trajetorias=trajetorias,
            tempos=tempos,
            preco_inicial=S0,
            parametros=self.parametros
        )
    
    def simular_euler(
        self,
        S0: float,
        n_passos: int = 252,
        n_caminhos: int = 1000,
        T: float = 1.0,
        semente: Optional[int] = None
    ) -> np.ndarray:
        """
        Simula usando método de Euler-Maruyama (para comparação).
        
        dS_t ≈ μ S_t dt + σ S_t dW_t
        S_{t+dt} = S_t + μ S_t dt + σ S_t dW_t
        """
        if semente is not None:
            configurar_semente(semente)
            
        dt = T / n_passos
        mu = self.parametros.mu
        sigma = self.parametros.sigma
        
        dW = gerar_incrementos_wiener(n_passos, n_caminhos, dt)
        
        S = np.zeros((n_caminhos, n_passos + 1))
        S[:, 0] = S0
        
        for t in range(n_passos):
            S[:, t+1] = S[:, t] * (1 + mu * dt + sigma * dW[:, t])
        
        return S
    
    def calcular_preco_esperado(self, S0: float, t: float) -> float:
        """
        Calcula preço esperado no tempo t.
        
        E[S_t] = S_0 * exp(μt)
        """
        return S0 * np.exp(self.parametros.mu * t)
    
    def calcular_variancia(self, S0: float, t: float) -> float:
        """
        Calcula variância do preço no tempo t.
        
        Var[S_t] = S_0² * exp(2μt) * (exp(σ²t) - 1)
        """
        mu = self.parametros.mu
        sigma = self.parametros.sigma
        
        return S0**2 * np.exp(2 * mu * t) * (np.exp(sigma**2 * t) - 1)
    
    def calcular_intervalo_confianca(
        self,
        S0: float,
        t: float,
        nivel: float = 0.95
    ) -> Tuple[float, float]:
        """
        Calcula intervalo de confiança analítico.
        
        Como ln(S_t) ~ N(ln(S_0) + (μ - σ²/2)t, σ²t)
        """
        from scipy.stats import norm
        
        mu = self.parametros.mu
        sigma = self.parametros.sigma
        
        # Parâmetros da log-normal
        media_log = np.log(S0) + (mu - 0.5 * sigma**2) * t
        std_log = sigma * np.sqrt(t)
        
        # Quantis
        alpha = 1 - nivel
        z = norm.ppf(1 - alpha/2)
        
        limite_inferior = np.exp(media_log - z * std_log)
        limite_superior = np.exp(media_log + z * std_log)
        
        return (limite_inferior, limite_superior)

# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================

def calibrar_gbm(retornos: np.ndarray, dt: float = 1/252) -> ParametrosGBM:
    """
    Calibra parâmetros GBM a partir de retornos históricos.
    
    Parâmetros:
    -----------
    retornos : np.ndarray
        Retornos log diários
    dt : float
        Intervalo de tempo (fração de ano)
        
    Retorna:
    --------
    ParametrosGBM
    """
    # Estimação por máxima verossimilhança
    mu_diario = np.mean(retornos)
    sigma_diario = np.std(retornos)
    
    # Anualizar
    mu_anual = mu_diario / dt + 0.5 * (sigma_diario / np.sqrt(dt))**2
    sigma_anual = sigma_diario / np.sqrt(dt)
    
    return ParametrosGBM(mu=mu_anual, sigma=sigma_anual)

def simular_gbm_rapido(
    S0: float,
    mu: float,
    sigma: float,
    n_passos: int,
    n_caminhos: int,
    T: float = 1.0,
    semente: Optional[int] = None
) -> np.ndarray:
    """
    Função rápida para simular GBM sem criar objeto.
    """
    modelo = ModeloGBM(ParametrosGBM(mu=mu, sigma=sigma))
    resultado = modelo.simular(S0, n_passos, n_caminhos, T, semente)
    return resultado.trajetorias

print("✓ Módulo 07 - Modelo GBM carregado com sucesso")
