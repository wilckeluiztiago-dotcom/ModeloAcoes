"""
Módulo 09 - Modelo de Merton (Jump-Diffusion)
=============================================
Modelo de Jump-Diffusion de Merton (1976).

Autor: Luiz Tiago Wilcke

Equação Diferencial Estocástica:
dS_t = (μ - λk̄)S_t dt + σ S_t dW_t + S_t dJ_t

Onde:
- dJ_t: processo de Poisson composto
- λ: intensidade dos saltos
- k̄ = E[exp(Y) - 1]: média dos tamanhos de salto
- Y ~ N(μ_J, σ_J²): log do tamanho do salto
"""

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass

from .modulo_01_configuracao import (
    ParametrosMerton,
    PARAMETROS_MERTON,
    configurar_semente
)
from .modulo_04_processos_wiener import gerar_incrementos_wiener
from .modulo_06_processos_salto import (
    gerar_incrementos_poisson,
    gerar_tamanhos_salto_lognormal,
    calcular_compensador_saltos
)

# =============================================================================
# CLASSE DO MODELO MERTON
# =============================================================================

@dataclass
class ResultadoSimulacaoMerton:
    """Resultado da simulação Merton."""
    trajetorias: np.ndarray           # Shape: (n_caminhos, n_passos + 1)
    tempos: np.ndarray
    preco_inicial: float
    parametros: ParametrosMerton
    contagem_saltos: np.ndarray       # Número de saltos por caminho
    localizacao_saltos: list          # Lista de índices de saltos

class ModeloMerton:
    """
    Modelo Jump-Diffusion de Merton.
    
    dS_t = (μ - λk̄)S_t dt + σ S_t dW_t + S_t (exp(Y) - 1) dN_t
    """
    
    def __init__(self, parametros: Optional[ParametrosMerton] = None):
        """
        Inicializa o modelo Merton.
        
        Parâmetros:
        -----------
        parametros : ParametrosMerton, opcional
            Parâmetros do modelo
        """
        self.parametros = parametros or ParametrosMerton()
        self.nome = "Merton (Jump-Diffusion)"
        
        # Calcular compensador
        self._k_barra = calcular_compensador_saltos(
            self.parametros.lambda_salto,
            self.parametros.mu_salto,
            self.parametros.sigma_salto
        )
    
    def simular(
        self,
        S0: float,
        n_passos: int = 252,
        n_caminhos: int = 1000,
        T: float = 1.0,
        semente: Optional[int] = None
    ) -> ResultadoSimulacaoMerton:
        """
        Simula trajetórias do modelo Merton.
        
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
        ResultadoSimulacaoMerton
        """
        if semente is not None:
            configurar_semente(semente)
        
        dt = T / n_passos
        p = self.parametros
        
        # Drift compensado
        mu_comp = p.mu - p.lambda_salto * self._k_barra
        
        # Gerar incrementos de Wiener
        dW = gerar_incrementos_wiener(n_passos, n_caminhos, dt)
        
        # Gerar processo de Poisson (número de saltos em cada intervalo)
        dN = gerar_incrementos_poisson(
            n_passos, n_caminhos, p.lambda_salto, dt
        )
        
        # Array para trajetórias
        S = np.zeros((n_caminhos, n_passos + 1))
        S[:, 0] = S0
        
        contagem_saltos = np.zeros(n_caminhos)
        localizacao_saltos = [[] for _ in range(n_caminhos)]
        
        for t in range(n_passos):
            # Componente de difusão
            log_difusao = (mu_comp - 0.5 * p.sigma**2) * dt + p.sigma * dW[:, t]
            
            # Componente de salto
            log_salto = np.zeros(n_caminhos)
            
            for i in range(n_caminhos):
                n_saltos = int(dN[i, t])
                if n_saltos > 0:
                    # Gerar tamanhos de salto
                    tamanhos = gerar_tamanhos_salto_lognormal(
                        n_saltos, p.mu_salto, p.sigma_salto
                    )
                    # Soma dos log(1 + J)
                    log_salto[i] = np.sum(np.log(1 + tamanhos))
                    contagem_saltos[i] += n_saltos
                    localizacao_saltos[i].append(t)
            
            # Atualizar preço
            log_S = np.log(S[:, t])
            log_S_novo = log_S + log_difusao + log_salto
            S[:, t+1] = np.exp(log_S_novo)
        
        tempos = np.linspace(0, T, n_passos + 1)
        
        return ResultadoSimulacaoMerton(
            trajetorias=S,
            tempos=tempos,
            preco_inicial=S0,
            parametros=p,
            contagem_saltos=contagem_saltos,
            localizacao_saltos=localizacao_saltos
        )
    
    def simular_rapido(
        self,
        S0: float,
        n_passos: int = 252,
        n_caminhos: int = 1000,
        T: float = 1.0,
        semente: Optional[int] = None
    ) -> np.ndarray:
        """
        Versão vetorizada mais rápida (menos precisa para estatísticas de salto).
        """
        if semente is not None:
            configurar_semente(semente)
        
        dt = T / n_passos
        p = self.parametros
        
        mu_comp = p.mu - p.lambda_salto * self._k_barra
        
        # Gerar todos os componentes de uma vez
        dW = np.sqrt(dt) * np.random.randn(n_caminhos, n_passos)
        dN = np.random.poisson(p.lambda_salto * dt, (n_caminhos, n_passos))
        
        # Tamanhos de salto (um por potencial salto)
        max_saltos = int(p.lambda_salto * T * 10)  # Margem de segurança
        todos_saltos = gerar_tamanhos_salto_lognormal(
            n_caminhos * n_passos * max_saltos,
            p.mu_salto, p.sigma_salto
        ).reshape(n_caminhos, n_passos, max_saltos)
        
        # Log-incrementos
        log_incrementos = (mu_comp - 0.5 * p.sigma**2) * dt + p.sigma * dW
        
        # Adicionar saltos
        for i in range(n_caminhos):
            for t in range(n_passos):
                n = dN[i, t]
                if n > 0:
                    tamanhos = todos_saltos[i, t, :min(n, max_saltos)]
                    log_incrementos[i, t] += np.sum(np.log(1 + tamanhos))
        
        # Soma cumulativa
        log_precos = np.zeros((n_caminhos, n_passos + 1))
        log_precos[:, 0] = np.log(S0)
        log_precos[:, 1:] = np.log(S0) + np.cumsum(log_incrementos, axis=1)
        
        return np.exp(log_precos)
    
    def calcular_momentos(self, t: float) -> dict:
        """
        Calcula momentos teóricos da distribuição.
        """
        p = self.parametros
        
        # E[exp(Y)]
        E_exp_Y = np.exp(p.mu_salto + 0.5 * p.sigma_salto**2)
        
        # E[S_t] (sob medida real)
        media = np.exp(p.mu * t)
        
        return {
            'media_teorica': media,
            'compensador_k_barra': self._k_barra,
            'E_exp_Y': E_exp_Y
        }

# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================

def calibrar_merton(
    retornos: np.ndarray,
    threshold: float = 3.0,
    dt: float = 1/252
) -> ParametrosMerton:
    """
    Calibra parâmetros do modelo Merton.
    
    Parâmetros:
    -----------
    retornos : np.ndarray
        Retornos log
    threshold : float
        Threshold para detecção de saltos (em desvios padrão)
    dt : float
        Intervalo de tempo
        
    Retorna:
    --------
    ParametrosMerton
    """
    from .modulo_06_processos_salto import estimar_parametros_salto
    
    # Detectar saltos
    param_saltos = estimar_parametros_salto(retornos, threshold)
    
    # Separar retornos normais (sem saltos)
    sigma = np.std(retornos)
    limite = threshold * sigma
    retornos_normais = retornos[np.abs(retornos) <= limite]
    
    # Parâmetros de difusão
    mu = np.mean(retornos) / dt
    sigma_difusao = np.std(retornos_normais) / np.sqrt(dt)
    
    return ParametrosMerton(
        mu=mu,
        sigma=sigma_difusao,
        lambda_salto=param_saltos['intensidade'],
        mu_salto=param_saltos['mu_salto'],
        sigma_salto=param_saltos['sigma_salto']
    )

print("✓ Módulo 09 - Modelo Merton carregado com sucesso")
