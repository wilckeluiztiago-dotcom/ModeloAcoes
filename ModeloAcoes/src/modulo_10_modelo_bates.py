"""
Módulo 10 - Modelo Bates
========================
Modelo Bates (1996) = Heston + Jump-Diffusion.

Autor: Luiz Tiago Wilcke

Equações Diferenciais Estocásticas:
dS_t = (μ - λk̄)S_t dt + √v_t S_t dW_t^S + S_t dJ_t
dv_t = κ(θ - v_t)dt + ξ√v_t dW_t^v

Combina:
- Volatilidade estocástica (Heston)
- Saltos no preço (Merton)
"""

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass

from .modulo_01_configuracao import (
    ParametrosBates,
    PARAMETROS_BATES,
    configurar_semente
)
from .modulo_04_processos_wiener import gerar_processos_correlacionados
from .modulo_06_processos_salto import (
    gerar_incrementos_poisson,
    gerar_tamanhos_salto_lognormal,
    calcular_compensador_saltos
)

# =============================================================================
# CLASSE DO MODELO BATES
# =============================================================================

@dataclass
class ResultadoSimulacaoBates:
    """Resultado da simulação Bates."""
    trajetorias_preco: np.ndarray
    trajetorias_variancia: np.ndarray
    tempos: np.ndarray
    preco_inicial: float
    variancia_inicial: float
    parametros: ParametrosBates
    contagem_saltos: np.ndarray

class ModeloBates:
    """
    Modelo Bates (Heston + Jumps).
    
    Combina volatilidade estocástica com saltos.
    """
    
    def __init__(self, parametros: Optional[ParametrosBates] = None):
        """
        Inicializa o modelo Bates.
        
        Parâmetros:
        -----------
        parametros : ParametrosBates, opcional
            Parâmetros do modelo
        """
        self.parametros = parametros or ParametrosBates()
        self.nome = "Bates (Heston + Jumps)"
        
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
    ) -> ResultadoSimulacaoBates:
        """
        Simula trajetórias do modelo Bates.
        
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
        ResultadoSimulacaoBates
        """
        if semente is not None:
            configurar_semente(semente)
        
        dt = T / n_passos
        p = self.parametros
        
        # Drift compensado
        mu_comp = p.mu - p.lambda_salto * self._k_barra
        
        # Gerar Brownianos correlacionados (para Heston)
        dW_S, dW_v = gerar_processos_correlacionados(
            n_passos, n_caminhos, p.rho, dt
        )
        
        # Gerar processo de Poisson (para saltos)
        dN = gerar_incrementos_poisson(
            n_passos, n_caminhos, p.lambda_salto, dt
        )
        
        # Arrays para trajetórias
        S = np.zeros((n_caminhos, n_passos + 1))
        v = np.zeros((n_caminhos, n_passos + 1))
        
        S[:, 0] = S0
        v[:, 0] = p.v0
        
        contagem_saltos = np.zeros(n_caminhos)
        
        for t in range(n_passos):
            # Variância atual
            v_atual = np.maximum(v[:, t], 0)
            sqrt_v = np.sqrt(v_atual)
            
            # Atualizar variância (esquema Milstein)
            v[:, t+1] = (v_atual + 
                        p.kappa * (p.theta - v_atual) * dt +
                        p.xi * sqrt_v * dW_v[:, t] +
                        0.25 * p.xi**2 * (dW_v[:, t]**2 - dt))
            v[:, t+1] = np.maximum(v[:, t+1], 0)
            
            # Componente de difusão do preço
            log_difusao = (mu_comp - 0.5 * v_atual) * dt + sqrt_v * dW_S[:, t]
            
            # Componente de salto
            log_salto = np.zeros(n_caminhos)
            
            for i in range(n_caminhos):
                n_saltos = int(dN[i, t])
                if n_saltos > 0:
                    tamanhos = gerar_tamanhos_salto_lognormal(
                        n_saltos, p.mu_salto, p.sigma_salto
                    )
                    log_salto[i] = np.sum(np.log(1 + tamanhos))
                    contagem_saltos[i] += n_saltos
            
            # Atualizar preço
            log_S = np.log(S[:, t])
            log_S_novo = log_S + log_difusao + log_salto
            S[:, t+1] = np.exp(log_S_novo)
        
        tempos = np.linspace(0, T, n_passos + 1)
        
        return ResultadoSimulacaoBates(
            trajetorias_preco=S,
            trajetorias_variancia=v,
            tempos=tempos,
            preco_inicial=S0,
            variancia_inicial=p.v0,
            parametros=p,
            contagem_saltos=contagem_saltos
        )
    
    def simular_vetorizado(
        self,
        S0: float,
        n_passos: int = 252,
        n_caminhos: int = 1000,
        T: float = 1.0,
        semente: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Versão vetorizada para simulação rápida.
        
        Retorna:
        --------
        Tuple[np.ndarray, np.ndarray]
            (trajetórias_preco, trajetórias_variancia)
        """
        if semente is not None:
            configurar_semente(semente)
        
        dt = T / n_passos
        p = self.parametros
        
        mu_comp = p.mu - p.lambda_salto * self._k_barra
        
        # Pré-gerar todos os números aleatórios
        Z1 = np.random.randn(n_caminhos, n_passos)
        Z2 = np.random.randn(n_caminhos, n_passos)
        U_poisson = np.random.poisson(p.lambda_salto * dt, (n_caminhos, n_passos))
        
        # Brownianos correlacionados
        dW_S = np.sqrt(dt) * Z1
        dW_v = np.sqrt(dt) * (p.rho * Z1 + np.sqrt(1 - p.rho**2) * Z2)
        
        # Arrays
        S = np.zeros((n_caminhos, n_passos + 1))
        v = np.zeros((n_caminhos, n_passos + 1))
        
        S[:, 0] = S0
        v[:, 0] = p.v0
        
        # Simular
        for t in range(n_passos):
            v_atual = np.maximum(v[:, t], 1e-8)
            sqrt_v = np.sqrt(v_atual)
            
            # Variância
            v[:, t+1] = np.maximum(
                v_atual + p.kappa * (p.theta - v_atual) * dt +
                p.xi * sqrt_v * dW_v[:, t] +
                0.25 * p.xi**2 * (dW_v[:, t]**2 - dt),
                0
            )
            
            # Log-incremento sem saltos
            log_inc = (mu_comp - 0.5 * v_atual) * dt + sqrt_v * dW_S[:, t]
            
            # Adicionar saltos
            n_saltos = U_poisson[:, t]
            mask = n_saltos > 0
            if np.any(mask):
                for i in np.where(mask)[0]:
                    tamanhos = np.random.normal(
                        p.mu_salto, p.sigma_salto, n_saltos[i]
                    )
                    log_inc[i] += np.sum(tamanhos)
            
            S[:, t+1] = S[:, t] * np.exp(log_inc)
        
        return S, v

# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================

def calibrar_bates(
    retornos: np.ndarray,
    threshold: float = 3.0,
    dt: float = 1/252
) -> ParametrosBates:
    """
    Calibra parâmetros do modelo Bates.
    """
    from .modulo_08_modelo_heston import calibrar_heston_momentos
    from .modulo_06_processos_salto import estimar_parametros_salto
    
    # Calibrar componente Heston
    param_heston = calibrar_heston_momentos(retornos, dt)
    
    # Calibrar componente de saltos
    param_saltos = estimar_parametros_salto(retornos, threshold)
    
    return ParametrosBates(
        mu=param_heston.mu,
        v0=param_heston.v0,
        kappa=param_heston.kappa,
        theta=param_heston.theta,
        xi=param_heston.xi,
        rho=param_heston.rho,
        lambda_salto=param_saltos['intensidade'],
        mu_salto=param_saltos['mu_salto'],
        sigma_salto=param_saltos['sigma_salto']
    )

print("✓ Módulo 10 - Modelo Bates carregado com sucesso")
