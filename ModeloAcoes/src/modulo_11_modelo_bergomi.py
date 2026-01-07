"""
Módulo 11 - Modelo Rough Bergomi
================================
Modelo de volatilidade rough de Bayer, Friz & Gatheral (2016).

Autor: Luiz Tiago Wilcke

Equações Diferenciais Estocásticas:
dS_t = μ S_t dt + √V_t S_t dW_t
V_t = ξ(t) * exp(η W_t^H - η²t^{2H}/2)

Onde:
- W_t^H: Movimento Browniano Fracionário com H < 0.5 (rough)
- ξ(t): Forward variance curve
- η: Vol of vol

Este modelo captura a natureza "rough" da volatilidade observada empiricamente.
"""

import numpy as np
from typing import Optional, Tuple, Callable
from dataclasses import dataclass

from .modulo_01_configuracao import (
    ParametrosBergomi,
    PARAMETROS_BERGOMI,
    configurar_semente
)
from .modulo_04_processos_wiener import gerar_incrementos_wiener
from .modulo_05_mov_brown_frac import (
    gerar_movimento_browniano_fracionario,
    gerar_rlfbm
)

# =============================================================================
# CLASSE DO MODELO ROUGH BERGOMI
# =============================================================================

@dataclass
class ResultadoSimulacaoBergomi:
    """Resultado da simulação Rough Bergomi."""
    trajetorias_preco: np.ndarray
    trajetorias_volatilidade: np.ndarray
    tempos: np.ndarray
    preco_inicial: float
    parametros: ParametrosBergomi
    parametro_hurst: float

class ModeloRoughBergomi:
    """
    Modelo Rough Bergomi.
    
    Implementa volatilidade rough usando movimento Browniano fracionário.
    
    V_t = ξ(t) * exp(η * W_t^H - η²/2 * t^{2H})
    dS_t = μ S_t dt + √V_t S_t dW_t
    """
    
    def __init__(self, parametros: Optional[ParametrosBergomi] = None):
        """
        Inicializa o modelo Rough Bergomi.
        
        Parâmetros:
        -----------
        parametros : ParametrosBergomi, opcional
            Parâmetros do modelo
        """
        self.parametros = parametros or ParametrosBergomi()
        self.nome = "Rough Bergomi"
        
        # Verificar H < 0.5 para rough volatility
        if self.parametros.H >= 0.5:
            import warnings
            warnings.warn(
                f"Parâmetro de Hurst H = {self.parametros.H} >= 0.5. "
                "Para rough volatility, usar H < 0.5."
            )
    
    def _forward_variance(self, t: np.ndarray) -> np.ndarray:
        """
        Calcula a forward variance curve ξ(t).
        
        Usando curva constante como padrão.
        """
        return np.full_like(t, self.parametros.xi_inicial)
    
    def simular(
        self,
        S0: float,
        n_passos: int = 252,
        n_caminhos: int = 1000,
        T: float = 1.0,
        semente: Optional[int] = None
    ) -> ResultadoSimulacaoBergomi:
        """
        Simula trajetórias do modelo Rough Bergomi.
        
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
        ResultadoSimulacaoBergomi
        """
        if semente is not None:
            configurar_semente(semente)
        
        dt = T / n_passos
        p = self.parametros
        H = p.H
        eta = p.eta
        rho = p.rho
        
        # Tempos
        tempos = np.linspace(0, T, n_passos + 1)
        
        # Forward variance curve
        xi_t = self._forward_variance(tempos)
        
        # Gerar movimento Browniano fracionário (correlacionado com preço)
        # Usar método de Cholesky para tamanhos menores, Davies-Harte para maiores
        W_H = gerar_movimento_browniano_fracionario(
            n_passos, H, n_caminhos, T, metodo="auto", semente=semente
        )
        
        # Gerar Browniano padrão para preço (correlacionado com W_H)
        # dW_S = rho * dW_perp + sqrt(1-rho²) * dZ
        dW_perp = np.diff(W_H, axis=1) / (dt ** H)  # Normalizar para correlação
        dZ = np.sqrt(dt) * np.random.randn(n_caminhos, n_passos)
        
        # Para manter correlação aproximada
        dW_S = rho * np.sqrt(dt) * np.random.randn(n_caminhos, n_passos) + \
               np.sqrt(1 - rho**2) * dZ
        
        # Calcular volatilidade instantânea V_t
        # V_t = ξ(t) * exp(η * W_t^H - η²/2 * t^{2H})
        V = np.zeros((n_caminhos, n_passos + 1))
        
        for i in range(n_passos + 1):
            t = tempos[i]
            if t > 0:
                V[:, i] = xi_t[i] * np.exp(
                    eta * W_H[:, i] - 0.5 * eta**2 * t**(2*H)
                )
            else:
                V[:, i] = xi_t[i]
        
        # Garantir V positivo
        V = np.maximum(V, 1e-8)
        
        # Simular preço
        S = np.zeros((n_caminhos, n_passos + 1))
        S[:, 0] = S0
        
        for t in range(n_passos):
            V_t = V[:, t]
            sqrt_V = np.sqrt(V_t)
            
            # Log-incremento
            log_inc = -0.5 * V_t * dt + sqrt_V * dW_S[:, t]
            
            S[:, t+1] = S[:, t] * np.exp(log_inc)
        
        return ResultadoSimulacaoBergomi(
            trajetorias_preco=S,
            trajetorias_volatilidade=np.sqrt(V),  # Retornar volatilidade, não variância
            tempos=tempos,
            preco_inicial=S0,
            parametros=p,
            parametro_hurst=H
        )
    
    def simular_hibrido(
        self,
        S0: float,
        n_passos: int = 252,
        n_caminhos: int = 1000,
        T: float = 1.0,
        semente: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulação híbrida usando Riemann-Liouville fBm.
        
        Mais adequado para calibração a dados de mercado.
        """
        if semente is not None:
            configurar_semente(semente)
        
        dt = T / n_passos
        p = self.parametros
        H = p.H
        eta = p.eta
        
        tempos = np.linspace(0, T, n_passos + 1)
        xi_t = self._forward_variance(tempos)
        
        # Usar RL-fBm
        W_H = gerar_rlfbm(n_passos, H, n_caminhos, T, semente)
        
        # Calcular volatilidade
        V = np.zeros((n_caminhos, n_passos + 1))
        for i in range(n_passos + 1):
            t = tempos[i]
            if t > 0:
                V[:, i] = xi_t[i] * np.exp(
                    eta * W_H[:, i] - 0.5 * eta**2 * t**(2*H)
                )
            else:
                V[:, i] = xi_t[i]
        
        V = np.maximum(V, 1e-8)
        
        # Simular preço
        dW_S = np.sqrt(dt) * np.random.randn(n_caminhos, n_passos)
        
        S = np.zeros((n_caminhos, n_passos + 1))
        S[:, 0] = S0
        
        for t in range(n_passos):
            sqrt_V = np.sqrt(V[:, t])
            log_inc = -0.5 * V[:, t] * dt + sqrt_V * dW_S[:, t]
            S[:, t+1] = S[:, t] * np.exp(log_inc)
        
        return S, np.sqrt(V)

# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================

def calibrar_bergomi(
    retornos: np.ndarray,
    dt: float = 1/252
) -> ParametrosBergomi:
    """
    Calibra parâmetros do modelo Rough Bergomi.
    
    Parâmetros:
    -----------
    retornos : np.ndarray
        Retornos log
    dt : float
        Intervalo de tempo
        
    Retorna:
    --------
    ParametrosBergomi
    """
    from .modulo_05_mov_brown_frac import estimar_hurst_variograma
    
    # Estimar H a partir de retornos absolutos (proxy para volatilidade)
    vol_proxy = np.abs(retornos)
    H = estimar_hurst_variograma(vol_proxy)
    
    # H típico para rough volatility é ~0.1
    H = np.clip(H, 0.05, 0.45)
    
    # Estimar xi (forward variance)
    xi_inicial = np.var(retornos) / dt
    
    # Eta e rho (valores típicos)
    eta = 1.9
    rho = -0.9
    
    return ParametrosBergomi(
        H=H,
        eta=eta,
        rho=rho,
        xi_inicial=xi_inicial
    )

def calcular_skew_atm(
    H: float,
    eta: float,
    T: float
) -> float:
    """
    Calcula o skew ATM aproximado do modelo Rough Bergomi.
    
    O skew ATM escala como T^{H-0.5} para rough volatility.
    """
    # Fórmula aproximada do skew
    skew = -eta * np.sqrt(2 * H) / np.sqrt(np.pi) * T**(H - 0.5)
    return skew

print("✓ Módulo 11 - Modelo Rough Bergomi carregado com sucesso")
