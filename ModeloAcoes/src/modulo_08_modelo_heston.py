"""
Módulo 08 - Modelo de Heston
============================
Modelo de volatilidade estocástica de Heston (1993).

Autor: Luiz Tiago Wilcke

Equações Diferenciais Estocásticas:
dS_t = μ S_t dt + √v_t S_t dW_t^S
dv_t = κ(θ - v_t)dt + ξ√v_t dW_t^v

Onde:
- v_t: variância instantânea
- κ: velocidade de reversão à média
- θ: variância de longo prazo
- ξ: volatilidade da volatilidade
- ρ: correlação entre dW_t^S e dW_t^v
"""

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass

from .modulo_01_configuracao import (
    ParametrosHeston,
    PARAMETROS_HESTON,
    configurar_semente
)
from .modulo_04_processos_wiener import gerar_processos_correlacionados

# =============================================================================
# CLASSE DO MODELO HESTON
# =============================================================================

@dataclass
class ResultadoSimulacaoHeston:
    """Resultado da simulação Heston."""
    trajetorias_preco: np.ndarray     # Shape: (n_caminhos, n_passos + 1)
    trajetorias_variancia: np.ndarray # Shape: (n_caminhos, n_passos + 1)
    tempos: np.ndarray
    preco_inicial: float
    variancia_inicial: float
    parametros: ParametrosHeston

class ModeloHeston:
    """
    Modelo de volatilidade estocástica de Heston.
    
    dS_t = μ S_t dt + √v_t S_t dW_t^S
    dv_t = κ(θ - v_t)dt + ξ√v_t dW_t^v
    """
    
    def __init__(self, parametros: Optional[ParametrosHeston] = None):
        """
        Inicializa o modelo Heston.
        
        Parâmetros:
        -----------
        parametros : ParametrosHeston, opcional
            Parâmetros do modelo
        """
        self.parametros = parametros or ParametrosHeston()
        self.nome = "Heston (Volatilidade Estocástica)"
        
        # Verificar condição de Feller
        self._verificar_feller()
    
    def _verificar_feller(self) -> bool:
        """
        Verifica condição de Feller: 2κθ > ξ²
        
        Garante que variância permanece positiva.
        """
        p = self.parametros
        feller = 2 * p.kappa * p.theta > p.xi**2
        
        if not feller:
            import warnings
            warnings.warn(
                f"Condição de Feller não satisfeita: 2κθ = {2*p.kappa*p.theta:.4f} <= ξ² = {p.xi**2:.4f}. "
                "Variância pode se tornar negativa."
            )
        
        return feller
    
    def simular(
        self,
        S0: float,
        n_passos: int = 252,
        n_caminhos: int = 1000,
        T: float = 1.0,
        semente: Optional[int] = None,
        esquema: str = "milstein"
    ) -> ResultadoSimulacaoHeston:
        """
        Simula trajetórias do modelo Heston.
        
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
        esquema : str
            'euler', 'milstein', ou 'qe' (Quadratic Exponential)
            
        Retorna:
        --------
        ResultadoSimulacaoHeston
        """
        if semente is not None:
            configurar_semente(semente)
        
        dt = T / n_passos
        p = self.parametros
        
        if esquema == "qe":
            return self._simular_qe(S0, n_passos, n_caminhos, T, dt)
        
        # Gerar Brownianos correlacionados
        dW_S, dW_v = gerar_processos_correlacionados(
            n_passos, n_caminhos, p.rho, dt
        )
        
        # Arrays para trajetórias
        S = np.zeros((n_caminhos, n_passos + 1))
        v = np.zeros((n_caminhos, n_passos + 1))
        
        S[:, 0] = S0
        v[:, 0] = p.v0
        
        for t in range(n_passos):
            # Variância atual (trucada para evitar negativos)
            v_atual = np.maximum(v[:, t], 0)
            sqrt_v = np.sqrt(v_atual)
            
            if esquema == "euler":
                # Euler-Maruyama para variância
                v[:, t+1] = (v_atual + 
                            p.kappa * (p.theta - v_atual) * dt + 
                            p.xi * sqrt_v * dW_v[:, t])
                
                # Euler para preço (log-transformado para estabilidade)
                log_S = np.log(S[:, t])
                log_S_novo = (log_S + 
                             (p.mu - 0.5 * v_atual) * dt + 
                             sqrt_v * dW_S[:, t])
                S[:, t+1] = np.exp(log_S_novo)
                
            elif esquema == "milstein":
                # Milstein para variância (inclui termo de correção)
                v[:, t+1] = (v_atual + 
                            p.kappa * (p.theta - v_atual) * dt + 
                            p.xi * sqrt_v * dW_v[:, t] +
                            0.25 * p.xi**2 * (dW_v[:, t]**2 - dt))
                
                # Milstein para preço
                log_S = np.log(S[:, t])
                log_S_novo = (log_S + 
                             (p.mu - 0.5 * v_atual) * dt + 
                             sqrt_v * dW_S[:, t] +
                             0.5 * v_atual * (dW_S[:, t]**2 - dt))
                S[:, t+1] = np.exp(log_S_novo)
            
            # Garantir variância não-negativa (reflexão)
            v[:, t+1] = np.maximum(v[:, t+1], 0)
        
        tempos = np.linspace(0, T, n_passos + 1)
        
        return ResultadoSimulacaoHeston(
            trajetorias_preco=S,
            trajetorias_variancia=v,
            tempos=tempos,
            preco_inicial=S0,
            variancia_inicial=p.v0,
            parametros=p
        )
    
    def _simular_qe(
        self,
        S0: float,
        n_passos: int,
        n_caminhos: int,
        T: float,
        dt: float
    ) -> ResultadoSimulacaoHeston:
        """
        Esquema Quadratic-Exponential de Andersen (2008).
        
        Mais preciso para simulação de Heston.
        """
        p = self.parametros
        
        # Parâmetros do esquema QE
        psi_c = 1.5  # Limiar para escolha do esquema
        
        # Arrays
        S = np.zeros((n_caminhos, n_passos + 1))
        v = np.zeros((n_caminhos, n_passos + 1))
        
        S[:, 0] = S0
        v[:, 0] = p.v0
        
        for t in range(n_passos):
            v_atual = v[:, t]
            
            # Momentos condicionais de v_{t+1}
            exp_kappa_dt = np.exp(-p.kappa * dt)
            m = p.theta + (v_atual - p.theta) * exp_kappa_dt
            s2 = (v_atual * p.xi**2 * exp_kappa_dt / p.kappa * (1 - exp_kappa_dt) +
                  p.theta * p.xi**2 / (2 * p.kappa) * (1 - exp_kappa_dt)**2)
            
            psi = s2 / (m**2 + 1e-10)
            
            # Gerar v_{t+1}
            U = np.random.uniform(size=n_caminhos)
            
            # Máscara para os dois regimes
            regime_exp = psi <= psi_c
            
            # Regime exponencial (psi pequeno)
            b2 = 2 / psi[regime_exp] - 1 + np.sqrt(2 / psi[regime_exp] * (2 / psi[regime_exp] - 1))
            b2 = np.maximum(b2, 0)
            a = m[regime_exp] / (1 + b2)
            
            Z = np.random.randn(np.sum(regime_exp))
            v[regime_exp, t+1] = a * (np.sqrt(b2) + Z)**2
            
            # Regime quadrático (psi grande)
            regime_quad = ~regime_exp
            p_switch = (psi[regime_quad] - 1) / (psi[regime_quad] + 1)
            beta = (1 - p_switch) / (m[regime_quad] + 1e-10)
            
            # Inversão de U
            v[regime_quad, t+1] = np.where(
                U[regime_quad] <= p_switch,
                0,
                np.log((1 - p_switch) / (1 - U[regime_quad])) / beta
            )
            
            v[:, t+1] = np.maximum(v[:, t+1], 0)
            
            # Simular preço
            dW_S = np.sqrt(dt) * np.random.randn(n_caminhos)
            dW_v = p.rho * dW_S + np.sqrt(1 - p.rho**2) * np.sqrt(dt) * np.random.randn(n_caminhos)
            
            # Integral de variância (aproximação)
            v_integral = 0.5 * (v[:, t] + v[:, t+1]) * dt
            
            log_S = np.log(S[:, t])
            log_S_novo = (log_S + 
                         p.mu * dt - 0.5 * v_integral +
                         p.rho / p.xi * (v[:, t+1] - v[:, t] - p.kappa * p.theta * dt + p.kappa * v_integral) +
                         np.sqrt((1 - p.rho**2) * v_integral) * np.random.randn(n_caminhos))
            
            S[:, t+1] = np.exp(log_S_novo)
        
        tempos = np.linspace(0, T, n_passos + 1)
        
        return ResultadoSimulacaoHeston(
            trajetorias_preco=S,
            trajetorias_variancia=v,
            tempos=tempos,
            preco_inicial=S0,
            variancia_inicial=p.v0,
            parametros=p
        )
    
    def calcular_variancia_longo_prazo(self) -> float:
        """Retorna variância de longo prazo θ."""
        return self.parametros.theta
    
    def calcular_volatilidade_longo_prazo(self) -> float:
        """Retorna volatilidade de longo prazo √θ."""
        return np.sqrt(self.parametros.theta)

# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================

def calibrar_heston_momentos(
    retornos: np.ndarray,
    dt: float = 1/252
) -> ParametrosHeston:
    """
    Calibração aproximada do modelo Heston usando método dos momentos.
    
    Parâmetros:
    -----------
    retornos : np.ndarray
        Retornos log
    dt : float
        Intervalo de tempo
        
    Retorna:
    --------
    ParametrosHeston
    """
    # Estimar volatilidade realizada rolling
    vol_realizada = np.abs(retornos)
    
    # Estimativas básicas
    mu = np.mean(retornos) / dt
    
    # Variância da volatilidade
    var_vol = np.var(vol_realizada)
    media_vol = np.mean(vol_realizada)
    
    # Autocorrelação da volatilidade para estimar kappa
    from scipy.stats import pearsonr
    if len(vol_realizada) > 1:
        autocorr, _ = pearsonr(vol_realizada[:-1], vol_realizada[1:])
        kappa = -np.log(max(autocorr, 0.01)) / dt
    else:
        kappa = 2.0
    
    # Parâmetros estimados
    theta = media_vol**2  # Variância de longo prazo
    v0 = vol_realizada[-1]**2  # Variância inicial
    xi = np.sqrt(var_vol) * 2  # Vol of vol
    
    # Correlação (usando proxy)
    rho = -0.7  # Valor típico para ações
    
    return ParametrosHeston(
        mu=mu,
        v0=max(v0, 0.001),
        kappa=max(kappa, 0.1),
        theta=max(theta, 0.001),
        xi=max(xi, 0.01),
        rho=rho
    )

print("✓ Módulo 08 - Modelo Heston carregado com sucesso")
