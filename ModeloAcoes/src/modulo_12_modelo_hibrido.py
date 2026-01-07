"""
Módulo 12 - Modelo Híbrido Estocástico Brasileiro (MHEB)
========================================================
Modelo inovador proposto combinando rough volatility, volatilidade 
estocástica e saltos.

Autor: Luiz Tiago Wilcke

EQUAÇÕES DIFERENCIAIS ESTOCÁSTICAS DO MHEB:

dS_t = (μ - λk̄)S_t dt + √V_t S_t dW_t^S + S_t dJ_t

dV_t = κ(θ - V_t)dt + ξ√V_t dW_t^v + η V_t dW_t^H

Onde:
- Componente Heston: volatilidade estocástica com reversão à média
- Componente Rough: perturbação fracionária na volatilidade (H < 0.5)
- Componente Merton: saltos no preço

Este modelo é especialmente calibrado para o mercado brasileiro (B3),
capturando:
1. Volatilidade persistente (Heston)
2. Comportamento rough (rápidas mudanças de volatilidade)
3. Saltos durante crises e eventos corporativos
"""

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass

from .modulo_01_configuracao import (
    ParametrosHibrido,
    PARAMETROS_HIBRIDO,
    configurar_semente
)
from .modulo_04_processos_wiener import gerar_processos_correlacionados
from .modulo_05_mov_brown_frac import gerar_rlfbm
from .modulo_06_processos_salto import (
    gerar_incrementos_poisson,
    gerar_tamanhos_salto_lognormal,
    calcular_compensador_saltos
)

# =============================================================================
# CLASSE DO MODELO HÍBRIDO
# =============================================================================

@dataclass
class ResultadoSimulacaoHibrido:
    """Resultado da simulação do Modelo Híbrido."""
    trajetorias_preco: np.ndarray
    trajetorias_volatilidade: np.ndarray
    tempos: np.ndarray
    preco_inicial: float
    parametros: ParametrosHibrido
    contagem_saltos: np.ndarray
    contribuicao_heston: np.ndarray    # Componente determinístico
    contribuicao_rough: np.ndarray     # Componente fracionário

class ModeloHibridoEstocasticoBrasileiro:
    """
    Modelo Híbrido Estocástico Brasileiro (MHEB).
    
    Combina:
    1. Volatilidade estocástica (Heston)
    2. Rough volatility (fBm com H < 0.5)
    3. Saltos (Merton)
    
    Equações:
    dS_t = (μ - λk̄)S_t dt + √V_t S_t dW_t^S + S_t dJ_t
    dV_t = κ(θ - V_t)dt + ξ√V_t dW_t^v + η V_t dW_t^H
    """
    
    def __init__(self, parametros: Optional[ParametrosHibrido] = None):
        """
        Inicializa o Modelo Híbrido.
        
        Parâmetros:
        -----------
        parametros : ParametrosHibrido, opcional
            Parâmetros do modelo
        """
        self.parametros = parametros or ParametrosHibrido()
        self.nome = "MHEB - Modelo Híbrido Estocástico Brasileiro"
        
        # Compensador dos saltos
        self._k_barra = calcular_compensador_saltos(
            self.parametros.lambda_salto,
            self.parametros.mu_salto,
            self.parametros.sigma_salto
        )
        
        self._validar_parametros()
    
    def _validar_parametros(self) -> None:
        """Valida parâmetros do modelo."""
        p = self.parametros
        
        # Verificar condição de Feller modificada
        feller = 2 * p.kappa * p.theta > p.xi**2
        if not feller:
            import warnings
            warnings.warn(
                "Condição de Feller não satisfeita. Volatilidade pode tornar-se negativa."
            )
        
        # Verificar H < 0.5 para rough
        if p.H >= 0.5:
            import warnings
            warnings.warn(
                f"H = {p.H} >= 0.5: não é rough volatility. Usar H < 0.5."
            )
    
    def simular(
        self,
        S0: float,
        n_passos: int = 252,
        n_caminhos: int = 1000,
        T: float = 1.0,
        semente: Optional[int] = None,
        retornar_componentes: bool = False
    ) -> ResultadoSimulacaoHibrido:
        """
        Simula trajetórias do Modelo Híbrido.
        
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
        retornar_componentes : bool
            Se True, retorna componentes individuais
            
        Retorna:
        --------
        ResultadoSimulacaoHibrido
        """
        if semente is not None:
            configurar_semente(semente)
        
        dt = T / n_passos
        p = self.parametros
        
        # Drift compensado pelos saltos
        mu_comp = p.mu - p.lambda_salto * self._k_barra
        
        # =================================================================
        # ETAPA 1: Gerar processos estocásticos
        # =================================================================
        
        # Brownianos correlacionados (preço e volatilidade)
        dW_S, dW_v = gerar_processos_correlacionados(
            n_passos, n_caminhos, p.rho_sv, dt
        )
        
        # Movimento Browniano fracionário (componente rough)
        W_H = gerar_rlfbm(
            n_passos, p.H, n_caminhos, T, semente
        )
        dW_H = np.diff(W_H, axis=1)
        
        # Processo de Poisson para saltos
        dN = gerar_incrementos_poisson(
            n_passos, n_caminhos, p.lambda_salto, dt
        )
        
        # =================================================================
        # ETAPA 2: Simular volatilidade
        # =================================================================
        
        V = np.zeros((n_caminhos, n_passos + 1))
        V[:, 0] = p.v0
        
        # Componentes para análise
        contrib_heston = np.zeros((n_caminhos, n_passos + 1))
        contrib_rough = np.zeros((n_caminhos, n_passos + 1))
        
        for t in range(n_passos):
            V_atual = np.maximum(V[:, t], 1e-8)
            sqrt_V = np.sqrt(V_atual)
            
            # Componente Heston (reversão à média + difusão)
            delta_heston = (
                p.kappa * (p.theta - V_atual) * dt +
                p.xi * sqrt_V * dW_v[:, t]
            )
            
            # Componente Rough (perturbação fracionária) - com estabilidade numérica
            # Limitar o fator de escala para evitar overflow
            fator_rough = np.clip(dt ** (p.H - 0.5), 1e-6, 1e3)
            delta_rough = p.eta * V_atual * dW_H[:, t] * fator_rough
            delta_rough = np.clip(delta_rough, -V_atual * 0.5, V_atual * 0.5)
            
            # Atualizar volatilidade
            V[:, t+1] = V_atual + delta_heston + delta_rough
            
            # Garantir positividade (reflexão) e limitar para estabilidade
            V[:, t+1] = np.clip(V[:, t+1], 1e-8, 10.0)
            
            # Registrar componentes
            contrib_heston[:, t+1] = delta_heston
            contrib_rough[:, t+1] = delta_rough
        
        # =================================================================
        # ETAPA 3: Simular preço
        # =================================================================
        
        S = np.zeros((n_caminhos, n_passos + 1))
        S[:, 0] = S0
        
        contagem_saltos = np.zeros(n_caminhos)
        
        for t in range(n_passos):
            V_t = np.clip(V[:, t], 1e-8, 10.0)
            sqrt_V = np.sqrt(V_t)
            
            # Componente de difusão
            log_difusao = (mu_comp - 0.5 * V_t) * dt + sqrt_V * dW_S[:, t]
            log_difusao = np.clip(log_difusao, -1.0, 1.0)  # Stability
            
            # Componente de salto
            log_salto = np.zeros(n_caminhos)
            
            for i in range(n_caminhos):
                n_saltos = int(dN[i, t])
                if n_saltos > 0:
                    tamanhos = gerar_tamanhos_salto_lognormal(
                        n_saltos, p.mu_salto, p.sigma_salto
                    )
                    log_salto[i] = np.sum(np.log(1 + np.clip(tamanhos, -0.99, 10)))
            
            # Atualizar preço
            log_S = np.log(np.maximum(S[:, t], 1e-10))
            log_S_novo = log_S + log_difusao + log_salto
            log_S_novo = np.clip(log_S_novo, -50, 50)  # Prevent overflow
            S[:, t+1] = np.exp(log_S_novo)
            
            # NaN check
            S[:, t+1] = np.where(np.isnan(S[:, t+1]), S[:, t], S[:, t+1])
            S[:, t+1] = np.where(np.isinf(S[:, t+1]), S[:, t], S[:, t+1])
        
        tempos = np.linspace(0, T, n_passos + 1)
        
        return ResultadoSimulacaoHibrido(
            trajetorias_preco=S,
            trajetorias_volatilidade=np.sqrt(V),
            tempos=tempos,
            preco_inicial=S0,
            parametros=p,
            contagem_saltos=contagem_saltos,
            contribuicao_heston=contrib_heston if retornar_componentes else None,
            contribuicao_rough=contrib_rough if retornar_componentes else None
        )
    
    def descrever_modelo(self) -> str:
        """Retorna descrição do modelo."""
        p = self.parametros
        
        descricao = f"""
        ╔══════════════════════════════════════════════════════════════════╗
        ║     MODELO HÍBRIDO ESTOCÁSTICO BRASILEIRO (MHEB)                 ║
        ╠══════════════════════════════════════════════════════════════════╣
        ║                                                                  ║
        ║  EQUAÇÕES DIFERENCIAIS ESTOCÁSTICAS:                             ║
        ║                                                                  ║
        ║  dS_t = (μ - λk̄)S_t dt + √V_t S_t dW_t^S + S_t dJ_t            ║
        ║                                                                  ║
        ║  dV_t = κ(θ - V_t)dt + ξ√V_t dW_t^v + η V_t dW_t^H              ║
        ║                                                                  ║
        ╠══════════════════════════════════════════════════════════════════╣
        ║  PARÂMETROS ATUAIS:                                              ║
        ║                                                                  ║
        ║  • Drift (μ): {p.mu:.4f}                                         ║
        ║  • Variância inicial (v₀): {p.v0:.4f}                            ║
        ║  • Velocidade reversão (κ): {p.kappa:.4f}                        ║
        ║  • Variância longo prazo (θ): {p.theta:.4f}                      ║
        ║  • Vol of vol Heston (ξ): {p.xi:.4f}                             ║
        ║  • Correlação preço-vol (ρ_sv): {p.rho_sv:.4f}                   ║
        ║  • Parâmetro Hurst (H): {p.H:.4f}                                ║
        ║  • Peso rough (η): {p.eta:.4f}                                   ║
        ║  • Intensidade saltos (λ): {p.lambda_salto:.4f}                  ║
        ║  • Média salto (μ_J): {p.mu_salto:.4f}                           ║
        ║  • Vol salto (σ_J): {p.sigma_salto:.4f}                          ║
        ║                                                                  ║
        ╠══════════════════════════════════════════════════════════════════╣
        ║  CARACTERÍSTICAS:                                                ║
        ║  • Captura clustering de volatilidade (Heston)                   ║
        ║  • Modela comportamento rough (H < 0.5)                          ║
        ║  • Incorpora saltos para crises e eventos                        ║
        ║  • Calibrado para mercado brasileiro (B3)                        ║
        ╚══════════════════════════════════════════════════════════════════╝
        """
        return descricao

# =============================================================================
# FUNÇÕES DE CALIBRAÇÃO
# =============================================================================

def calibrar_modelo_hibrido(
    retornos: np.ndarray,
    threshold_saltos: float = 3.0,
    dt: float = 1/252
) -> ParametrosHibrido:
    """
    Calibra parâmetros do modelo híbrido a partir de dados históricos.
    
    Parâmetros:
    -----------
    retornos : np.ndarray
        Retornos log diários
    threshold_saltos : float
        Threshold para detecção de saltos
    dt : float
        Intervalo de tempo
        
    Retorna:
    --------
    ParametrosHibrido
    """
    from .modulo_05_mov_brown_frac import estimar_hurst_variograma
    from .modulo_06_processos_salto import estimar_parametros_salto
    
    # Drift
    mu = np.mean(retornos) / dt
    
    # Estimar variância
    var_retornos = np.var(retornos)
    vol_realizada = np.abs(retornos)
    
    # Parâmetros Heston
    v0 = var_retornos / dt
    theta = np.mean(vol_realizada**2) / dt
    
    # Estimar kappa via autocorrelação da volatilidade
    from scipy.stats import pearsonr
    autocorr = pearsonr(vol_realizada[:-1], vol_realizada[1:])[0]
    kappa = -np.log(max(autocorr, 0.01)) / dt
    
    # Vol of vol
    xi = np.std(vol_realizada) * 2 / np.sqrt(dt)
    
    # Correlação preço-volatilidade (leverage effect)
    corr_pv = pearsonr(retornos[:-1], vol_realizada[1:])[0]
    rho_sv = np.clip(corr_pv, -0.99, 0.99)
    
    # Parâmetro de Hurst
    H = estimar_hurst_variograma(vol_realizada)
    H = np.clip(H, 0.05, 0.45)
    
    # Peso rough
    eta = 0.5  # Valor conservador
    
    # Parâmetros de salto
    param_saltos = estimar_parametros_salto(retornos, threshold_saltos)
    
    return ParametrosHibrido(
        mu=mu,
        v0=np.clip(v0, 0.001, 0.5),
        kappa=np.clip(kappa, 0.1, 10.0),  # Cap kappa to avoid numerical issues
        theta=np.clip(theta, 0.001, 0.5),
        xi=np.clip(xi, 0.01, 1.0),
        rho_sv=rho_sv,
        H=H,
        eta=0.1,  # Reduced for numerical stability
        rho_rough=-0.5,
        lambda_salto=param_saltos['intensidade'],
        mu_salto=param_saltos['mu_salto'],
        sigma_salto=param_saltos['sigma_salto']
    )

print("✓ Módulo 12 - Modelo Híbrido (MHEB) carregado com sucesso")
