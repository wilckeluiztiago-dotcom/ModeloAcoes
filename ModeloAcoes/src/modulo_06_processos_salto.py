"""
Módulo 06 - Processos de Salto
==============================
Implementação de processos de Poisson e saltos para modelos Jump-Diffusion.

Autor: Luiz Tiago Wilcke

Usado nos modelos:
- Merton Jump-Diffusion
- Bates (Heston + Jumps)
- Modelo Híbrido Proposto (MHEB)
"""

import numpy as np
from typing import Optional, Tuple, List
from scipy.stats import poisson, norm, expon

from .modulo_01_configuracao import configurar_semente

# =============================================================================
# PROCESSO DE POISSON
# =============================================================================

def gerar_processo_poisson(
    T: float,
    intensidade: float,
    n_caminhos: int = 1,
    semente: Optional[int] = None
) -> List[np.ndarray]:
    """
    Gera trajetórias de processo de Poisson.
    
    N(t) ~ Poisson(λt)
    
    Parâmetros:
    -----------
    T : float
        Tempo final
    intensidade : float
        Taxa λ (saltos por unidade de tempo)
    n_caminhos : int
        Número de trajetórias
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    List[np.ndarray]
        Lista de arrays com tempos de salto para cada trajetória
    """
    if semente is not None:
        configurar_semente(semente)
    
    tempos_saltos = []
    
    for _ in range(n_caminhos):
        # Número esperado de saltos
        n_saltos = poisson.rvs(intensidade * T)
        
        if n_saltos > 0:
            # Tempos de salto uniformemente distribuídos em [0, T]
            tempos = np.sort(np.random.uniform(0, T, n_saltos))
        else:
            tempos = np.array([])
        
        tempos_saltos.append(tempos)
    
    return tempos_saltos

def gerar_incrementos_poisson(
    n_passos: int,
    n_caminhos: int = 1,
    intensidade: float = 1.0,
    dt: float = 1/252,
    semente: Optional[int] = None
) -> np.ndarray:
    """
    Gera incrementos do processo de Poisson em grade de tempo.
    
    dN_t ~ Poisson(λ * dt)
    
    Parâmetros:
    -----------
    n_passos : int
        Número de passos de tempo
    n_caminhos : int
        Número de trajetórias
    intensidade : float
        Taxa λ
    dt : float
        Intervalo de tempo
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    np.ndarray
        Incrementos do processo de Poisson, shape (n_caminhos, n_passos)
    """
    if semente is not None:
        configurar_semente(semente)
    
    # Número de saltos em cada intervalo
    dN = poisson.rvs(intensidade * dt, size=(n_caminhos, n_passos))
    
    return dN

# =============================================================================
# TAMANHO DOS SALTOS
# =============================================================================

def gerar_tamanhos_salto_lognormal(
    n_saltos: int,
    mu_salto: float = -0.05,
    sigma_salto: float = 0.10,
    semente: Optional[int] = None
) -> np.ndarray:
    """
    Gera tamanhos de salto com distribuição log-normal.
    
    J ~ exp(Y) - 1, onde Y ~ N(mu_salto, sigma_salto²)
    
    Parâmetros:
    -----------
    n_saltos : int
        Número de saltos a gerar
    mu_salto : float
        Média do log do salto
    sigma_salto : float
        Desvio padrão do log do salto
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    np.ndarray
        Tamanhos de salto (multiplicadores: J > 0 para salto positivo)
    """
    if semente is not None:
        configurar_semente(semente)
    
    # Y ~ N(mu, sigma²)
    Y = np.random.normal(mu_salto, sigma_salto, n_saltos)
    
    # J = exp(Y) - 1
    J = np.exp(Y) - 1
    
    return J

def gerar_tamanhos_salto_exponencial_dupla(
    n_saltos: int,
    p_positivo: float = 0.5,
    eta_positivo: float = 10.0,
    eta_negativo: float = 10.0,
    semente: Optional[int] = None
) -> np.ndarray:
    """
    Gera tamanhos de salto com distribuição exponencial dupla (Kou).
    
    Parâmetros:
    -----------
    n_saltos : int
        Número de saltos
    p_positivo : float
        Probabilidade de salto positivo
    eta_positivo : float
        Parâmetro da exponencial para saltos positivos
    eta_negativo : float
        Parâmetro da exponencial para saltos negativos
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    np.ndarray
        Tamanhos de salto
    """
    if semente is not None:
        configurar_semente(semente)
    
    J = np.zeros(n_saltos)
    
    # Determinar direção de cada salto
    direcao = np.random.random(n_saltos) < p_positivo
    
    # Saltos positivos
    n_positivos = np.sum(direcao)
    J[direcao] = expon.rvs(scale=1/eta_positivo, size=n_positivos)
    
    # Saltos negativos
    J[~direcao] = -expon.rvs(scale=1/eta_negativo, size=n_saltos - n_positivos)
    
    return J

# =============================================================================
# PROCESSO DE POISSON COMPOSTO
# =============================================================================

def gerar_poisson_composto(
    n_passos: int,
    n_caminhos: int = 1,
    intensidade: float = 1.0,
    mu_salto: float = -0.05,
    sigma_salto: float = 0.10,
    dt: float = 1/252,
    semente: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gera processo de Poisson composto para Jump-Diffusion.
    
    Retorna:
    --------
    Tuple[np.ndarray, np.ndarray]
        - Contagem de saltos por intervalo
        - Soma dos tamanhos de salto por intervalo
    """
    if semente is not None:
        configurar_semente(semente)
    
    # Número de saltos em cada intervalo
    dN = gerar_incrementos_poisson(n_passos, n_caminhos, intensidade, dt)
    
    # Soma de tamanhos de salto por intervalo
    dJ = np.zeros((n_caminhos, n_passos))
    
    for i in range(n_caminhos):
        for j in range(n_passos):
            n_saltos = dN[i, j]
            if n_saltos > 0:
                tamanhos = gerar_tamanhos_salto_lognormal(
                    n_saltos, mu_salto, sigma_salto
                )
                dJ[i, j] = np.sum(tamanhos)
    
    return dN, dJ

def gerar_incrementos_salto(
    n_passos: int,
    n_caminhos: int = 1,
    intensidade: float = 1.0,
    mu_salto: float = -0.05,
    sigma_salto: float = 0.10,
    dt: float = 1/252,
    semente: Optional[int] = None
) -> np.ndarray:
    """
    Gera incrementos de salto para uso direto em SDE.
    
    Usado para calcular: S_t * dJ_t
    
    Retorna:
    --------
    np.ndarray
        Incrementos de salto (soma dos (exp(Y) - 1) em cada intervalo)
    """
    _, dJ = gerar_poisson_composto(
        n_passos, n_caminhos, intensidade, 
        mu_salto, sigma_salto, dt, semente
    )
    
    return dJ

# =============================================================================
# MÉDIA COMPENSADA DOS SALTOS
# =============================================================================

def calcular_compensador_saltos(
    intensidade: float,
    mu_salto: float,
    sigma_salto: float
) -> float:
    """
    Calcula o compensador (média esperada) dos saltos.
    
    E[J] = E[exp(Y) - 1] = exp(mu + sigma²/2) - 1
    
    Compensador = λ * E[J]
    
    Parâmetros:
    -----------
    intensidade : float
        Taxa λ
    mu_salto : float
        Média do log do salto
    sigma_salto : float
        Desvio padrão do log do salto
        
    Retorna:
    --------
    float
        Compensador k̄ = E[J]
    """
    # E[exp(Y)] onde Y ~ N(mu, sigma²)
    E_exp_Y = np.exp(mu_salto + 0.5 * sigma_salto**2)
    
    # E[J] = E[exp(Y) - 1]
    k_barra = E_exp_Y - 1
    
    return k_barra

# =============================================================================
# DETECÇÃO DE SALTOS EM DADOS HISTÓRICOS
# =============================================================================

def detectar_saltos_threshold(
    retornos: np.ndarray,
    threshold: float = 3.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detecta saltos em retornos usando método de threshold.
    
    Salto se |r_t| > threshold * σ
    
    Parâmetros:
    -----------
    retornos : np.ndarray
        Série de retornos
    threshold : float
        Número de desvios padrão para considerar salto
        
    Retorna:
    --------
    Tuple[np.ndarray, np.ndarray]
        - Índices dos saltos
        - Tamanhos dos saltos
    """
    sigma = np.std(retornos)
    limite = threshold * sigma
    
    indices_saltos = np.where(np.abs(retornos) > limite)[0]
    tamanhos_saltos = retornos[indices_saltos]
    
    return indices_saltos, tamanhos_saltos

def detectar_saltos_bipower(
    retornos: np.ndarray,
    alpha: float = 0.999
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detecta saltos usando variação bi-power.
    
    Método mais robusto baseado em Barndorff-Nielsen & Shephard (2006).
    
    Parâmetros:
    -----------
    retornos : np.ndarray
        Série de retornos
    alpha : float
        Nível de significância para detecção
        
    Retorna:
    --------
    Tuple[np.ndarray, np.ndarray]
        - Índices dos saltos
        - Tamanhos dos saltos
    """
    from scipy.stats import norm
    
    n = len(retornos)
    
    # Variação realizada
    RV = np.sum(retornos**2)
    
    # Variação bi-power
    mu_1 = np.sqrt(2 / np.pi)
    BV = (np.pi / 2) * np.sum(np.abs(retornos[1:]) * np.abs(retornos[:-1]))
    
    # Variação de saltos
    JV = max(RV - BV, 0)
    
    # Estatística de teste para cada retorno
    sigma_continuo = np.sqrt(BV / n)
    estatisticas = np.abs(retornos) / sigma_continuo
    
    # Limiar baseado no quantil da normal
    limiar = norm.ppf(1 - (1 - alpha) / 2)
    
    indices_saltos = np.where(estatisticas > limiar)[0]
    tamanhos_saltos = retornos[indices_saltos]
    
    return indices_saltos, tamanhos_saltos

# =============================================================================
# ESTIMAÇÃO DE PARÂMETROS DE SALTO
# =============================================================================

def estimar_parametros_salto(
    retornos: np.ndarray,
    threshold: float = 3.0
) -> dict:
    """
    Estima parâmetros de salto a partir de dados históricos.
    
    Parâmetros:
    -----------
    retornos : np.ndarray
        Série de retornos
    threshold : float
        Threshold para detecção de saltos
        
    Retorna:
    --------
    dict com parâmetros estimados
    """
    n = len(retornos)
    
    # Detectar saltos
    indices, tamanhos = detectar_saltos_threshold(retornos, threshold)
    
    n_saltos = len(indices)
    
    # Intensidade anualizada
    # Assumindo dados diários
    T_anos = n / 252
    intensidade = n_saltos / T_anos
    
    # Parâmetros da distribuição log-normal
    if n_saltos > 0:
        # Converter tamanhos para log(1 + J)
        log_saltos = np.log(1 + np.abs(tamanhos)) * np.sign(tamanhos)
        
        mu_salto = np.mean(log_saltos)
        sigma_salto = np.std(log_saltos)
    else:
        mu_salto = -0.05
        sigma_salto = 0.10
    
    return {
        'intensidade': intensidade,
        'mu_salto': mu_salto,
        'sigma_salto': sigma_salto,
        'n_saltos_detectados': n_saltos,
        'proporcao_saltos': n_saltos / n
    }

print("✓ Módulo 06 - Processos de Salto carregado com sucesso")
