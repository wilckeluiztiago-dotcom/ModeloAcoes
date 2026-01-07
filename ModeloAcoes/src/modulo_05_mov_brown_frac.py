"""
Módulo 05 - Movimento Browniano Fracionário
============================================
Implementação do Movimento Browniano Fracionário (fBm) para modelos de rough volatility.

Autor: Luiz Tiago Wilcke

Baseado em estudos recentes de Rough Volatility (2024-2025):
- Parâmetro de Hurst H < 0.5 indica comportamento "rough" (anti-persistente)
- Usado no modelo Rough Bergomi e no modelo híbrido proposto
"""

import numpy as np
from typing import Optional, Tuple
from scipy.linalg import cholesky, toeplitz
from scipy.special import gamma

from .modulo_01_configuracao import configurar_semente

# =============================================================================
# FUNÇÕES DE COVARIÂNCIA
# =============================================================================

def covariancia_fbm(s: float, t: float, H: float) -> float:
    """
    Calcula a covariância do movimento Browniano fracionário.
    
    Cov(B^H_s, B^H_t) = 0.5 * (|s|^{2H} + |t|^{2H} - |t-s|^{2H})
    
    Parâmetros:
    -----------
    s, t : float
        Tempos
    H : float
        Parâmetro de Hurst (0 < H < 1)
        
    Retorna:
    --------
    float
        Covariância
    """
    return 0.5 * (abs(s)**(2*H) + abs(t)**(2*H) - abs(t - s)**(2*H))

def construir_matriz_covariancia(n: int, H: float, dt: float = 1.0) -> np.ndarray:
    """
    Constrói matriz de covariância para o fBm.
    
    Parâmetros:
    -----------
    n : int
        Número de pontos
    H : float
        Parâmetro de Hurst
    dt : float
        Intervalo de tempo
        
    Retorna:
    --------
    np.ndarray
        Matriz de covariância (n x n)
    """
    tempos = np.arange(1, n + 1) * dt
    
    # Matriz de covariância
    Sigma = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            Sigma[i, j] = covariancia_fbm(tempos[i], tempos[j], H)
    
    return Sigma

# =============================================================================
# GERAÇÃO POR DECOMPOSIÇÃO DE CHOLESKY
# =============================================================================

def gerar_fbm_cholesky(
    n_passos: int,
    H: float,
    n_caminhos: int = 1,
    T: float = 1.0,
    semente: Optional[int] = None
) -> np.ndarray:
    """
    Gera trajetórias de fBm usando decomposição de Cholesky.
    
    Método exato mas O(n³) em complexidade.
    
    Parâmetros:
    -----------
    n_passos : int
        Número de passos de tempo
    H : float
        Parâmetro de Hurst (0 < H < 1)
    n_caminhos : int
        Número de trajetórias
    T : float
        Tempo final
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    np.ndarray
        Trajetórias do fBm, shape (n_caminhos, n_passos + 1)
    """
    if not 0 < H < 1:
        raise ValueError(f"Parâmetro de Hurst deve estar em (0, 1), recebido: {H}")
    
    if semente is not None:
        configurar_semente(semente)
    
    dt = T / n_passos
    
    # Construir matriz de covariância
    Sigma = construir_matriz_covariancia(n_passos, H, dt)
    
    # Adicionar pequeno valor à diagonal para estabilidade numérica
    Sigma += 1e-10 * np.eye(n_passos)
    
    # Decomposição de Cholesky
    try:
        L = cholesky(Sigma, lower=True)
    except Exception:
        # Se falhar, usar aproximação
        eigvals, eigvecs = np.linalg.eigh(Sigma)
        eigvals = np.maximum(eigvals, 0)
        L = eigvecs @ np.diag(np.sqrt(eigvals))
    
    # Gerar variáveis normais independentes
    Z = np.random.randn(n_caminhos, n_passos)
    
    # Transformar para fBm (sem o valor inicial)
    B_sem_inicio = Z @ L.T
    
    # Adicionar valor inicial (0)
    B = np.zeros((n_caminhos, n_passos + 1))
    B[:, 1:] = B_sem_inicio
    
    return B

# =============================================================================
# GERAÇÃO POR MÉTODO DE DAVIES-HARTE (FFT)
# =============================================================================

def gerar_fbm_davies_harte(
    n_passos: int,
    H: float,
    n_caminhos: int = 1,
    T: float = 1.0,
    semente: Optional[int] = None
) -> np.ndarray:
    """
    Gera trajetórias de fBm usando método de Davies-Harte (FFT).
    
    Método mais eficiente: O(n log n).
    
    Parâmetros:
    -----------
    n_passos : int
        Número de passos de tempo (deve ser potência de 2 para eficiência)
    H : float
        Parâmetro de Hurst (0 < H < 1)
    n_caminhos : int
        Número de trajetórias
    T : float
        Tempo final
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    np.ndarray
        Trajetórias do fBm
    """
    if not 0 < H < 1:
        raise ValueError(f"Parâmetro de Hurst deve estar em (0, 1), recebido: {H}")
    
    if semente is not None:
        configurar_semente(semente)
    
    # Usar n_passos como potência de 2 para FFT eficiente
    n = n_passos
    
    # Primeira linha da matriz de covariância circulante
    k = np.arange(n)
    c = 0.5 * ((np.abs(k + 1)**(2*H)) + (np.abs(k - 1)**(2*H)) - 2 * (np.abs(k)**(2*H)))
    c[0] = 1
    
    # Estender para matriz circulante
    c_ext = np.concatenate([c, c[-2:0:-1]])
    
    # Eigenvalues via FFT
    eigenvalues = np.real(np.fft.fft(c_ext))
    
    # Verificar se todos são não-negativos
    if np.any(eigenvalues < -1e-10):
        # Fallback para método de Cholesky
        return gerar_fbm_cholesky(n_passos, H, n_caminhos, T, semente)
    
    eigenvalues = np.maximum(eigenvalues, 0)
    
    # Gerar trajetórias
    B = np.zeros((n_caminhos, n_passos + 1))
    
    for i in range(n_caminhos):
        # Gerar variáveis normais complexas
        Z = np.random.randn(2 * n) + 1j * np.random.randn(2 * n)
        
        # Multiplicar por raiz dos eigenvalues e aplicar FFT inversa
        W = np.real(np.fft.ifft(np.sqrt(eigenvalues) * Z))[:n]
        
        # Soma cumulativa para obter fBm
        B[i, 1:] = np.cumsum(W) * (T / n) ** H
    
    return B

# =============================================================================
# MOVIMENTO BROWNIANO FRACIONÁRIO DE RIEMANN-LIOUVILLE
# =============================================================================

def gerar_rlfbm(
    n_passos: int,
    H: float,
    n_caminhos: int = 1,
    T: float = 1.0,
    semente: Optional[int] = None
) -> np.ndarray:
    """
    Gera Movimento Browniano Fracionário de Riemann-Liouville.
    
    Usado no modelo Rough Bergomi.
    
    W^H_t = (1/Γ(H + 0.5)) * ∫_0^t (t-s)^{H-0.5} dW_s
    
    Parâmetros:
    -----------
    n_passos : int
        Número de passos
    H : float
        Parâmetro de Hurst
    n_caminhos : int
        Número de trajetórias
    T : float
        Tempo final
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    np.ndarray
        Trajetórias do RL-fBm
    """
    if semente is not None:
        configurar_semente(semente)
    
    dt = T / n_passos
    
    # Constante de normalização
    c_H = 1 / gamma(H + 0.5)
    
    # Gerar incrementos de Wiener padrão
    dW = np.sqrt(dt) * np.random.randn(n_caminhos, n_passos)
    
    # Construir kernel
    W_H = np.zeros((n_caminhos, n_passos + 1))
    
    for k in range(1, n_passos + 1):
        # Soma de convolução
        pesos = np.zeros(k)
        for j in range(k):
            pesos[j] = ((k - j) ** (H - 0.5) - max(k - j - 1, 0) ** (H - 0.5))
        
        pesos = pesos * c_H * (dt ** (H - 0.5))
        
        W_H[:, k] = np.sum(dW[:, :k] * pesos[::-1], axis=1)
    
    return W_H

# =============================================================================
# ESTIMAÇÃO DO PARÂMETRO DE HURST
# =============================================================================

def estimar_hurst_rs(dados: np.ndarray) -> float:
    """
    Estima o parâmetro de Hurst usando o método R/S (Rescaled Range).
    
    Parâmetros:
    -----------
    dados : np.ndarray
        Série temporal
        
    Retorna:
    --------
    float
        Estimativa do parâmetro de Hurst
    """
    n = len(dados)
    
    # Lista de tamanhos de subséries
    tamanhos = []
    rs_valores = []
    
    # Calcular R/S para diferentes tamanhos
    for tamanho in range(10, n // 2):
        n_subseries = n // tamanho
        
        if n_subseries < 2:
            continue
        
        rs_subseries = []
        
        for i in range(n_subseries):
            subserie = dados[i * tamanho:(i + 1) * tamanho]
            
            # Média
            media = np.mean(subserie)
            
            # Desvios acumulados
            desvios = np.cumsum(subserie - media)
            
            # Range
            R = np.max(desvios) - np.min(desvios)
            
            # Desvio padrão
            S = np.std(subserie)
            
            if S > 0:
                rs_subseries.append(R / S)
        
        if len(rs_subseries) > 0:
            tamanhos.append(tamanho)
            rs_valores.append(np.mean(rs_subseries))
    
    # Regressão log-log
    log_n = np.log(tamanhos)
    log_rs = np.log(rs_valores)
    
    # Regressão linear
    coef = np.polyfit(log_n, log_rs, 1)
    H = coef[0]
    
    # Limitar ao intervalo válido
    H = np.clip(H, 0.01, 0.99)
    
    return H

def estimar_hurst_variograma(dados: np.ndarray, max_lag: int = 50) -> float:
    """
    Estima o parâmetro de Hurst usando variograma.
    
    Para fBm: Var(X_{t+h} - X_t) ∝ h^{2H}
    
    Parâmetros:
    -----------
    dados : np.ndarray
        Série temporal
    max_lag : int
        Lag máximo para análise
        
    Retorna:
    --------
    float
        Estimativa do parâmetro de Hurst
    """
    lags = np.arange(1, min(max_lag, len(dados) // 4))
    variancias = []
    
    for lag in lags:
        diffs = dados[lag:] - dados[:-lag]
        variancias.append(np.var(diffs))
    
    # Regressão log-log
    log_lag = np.log(lags)
    log_var = np.log(variancias)
    
    coef = np.polyfit(log_lag, log_var, 1)
    H = coef[0] / 2  # Divide por 2 porque variância escala com h^{2H}
    
    # Limitar ao intervalo válido
    H = np.clip(H, 0.01, 0.99)
    
    return H

# =============================================================================
# FUNÇÃO PRINCIPAL DE GERAÇÃO
# =============================================================================

def gerar_movimento_browniano_fracionario(
    n_passos: int,
    H: float,
    n_caminhos: int = 1,
    T: float = 1.0,
    metodo: str = "auto",
    semente: Optional[int] = None
) -> np.ndarray:
    """
    Função principal para gerar fBm.
    
    Parâmetros:
    -----------
    n_passos : int
        Número de passos
    H : float
        Parâmetro de Hurst
    n_caminhos : int
        Número de trajetórias
    T : float
        Tempo final
    metodo : str
        'cholesky', 'davies_harte', 'rl' (Riemann-Liouville), ou 'auto'
    semente : int, opcional
        Semente aleatória
        
    Retorna:
    --------
    np.ndarray
        Trajetórias do fBm
    """
    if metodo == "auto":
        # Escolher método baseado no tamanho
        if n_passos < 500:
            metodo = "cholesky"
        else:
            metodo = "davies_harte"
    
    if metodo == "cholesky":
        return gerar_fbm_cholesky(n_passos, H, n_caminhos, T, semente)
    elif metodo == "davies_harte":
        return gerar_fbm_davies_harte(n_passos, H, n_caminhos, T, semente)
    elif metodo == "rl":
        return gerar_rlfbm(n_passos, H, n_caminhos, T, semente)
    else:
        raise ValueError(f"Método desconhecido: {metodo}")

print("✓ Módulo 05 - Movimento Browniano Fracionário carregado com sucesso")
