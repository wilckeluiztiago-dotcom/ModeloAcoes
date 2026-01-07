"""
Módulo 03 - Utilidades
======================
Funções auxiliares e decoradores para o sistema.

Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from functools import wraps
import time
from typing import Callable, Any, Optional
import logging
from datetime import datetime

# =============================================================================
# CONFIGURAÇÃO DE LOGGING
# =============================================================================

def configurar_logger(nome: str = "ModeloAcoes") -> logging.Logger:
    """Configura e retorna logger."""
    logger = logging.getLogger(nome)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    
    return logger

logger = configurar_logger()

# =============================================================================
# DECORADORES
# =============================================================================

def medir_tempo(func: Callable) -> Callable:
    """Decorador para medir tempo de execução de funções."""
    @wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        inicio = time.perf_counter()
        resultado = func(*args, **kwargs)
        fim = time.perf_counter()
        tempo = fim - inicio
        logger.info(f"⏱ {func.__name__}: {tempo:.4f}s")
        return resultado
    return wrapper

def tratar_excecoes(func: Callable) -> Callable:
    """Decorador para tratamento de exceções."""
    @wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.error(f"✗ Erro em {func.__name__}: {e}")
            raise
    return wrapper

def validar_array(func: Callable) -> Callable:
    """Decorador para validar arrays de entrada."""
    @wraps(func)
    def wrapper(arr: np.ndarray, *args, **kwargs) -> Any:
        if not isinstance(arr, np.ndarray):
            arr = np.array(arr)
        if arr.size == 0:
            raise ValueError("Array vazio fornecido")
        if np.any(np.isnan(arr)):
            logger.warning("Array contém valores NaN")
        return func(arr, *args, **kwargs)
    return wrapper

# =============================================================================
# FUNÇÕES MATEMÁTICAS AUXILIARES
# =============================================================================

def normalizar_dados(dados: np.ndarray, metodo: str = "zscore") -> np.ndarray:
    """
    Normaliza dados usando método especificado.
    
    Parâmetros:
    -----------
    dados : np.ndarray
        Dados a normalizar
    metodo : str
        'zscore', 'minmax', 'log'
    """
    if metodo == "zscore":
        return (dados - np.mean(dados)) / np.std(dados)
    elif metodo == "minmax":
        return (dados - np.min(dados)) / (np.max(dados) - np.min(dados))
    elif metodo == "log":
        return np.log(dados + 1)
    else:
        raise ValueError(f"Método desconhecido: {metodo}")

def desnormalizar_dados(
    dados_norm: np.ndarray,
    media_orig: float,
    std_orig: float
) -> np.ndarray:
    """Reverte normalização z-score."""
    return dados_norm * std_orig + media_orig

def calcular_intervalo_confianca(
    dados: np.ndarray,
    nivel: float = 0.95
) -> tuple:
    """
    Calcula intervalo de confiança.
    
    Retorna:
    --------
    tuple: (limite_inferior, limite_superior)
    """
    from scipy import stats
    
    n = len(dados)
    media = np.mean(dados)
    erro_padrao = stats.sem(dados)
    
    # Valor crítico t
    alpha = 1 - nivel
    t_critico = stats.t.ppf(1 - alpha/2, n - 1)
    
    margem = t_critico * erro_padrao
    
    return (media - margem, media + margem)

def calcular_percentis(dados: np.ndarray, percentis: list = [5, 25, 50, 75, 95]) -> dict:
    """Calcula percentis dos dados."""
    return {p: np.percentile(dados, p) for p in percentis}

# =============================================================================
# FUNÇÕES DE VALIDAÇÃO
# =============================================================================

def validar_parametros_positivos(**parametros) -> None:
    """Valida que parâmetros são positivos."""
    for nome, valor in parametros.items():
        if valor is not None and valor <= 0:
            raise ValueError(f"Parâmetro {nome} deve ser positivo, recebido: {valor}")

def validar_intervalo(valor: float, minimo: float, maximo: float, nome: str = "valor") -> None:
    """Valida que valor está no intervalo especificado."""
    if not (minimo <= valor <= maximo):
        raise ValueError(f"{nome} deve estar entre {minimo} e {maximo}, recebido: {valor}")

def validar_probabilidade(p: float, nome: str = "probabilidade") -> None:
    """Valida que valor é uma probabilidade válida [0, 1]."""
    validar_intervalo(p, 0.0, 1.0, nome)

# =============================================================================
# FUNÇÕES DE FORMATAÇÃO
# =============================================================================

def formatar_moeda(valor: float, simbolo: str = "R$") -> str:
    """Formata valor como moeda brasileira."""
    return f"{simbolo} {valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")

def formatar_porcentagem(valor: float, casas: int = 2) -> str:
    """Formata valor como porcentagem."""
    return f"{valor * 100:.{casas}f}%"

def formatar_numero_cientifico(valor: float, casas: int = 4) -> str:
    """Formata número em notação científica."""
    return f"{valor:.{casas}e}"

# =============================================================================
# FUNÇÕES DE CONVERSÃO
# =============================================================================

def retornos_para_precos(retornos: np.ndarray, preco_inicial: float) -> np.ndarray:
    """
    Converte série de retornos log para série de preços.
    
    S_t = S_0 * exp(Σ r_i)
    """
    retornos_cum = np.cumsum(np.concatenate([[0], retornos]))
    precos = preco_inicial * np.exp(retornos_cum)
    return precos

def precos_para_retornos(precos: np.ndarray) -> np.ndarray:
    """
    Converte série de preços para retornos log.
    
    r_t = ln(S_t / S_{t-1})
    """
    return np.diff(np.log(precos))

def volatilidade_diaria_para_anual(vol_diaria: float) -> float:
    """Converte volatilidade diária para anual."""
    return vol_diaria * np.sqrt(252)

def volatilidade_anual_para_diaria(vol_anual: float) -> float:
    """Converte volatilidade anual para diária."""
    return vol_anual / np.sqrt(252)

# =============================================================================
# FUNÇÕES DE AMOSTRAGEM
# =============================================================================

def amostragem_bootstrap(dados: np.ndarray, n_amostras: int, tamanho: Optional[int] = None) -> np.ndarray:
    """
    Realiza amostragem bootstrap.
    
    Retorna:
    --------
    np.ndarray de shape (n_amostras, tamanho)
    """
    if tamanho is None:
        tamanho = len(dados)
    
    indices = np.random.randint(0, len(dados), size=(n_amostras, tamanho))
    return dados[indices]

def dividir_em_blocos(dados: np.ndarray, tamanho_bloco: int) -> list:
    """Divide array em blocos de tamanho especificado."""
    n_blocos = len(dados) // tamanho_bloco
    return [dados[i*tamanho_bloco:(i+1)*tamanho_bloco] for i in range(n_blocos)]

# =============================================================================
# FUNÇÕES DE SÉRIES TEMPORAIS
# =============================================================================

def calcular_autocorrelacao(dados: np.ndarray, max_lag: int = 20) -> np.ndarray:
    """Calcula autocorrelação para diferentes lags."""
    n = len(dados)
    media = np.mean(dados)
    variancia = np.var(dados)
    
    autocorr = np.zeros(max_lag + 1)
    for lag in range(max_lag + 1):
        if lag == 0:
            autocorr[lag] = 1.0
        else:
            soma = np.sum((dados[lag:] - media) * (dados[:-lag] - media))
            autocorr[lag] = soma / ((n - lag) * variancia)
    
    return autocorr

def calcular_media_movel(dados: np.ndarray, janela: int) -> np.ndarray:
    """Calcula média móvel simples."""
    return np.convolve(dados, np.ones(janela)/janela, mode='valid')

def calcular_media_movel_exponencial(dados: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Calcula média móvel exponencial."""
    resultado = np.zeros_like(dados)
    resultado[0] = dados[0]
    
    for i in range(1, len(dados)):
        resultado[i] = alpha * dados[i] + (1 - alpha) * resultado[i-1]
    
    return resultado

print("✓ Módulo 03 - Utilidades carregado com sucesso")
