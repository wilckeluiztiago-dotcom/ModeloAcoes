"""
Módulo 16 - Análise Estatística
===============================
Análises estatísticas para validação dos modelos.

Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from scipy import stats
from scipy.stats import jarque_bera, shapiro, kstest, normaltest

from .modulo_03_utilidades import medir_tempo

# =============================================================================
# TESTES DE NORMALIDADE
# =============================================================================

def teste_normalidade_jarque_bera(dados: np.ndarray) -> Dict[str, float]:
    """
    Teste de Jarque-Bera para normalidade.
    
    H0: Dados são normalmente distribuídos.
    """
    estatistica, p_valor = jarque_bera(dados)
    
    return {
        'estatistica': estatistica,
        'p_valor': p_valor,
        'normal': p_valor > 0.05,
        'assimetria': stats.skew(dados),
        'curtose': stats.kurtosis(dados)
    }

def teste_normalidade_shapiro(dados: np.ndarray, max_n: int = 5000) -> Dict[str, float]:
    """
    Teste de Shapiro-Wilk para normalidade.
    
    Mais poderoso para amostras pequenas.
    """
    # Shapiro-Wilk tem limite de tamanho
    if len(dados) > max_n:
        dados = np.random.choice(dados, max_n, replace=False)
    
    estatistica, p_valor = shapiro(dados)
    
    return {
        'estatistica': estatistica,
        'p_valor': p_valor,
        'normal': p_valor > 0.05
    }

def teste_normalidade_dagostino(dados: np.ndarray) -> Dict[str, float]:
    """
    Teste de D'Agostino e Pearson para normalidade.
    """
    estatistica, p_valor = normaltest(dados)
    
    return {
        'estatistica': estatistica,
        'p_valor': p_valor,
        'normal': p_valor > 0.05
    }

def teste_kolmogorov_smirnov(dados: np.ndarray) -> Dict[str, float]:
    """
    Teste de Kolmogorov-Smirnov comparando com normal.
    """
    dados_padronizados = (dados - np.mean(dados)) / np.std(dados)
    estatistica, p_valor = kstest(dados_padronizados, 'norm')
    
    return {
        'estatistica': estatistica,
        'p_valor': p_valor,
        'normal': p_valor > 0.05
    }

# =============================================================================
# TESTES DE ESTACIONARIEDADE
# =============================================================================

def teste_adf(serie: np.ndarray) -> Dict[str, float]:
    """
    Teste Augmented Dickey-Fuller para estacionariedade.
    
    H0: Série tem raiz unitária (não estacionária).
    """
    from statsmodels.tsa.stattools import adfuller
    
    resultado = adfuller(serie, autolag='AIC')
    
    return {
        'estatistica': resultado[0],
        'p_valor': resultado[1],
        'lags_usados': resultado[2],
        'n_observacoes': resultado[3],
        'valores_criticos': resultado[4],
        'estacionaria': resultado[1] < 0.05
    }

def teste_kpss(serie: np.ndarray) -> Dict[str, float]:
    """
    Teste KPSS para estacionariedade.
    
    H0: Série é estacionária.
    """
    from statsmodels.tsa.stattools import kpss
    
    estatistica, p_valor, lags, valores_criticos = kpss(serie, regression='c')
    
    return {
        'estatistica': estatistica,
        'p_valor': p_valor,
        'lags_usados': lags,
        'valores_criticos': valores_criticos,
        'estacionaria': p_valor > 0.05
    }

# =============================================================================
# ANÁLISE DE AUTOCORRELAÇÃO
# =============================================================================

def calcular_acf(serie: np.ndarray, max_lag: int = 30) -> np.ndarray:
    """Calcula função de autocorrelação."""
    from statsmodels.tsa.stattools import acf
    return acf(serie, nlags=max_lag, fft=True)

def calcular_pacf(serie: np.ndarray, max_lag: int = 30) -> np.ndarray:
    """Calcula função de autocorrelação parcial."""
    from statsmodels.tsa.stattools import pacf
    return pacf(serie, nlags=max_lag)

def teste_ljung_box(serie: np.ndarray, lags: int = 10) -> Dict[str, float]:
    """
    Teste de Ljung-Box para autocorrelação.
    
    H0: Ausência de autocorrelação.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox
    
    resultado = acorr_ljungbox(serie, lags=lags, return_df=True)
    
    return {
        'estatisticas': resultado['lb_stat'].values,
        'p_valores': resultado['lb_pvalue'].values,
        'autocorrelacionada': any(resultado['lb_pvalue'] < 0.05)
    }

# =============================================================================
# ESTATÍSTICAS DESCRITIVAS
# =============================================================================

def estatisticas_descritivas(dados: np.ndarray) -> Dict[str, float]:
    """
    Calcula estatísticas descritivas completas.
    """
    return {
        'n': len(dados),
        'media': np.mean(dados),
        'mediana': np.median(dados),
        'desvio_padrao': np.std(dados),
        'variancia': np.var(dados),
        'minimo': np.min(dados),
        'maximo': np.max(dados),
        'amplitude': np.max(dados) - np.min(dados),
        'assimetria': stats.skew(dados),
        'curtose': stats.kurtosis(dados),
        'percentil_1': np.percentile(dados, 1),
        'percentil_5': np.percentile(dados, 5),
        'percentil_25': np.percentile(dados, 25),
        'percentil_75': np.percentile(dados, 75),
        'percentil_95': np.percentile(dados, 95),
        'percentil_99': np.percentile(dados, 99),
        'iqr': np.percentile(dados, 75) - np.percentile(dados, 25)
    }

# =============================================================================
# ANÁLISE DE RETORNOS FINANCEIROS
# =============================================================================

def analisar_retornos(retornos: np.ndarray, dt: float = 1/252) -> Dict[str, float]:
    """
    Análise completa de retornos financeiros.
    """
    # Estatísticas básicas
    media = np.mean(retornos)
    desvio = np.std(retornos)
    
    # Anualizar
    media_anual = media / dt
    volatilidade_anual = desvio / np.sqrt(dt)
    
    # Sharpe ratio (assumindo taxa livre de risco 0)
    sharpe = media_anual / volatilidade_anual if volatilidade_anual > 0 else 0
    
    # Momentos superiores
    assimetria = stats.skew(retornos)
    curtose = stats.kurtosis(retornos)
    
    # VaR e CVaR
    VaR_95 = -np.percentile(retornos, 5)
    retornos_extremos = retornos[retornos <= -VaR_95]
    CVaR_95 = -np.mean(retornos_extremos) if len(retornos_extremos) > 0 else VaR_95
    
    # Drawdown máximo
    precos_cumulativos = np.exp(np.cumsum(retornos))
    pico = np.maximum.accumulate(precos_cumulativos)
    drawdown = (precos_cumulativos - pico) / pico
    max_drawdown = np.min(drawdown)
    
    return {
        'media_diaria': media,
        'media_anual': media_anual,
        'volatilidade_diaria': desvio,
        'volatilidade_anual': volatilidade_anual,
        'sharpe_ratio': sharpe,
        'assimetria': assimetria,
        'curtose': curtose,
        'curtose_excesso': curtose,  # já é excesso na scipy
        'VaR_95': VaR_95,
        'CVaR_95': CVaR_95,
        'max_drawdown': max_drawdown,
        'retorno_positivo_pct': 100 * np.mean(retornos > 0)
    }

# =============================================================================
# CLUSTERING DE VOLATILIDADE
# =============================================================================

def testar_clustering_volatilidade(retornos: np.ndarray) -> Dict[str, float]:
    """
    Testa presença de clustering de volatilidade.
    
    Analisa autocorrelação dos retornos quadráticos.
    """
    retornos_quadraticos = retornos ** 2
    
    # ACF dos retornos quadráticos
    acf_vals = calcular_acf(retornos_quadraticos, max_lag=20)
    
    # Teste Ljung-Box nos retornos quadráticos
    lb_resultado = teste_ljung_box(retornos_quadraticos, lags=10)
    
    # Efeito ARCH
    persistence = np.sum(acf_vals[1:11])
    
    return {
        'acf_lag1': acf_vals[1],
        'acf_lag5': acf_vals[5],
        'acf_lag10': acf_vals[10],
        'persistencia': persistence,
        'clustering_presente': lb_resultado['autocorrelacionada'],
        'p_valor_ljung_box': lb_resultado['p_valores'][0]
    }

# =============================================================================
# ANÁLISE COMPLETA
# =============================================================================

class AnalisadorEstatistico:
    """
    Classe para análise estatística completa de dados financeiros.
    """
    
    def __init__(self, retornos: np.ndarray, dt: float = 1/252):
        """
        Inicializa o analisador.
        
        Parâmetros:
        -----------
        retornos : np.ndarray
            Série de retornos
        dt : float
            Intervalo de tempo
        """
        self.retornos = retornos
        self.dt = dt
        self.resultados = {}
    
    @medir_tempo
    def executar_analise_completa(self) -> Dict[str, Dict]:
        """Executa todas as análises."""
        
        # Estatísticas descritivas
        self.resultados['descritivas'] = estatisticas_descritivas(self.retornos)
        
        # Análise de retornos
        self.resultados['retornos'] = analisar_retornos(self.retornos, self.dt)
        
        # Testes de normalidade
        self.resultados['normalidade'] = {
            'jarque_bera': teste_normalidade_jarque_bera(self.retornos),
            'shapiro': teste_normalidade_shapiro(self.retornos),
            'dagostino': teste_normalidade_dagostino(self.retornos)
        }
        
        # Testes de estacionariedade
        try:
            self.resultados['estacionariedade'] = {
                'adf': teste_adf(self.retornos),
                'kpss': teste_kpss(self.retornos)
            }
        except:
            self.resultados['estacionariedade'] = {'erro': 'Não foi possível executar'}
        
        # Clustering de volatilidade
        self.resultados['clustering'] = testar_clustering_volatilidade(self.retornos)
        
        return self.resultados
    
    def resumo(self) -> str:
        """Retorna resumo textual da análise."""
        if not self.resultados:
            self.executar_analise_completa()
        
        linhas = [
            "=" * 60,
            "ANÁLISE ESTATÍSTICA DOS RETORNOS",
            "=" * 60,
            "",
            f"Número de observações: {self.resultados['descritivas']['n']}",
            f"Média diária: {self.resultados['retornos']['media_diaria']:.6f}",
            f"Volatilidade anual: {self.resultados['retornos']['volatilidade_anual']:.2%}",
            f"Sharpe Ratio: {self.resultados['retornos']['sharpe_ratio']:.2f}",
            f"Assimetria: {self.resultados['descritivas']['assimetria']:.4f}",
            f"Curtose: {self.resultados['descritivas']['curtose']:.4f}",
            "",
            "Testes de Normalidade:",
            f"  Jarque-Bera p-valor: {self.resultados['normalidade']['jarque_bera']['p_valor']:.4f}",
            f"  Normal: {'Não' if not self.resultados['normalidade']['jarque_bera']['normal'] else 'Sim'}",
            "",
            "Clustering de Volatilidade:",
            f"  ACF(1) retornos²: {self.resultados['clustering']['acf_lag1']:.4f}",
            f"  Clustering presente: {'Sim' if self.resultados['clustering']['clustering_presente'] else 'Não'}"
        ]
        
        return "\n".join(linhas)

print("✓ Módulo 16 - Análise Estatística carregado com sucesso")
