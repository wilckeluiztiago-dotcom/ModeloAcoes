"""
Módulo 17 - Métricas
====================
Métricas de avaliação para comparação de modelos.

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Dict, Optional

# =============================================================================
# MÉTRICAS DE ERRO
# =============================================================================

def mse(real: np.ndarray, previsto: np.ndarray) -> float:
    """Mean Squared Error."""
    return np.mean((real - previsto) ** 2)

def rmse(real: np.ndarray, previsto: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return np.sqrt(mse(real, previsto))

def mae(real: np.ndarray, previsto: np.ndarray) -> float:
    """Mean Absolute Error."""
    return np.mean(np.abs(real - previsto))

def mape(real: np.ndarray, previsto: np.ndarray) -> float:
    """Mean Absolute Percentage Error."""
    mascara = real != 0
    return np.mean(np.abs((real[mascara] - previsto[mascara]) / real[mascara])) * 100

def smape(real: np.ndarray, previsto: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error."""
    denominador = (np.abs(real) + np.abs(previsto)) / 2
    mascara = denominador != 0
    return np.mean(np.abs(real[mascara] - previsto[mascara]) / denominador[mascara]) * 100

# =============================================================================
# MÉTRICAS DE QUALIDADE
# =============================================================================

def r_quadrado(real: np.ndarray, previsto: np.ndarray) -> float:
    """Coeficiente de determinação R²."""
    ss_res = np.sum((real - previsto) ** 2)
    ss_tot = np.sum((real - np.mean(real)) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

def r_quadrado_ajustado(real: np.ndarray, previsto: np.ndarray, n_parametros: int) -> float:
    """R² ajustado."""
    n = len(real)
    r2 = r_quadrado(real, previsto)
    return 1 - (1 - r2) * (n - 1) / (n - n_parametros - 1)

def correlacao(real: np.ndarray, previsto: np.ndarray) -> float:
    """Correlação de Pearson."""
    return np.corrcoef(real, previsto)[0, 1]

# =============================================================================
# MÉTRICAS FINANCEIRAS
# =============================================================================

def sharpe_ratio(retornos: np.ndarray, taxa_livre_risco: float = 0.0, periodos_ano: int = 252) -> float:
    """
    Sharpe Ratio anualizado.
    """
    excesso = retornos - taxa_livre_risco / periodos_ano
    media = np.mean(excesso) * periodos_ano
    volatilidade = np.std(retornos) * np.sqrt(periodos_ano)
    return media / volatilidade if volatilidade > 0 else 0

def sortino_ratio(retornos: np.ndarray, taxa_livre_risco: float = 0.0, periodos_ano: int = 252) -> float:
    """
    Sortino Ratio - considera apenas downside deviation.
    """
    excesso = retornos - taxa_livre_risco / periodos_ano
    media = np.mean(excesso) * periodos_ano
    retornos_negativos = retornos[retornos < 0]
    downside = np.std(retornos_negativos) * np.sqrt(periodos_ano) if len(retornos_negativos) > 0 else 1e-10
    return media / downside

def calmar_ratio(retornos: np.ndarray, periodos_ano: int = 252) -> float:
    """
    Calmar Ratio = retorno anualizado / max drawdown.
    """
    retorno_anual = np.mean(retornos) * periodos_ano
    precos = np.exp(np.cumsum(retornos))
    pico = np.maximum.accumulate(precos)
    drawdown = (precos - pico) / pico
    max_dd = abs(np.min(drawdown))
    return retorno_anual / max_dd if max_dd > 0 else 0

def value_at_risk(retornos: np.ndarray, nivel: float = 0.95) -> float:
    """
    Value at Risk paramétrico.
    """
    return -np.percentile(retornos, (1 - nivel) * 100)

def cvar(retornos: np.ndarray, nivel: float = 0.95) -> float:
    """
    Conditional VaR (Expected Shortfall).
    """
    var = value_at_risk(retornos, nivel)
    retornos_extremos = retornos[retornos <= -var]
    return -np.mean(retornos_extremos) if len(retornos_extremos) > 0 else var

def max_drawdown(retornos: np.ndarray) -> float:
    """Maximum Drawdown."""
    precos = np.exp(np.cumsum(retornos))
    pico = np.maximum.accumulate(precos)
    drawdown = (precos - pico) / pico
    return abs(np.min(drawdown))

# =============================================================================
# MÉTRICAS DE DISTRIBUIÇÃO
# =============================================================================

def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    Divergência de Kullback-Leibler.
    """
    p = p + 1e-10
    q = q + 1e-10
    p = p / np.sum(p)
    q = q / np.sum(q)
    return np.sum(p * np.log(p / q))

def wasserstein_distance(distribuicao1: np.ndarray, distribuicao2: np.ndarray) -> float:
    """
    Distância de Wasserstein (Earth Mover's Distance).
    """
    from scipy.stats import wasserstein_distance as wd
    return wd(distribuicao1, distribuicao2)

# =============================================================================
# CLASSE AVALIADORA
# =============================================================================

class AvaliadorModelo:
    """
    Classe para avaliar e comparar modelos.
    """
    
    def __init__(
        self,
        real: np.ndarray,
        previsto: np.ndarray,
        retornos_real: Optional[np.ndarray] = None,
        retornos_previsto: Optional[np.ndarray] = None
    ):
        """
        Inicializa o avaliador.
        """
        self.real = real
        self.previsto = previsto
        self.retornos_real = retornos_real
        self.retornos_previsto = retornos_previsto
        
    def calcular_metricas_erro(self) -> Dict[str, float]:
        """Calcula todas as métricas de erro."""
        return {
            'MSE': mse(self.real, self.previsto),
            'RMSE': rmse(self.real, self.previsto),
            'MAE': mae(self.real, self.previsto),
            'MAPE': mape(self.real, self.previsto),
            'SMAPE': smape(self.real, self.previsto),
            'R2': r_quadrado(self.real, self.previsto),
            'Correlacao': correlacao(self.real, self.previsto)
        }
    
    def calcular_metricas_financeiras(self) -> Dict[str, float]:
        """Calcula métricas financeiras."""
        if self.retornos_real is None:
            return {}
        
        return {
            'Sharpe_Real': sharpe_ratio(self.retornos_real),
            'Sharpe_Previsto': sharpe_ratio(self.retornos_previsto) if self.retornos_previsto is not None else None,
            'Sortino_Real': sortino_ratio(self.retornos_real),
            'VaR_95_Real': value_at_risk(self.retornos_real),
            'CVaR_95_Real': cvar(self.retornos_real),
            'MaxDD_Real': max_drawdown(self.retornos_real)
        }
    
    def resumo(self) -> str:
        """Retorna resumo textual."""
        metricas_erro = self.calcular_metricas_erro()
        
        linhas = [
            "=" * 50,
            "MÉTRICAS DE AVALIAÇÃO",
            "=" * 50,
            "",
            f"RMSE: {metricas_erro['RMSE']:.4f}",
            f"MAE: {metricas_erro['MAE']:.4f}",
            f"MAPE: {metricas_erro['MAPE']:.2f}%",
            f"R²: {metricas_erro['R2']:.4f}",
            f"Correlação: {metricas_erro['Correlacao']:.4f}"
        ]
        
        return "\n".join(linhas)

def calcular_todas_metricas(
    real: np.ndarray,
    previsto: np.ndarray,
    retornos: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Calcula todas as métricas de uma vez.
    """
    metricas = {
        'MSE': mse(real, previsto),
        'RMSE': rmse(real, previsto),
        'MAE': mae(real, previsto),
        'MAPE': mape(real, previsto),
        'R2': r_quadrado(real, previsto),
        'Correlacao': correlacao(real, previsto)
    }
    
    if retornos is not None:
        metricas.update({
            'Sharpe': sharpe_ratio(retornos),
            'Sortino': sortino_ratio(retornos),
            'VaR_95': value_at_risk(retornos),
            'CVaR_95': cvar(retornos),
            'MaxDD': max_drawdown(retornos)
        })
    
    return metricas

print("✓ Módulo 17 - Métricas carregado com sucesso")
