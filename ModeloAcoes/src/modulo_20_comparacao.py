"""
Módulo 20 - Comparação de Modelos
=================================
Comparação sistemática entre modelos SDE.

Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

from .modulo_17_metricas import (
    mse, rmse, mae, mape, r_quadrado, 
    sharpe_ratio, value_at_risk, cvar, max_drawdown
)
from .modulo_14_monte_carlo import SimuladorMonteCarlo

# =============================================================================
# CLASSE DE COMPARAÇÃO
# =============================================================================

@dataclass
class ResultadoComparacao:
    """Resultado da comparação entre modelos."""
    ranking: pd.DataFrame
    metricas_detalhadas: Dict[str, Dict[str, float]]
    melhor_modelo: str
    pior_modelo: str

class ComparadorModelos:
    """
    Compara performance de diferentes modelos SDE.
    """
    
    def __init__(self, modelos: Dict[str, Any], dados_reais: np.ndarray):
        """
        Inicializa o comparador.
        
        Parâmetros:
        -----------
        modelos : Dict[str, Any]
            Dicionário de modelos calibrados
        dados_reais : np.ndarray
            Dados históricos para comparação
        """
        self.modelos = modelos
        self.dados_reais = dados_reais
        self.resultados = {}
        
    def comparar_trajetorias(
        self,
        S0: float,
        n_passos: int,
        n_simulacoes: int = 1000,
        T: float = 1.0
    ) -> Dict[str, np.ndarray]:
        """
        Simula e compara trajetórias de todos os modelos.
        """
        trajetorias = {}
        
        for nome, modelo in self.modelos.items():
            try:
                resultado = modelo.simular(S0, n_passos, n_simulacoes, T)
                if hasattr(resultado, 'trajetorias'):
                    trajetorias[nome] = resultado.trajetorias
                elif hasattr(resultado, 'trajetorias_preco'):
                    trajetorias[nome] = resultado.trajetorias_preco
            except Exception as e:
                print(f"Erro ao simular {nome}: {e}")
        
        return trajetorias
    
    def calcular_metricas(
        self,
        trajetorias: Dict[str, np.ndarray],
        dados_teste: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """
        Calcula métricas para cada modelo.
        """
        metricas = {}
        
        for nome, traj in trajetorias.items():
            media_simulada = np.mean(traj, axis=0)
            
            # Ajustar tamanho
            n = min(len(media_simulada), len(dados_teste))
            real = dados_teste[:n]
            prev = media_simulada[:n]
            
            # Retornos
            retornos_simulados = np.diff(np.log(media_simulada))
            
            metricas[nome] = {
                'RMSE': rmse(real, prev),
                'MAE': mae(real, prev),
                'MAPE': mape(real, prev),
                'R2': r_quadrado(real, prev),
                'Sharpe': sharpe_ratio(retornos_simulados),
                'VaR_95': value_at_risk(retornos_simulados) * 100,
                'CVaR_95': cvar(retornos_simulados) * 100,
                'MaxDD': max_drawdown(retornos_simulados) * 100
            }
        
        return metricas
    
    def gerar_ranking(
        self,
        metricas: Dict[str, Dict[str, float]],
        pesos: Optional[Dict[str, float]] = None
    ) -> pd.DataFrame:
        """
        Gera ranking dos modelos.
        """
        if pesos is None:
            pesos = {'RMSE': 0.3, 'MAPE': 0.2, 'R2': 0.2, 'Sharpe': 0.15, 'MaxDD': 0.15}
        
        df = pd.DataFrame(metricas).T
        
        # Normalizar métricas (min-max)
        df_norm = df.copy()
        for col in df.columns:
            min_val = df[col].min()
            max_val = df[col].max()
            if max_val > min_val:
                df_norm[col] = (df[col] - min_val) / (max_val - min_val)
        
        # Inverter para métricas onde menor é melhor
        for col in ['RMSE', 'MAE', 'MAPE', 'VaR_95', 'CVaR_95', 'MaxDD']:
            if col in df_norm.columns:
                df_norm[col] = 1 - df_norm[col]
        
        # Score ponderado
        df['Score'] = 0
        for metrica, peso in pesos.items():
            if metrica in df_norm.columns:
                df['Score'] += peso * df_norm[metrica]
        
        # Ordenar por score
        df = df.sort_values('Score', ascending=False)
        df['Ranking'] = range(1, len(df) + 1)
        
        return df
    
    def executar_comparacao_completa(
        self,
        S0: float,
        horizonte: int = 252,
        n_simulacoes: int = 1000
    ) -> ResultadoComparacao:
        """
        Executa comparação completa.
        """
        T = horizonte / 252
        
        # Simular
        trajetorias = self.comparar_trajetorias(S0, horizonte, n_simulacoes, T)
        
        # Calcular métricas
        metricas = self.calcular_metricas(trajetorias, self.dados_reais)
        
        # Ranking
        ranking = self.gerar_ranking(metricas)
        
        return ResultadoComparacao(
            ranking=ranking,
            metricas_detalhadas=metricas,
            melhor_modelo=ranking.index[0],
            pior_modelo=ranking.index[-1]
        )
    
    def resumo(self, resultado: ResultadoComparacao) -> str:
        """Gera resumo textual."""
        linhas = [
            "=" * 70,
            "COMPARAÇÃO DE MODELOS",
            "=" * 70,
            "",
            f"Melhor Modelo: {resultado.melhor_modelo}",
            f"Pior Modelo:   {resultado.pior_modelo}",
            "",
            "RANKING:",
            resultado.ranking[['RMSE', 'MAPE', 'R2', 'Score', 'Ranking']].to_string(),
            ""
        ]
        return "\n".join(linhas)

def comparar_modelos_rapido(
    modelos: Dict[str, Any],
    S0: float,
    dados_reais: np.ndarray,
    horizonte: int = 252
) -> pd.DataFrame:
    """
    Função rápida para comparar modelos.
    """
    comparador = ComparadorModelos(modelos, dados_reais)
    resultado = comparador.executar_comparacao_completa(S0, horizonte)
    return resultado.ranking

print("✓ Módulo 20 - Comparação carregado com sucesso")
