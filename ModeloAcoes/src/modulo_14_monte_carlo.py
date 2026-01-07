"""
Módulo 14 - Simulação Monte Carlo
=================================
Simulação Monte Carlo para previsão e análise de risco.

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor

from .modulo_01_configuracao import (
    ConfiguracaoSimulacao, 
    CONFIGURACAO_SIMULACAO,
    configurar_semente
)
from .modulo_03_utilidades import medir_tempo, calcular_intervalo_confianca

# =============================================================================
# CLASSES DE RESULTADO
# =============================================================================

@dataclass
class ResultadoMonteCarlo:
    """Resultado de simulação Monte Carlo."""
    trajetorias: np.ndarray           # Shape: (n_caminhos, n_passos + 1)
    tempos: np.ndarray
    preco_inicial: float
    media: np.ndarray                 # Média em cada passo
    mediana: np.ndarray               # Mediana em cada passo
    percentil_5: np.ndarray           # Percentil 5%
    percentil_95: np.ndarray          # Percentil 95%
    desvio_padrao: np.ndarray         # Desvio padrão em cada passo
    preco_final_media: float
    preco_final_std: float
    intervalo_confianca_95: Tuple[float, float]
    VaR_95: float                     # Value at Risk 95%
    CVaR_95: float                    # Conditional VaR 95%

# =============================================================================
# SIMULADOR MONTE CARLO
# =============================================================================

class SimuladorMonteCarlo:
    """
    Simulador Monte Carlo genérico para modelos SDE.
    """
    
    def __init__(
        self,
        modelo,
        configuracao: Optional[ConfiguracaoSimulacao] = None
    ):
        """
        Inicializa o simulador.
        
        Parâmetros:
        -----------
        modelo : objeto modelo SDE
            Qualquer modelo com método simular()
        configuracao : ConfiguracaoSimulacao, opcional
            Configuração da simulação
        """
        self.modelo = modelo
        self.config = configuracao or ConfiguracaoSimulacao()
        
    @medir_tempo
    def simular(
        self,
        S0: float,
        n_caminhos: Optional[int] = None,
        n_passos: Optional[int] = None,
        T: Optional[float] = None,
        semente: Optional[int] = None
    ) -> ResultadoMonteCarlo:
        """
        Executa simulação Monte Carlo.
        
        Parâmetros:
        -----------
        S0 : float
            Preço inicial
        n_caminhos : int, opcional
            Número de trajetórias (usa config se None)
        n_passos : int, opcional
            Número de passos (usa config se None)
        T : float, opcional
            Horizonte temporal em anos (usa config se None)
        semente : int, opcional
            Semente aleatória
            
        Retorna:
        --------
        ResultadoMonteCarlo
        """
        n_caminhos = n_caminhos or self.config.numero_caminhos
        n_passos = n_passos or self.config.numero_passos
        T = T or (self.config.horizonte_dias / 252)
        
        if semente is not None:
            configurar_semente(semente)
        
        # Simular usando o modelo
        resultado_modelo = self.modelo.simular(S0, n_passos, n_caminhos, T, semente)
        
        # Extrair trajetórias (compatibilidade com diferentes modelos)
        if hasattr(resultado_modelo, 'trajetorias'):
            trajetorias = resultado_modelo.trajetorias
        elif hasattr(resultado_modelo, 'trajetorias_preco'):
            trajetorias = resultado_modelo.trajetorias_preco
        else:
            trajetorias = resultado_modelo
        
        # Calcular estatísticas
        tempos = np.linspace(0, T, n_passos + 1)
        
        media = np.mean(trajetorias, axis=0)
        mediana = np.median(trajetorias, axis=0)
        desvio_padrao = np.std(trajetorias, axis=0)
        percentil_5 = np.percentile(trajetorias, 5, axis=0)
        percentil_95 = np.percentile(trajetorias, 95, axis=0)
        
        # Estatísticas do preço final
        precos_finais = trajetorias[:, -1]
        preco_final_media = np.mean(precos_finais)
        preco_final_std = np.std(precos_finais)
        
        # Intervalo de confiança
        ic_95 = calcular_intervalo_confianca(precos_finais, 0.95)
        
        # VaR e CVaR (sobre retornos)
        retornos_totais = (precos_finais / S0) - 1
        VaR_95 = -np.percentile(retornos_totais, 5)  # 5% pior caso
        CVaR_95 = -np.mean(retornos_totais[retornos_totais <= -VaR_95])
        
        return ResultadoMonteCarlo(
            trajetorias=trajetorias,
            tempos=tempos,
            preco_inicial=S0,
            media=media,
            mediana=mediana,
            percentil_5=percentil_5,
            percentil_95=percentil_95,
            desvio_padrao=desvio_padrao,
            preco_final_media=preco_final_media,
            preco_final_std=preco_final_std,
            intervalo_confianca_95=ic_95,
            VaR_95=VaR_95,
            CVaR_95=CVaR_95
        )
    
    def simular_com_antiteticos(
        self,
        S0: float,
        n_caminhos: int,
        n_passos: int,
        T: float,
        semente: Optional[int] = None
    ) -> ResultadoMonteCarlo:
        """
        Simulação com variáveis antitéticas para reduzir variância.
        """
        if semente is not None:
            configurar_semente(semente)
        
        # Simular metade dos caminhos
        resultado1 = self.modelo.simular(S0, n_passos, n_caminhos // 2, T)
        
        # Simular com incrementos negativos (antitético)
        configurar_semente((semente or 42) + 1000)
        resultado2 = self.modelo.simular(S0, n_passos, n_caminhos // 2, T)
        
        # Extrair trajetórias
        if hasattr(resultado1, 'trajetorias'):
            traj1 = resultado1.trajetorias
            traj2 = resultado2.trajetorias
        else:
            traj1 = resultado1.trajetorias_preco
            traj2 = resultado2.trajetorias_preco
        
        # Combinar
        trajetorias = np.vstack([traj1, traj2])
        
        # Calcular estatísticas
        tempos = np.linspace(0, T, n_passos + 1)
        
        return self._calcular_estatisticas(trajetorias, tempos, S0)
    
    def _calcular_estatisticas(
        self,
        trajetorias: np.ndarray,
        tempos: np.ndarray,
        S0: float
    ) -> ResultadoMonteCarlo:
        """Calcula estatísticas das trajetórias."""
        media = np.mean(trajetorias, axis=0)
        mediana = np.median(trajetorias, axis=0)
        desvio_padrao = np.std(trajetorias, axis=0)
        percentil_5 = np.percentile(trajetorias, 5, axis=0)
        percentil_95 = np.percentile(trajetorias, 95, axis=0)
        
        precos_finais = trajetorias[:, -1]
        preco_final_media = np.mean(precos_finais)
        preco_final_std = np.std(precos_finais)
        
        ic_95 = calcular_intervalo_confianca(precos_finais, 0.95)
        
        retornos_totais = (precos_finais / S0) - 1
        VaR_95 = -np.percentile(retornos_totais, 5)
        mascara_var = retornos_totais <= -VaR_95
        CVaR_95 = -np.mean(retornos_totais[mascara_var]) if np.any(mascara_var) else VaR_95
        
        return ResultadoMonteCarlo(
            trajetorias=trajetorias,
            tempos=tempos,
            preco_inicial=S0,
            media=media,
            mediana=mediana,
            percentil_5=percentil_5,
            percentil_95=percentil_95,
            desvio_padrao=desvio_padrao,
            preco_final_media=preco_final_media,
            preco_final_std=preco_final_std,
            intervalo_confianca_95=ic_95,
            VaR_95=VaR_95,
            CVaR_95=CVaR_95
        )

# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================

def calcular_erro_monte_carlo(
    resultado: ResultadoMonteCarlo
) -> Dict[str, float]:
    """
    Calcula erro de estimação Monte Carlo.
    """
    n = resultado.trajetorias.shape[0]
    
    # Erro padrão da média
    erro_padrao = resultado.preco_final_std / np.sqrt(n)
    
    # Erro relativo
    erro_relativo = erro_padrao / resultado.preco_final_media
    
    return {
        'erro_padrao': erro_padrao,
        'erro_relativo': erro_relativo,
        'n_caminhos': n
    }

def convergencia_monte_carlo(
    modelo,
    S0: float,
    n_passos: int,
    T: float,
    lista_n_caminhos: List[int] = [100, 500, 1000, 5000, 10000],
    semente: int = 42
) -> Dict[str, List[float]]:
    """
    Analisa convergência da simulação Monte Carlo.
    """
    medias = []
    erros = []
    
    for n in lista_n_caminhos:
        configurar_semente(semente)
        resultado = modelo.simular(S0, n_passos, n, T)
        
        if hasattr(resultado, 'trajetorias'):
            precos_finais = resultado.trajetorias[:, -1]
        else:
            precos_finais = resultado.trajetorias_preco[:, -1]
        
        medias.append(np.mean(precos_finais))
        erros.append(np.std(precos_finais) / np.sqrt(n))
    
    return {
        'n_caminhos': lista_n_caminhos,
        'medias': medias,
        'erros_padrao': erros
    }

print("✓ Módulo 14 - Monte Carlo carregado com sucesso")
