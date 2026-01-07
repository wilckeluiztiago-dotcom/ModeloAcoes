"""
Módulo 19 - Previsão
====================
Sistema de previsão de preços de ações.

Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

from .modulo_01_configuracao import configurar_semente, ConfiguracaoSimulacao
from .modulo_14_monte_carlo import SimuladorMonteCarlo, ResultadoMonteCarlo

# =============================================================================
# CLASSES DE PREVISÃO
# =============================================================================

@dataclass
class ResultadoPrevisao:
    """Resultado de uma previsão."""
    preco_inicial: float
    horizonte_dias: int
    previsao_media: float
    previsao_mediana: float
    intervalo_confianca_inferior: float
    intervalo_confianca_superior: float
    probabilidade_alta: float
    probabilidade_queda: float
    VaR_95: float
    modelo_usado: str
    trajetorias: Optional[np.ndarray] = None

class SistemaPrevisao:
    """
    Sistema de previsão de preços usando modelos SDE.
    """
    
    def __init__(self, modelos: Dict[str, Any]):
        """
        Inicializa o sistema de previsão.
        
        Parâmetros:
        -----------
        modelos : Dict[str, Any]
            Dicionário de modelos calibrados
        """
        self.modelos = modelos
        self.resultados = {}
        
    def prever(
        self,
        S0: float,
        horizonte_dias: int = 30,
        n_simulacoes: int = 10000,
        modelo_nome: Optional[str] = None,
        semente: Optional[int] = None
    ) -> ResultadoPrevisao:
        """
        Gera previsão para um horizonte específico.
        
        Parâmetros:
        -----------
        S0 : float
            Preço atual
        horizonte_dias : int
            Horizonte de previsão em dias úteis
        n_simulacoes : int
            Número de simulações Monte Carlo
        modelo_nome : str, opcional
            Nome do modelo a usar (usa MHEB se não especificado)
        semente : int, opcional
            Semente aleatória
            
        Retorna:
        --------
        ResultadoPrevisao
        """
        if semente is not None:
            configurar_semente(semente)
        
        # Selecionar modelo
        if modelo_nome is None:
            modelo_nome = 'MHEB' if 'MHEB' in self.modelos else list(self.modelos.keys())[0]
        
        modelo = self.modelos[modelo_nome]
        
        # Converter horizonte para anos
        T = horizonte_dias / 252
        
        # Simular
        simulador = SimuladorMonteCarlo(modelo)
        resultado = simulador.simular(S0, n_simulacoes, horizonte_dias, T, semente)
        
        # Extrair preços finais
        precos_finais = resultado.trajetorias[:, -1]
        
        # Calcular estatísticas
        previsao_media = np.mean(precos_finais)
        previsao_mediana = np.median(precos_finais)
        
        # Intervalo de confiança
        ic_inferior = np.percentile(precos_finais, 5)
        ic_superior = np.percentile(precos_finais, 95)
        
        # Probabilidades
        prob_alta = np.mean(precos_finais > S0) * 100
        prob_queda = np.mean(precos_finais < S0) * 100
        
        # VaR
        retornos = (precos_finais / S0) - 1
        VaR_95 = -np.percentile(retornos, 5) * 100
        
        resultado_previsao = ResultadoPrevisao(
            preco_inicial=S0,
            horizonte_dias=horizonte_dias,
            previsao_media=previsao_media,
            previsao_mediana=previsao_mediana,
            intervalo_confianca_inferior=ic_inferior,
            intervalo_confianca_superior=ic_superior,
            probabilidade_alta=prob_alta,
            probabilidade_queda=prob_queda,
            VaR_95=VaR_95,
            modelo_usado=modelo_nome,
            trajetorias=resultado.trajetorias
        )
        
        self.resultados[modelo_nome] = resultado_previsao
        return resultado_previsao
    
    def prever_multiplos_horizontes(
        self,
        S0: float,
        horizontes: List[int] = [5, 10, 21, 63, 126, 252],
        n_simulacoes: int = 10000,
        modelo_nome: Optional[str] = None
    ) -> Dict[int, ResultadoPrevisao]:
        """
        Previsão para múltiplos horizontes.
        
        Horizontes padrão:
        - 5 dias (1 semana)
        - 10 dias (2 semanas)
        - 21 dias (1 mês)
        - 63 dias (3 meses)
        - 126 dias (6 meses)
        - 252 dias (1 ano)
        """
        resultados = {}
        
        for h in horizontes:
            resultados[h] = self.prever(S0, h, n_simulacoes, modelo_nome)
        
        return resultados
    
    def ensemble_previsao(
        self,
        S0: float,
        horizonte_dias: int = 30,
        n_simulacoes: int = 5000,
        pesos: Optional[Dict[str, float]] = None
    ) -> ResultadoPrevisao:
        """
        Previsão ensemble combinando múltiplos modelos.
        
        Parâmetros:
        -----------
        S0 : float
            Preço inicial
        horizonte_dias : int
            Horizonte de previsão
        n_simulacoes : int
            Simulações por modelo
        pesos : Dict[str, float], opcional
            Pesos para cada modelo
            
        Retorna:
        --------
        ResultadoPrevisao com média ponderada
        """
        if pesos is None:
            # Pesos iguais
            pesos = {nome: 1/len(self.modelos) for nome in self.modelos}
        
        # Normalizar pesos
        total = sum(pesos.values())
        pesos = {k: v/total for k, v in pesos.items()}
        
        todas_trajetorias = []
        
        for nome, modelo in self.modelos.items():
            if nome in pesos:
                n_modelo = int(n_simulacoes * pesos[nome])
                T = horizonte_dias / 252
                
                simulador = SimuladorMonteCarlo(modelo)
                resultado = simulador.simular(S0, n_modelo, horizonte_dias, T)
                
                todas_trajetorias.append(resultado.trajetorias)
        
        # Combinar trajetórias
        trajetorias_combinadas = np.vstack(todas_trajetorias)
        precos_finais = trajetorias_combinadas[:, -1]
        
        return ResultadoPrevisao(
            preco_inicial=S0,
            horizonte_dias=horizonte_dias,
            previsao_media=np.mean(precos_finais),
            previsao_mediana=np.median(precos_finais),
            intervalo_confianca_inferior=np.percentile(precos_finais, 5),
            intervalo_confianca_superior=np.percentile(precos_finais, 95),
            probabilidade_alta=np.mean(precos_finais > S0) * 100,
            probabilidade_queda=np.mean(precos_finais < S0) * 100,
            VaR_95=-np.percentile((precos_finais / S0) - 1, 5) * 100,
            modelo_usado='Ensemble',
            trajetorias=trajetorias_combinadas
        )
    
    def resumo(self, resultado: ResultadoPrevisao) -> str:
        """Gera resumo textual da previsão."""
        return f"""
╔══════════════════════════════════════════════════════════════╗
║                    PREVISÃO DE PREÇO                         ║
╠══════════════════════════════════════════════════════════════╣
║  Modelo: {resultado.modelo_usado:48}  ║
║  Horizonte: {resultado.horizonte_dias} dias úteis                               ║
╠══════════════════════════════════════════════════════════════╣
║  Preço Atual:     R$ {resultado.preco_inicial:>10.2f}                          ║
║  Previsão Média:  R$ {resultado.previsao_media:>10.2f}                          ║
║  Previsão Mediana:R$ {resultado.previsao_mediana:>10.2f}                          ║
╠══════════════════════════════════════════════════════════════╣
║  Intervalo de Confiança 90%:                                 ║
║    Inferior: R$ {resultado.intervalo_confianca_inferior:>10.2f}                              ║
║    Superior: R$ {resultado.intervalo_confianca_superior:>10.2f}                              ║
╠══════════════════════════════════════════════════════════════╣
║  Probabilidade de Alta:  {resultado.probabilidade_alta:>5.1f}%                            ║
║  Probabilidade de Queda: {resultado.probabilidade_queda:>5.1f}%                            ║
║  VaR 95%: {resultado.VaR_95:>5.1f}%                                            ║
╚══════════════════════════════════════════════════════════════╝
        """

print("✓ Módulo 19 - Previsão carregado com sucesso")
