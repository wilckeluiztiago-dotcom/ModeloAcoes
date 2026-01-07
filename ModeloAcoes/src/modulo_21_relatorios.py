"""
Módulo 21 - Relatórios
======================
Geração de relatórios e exportação de resultados.

Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path

from .modulo_01_configuracao import DIRETORIO_GRAFICOS, DIRETORIO_DADOS

# =============================================================================
# GERADOR DE RELATÓRIOS
# =============================================================================

class GeradorRelatorios:
    """
    Gera relatórios de análise em diferentes formatos.
    """
    
    def __init__(self, diretorio_saida: Optional[Path] = None):
        """
        Inicializa o gerador.
        """
        self.diretorio = diretorio_saida or DIRETORIO_DADOS
        self.data_geracao = datetime.now()
        
    def gerar_relatorio_texto(
        self,
        dados_analise: Dict[str, Any],
        metricas: Dict[str, float],
        previsoes: Dict[str, Any],
        nome_arquivo: str = 'relatorio_analise.txt'
    ) -> str:
        """
        Gera relatório em formato texto.
        """
        linhas = [
            "=" * 80,
            "RELATÓRIO DE ANÁLISE - MODELO DE PREVISÃO DE AÇÕES B3",
            "=" * 80,
            f"Gerado em: {self.data_geracao.strftime('%d/%m/%Y %H:%M:%S')}",
            f"Autor: Luiz Tiago Wilcke",
            "",
            "-" * 80,
            "1. DADOS ANALISADOS",
            "-" * 80,
        ]
        
        if 'dados' in dados_analise:
            linhas.extend([
                f"Ativo: {dados_analise.get('ativo', 'N/A')}",
                f"Período: {dados_analise.get('periodo_inicio', 'N/A')} a {dados_analise.get('periodo_fim', 'N/A')}",
                f"Número de observações: {dados_analise.get('n_observacoes', 'N/A')}",
                ""
            ])
        
        linhas.extend([
            "-" * 80,
            "2. ESTATÍSTICAS DESCRITIVAS",
            "-" * 80,
        ])
        
        if 'estatisticas' in dados_analise:
            for chave, valor in dados_analise['estatisticas'].items():
                if isinstance(valor, float):
                    linhas.append(f"  {chave}: {valor:.6f}")
                else:
                    linhas.append(f"  {chave}: {valor}")
        
        linhas.extend([
            "",
            "-" * 80,
            "3. MÉTRICAS DOS MODELOS",
            "-" * 80,
        ])
        
        for modelo, metr in metricas.items() if isinstance(metricas, dict) else []:
            linhas.append(f"\n  {modelo}:")
            if isinstance(metr, dict):
                for k, v in metr.items():
                    linhas.append(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")
        
        linhas.extend([
            "",
            "-" * 80,
            "4. PREVISÕES",
            "-" * 80,
        ])
        
        for horizonte, prev in previsoes.items() if isinstance(previsoes, dict) else []:
            if hasattr(prev, 'previsao_media'):
                linhas.extend([
                    f"\n  Horizonte: {horizonte} dias",
                    f"    Previsão Média: R$ {prev.previsao_media:.2f}",
                    f"    IC 90%: R$ {prev.intervalo_confianca_inferior:.2f} - R$ {prev.intervalo_confianca_superior:.2f}",
                    f"    Prob. Alta: {prev.probabilidade_alta:.1f}%"
                ])
        
        linhas.extend([
            "",
            "=" * 80,
            "FIM DO RELATÓRIO",
            "=" * 80
        ])
        
        relatorio = "\n".join(linhas)
        
        # Salvar
        caminho = self.diretorio / nome_arquivo
        with open(caminho, 'w', encoding='utf-8') as f:
            f.write(relatorio)
        
        return relatorio
    
    def gerar_relatorio_csv(
        self,
        metricas: Dict[str, Dict[str, float]],
        nome_arquivo: str = 'metricas_modelos.csv'
    ) -> pd.DataFrame:
        """
        Exporta métricas para CSV.
        """
        df = pd.DataFrame(metricas).T
        caminho = self.diretorio / nome_arquivo
        df.to_csv(caminho)
        return df
    
    def exportar_trajetorias(
        self,
        trajetorias: Dict[str, np.ndarray],
        tempos: np.ndarray,
        nome_arquivo: str = 'trajetorias_simuladas.csv'
    ) -> None:
        """
        Exporta trajetórias simuladas.
        """
        dados = {'tempo': tempos}
        
        for nome, traj in trajetorias.items():
            # Média e percentis
            dados[f'{nome}_media'] = np.mean(traj, axis=0)
            dados[f'{nome}_p5'] = np.percentile(traj, 5, axis=0)
            dados[f'{nome}_p95'] = np.percentile(traj, 95, axis=0)
        
        df = pd.DataFrame(dados)
        caminho = self.diretorio / nome_arquivo
        df.to_csv(caminho, index=False)
    
    def gerar_sumario_executivo(
        self,
        melhor_modelo: str,
        previsao_principal: Any,
        metricas_resumo: Dict[str, float]
    ) -> str:
        """
        Gera sumário executivo conciso.
        """
        sumario = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                            SUMÁRIO EXECUTIVO                                  ║
║                  Modelo de Previsão de Ações B3 - MHEB                       ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  Data: {self.data_geracao.strftime('%d/%m/%Y')}                                                          ║
║  Autor: Luiz Tiago Wilcke                                                    ║
║                                                                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  MODELO RECOMENDADO: {melhor_modelo:53} ║
╠══════════════════════════════════════════════════════════════════════════════╣"""
        
        if hasattr(previsao_principal, 'previsao_media'):
            sumario += f"""
║  PREVISÃO ({previsao_principal.horizonte_dias} dias):                                                    ║
║    • Preço Atual:      R$ {previsao_principal.preco_inicial:>12.2f}                               ║
║    • Previsão Média:   R$ {previsao_principal.previsao_media:>12.2f}                               ║
║    • Intervalo 90%:    R$ {previsao_principal.intervalo_confianca_inferior:>8.2f} - R$ {previsao_principal.intervalo_confianca_superior:>8.2f}              ║
║    • Prob. Alta:       {previsao_principal.probabilidade_alta:>10.1f}%                                 ║
║    • VaR 95%:          {previsao_principal.VaR_95:>10.1f}%                                  ║
║                                                                              ║"""
        
        sumario += """
╠══════════════════════════════════════════════════════════════════════════════╣
║  MÉTRICAS DE PERFORMANCE:                                                    ║"""
        
        for nome, valor in list(metricas_resumo.items())[:5]:
            if isinstance(valor, float):
                sumario += f"\n║    • {nome:20}: {valor:>12.4f}                               ║"
        
        sumario += """
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
        return sumario

def gerar_relatorio_completo(
    dados_historicos: pd.DataFrame,
    modelos: Dict[str, Any],
    metricas: Dict[str, Dict[str, float]],
    previsoes: Dict[int, Any],
    diretorio: Optional[Path] = None
) -> Dict[str, str]:
    """
    Função para gerar todos os relatórios.
    """
    gerador = GeradorRelatorios(diretorio)
    
    # Preparar dados
    dados_analise = {
        'ativo': 'IBOVESPA',
        'periodo_inicio': str(dados_historicos.index[0].date()) if len(dados_historicos) > 0 else 'N/A',
        'periodo_fim': str(dados_historicos.index[-1].date()) if len(dados_historicos) > 0 else 'N/A',
        'n_observacoes': len(dados_historicos)
    }
    
    # Gerar relatórios
    relatorio_texto = gerador.gerar_relatorio_texto(dados_analise, metricas, previsoes)
    
    # CSV de métricas
    if metricas:
        gerador.gerar_relatorio_csv(metricas)
    
    return {
        'texto': relatorio_texto,
        'diretorio': str(gerador.diretorio)
    }

print("✓ Módulo 21 - Relatórios carregado com sucesso")
