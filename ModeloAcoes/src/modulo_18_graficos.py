"""
Módulo 18 - Gráficos
====================
Visualizações para análise e apresentação dos modelos.

Autor: Luiz Tiago Wilcke

Gráficos implementados (30+):
1-7: Análise de dados históricos
8-14: Trajetórias simuladas
15-20: Análise de modelos
21-25: Métricas e comparações
26-30: Previsões e resumos
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

from .modulo_01_configuracao import (
    DIRETORIO_GRAFICOS, 
    ESTILO_GRAFICO,
    TAMANHO_FIGURA,
    DPI_FIGURA,
    obter_caminho_grafico
)

# Configuração global
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = TAMANHO_FIGURA
plt.rcParams['figure.dpi'] = DPI_FIGURA
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10

# =============================================================================
# GRÁFICOS DE DADOS HISTÓRICOS
# =============================================================================

def grafico_serie_temporal(
    dados: pd.DataFrame,
    coluna: str = 'Fechamento',
    titulo: str = 'Série Temporal de Preços',
    salvar: bool = True,
    nome: str = '01_serie_temporal'
) -> plt.Figure:
    """Gráfico 1: Série temporal de preços."""
    fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
    
    ax.plot(dados.index, dados[coluna], color='#2E86AB', linewidth=1.5)
    ax.set_xlabel('Data')
    ax.set_ylabel('Preço (R$)')
    ax.set_title(titulo)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

def grafico_retornos(
    retornos: np.ndarray,
    datas: Optional[pd.DatetimeIndex] = None,
    titulo: str = 'Retornos Logarítmicos',
    salvar: bool = True,
    nome: str = '02_retornos'
) -> plt.Figure:
    """Gráfico 2: Retornos logarítmicos."""
    fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
    
    x = datas if datas is not None else np.arange(len(retornos))
    colors = np.where(retornos >= 0, '#2ECC71', '#E74C3C')
    
    ax.bar(x, retornos, color=colors, alpha=0.7, width=1)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel('Data')
    ax.set_ylabel('Retorno')
    ax.set_title(titulo)
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

def grafico_distribuicao_retornos(
    retornos: np.ndarray,
    titulo: str = 'Distribuição de Retornos',
    salvar: bool = True,
    nome: str = '03_distribuicao_retornos'
) -> plt.Figure:
    """Gráfico 3: Histograma de retornos com ajuste normal."""
    fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
    
    from scipy import stats
    
    # Histograma
    n, bins, patches = ax.hist(retornos, bins=50, density=True, alpha=0.7, 
                                color='#3498DB', edgecolor='white')
    
    # Ajuste normal
    mu, std = stats.norm.fit(retornos)
    x = np.linspace(retornos.min(), retornos.max(), 100)
    ax.plot(x, stats.norm.pdf(x, mu, std), 'r-', linewidth=2, 
            label=f'Normal(μ={mu:.4f}, σ={std:.4f})')
    
    ax.set_xlabel('Retorno')
    ax.set_ylabel('Densidade')
    ax.set_title(titulo)
    ax.legend()
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

def grafico_qq(
    retornos: np.ndarray,
    titulo: str = 'QQ-Plot de Retornos',
    salvar: bool = True,
    nome: str = '04_qqplot'
) -> plt.Figure:
    """Gráfico 4: QQ-Plot."""
    from scipy import stats
    
    fig, ax = plt.subplots(figsize=(10, 10))
    stats.probplot(retornos, dist="norm", plot=ax)
    ax.set_title(titulo)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

def grafico_volatilidade_realizada(
    volatilidade: np.ndarray,
    datas: Optional[pd.DatetimeIndex] = None,
    titulo: str = 'Volatilidade Realizada',
    salvar: bool = True,
    nome: str = '05_volatilidade_realizada'
) -> plt.Figure:
    """Gráfico 5: Volatilidade realizada rolling."""
    fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
    
    x = datas if datas is not None else np.arange(len(volatilidade))
    ax.plot(x, volatilidade, color='#9B59B6', linewidth=1.5)
    ax.fill_between(x, 0, volatilidade, alpha=0.3, color='#9B59B6')
    ax.set_xlabel('Data')
    ax.set_ylabel('Volatilidade Anualizada')
    ax.set_title(titulo)
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

def grafico_acf(
    dados: np.ndarray,
    max_lag: int = 30,
    titulo: str = 'Autocorrelação',
    salvar: bool = True,
    nome: str = '06_acf'
) -> plt.Figure:
    """Gráfico 6: Função de autocorrelação."""
    from statsmodels.graphics.tsaplots import plot_acf
    
    fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
    plot_acf(dados, lags=max_lag, ax=ax, alpha=0.05)
    ax.set_title(titulo)
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

def grafico_acf_retornos_quadraticos(
    retornos: np.ndarray,
    max_lag: int = 30,
    titulo: str = 'ACF de Retornos² (Clustering de Volatilidade)',
    salvar: bool = True,
    nome: str = '07_acf_quadraticos'
) -> plt.Figure:
    """Gráfico 7: ACF de retornos quadráticos."""
    return grafico_acf(retornos**2, max_lag, titulo, salvar, nome)

# =============================================================================
# GRÁFICOS DE TRAJETÓRIAS SIMULADAS
# =============================================================================

def grafico_trajetorias(
    trajetorias: np.ndarray,
    tempos: np.ndarray,
    titulo: str = 'Trajetórias Simuladas',
    n_trajetorias_mostrar: int = 100,
    salvar: bool = True,
    nome: str = '08_trajetorias'
) -> plt.Figure:
    """Gráfico 8-13: Trajetórias de diferentes modelos."""
    fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
    
    n = min(n_trajetorias_mostrar, trajetorias.shape[0])
    
    for i in range(n):
        ax.plot(tempos, trajetorias[i], alpha=0.3, linewidth=0.5)
    
    # Média e percentis
    media = np.mean(trajetorias, axis=0)
    p5 = np.percentile(trajetorias, 5, axis=0)
    p95 = np.percentile(trajetorias, 95, axis=0)
    
    ax.plot(tempos, media, 'k-', linewidth=2, label='Média')
    ax.fill_between(tempos, p5, p95, alpha=0.2, color='gray', label='IC 90%')
    
    ax.set_xlabel('Tempo (anos)')
    ax.set_ylabel('Preço')
    ax.set_title(titulo)
    ax.legend()
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

def grafico_comparacao_modelos(
    resultados: Dict[str, np.ndarray],
    tempos: np.ndarray,
    titulo: str = 'Comparação de Modelos',
    salvar: bool = True,
    nome: str = '14_comparacao_modelos'
) -> plt.Figure:
    """Gráfico 14: Comparação de médias de diferentes modelos."""
    fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
    
    cores = plt.cm.Set2(np.linspace(0, 1, len(resultados)))
    
    for (modelo, trajetorias), cor in zip(resultados.items(), cores):
        media = np.mean(trajetorias, axis=0)
        ax.plot(tempos, media, linewidth=2, label=modelo, color=cor)
    
    ax.set_xlabel('Tempo (anos)')
    ax.set_ylabel('Preço Médio')
    ax.set_title(titulo)
    ax.legend()
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

# =============================================================================
# GRÁFICOS DE ANÁLISE
# =============================================================================

def grafico_convergencia_numerica(
    n_passos_lista: List[int],
    erros_euler: List[float],
    erros_milstein: List[float],
    titulo: str = 'Convergência Numérica',
    salvar: bool = True,
    nome: str = '15_convergencia_numerica'
) -> plt.Figure:
    """Gráfico 15: Convergência Euler vs Milstein."""
    fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
    
    ax.loglog(n_passos_lista, erros_euler, 'o-', label='Euler-Maruyama', linewidth=2)
    ax.loglog(n_passos_lista, erros_milstein, 's-', label='Milstein', linewidth=2)
    
    ax.set_xlabel('Número de Passos')
    ax.set_ylabel('Erro')
    ax.set_title(titulo)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

def grafico_fan_chart(
    tempos: np.ndarray,
    trajetorias: np.ndarray,
    preco_inicial: float,
    titulo: str = 'Fan Chart de Previsão',
    salvar: bool = True,
    nome: str = '17_fan_chart'
) -> plt.Figure:
    """Gráfico 17: Fan chart com intervalos de confiança."""
    fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
    
    percentis = [5, 10, 25, 50, 75, 90, 95]
    cores = plt.cm.Blues(np.linspace(0.3, 0.9, len(percentis) // 2 + 1))
    
    for i, (p_baixo, p_alto) in enumerate([(5, 95), (10, 90), (25, 75)]):
        baixo = np.percentile(trajetorias, p_baixo, axis=0)
        alto = np.percentile(trajetorias, p_alto, axis=0)
        ax.fill_between(tempos, baixo, alto, alpha=0.3, color=cores[i],
                       label=f'{p_alto-p_baixo}% IC')
    
    mediana = np.median(trajetorias, axis=0)
    ax.plot(tempos, mediana, 'k-', linewidth=2, label='Mediana')
    ax.axhline(y=preco_inicial, color='r', linestyle='--', label='Preço Inicial')
    
    ax.set_xlabel('Tempo (anos)')
    ax.set_ylabel('Preço')
    ax.set_title(titulo)
    ax.legend()
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

def grafico_distribuicao_final(
    precos_finais: np.ndarray,
    preco_inicial: float,
    titulo: str = 'Distribuição de Preços Finais',
    salvar: bool = True,
    nome: str = '18_distribuicao_final'
) -> plt.Figure:
    """Gráfico 18: Distribuição de preços finais."""
    fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
    
    ax.hist(precos_finais, bins=50, density=True, alpha=0.7, 
            color='#3498DB', edgecolor='white')
    
    ax.axvline(x=preco_inicial, color='r', linestyle='--', linewidth=2, 
               label=f'Preço Inicial: {preco_inicial:.2f}')
    ax.axvline(x=np.mean(precos_finais), color='g', linestyle='-', linewidth=2,
               label=f'Média: {np.mean(precos_finais):.2f}')
    
    ax.set_xlabel('Preço Final')
    ax.set_ylabel('Densidade')
    ax.set_title(titulo)
    ax.legend()
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

def grafico_var_cvar(
    retornos: np.ndarray,
    titulo: str = 'VaR e CVaR',
    salvar: bool = True,
    nome: str = '24_var_cvar'
) -> plt.Figure:
    """Gráfico 24: Distribuição com VaR e CVaR."""
    fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
    
    ax.hist(retornos, bins=50, density=True, alpha=0.7, color='#3498DB')
    
    var_95 = -np.percentile(retornos, 5)
    mascara_cvar = retornos <= -var_95
    cvar_95 = -np.mean(retornos[mascara_cvar]) if np.any(mascara_cvar) else var_95
    
    ax.axvline(x=-var_95, color='orange', linestyle='--', linewidth=2, 
               label=f'VaR 95%: {var_95:.2%}')
    ax.axvline(x=-cvar_95, color='red', linestyle='--', linewidth=2,
               label=f'CVaR 95%: {cvar_95:.2%}')
    
    ax.set_xlabel('Retorno')
    ax.set_ylabel('Densidade')
    ax.set_title(titulo)
    ax.legend()
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

def grafico_heatmap_correlacao(
    dados: pd.DataFrame,
    titulo: str = 'Matriz de Correlação',
    salvar: bool = True,
    nome: str = '22_heatmap_correlacao'
) -> plt.Figure:
    """Gráfico 22: Heatmap de correlações."""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    corr = dados.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, ax=ax, square=True)
    ax.set_title(titulo)
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

def grafico_boxplot_erros(
    erros_por_modelo: Dict[str, np.ndarray],
    titulo: str = 'Distribuição de Erros por Modelo',
    salvar: bool = True,
    nome: str = '23_boxplot_erros'
) -> plt.Figure:
    """Gráfico 23: Boxplot de erros por modelo."""
    fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
    
    dados = [erros for erros in erros_por_modelo.values()]
    labels = list(erros_por_modelo.keys())
    
    bp = ax.boxplot(dados, labels=labels, patch_artist=True)
    
    cores = plt.cm.Set3(np.linspace(0, 1, len(dados)))
    for patch, cor in zip(bp['boxes'], cores):
        patch.set_facecolor(cor)
    
    ax.set_ylabel('Erro')
    ax.set_title(titulo)
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

def grafico_previsao_vs_real(
    real: np.ndarray,
    previsto: np.ndarray,
    datas: Optional[np.ndarray] = None,
    ic_inferior: Optional[np.ndarray] = None,
    ic_superior: Optional[np.ndarray] = None,
    titulo: str = 'Previsão vs Realizado',
    salvar: bool = True,
    nome: str = '28_previsao_vs_real'
) -> plt.Figure:
    """Gráfico 28: Previsão versus realizado (backtest)."""
    fig, ax = plt.subplots(figsize=TAMANHO_FIGURA)
    
    x = datas if datas is not None else np.arange(len(real))
    
    ax.plot(x, real, 'b-', linewidth=2, label='Real')
    ax.plot(x, previsto, 'r--', linewidth=2, label='Previsto')
    
    if ic_inferior is not None and ic_superior is not None:
        ax.fill_between(x, ic_inferior, ic_superior, alpha=0.2, color='red')
    
    ax.set_xlabel('Data')
    ax.set_ylabel('Preço')
    ax.set_title(titulo)
    ax.legend()
    
    plt.tight_layout()
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

def grafico_dashboard_resumo(
    dados_historicos: pd.DataFrame,
    retornos: np.ndarray,
    trajetorias: np.ndarray,
    tempos: np.ndarray,
    metricas: Dict[str, float],
    titulo: str = 'Dashboard - Resumo da Análise',
    salvar: bool = True,
    nome: str = '30_dashboard_resumo'
) -> plt.Figure:
    """Gráfico 30: Dashboard resumo final."""
    fig = plt.figure(figsize=(16, 12))
    
    # Layout 2x3
    ax1 = fig.add_subplot(2, 3, 1)
    ax2 = fig.add_subplot(2, 3, 2)
    ax3 = fig.add_subplot(2, 3, 3)
    ax4 = fig.add_subplot(2, 3, 4)
    ax5 = fig.add_subplot(2, 3, 5)
    ax6 = fig.add_subplot(2, 3, 6)
    
    # 1. Série histórica
    ax1.plot(dados_historicos.index, dados_historicos['Fechamento'], 'b-', linewidth=1)
    ax1.set_title('Série Histórica')
    ax1.set_xlabel('Data')
    ax1.set_ylabel('Preço')
    
    # 2. Distribuição de retornos
    ax2.hist(retornos, bins=40, density=True, alpha=0.7, color='#3498DB')
    ax2.set_title('Distribuição de Retornos')
    ax2.set_xlabel('Retorno')
    
    # 3. Trajetórias simuladas
    for i in range(min(50, trajetorias.shape[0])):
        ax3.plot(tempos, trajetorias[i], alpha=0.2, linewidth=0.5)
    ax3.plot(tempos, np.mean(trajetorias, axis=0), 'k-', linewidth=2)
    ax3.set_title('Trajetórias Simuladas')
    ax3.set_xlabel('Tempo')
    ax3.set_ylabel('Preço')
    
    # 4. Fan chart
    percentis = [(5, 95), (25, 75)]
    cores = ['#AED6F1', '#5DADE2']
    for (p_low, p_high), cor in zip(percentis, cores):
        ax4.fill_between(tempos,
                        np.percentile(trajetorias, p_low, axis=0),
                        np.percentile(trajetorias, p_high, axis=0),
                        alpha=0.5, color=cor)
    ax4.plot(tempos, np.median(trajetorias, axis=0), 'k-', linewidth=2)
    ax4.set_title('Cone de Previsão')
    ax4.set_xlabel('Tempo')
    ax4.set_ylabel('Preço')
    
    # 5. Distribuição final
    precos_finais = trajetorias[:, -1]
    ax5.hist(precos_finais, bins=40, density=True, alpha=0.7, color='#2ECC71')
    ax5.axvline(np.mean(precos_finais), color='red', linestyle='--', label=f'Média: {np.mean(precos_finais):.2f}')
    ax5.set_title('Distribuição de Preços Finais')
    ax5.set_xlabel('Preço')
    ax5.legend()
    
    # 6. Métricas
    ax6.axis('off')
    texto = "MÉTRICAS\n" + "=" * 30 + "\n"
    for chave, valor in list(metricas.items())[:8]:
        if isinstance(valor, float):
            texto += f"{chave}: {valor:.4f}\n"
        else:
            texto += f"{chave}: {valor}\n"
    ax6.text(0.1, 0.5, texto, fontsize=11, family='monospace',
             verticalalignment='center', transform=ax6.transAxes)
    ax6.set_title('Estatísticas')
    
    fig.suptitle(titulo, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if salvar:
        fig.savefig(obter_caminho_grafico(nome), dpi=DPI_FIGURA, bbox_inches='tight')
    return fig

# =============================================================================
# FUNÇÃO PRINCIPAL
# =============================================================================

def gerar_todos_graficos(
    dados_historicos: pd.DataFrame,
    retornos: np.ndarray,
    volatilidade: np.ndarray,
    resultados_modelos: Dict[str, Any],
    tempos: np.ndarray
) -> List[str]:
    """
    Gera todos os gráficos disponíveis.
    
    Retorna:
    --------
    List[str]
        Lista de caminhos dos gráficos gerados
    """
    graficos_gerados = []
    
    print("Gerando gráficos...")
    
    # Gráficos de dados históricos
    try:
        grafico_serie_temporal(dados_historicos)
        graficos_gerados.append('01_serie_temporal')
    except Exception as e:
        print(f"  Erro em série temporal: {e}")
    
    try:
        grafico_retornos(retornos)
        graficos_gerados.append('02_retornos')
    except Exception as e:
        print(f"  Erro em retornos: {e}")
    
    try:
        grafico_distribuicao_retornos(retornos)
        graficos_gerados.append('03_distribuicao_retornos')
    except Exception as e:
        print(f"  Erro em distribuição: {e}")
    
    try:
        grafico_qq(retornos)
        graficos_gerados.append('04_qqplot')
    except Exception as e:
        print(f"  Erro em QQ-plot: {e}")
    
    try:
        grafico_volatilidade_realizada(volatilidade)
        graficos_gerados.append('05_volatilidade_realizada')
    except Exception as e:
        print(f"  Erro em volatilidade: {e}")
    
    try:
        grafico_acf(retornos)
        graficos_gerados.append('06_acf')
    except Exception as e:
        print(f"  Erro em ACF: {e}")
    
    try:
        grafico_acf_retornos_quadraticos(retornos)
        graficos_gerados.append('07_acf_quadraticos')
    except Exception as e:
        print(f"  Erro em ACF quadráticos: {e}")
    
    print(f"✓ {len(graficos_gerados)} gráficos gerados em {DIRETORIO_GRAFICOS}")
    
    return graficos_gerados

print("✓ Módulo 18 - Gráficos carregado com sucesso")
