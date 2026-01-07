"""
Módulo 02 - Dados
=================
Coleta e processamento de dados reais de ações brasileiras via yfinance.

Autor: Luiz Tiago Wilcke
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Tuple
from pathlib import Path
import warnings

from .modulo_01_configuracao import (
    ATIVOS_BRASILEIROS, 
    ANOS_HISTORICO,
    DIRETORIO_DADOS,
    obter_caminho_dados
)

warnings.filterwarnings('ignore')

# =============================================================================
# FUNÇÕES DE COLETA DE DADOS
# =============================================================================

def coletar_dados_ativo(
    ticker: str,
    data_inicio: Optional[str] = None,
    data_fim: Optional[str] = None,
    usar_cache: bool = True
) -> pd.DataFrame:
    """
    Coleta dados históricos de um ativo via yfinance.
    
    Parâmetros:
    -----------
    ticker : str
        Símbolo do ativo (ex: 'PETR4.SA', '^BVSP')
    data_inicio : str, opcional
        Data inicial no formato 'YYYY-MM-DD'
    data_fim : str, opcional
        Data final no formato 'YYYY-MM-DD'
    usar_cache : bool
        Se True, usa cache local quando disponível
        
    Retorna:
    --------
    pd.DataFrame
        DataFrame com dados OHLCV
    """
    # Definir datas padrão
    if data_fim is None:
        data_fim = datetime.now().strftime('%Y-%m-%d')
    if data_inicio is None:
        data_inicio = (datetime.now() - timedelta(days=365 * ANOS_HISTORICO)).strftime('%Y-%m-%d')
    
    # Verificar cache
    nome_cache = ticker.replace('^', 'INDICE_').replace('.', '_')
    caminho_cache = obter_caminho_dados(f"cache_{nome_cache}")
    
    if usar_cache and caminho_cache.exists():
        try:
            dados_cache = pd.read_csv(caminho_cache, index_col=0, parse_dates=True)
            # Verificar se dados estão atualizados
            ultima_data = dados_cache.index[-1].strftime('%Y-%m-%d')
            if ultima_data >= data_fim:
                print(f"  → Usando cache para {ticker}")
                return dados_cache
        except Exception:
            pass
    
    # Baixar dados
    print(f"  → Baixando dados de {ticker}...")
    try:
        ativo = yf.Ticker(ticker)
        dados = ativo.history(start=data_inicio, end=data_fim, auto_adjust=True)
        
        if dados.empty:
            raise ValueError(f"Nenhum dado encontrado para {ticker}")
        
        # Renomear colunas para português
        dados.columns = ['Abertura', 'Maximo', 'Minimo', 'Fechamento', 'Volume']
        if 'Dividends' in dados.columns:
            dados = dados.drop(['Dividends', 'Stock Splits'], axis=1, errors='ignore')
        
        # Salvar cache
        dados.to_csv(caminho_cache)
        
        return dados
        
    except Exception as e:
        print(f"  ✗ Erro ao baixar {ticker}: {e}")
        return pd.DataFrame()

def coletar_dados_ibovespa(
    data_inicio: Optional[str] = None,
    data_fim: Optional[str] = None
) -> pd.DataFrame:
    """Coleta dados do índice IBOVESPA."""
    return coletar_dados_ativo("^BVSP", data_inicio, data_fim)

def coletar_multiplos_ativos(
    tickers: Optional[List[str]] = None,
    data_inicio: Optional[str] = None,
    data_fim: Optional[str] = None
) -> Dict[str, pd.DataFrame]:
    """
    Coleta dados de múltiplos ativos.
    
    Retorna:
    --------
    Dict[str, pd.DataFrame]
        Dicionário com dados de cada ativo
    """
    if tickers is None:
        tickers = ATIVOS_BRASILEIROS
        
    dados = {}
    print(f"Coletando dados de {len(tickers)} ativos...")
    
    for ticker in tickers:
        df = coletar_dados_ativo(ticker, data_inicio, data_fim)
        if not df.empty:
            dados[ticker] = df
            
    print(f"✓ Dados coletados para {len(dados)} ativos")
    return dados

# =============================================================================
# FUNÇÕES DE PROCESSAMENTO
# =============================================================================

def calcular_retornos_log(precos: pd.Series) -> pd.Series:
    """
    Calcula retornos logarítmicos.
    
    r_t = ln(S_t / S_{t-1})
    """
    retornos = np.log(precos / precos.shift(1))
    return retornos.dropna()

def calcular_retornos_simples(precos: pd.Series) -> pd.Series:
    """
    Calcula retornos simples.
    
    r_t = (S_t - S_{t-1}) / S_{t-1}
    """
    retornos = precos.pct_change()
    return retornos.dropna()

def calcular_volatilidade_realizada(
    retornos: pd.Series,
    janela: int = 21
) -> pd.Series:
    """
    Calcula volatilidade realizada com janela móvel.
    
    Parâmetros:
    -----------
    retornos : pd.Series
        Série de retornos
    janela : int
        Tamanho da janela (padrão: 21 dias = 1 mês)
        
    Retorna:
    --------
    pd.Series
        Volatilidade anualizada
    """
    volatilidade = retornos.rolling(window=janela).std() * np.sqrt(252)
    return volatilidade.dropna()

def calcular_estatisticas_descritivas(dados: pd.DataFrame) -> Dict[str, float]:
    """
    Calcula estatísticas descritivas dos dados.
    
    Retorna:
    --------
    Dict com estatísticas
    """
    retornos = calcular_retornos_log(dados['Fechamento'])
    
    estatisticas = {
        'media_retorno_diario': retornos.mean(),
        'media_retorno_anual': retornos.mean() * 252,
        'volatilidade_diaria': retornos.std(),
        'volatilidade_anual': retornos.std() * np.sqrt(252),
        'assimetria': retornos.skew(),
        'curtose': retornos.kurtosis(),
        'minimo': retornos.min(),
        'maximo': retornos.max(),
        'preco_inicial': dados['Fechamento'].iloc[0],
        'preco_final': dados['Fechamento'].iloc[-1],
        'retorno_total': (dados['Fechamento'].iloc[-1] / dados['Fechamento'].iloc[0] - 1) * 100,
        'numero_observacoes': len(dados)
    }
    
    return estatisticas

def preparar_dados_para_modelo(dados: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Prepara dados para uso nos modelos SDE.
    
    Retorna:
    --------
    Tuple contendo:
        - precos: array de preços
        - retornos: array de retornos log
        - info: dicionário com informações adicionais
    """
    precos = dados['Fechamento'].values
    retornos = calcular_retornos_log(dados['Fechamento']).values
    
    info = {
        'datas': dados.index.tolist(),
        'preco_inicial': precos[0],
        'preco_final': precos[-1],
        'mu_empirico': np.mean(retornos) * 252,  # Anualizado
        'sigma_empirico': np.std(retornos) * np.sqrt(252),  # Anualizado
        'n_observacoes': len(precos)
    }
    
    return precos, retornos, info

def detectar_outliers(retornos: np.ndarray, n_sigma: float = 3.0) -> np.ndarray:
    """
    Detecta outliers nos retornos usando critério de n desvios padrão.
    
    Retorna:
    --------
    np.ndarray
        Índices dos outliers
    """
    media = np.mean(retornos)
    desvio = np.std(retornos)
    
    limite_inferior = media - n_sigma * desvio
    limite_superior = media + n_sigma * desvio
    
    outliers = np.where((retornos < limite_inferior) | (retornos > limite_superior))[0]
    
    return outliers

def dividir_treino_teste(
    dados: pd.DataFrame,
    proporcao_treino: float = 0.8
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Divide dados em conjuntos de treino e teste.
    """
    n = len(dados)
    ponto_corte = int(n * proporcao_treino)
    
    dados_treino = dados.iloc[:ponto_corte]
    dados_teste = dados.iloc[ponto_corte:]
    
    return dados_treino, dados_teste

print("✓ Módulo 02 - Dados carregado com sucesso")
