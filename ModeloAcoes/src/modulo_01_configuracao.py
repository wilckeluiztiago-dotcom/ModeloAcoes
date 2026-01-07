"""
Módulo 01 - Configuração
========================
Configurações globais e parâmetros padrão para o modelo de previsão de ações.

Autor: Luiz Tiago Wilcke
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Any
import numpy as np

# =============================================================================
# CONSTANTES GLOBAIS
# =============================================================================

# Semente para reprodutibilidade
SEMENTE_ALEATORIA: int = 42

# Diretórios
DIRETORIO_BASE: Path = Path(__file__).parent.parent
DIRETORIO_GRAFICOS: Path = DIRETORIO_BASE / "graficos"
DIRETORIO_DADOS: Path = DIRETORIO_BASE / "dados"

# Garantir que diretórios existam
DIRETORIO_GRAFICOS.mkdir(exist_ok=True)
DIRETORIO_DADOS.mkdir(exist_ok=True)

# Configurações de plotagem
ESTILO_GRAFICO: str = "seaborn-v0_8-darkgrid"
TAMANHO_FIGURA: tuple = (12, 8)
DPI_FIGURA: int = 150
FORMATO_SALVAMENTO: str = "png"

# Ativos brasileiros padrão
ATIVOS_BRASILEIROS: List[str] = [
    "^BVSP",      # IBOVESPA
    "PETR4.SA",   # Petrobras
    "VALE3.SA",   # Vale
    "ITUB4.SA",   # Itaú
    "BBDC4.SA",   # Bradesco
    "ABEV3.SA",   # Ambev
    "WEGE3.SA",   # WEG
    "RENT3.SA",   # Localiza
    "BBAS3.SA",   # Banco do Brasil
    "MGLU3.SA",   # Magazine Luiza
]

# Período padrão de dados
ANOS_HISTORICO: int = 5

# =============================================================================
# PARÂMETROS DOS MODELOS SDE
# =============================================================================

@dataclass
class ParametrosGBM:
    """Parâmetros para Geometric Brownian Motion."""
    mu: float = 0.10          # Drift (retorno esperado anual)
    sigma: float = 0.25       # Volatilidade anual
    
@dataclass
class ParametrosHeston:
    """Parâmetros para o modelo de volatilidade estocástica de Heston."""
    mu: float = 0.10          # Drift do preço
    v0: float = 0.04          # Variância inicial (volatilidade² inicial)
    kappa: float = 2.0        # Velocidade de reversão à média
    theta: float = 0.04       # Variância de longo prazo
    xi: float = 0.3           # Volatilidade da volatilidade (vol of vol)
    rho: float = -0.7         # Correlação entre preço e volatilidade
    
@dataclass
class ParametrosMerton:
    """Parâmetros para o modelo de Jump-Diffusion de Merton."""
    mu: float = 0.10          # Drift
    sigma: float = 0.20       # Volatilidade do componente contínuo
    lambda_salto: float = 1.0 # Intensidade dos saltos (saltos por ano)
    mu_salto: float = -0.05   # Média do tamanho do salto (log)
    sigma_salto: float = 0.10 # Desvio padrão do tamanho do salto
    
@dataclass
class ParametrosBates:
    """Parâmetros para o modelo Bates (Heston + Jumps)."""
    # Parâmetros Heston
    mu: float = 0.10
    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.3
    rho: float = -0.7
    # Parâmetros de salto
    lambda_salto: float = 0.5
    mu_salto: float = -0.05
    sigma_salto: float = 0.10

@dataclass
class ParametrosBergomi:
    """Parâmetros para o modelo Rough Bergomi."""
    # Parâmetros de volatilidade fracionária
    H: float = 0.1            # Parâmetro de Hurst (< 0.5 para rough)
    eta: float = 1.9          # Vol of vol
    rho: float = -0.9         # Correlação
    xi_inicial: float = 0.04  # Forward variance inicial
    
@dataclass
class ParametrosHibrido:
    """
    Parâmetros para o Modelo Híbrido Estocástico Brasileiro (MHEB).
    Combina rough volatility + stochastic volatility + jumps.
    """
    # Drift
    mu: float = 0.12
    
    # Volatilidade estocástica (componente Heston)
    v0: float = 0.04
    kappa: float = 1.5
    theta: float = 0.04
    xi: float = 0.25
    rho_sv: float = -0.7      # Correlação preço-volatilidade
    
    # Rough volatility (componente Bergomi)
    H: float = 0.15           # Parâmetro de Hurst
    eta: float = 0.5          # Peso do componente rough
    rho_rough: float = -0.5   # Correlação com fBm
    
    # Saltos (componente Merton)
    lambda_salto: float = 0.8
    mu_salto: float = -0.03
    sigma_salto: float = 0.08

# =============================================================================
# CONFIGURAÇÃO DE SIMULAÇÃO
# =============================================================================

@dataclass
class ConfiguracaoSimulacao:
    """Configuração para simulações Monte Carlo."""
    numero_caminhos: int = 10000     # Número de trajetórias
    numero_passos: int = 252         # Passos por trajetória (dias úteis/ano)
    horizonte_dias: int = 252        # Horizonte de previsão
    dt: float = 1/252                # Intervalo de tempo (fração de ano)
    nivel_confianca: float = 0.95    # Nível de confiança para intervalos
    
@dataclass
class ConfiguracaoNumerica:
    """Configuração para métodos numéricos."""
    metodo: str = "milstein"         # euler, milstein, theta
    theta: float = 0.5               # Parâmetro theta (0.5 = Crank-Nicolson)
    tolerancia: float = 1e-6         # Tolerância numérica

# =============================================================================
# INSTÂNCIAS PADRÃO
# =============================================================================

PARAMETROS_GBM = ParametrosGBM()
PARAMETROS_HESTON = ParametrosHeston()
PARAMETROS_MERTON = ParametrosMerton()
PARAMETROS_BATES = ParametrosBates()
PARAMETROS_BERGOMI = ParametrosBergomi()
PARAMETROS_HIBRIDO = ParametrosHibrido()
CONFIGURACAO_SIMULACAO = ConfiguracaoSimulacao()
CONFIGURACAO_NUMERICA = ConfiguracaoNumerica()

# =============================================================================
# FUNÇÕES DE CONFIGURAÇÃO
# =============================================================================

def configurar_semente(semente: int = SEMENTE_ALEATORIA) -> None:
    """Configura a semente aleatória para reprodutibilidade."""
    np.random.seed(semente)
    
def obter_caminho_grafico(nome: str) -> Path:
    """Retorna o caminho completo para salvar um gráfico."""
    return DIRETORIO_GRAFICOS / f"{nome}.{FORMATO_SALVAMENTO}"

def obter_caminho_dados(nome: str) -> Path:
    """Retorna o caminho completo para salvar/carregar dados."""
    return DIRETORIO_DADOS / f"{nome}.csv"

# Configurar semente na importação
configurar_semente()

print("✓ Módulo 01 - Configuração carregado com sucesso")
