#!/usr/bin/env python3
"""
Modelo Matemático para Previsão de Preços de Ações B3
=====================================================

Sistema de previsão de preços de ações na bolsa brasileira usando
Equações Diferenciais Estocásticas (EDEs) avançadas.

Autor: Luiz Tiago Wilcke

Modelos Implementados:
- GBM (Geometric Brownian Motion)
- Heston (Volatilidade Estocástica)
- Merton (Jump-Diffusion)
- Bates (Heston + Jumps)
- Rough Bergomi (Volatilidade Fracionária)
- MHEB - Modelo Híbrido Estocástico Brasileiro (Inovação)
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Backend não-interativo
import matplotlib.pyplot as plt

# Importar módulos do sistema
from src.modulo_01_configuracao import (
    configurar_semente, 
    SEMENTE_ALEATORIA,
    DIRETORIO_GRAFICOS,
    PARAMETROS_GBM, PARAMETROS_HESTON, PARAMETROS_MERTON,
    PARAMETROS_BATES, PARAMETROS_BERGOMI, PARAMETROS_HIBRIDO
)
from src.modulo_02_dados import (
    coletar_dados_ibovespa,
    coletar_dados_ativo,
    calcular_retornos_log,
    calcular_volatilidade_realizada,
    preparar_dados_para_modelo,
    dividir_treino_teste
)
from src.modulo_03_utilidades import medir_tempo
from src.modulo_07_modelo_gbm import ModeloGBM, calibrar_gbm
from src.modulo_08_modelo_heston import ModeloHeston, calibrar_heston_momentos
from src.modulo_09_modelo_merton import ModeloMerton, calibrar_merton
from src.modulo_10_modelo_bates import ModeloBates, calibrar_bates
from src.modulo_11_modelo_bergomi import ModeloRoughBergomi, calibrar_bergomi
from src.modulo_12_modelo_hibrido import ModeloHibridoEstocasticoBrasileiro, calibrar_modelo_hibrido
from src.modulo_13_calibracao import CalibradorModelos
from src.modulo_14_monte_carlo import SimuladorMonteCarlo
from src.modulo_16_analise_estatistica import AnalisadorEstatistico
from src.modulo_17_metricas import calcular_todas_metricas
from src.modulo_18_graficos import (
    grafico_serie_temporal,
    grafico_retornos,
    grafico_distribuicao_retornos,
    grafico_qq,
    grafico_volatilidade_realizada,
    grafico_acf,
    grafico_acf_retornos_quadraticos,
    grafico_trajetorias,
    grafico_fan_chart,
    grafico_distribuicao_final,
    grafico_dashboard_resumo
)
from src.modulo_19_previsao import SistemaPrevisao
from src.modulo_20_comparacao import ComparadorModelos
from src.modulo_21_relatorios import GeradorRelatorios, gerar_relatorio_completo


def main():
    """Função principal de execução."""
    
    print("=" * 70)
    print("MODELO MATEMÁTICO PARA PREVISÃO DE PREÇOS DE AÇÕES B3")
    print("Autor: Luiz Tiago Wilcke")
    print("=" * 70)
    print()
    
    # Configurar semente para reprodutibilidade
    configurar_semente(SEMENTE_ALEATORIA)
    
    # =========================================================================
    # ETAPA 1: COLETA DE DADOS
    # =========================================================================
    print("\n" + "=" * 70)
    print("ETAPA 1: COLETA DE DADOS")
    print("=" * 70)
    
    print("\nBaixando dados do IBOVESPA...")
    dados_ibovespa = coletar_dados_ibovespa()
    
    if dados_ibovespa.empty:
        print("ERRO: Não foi possível obter dados. Usando dados simulados...")
        # Gerar dados simulados para demonstração
        np.random.seed(42)
        n = 1260  # 5 anos
        precos = 100000 * np.exp(np.cumsum(0.0003 + 0.015 * np.random.randn(n)))
        datas = pd.date_range(end=pd.Timestamp.now(), periods=n, freq='B')
        dados_ibovespa = pd.DataFrame({
            'Fechamento': precos,
            'Abertura': precos * (1 + 0.002 * np.random.randn(n)),
            'Maximo': precos * (1 + np.abs(0.01 * np.random.randn(n))),
            'Minimo': precos * (1 - np.abs(0.01 * np.random.randn(n))),
            'Volume': np.random.randint(1e9, 2e10, n)
        }, index=datas)
    
    print(f"✓ Dados coletados: {len(dados_ibovespa)} observações")
    print(f"  Período: {dados_ibovespa.index[0].date()} a {dados_ibovespa.index[-1].date()}")
    print(f"  Preço inicial: R$ {dados_ibovespa['Fechamento'].iloc[0]:,.2f}")
    print(f"  Preço final: R$ {dados_ibovespa['Fechamento'].iloc[-1]:,.2f}")
    
    # Preparar dados
    precos, retornos, info = preparar_dados_para_modelo(dados_ibovespa)
    volatilidade = calcular_volatilidade_realizada(pd.Series(retornos)).values
    
    # Dividir em treino e teste
    dados_treino, dados_teste = dividir_treino_teste(dados_ibovespa, 0.8)
    _, retornos_treino, info_treino = preparar_dados_para_modelo(dados_treino)
    
    print(f"\n  Dados de treino: {len(dados_treino)} observações")
    print(f"  Dados de teste: {len(dados_teste)} observações")
    
    # =========================================================================
    # ETAPA 2: ANÁLISE ESTATÍSTICA
    # =========================================================================
    print("\n" + "=" * 70)
    print("ETAPA 2: ANÁLISE ESTATÍSTICA")
    print("=" * 70)
    
    analisador = AnalisadorEstatistico(retornos)
    resultados_analise = analisador.executar_analise_completa()
    
    print(analisador.resumo())
    
    # =========================================================================
    # ETAPA 3: CALIBRAÇÃO DOS MODELOS
    # =========================================================================
    print("\n" + "=" * 70)
    print("ETAPA 3: CALIBRAÇÃO DOS MODELOS")
    print("=" * 70)
    
    calibrador = CalibradorModelos(retornos_treino)
    parametros_calibrados = calibrador.calibrar_todos()
    
    print(calibrador.resumo())
    
    # Criar modelos calibrados
    modelos = {
        'GBM': ModeloGBM(calibrador.calibrar_gbm()),
        'Heston': ModeloHeston(calibrador.calibrar_heston()),
        'Merton': ModeloMerton(calibrador.calibrar_merton()),
        'Bates': ModeloBates(calibrador.calibrar_bates()),
        'Bergomi': ModeloRoughBergomi(calibrador.calibrar_bergomi()),
        'MHEB': ModeloHibridoEstocasticoBrasileiro(calibrador.calibrar_hibrido())
    }
    
    print(f"\n✓ {len(modelos)} modelos calibrados com sucesso")
    
    # =========================================================================
    # ETAPA 4: SIMULAÇÃO MONTE CARLO
    # =========================================================================
    print("\n" + "=" * 70)
    print("ETAPA 4: SIMULAÇÃO MONTE CARLO")
    print("=" * 70)
    
    S0 = precos[-1]  # Último preço
    n_simulacoes = 5000
    horizonte = 252  # 1 ano
    T = 1.0
    
    resultados_simulacao = {}
    
    for nome, modelo in modelos.items():
        print(f"\n  Simulando {nome}...", end=" ")
        try:
            simulador = SimuladorMonteCarlo(modelo)
            resultado = simulador.simular(S0, n_simulacoes, horizonte, T, semente=42)
            resultados_simulacao[nome] = resultado
            print(f"✓ Média final: R$ {resultado.preco_final_media:,.2f}")
        except Exception as e:
            print(f"✗ Erro: {e}")
    
    # =========================================================================
    # ETAPA 5: GERAÇÃO DE GRÁFICOS
    # =========================================================================
    print("\n" + "=" * 70)
    print("ETAPA 5: GERAÇÃO DE GRÁFICOS")
    print("=" * 70)
    
    print(f"\nSalvando gráficos em: {DIRETORIO_GRAFICOS}")
    
    # Gráficos de dados históricos
    print("\n  Gerando gráficos de dados históricos...")
    try:
        grafico_serie_temporal(dados_ibovespa, titulo='IBOVESPA - Série Histórica')
        print("    ✓ 01_serie_temporal.png")
    except Exception as e:
        print(f"    ✗ Erro: {e}")
    
    try:
        grafico_retornos(retornos, titulo='IBOVESPA - Retornos Diários')
        print("    ✓ 02_retornos.png")
    except Exception as e:
        print(f"    ✗ Erro: {e}")
    
    try:
        grafico_distribuicao_retornos(retornos)
        print("    ✓ 03_distribuicao_retornos.png")
    except Exception as e:
        print(f"    ✗ Erro: {e}")
    
    try:
        grafico_qq(retornos)
        print("    ✓ 04_qqplot.png")
    except Exception as e:
        print(f"    ✗ Erro: {e}")
    
    try:
        grafico_volatilidade_realizada(volatilidade)
        print("    ✓ 05_volatilidade_realizada.png")
    except Exception as e:
        print(f"    ✗ Erro: {e}")
    
    try:
        grafico_acf(retornos)
        print("    ✓ 06_acf.png")
    except Exception as e:
        print(f"    ✗ Erro: {e}")
    
    try:
        grafico_acf_retornos_quadraticos(retornos)
        print("    ✓ 07_acf_quadraticos.png")
    except Exception as e:
        print(f"    ✗ Erro: {e}")
    
    # Gráficos de simulação
    print("\n  Gerando gráficos de simulação...")
    tempos = np.linspace(0, T, horizonte + 1)
    
    contador_grafico = 8
    for nome, resultado in resultados_simulacao.items():
        try:
            grafico_trajetorias(
                resultado.trajetorias, 
                tempos, 
                titulo=f'Trajetórias - {nome}',
                nome=f'{contador_grafico:02d}_trajetorias_{nome.lower()}'
            )
            print(f"    ✓ {contador_grafico:02d}_trajetorias_{nome.lower()}.png")
            contador_grafico += 1
        except Exception as e:
            print(f"    ✗ Erro em {nome}: {e}")
            contador_grafico += 1
    
    # Fan chart do MHEB
    if 'MHEB' in resultados_simulacao:
        try:
            grafico_fan_chart(
                tempos,
                resultados_simulacao['MHEB'].trajetorias,
                S0,
                titulo='Cone de Previsão - MHEB',
                nome='17_fan_chart_mheb'
            )
            print("    ✓ 17_fan_chart_mheb.png")
        except Exception as e:
            print(f"    ✗ Erro fan chart: {e}")
    
    # Distribuição final
    if 'MHEB' in resultados_simulacao:
        try:
            grafico_distribuicao_final(
                resultados_simulacao['MHEB'].trajetorias[:, -1],
                S0,
                titulo='Distribuição de Preços Finais - MHEB',
                nome='18_distribuicao_final_mheb'
            )
            print("    ✓ 18_distribuicao_final_mheb.png")
        except Exception as e:
            print(f"    ✗ Erro distribuição final: {e}")
    
    # Dashboard resumo
    if 'MHEB' in resultados_simulacao:
        try:
            metricas_resumo = {
                'Volatilidade Anual': info['sigma_empirico'],
                'Retorno Anual': info['mu_empirico'],
                'VaR 95%': resultados_simulacao['MHEB'].VaR_95,
                'CVaR 95%': resultados_simulacao['MHEB'].CVaR_95,
                'Preço Médio Previsto': resultados_simulacao['MHEB'].preco_final_media
            }
            grafico_dashboard_resumo(
                dados_ibovespa,
                retornos,
                resultados_simulacao['MHEB'].trajetorias,
                tempos,
                metricas_resumo,
                titulo='Dashboard - Análise IBOVESPA',
                nome='30_dashboard_resumo'
            )
            print("    ✓ 30_dashboard_resumo.png")
        except Exception as e:
            print(f"    ✗ Erro dashboard: {e}")
    
    # =========================================================================
    # ETAPA 6: COMPARAÇÃO DE MODELOS
    # =========================================================================
    print("\n" + "=" * 70)
    print("ETAPA 6: COMPARAÇÃO DE MODELOS")
    print("=" * 70)
    
    try:
        comparador = ComparadorModelos(modelos, precos)
        resultado_comparacao = comparador.executar_comparacao_completa(S0, horizonte)
        
        print(comparador.resumo(resultado_comparacao))
        print(f"\n✓ Melhor modelo: {resultado_comparacao.melhor_modelo}")
    except Exception as e:
        print(f"Erro na comparação: {e}")
    
    # =========================================================================
    # ETAPA 7: PREVISÃO
    # =========================================================================
    print("\n" + "=" * 70)
    print("ETAPA 7: PREVISÃO COM MODELO MHEB")
    print("=" * 70)
    
    sistema_previsao = SistemaPrevisao(modelos)
    
    previsao_30d = sistema_previsao.prever(S0, horizonte_dias=30, modelo_nome='MHEB')
    print(sistema_previsao.resumo(previsao_30d))
    
    # =========================================================================
    # ETAPA 8: RELATÓRIO FINAL
    # =========================================================================
    print("\n" + "=" * 70)
    print("ETAPA 8: GERAÇÃO DE RELATÓRIO")
    print("=" * 70)
    
    gerador = GeradorRelatorios()
    
    dados_analise = {
        'ativo': 'IBOVESPA',
        'periodo_inicio': str(dados_ibovespa.index[0].date()),
        'periodo_fim': str(dados_ibovespa.index[-1].date()),
        'n_observacoes': len(dados_ibovespa),
        'estatisticas': resultados_analise.get('retornos', {})
    }
    
    metricas_modelos = {}
    for nome in modelos.keys():
        if nome in resultados_simulacao:
            metricas_modelos[nome] = {
                'Preco_Final_Medio': resultados_simulacao[nome].preco_final_media,
                'VaR_95': resultados_simulacao[nome].VaR_95,
                'CVaR_95': resultados_simulacao[nome].CVaR_95
            }
    
    previsoes = {30: previsao_30d}
    
    try:
        relatorio = gerador.gerar_relatorio_texto(dados_analise, metricas_modelos, previsoes)
        print("✓ Relatório gerado com sucesso")
    except Exception as e:
        print(f"Erro ao gerar relatório: {e}")
    
    # Sumário executivo
    try:
        sumario = gerador.gerar_sumario_executivo('MHEB', previsao_30d, metricas_resumo)
        print(sumario)
    except Exception as e:
        print(f"Erro sumário: {e}")
    
    # =========================================================================
    # CONCLUSÃO
    # =========================================================================
    print("\n" + "=" * 70)
    print("EXECUÇÃO CONCLUÍDA COM SUCESSO!")
    print("=" * 70)
    print(f"\nGráficos salvos em: {DIRETORIO_GRAFICOS}")
    print("Autor: Luiz Tiago Wilcke")
    print("=" * 70)
    
    plt.close('all')
    
    return {
        'dados': dados_ibovespa,
        'modelos': modelos,
        'resultados_simulacao': resultados_simulacao,
        'previsao': previsao_30d
    }


if __name__ == "__main__":
    resultados = main()
