# Modelo Matemático para Previsão de Preços de Ações B3

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Autor: Luiz Tiago Wilcke**

Sistema avançado de previsão de preços de ações na bolsa brasileira (B3/IBOVESPA) utilizando **Equações Diferenciais Estocásticas (EDEs)** baseadas em estudos recentes (2024-2025).

## 🎯 Objetivo

Desenvolver e implementar modelos matemáticos inovadores para previsão de preços de ações, incluindo um **Modelo Híbrido Estocástico Brasileiro (MHEB)** original que combina técnicas de rough volatility, volatilidade estocástica e jump-diffusion.

---

## 📐 Fundamentação Matemática

### 1. Geometric Brownian Motion (GBM) - Baseline

O modelo mais básico para preços de ativos:

$$dS_t = \mu S_t \, dt + \sigma S_t \, dW_t$$

**Solução analítica:**

$$S_t = S_0 \exp\left[\left(\mu - \frac{\sigma^2}{2}\right)t + \sigma W_t\right]$$

Onde:
- $S_t$: Preço no tempo $t$
- $\mu$: Drift (retorno esperado)
- $\sigma$: Volatilidade
- $W_t$: Processo de Wiener

---

### 2. Modelo de Heston (Volatilidade Estocástica)

Volatilidade como processo estocástico com reversão à média:

$$dS_t = \mu S_t \, dt + \sqrt{v_t} S_t \, dW_t^S$$

$$dv_t = \kappa(\theta - v_t) \, dt + \xi\sqrt{v_t} \, dW_t^v$$

**Correlação entre processos:**

$$\text{Corr}(dW_t^S, dW_t^v) = \rho$$

Parâmetros:
- $v_t$: Variância instantânea
- $\kappa$: Velocidade de reversão à média
- $\theta$: Variância de longo prazo
- $\xi$: Volatilidade da volatilidade
- $\rho$: Correlação (leverage effect, tipicamente $\rho < 0$)

**Condição de Feller** (garante $v_t > 0$):

$$2\kappa\theta > \xi^2$$

---

### 3. Modelo de Merton (Jump-Diffusion)

Incorpora saltos para capturar movimentos bruscos:

$$dS_t = (\mu - \lambda\bar{k})S_t \, dt + \sigma S_t \, dW_t + S_t \, dJ_t$$

Onde:
- $dJ_t = \sum_{i=1}^{N_t}(e^{Y_i} - 1)$: Processo de Poisson composto
- $\lambda$: Intensidade dos saltos (média por unidade de tempo)
- $Y_i \sim N(\mu_J, \sigma_J^2)$: Tamanho do salto (log)
- $\bar{k} = E[e^Y - 1] = e^{\mu_J + \frac{\sigma_J^2}{2}} - 1$: Compensador

---

### 4. Modelo de Bates (Heston + Jumps)

Combinação de volatilidade estocástica com saltos:

$$dS_t = (\mu - \lambda\bar{k})S_t \, dt + \sqrt{v_t} S_t \, dW_t^S + S_t \, dJ_t$$

$$dv_t = \kappa(\theta - v_t) \, dt + \xi\sqrt{v_t} \, dW_t^v$$

---

### 5. Modelo Rough Bergomi (Volatilidade Fracionária)

Baseado em estudos recentes que mostram que a volatilidade é "rough" (H < 0.5):

$$dS_t = \mu S_t \, dt + \sqrt{V_t} S_t \, dW_t$$

$$V_t = \xi(t) \exp\left(\eta W_t^H - \frac{\eta^2}{2}t^{2H}\right)$$

Onde:
- $W_t^H$: Movimento Browniano Fracionário com parâmetro de Hurst $H$
- $H < 0.5$: Indica comportamento rough (anti-persistente)
- $\xi(t)$: Forward variance curve
- $\eta$: Volatilidade da volatilidade

**Covariância do fBm:**

$$\text{Cov}(W_s^H, W_t^H) = \frac{1}{2}\left(|s|^{2H} + |t|^{2H} - |t-s|^{2H}\right)$$

---

### 6. MHEB - Modelo Híbrido Estocástico Brasileiro (INOVAÇÃO)

**Modelo proposto neste trabalho**, combinando as melhores características:

$$\boxed{dS_t = (\mu - \lambda\bar{k})S_t \, dt + \sqrt{V_t} S_t \, dW_t^S + S_t \, dJ_t}$$

$$\boxed{dV_t = \kappa(\theta - V_t) \, dt + \xi\sqrt{V_t} \, dW_t^v + \eta V_t \, dW_t^H}$$

**Componentes:**
1. **Heston**: Volatilidade estocástica com reversão à média ($\kappa, \theta, \xi$)
2. **Rough**: Perturbação fracionária na volatilidade ($\eta, W_t^H$ com $H < 0.5$)
3. **Merton**: Saltos no preço ($\lambda, \mu_J, \sigma_J$)

**Motivação:**
- Captura clustering de volatilidade (mercado brasileiro volátil)
- Modela comportamento rough observado empiricamente
- Incorpora saltos durante crises e eventos corporativos

---

## 🔢 Métodos Numéricos

### Euler-Maruyama

$$X_{n+1} = X_n + a(t_n, X_n)\Delta t + b(t_n, X_n)\Delta W_n$$

### Milstein (Convergência Superior)

$$X_{n+1} = X_n + a\Delta t + b\Delta W_n + \frac{1}{2}b\frac{\partial b}{\partial x}(\Delta W_n^2 - \Delta t)$$

### θ-Scheme (Estabilidade)

$$X_{n+1} = X_n + [(1-\theta)a_n + \theta a_{n+1}]\Delta t + b_n\Delta W_n$$

---

## 📁 Estrutura do Projeto

```
ModeloAcoes/
├── main.py                          # Execução principal
├── README.md                        # Documentação
├── requirements.txt                 # Dependências
├── src/
│   ├── __init__.py
│   ├── modulo_01_configuracao.py    # Configurações globais
│   ├── modulo_02_dados.py           # Coleta dados via yfinance
│   ├── modulo_03_utilidades.py      # Funções auxiliares
│   ├── modulo_04_processos_wiener.py# Processos de Wiener
│   ├── modulo_05_mov_brown_frac.py  # Movimento Browniano Fracionário
│   ├── modulo_06_processos_salto.py # Processos de Poisson/saltos
│   ├── modulo_07_modelo_gbm.py      # GBM clássico
│   ├── modulo_08_modelo_heston.py   # Modelo Heston
│   ├── modulo_09_modelo_merton.py   # Merton Jump-Diffusion
│   ├── modulo_10_modelo_bates.py    # Bates (Heston + Jumps)
│   ├── modulo_11_modelo_bergomi.py  # Rough Bergomi
│   ├── modulo_12_modelo_hibrido.py  # MHEB (modelo proposto)
│   ├── modulo_13_calibracao.py      # Calibração de parâmetros
│   ├── modulo_14_monte_carlo.py     # Simulações Monte Carlo
│   ├── modulo_15_metodos_numericos.py # Euler, Milstein, θ-Scheme
│   ├── modulo_16_analise_estatistica.py # Análises estatísticas
│   ├── modulo_17_metricas.py        # Métricas (MSE, VaR, Sharpe)
│   ├── modulo_18_graficos.py        # Visualizações (30+ gráficos)
│   ├── modulo_19_previsao.py        # Sistema de previsão
│   ├── modulo_20_comparacao.py      # Comparação de modelos
│   └── modulo_21_relatorios.py      # Geração de relatórios
├── graficos/                        # Gráficos gerados
└── dados/                           # Cache de dados
```

---

## 🚀 Instalação e Uso

### Requisitos

```bash
pip install -r requirements.txt
```

### Execução

```bash
python main.py
```

### Saída

O sistema irá:
1. Baixar dados históricos do IBOVESPA
2. Realizar análise estatística
3. Calibrar todos os 6 modelos
4. Executar simulações Monte Carlo
5. Gerar 30+ gráficos
6. Comparar modelos
7. Gerar previsões
8. Criar relatório final

---

## 📊 Gráficos Gerados

| # | Gráfico | Descrição |
|---|---------|-----------|
| 01 | Série Temporal | Preços históricos |
| 02 | Retornos | Retornos logarítmicos |
| 03 | Distribuição | Histograma de retornos |
| 04 | QQ-Plot | Comparação com normal |
| 05 | Volatilidade | Volatilidade realizada |
| 06 | ACF | Autocorrelação |
| 07 | ACF² | Clustering de volatilidade |
| 08-13 | Trajetórias | Simulações por modelo |
| 14 | Comparação | Médias dos modelos |
| 15 | Convergência | Euler vs Milstein |
| 17 | Fan Chart | Cone de previsão |
| 18 | Distribuição Final | Preços finais |
| 22 | Heatmap | Correlações |
| 23 | Boxplot | Erros por modelo |
| 24 | VaR/CVaR | Distribuição de risco |
| 28 | Backtest | Previsão vs Real |
| 30 | Dashboard | Resumo final |

---

## 📈 Métricas de Avaliação

### Métricas de Erro
- **MSE**: Mean Squared Error
- **RMSE**: Root MSE
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error
- **R²**: Coeficiente de determinação

### Métricas Financeiras
- **Sharpe Ratio**: Retorno ajustado pelo risco
- **Sortino Ratio**: Considera apenas downside
- **VaR**: Value at Risk (95%)
- **CVaR**: Conditional VaR / Expected Shortfall
- **Max Drawdown**: Máxima perda do pico

---

## 📚 Referências

1. **Heston, S.L.** (1993). "A Closed-Form Solution for Options with Stochastic Volatility"
2. **Merton, R.C.** (1976). "Option Pricing When Underlying Stock Returns Are Discontinuous"
3. **Bates, D.S.** (1996). "Jumps and Stochastic Volatility"
4. **Bayer, C., Friz, P., Gatheral, J.** (2016). "Pricing under rough volatility"
5. **Gatheral, J., Jaisson, T., Rosenbaum, M.** (2018). "Volatility is rough"

---

## 📝 Licença

MIT License - Uso livre com atribuição.

---

## 👨‍💻 Autor

**Luiz Tiago Wilcke**

*Modelo Matemático para Previsão de Preços de Ações na Bolsa de Valores Brasileira*
