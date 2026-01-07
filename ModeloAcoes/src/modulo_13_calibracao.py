"""
Módulo 13 - Calibração
======================
Estimação de parâmetros para todos os modelos SDE.

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Dict, Any, Optional, Callable
from scipy.optimize import minimize, differential_evolution
from scipy.stats import norm
from dataclasses import asdict

from .modulo_01_configuracao import (
    ParametrosGBM, ParametrosHeston, ParametrosMerton,
    ParametrosBates, ParametrosBergomi, ParametrosHibrido
)
from .modulo_02_dados import calcular_retornos_log, calcular_volatilidade_realizada
from .modulo_03_utilidades import medir_tempo

# =============================================================================
# CALIBRAÇÃO POR MÁXIMA VEROSSIMILHANÇA
# =============================================================================

def log_verossimilhanca_gbm(
    parametros: tuple,
    retornos: np.ndarray,
    dt: float
) -> float:
    """
    Calcula log-verossimilhança para o modelo GBM.
    
    Retornos ~ N((μ - σ²/2)dt, σ²dt)
    """
    mu, sigma = parametros
    
    if sigma <= 0:
        return 1e10
    
    media = (mu - 0.5 * sigma**2) * dt
    variancia = sigma**2 * dt
    
    # Log-verossimilhança
    n = len(retornos)
    ll = -0.5 * n * np.log(2 * np.pi * variancia)
    ll -= 0.5 * np.sum((retornos - media)**2) / variancia
    
    return -ll  # Retorna negativo para minimização

@medir_tempo
def calibrar_gbm_mle(
    retornos: np.ndarray,
    dt: float = 1/252
) -> ParametrosGBM:
    """
    Calibra GBM por máxima verossimilhança.
    """
    # Estimativa inicial
    mu0 = np.mean(retornos) / dt + 0.5 * (np.std(retornos) / np.sqrt(dt))**2
    sigma0 = np.std(retornos) / np.sqrt(dt)
    
    resultado = minimize(
        log_verossimilhanca_gbm,
        x0=[mu0, sigma0],
        args=(retornos, dt),
        method='L-BFGS-B',
        bounds=[(None, None), (0.001, None)]
    )
    
    return ParametrosGBM(mu=resultado.x[0], sigma=resultado.x[1])

# =============================================================================
# CALIBRAÇÃO POR MÉTODO DOS MOMENTOS
# =============================================================================

def calibrar_heston_momentos(
    retornos: np.ndarray,
    dt: float = 1/252
) -> ParametrosHeston:
    """
    Calibra modelo Heston por método dos momentos.
    """
    # Volatilidade realizada como proxy
    vol_proxy = np.abs(retornos) / np.sqrt(dt)
    
    # Momentos
    mu = np.mean(retornos) / dt
    v0 = vol_proxy[-1]**2
    theta = np.mean(vol_proxy**2)
    
    # Autocorrelação da volatilidade para kappa
    from scipy.stats import pearsonr
    if len(vol_proxy) > 1:
        try:
            autocorr = pearsonr(vol_proxy[:-1], vol_proxy[1:])[0]
            kappa = -np.log(max(autocorr, 0.01)) / dt
        except:
            kappa = 2.0
    else:
        kappa = 2.0
    
    # Vol of vol
    xi = np.std(vol_proxy) * 2
    
    # Correlação (leverage effect)
    try:
        rho = pearsonr(retornos[:-1], vol_proxy[1:])[0]
        rho = np.clip(rho, -0.99, 0.99)
    except:
        rho = -0.7
    
    return ParametrosHeston(
        mu=mu,
        v0=max(v0, 0.0001),
        kappa=max(kappa, 0.01),
        theta=max(theta, 0.0001),
        xi=max(xi, 0.01),
        rho=rho
    )

# =============================================================================
# CALIBRAÇÃO POR EVOLUÇÃO DIFERENCIAL
# =============================================================================

def funcao_objetivo_heston(
    parametros: np.ndarray,
    retornos: np.ndarray,
    dt: float
) -> float:
    """
    Função objetivo para calibração do modelo Heston.
    
    Minimiza diferença entre momentos empíricos e teóricos.
    """
    v0, kappa, theta, xi, rho = parametros
    
    # Verificar restrições
    if v0 <= 0 or kappa <= 0 or theta <= 0 or xi <= 0:
        return 1e10
    if not -1 <= rho <= 1:
        return 1e10
    
    # Condição de Feller
    if 2 * kappa * theta <= xi**2:
        return 1e10  # Penalizar modelos que violam Feller
    
    # Momentos empíricos
    vol_empirica = np.abs(retornos) / np.sqrt(dt)
    media_vol_emp = np.mean(vol_empirica**2)
    var_vol_emp = np.var(vol_empirica**2)
    
    # Momentos teóricos (aproximados)
    media_vol_teorica = theta
    # Variância de longo prazo aproximada
    var_vol_teorica = theta * xi**2 / (2 * kappa)
    
    # Erro
    erro = (media_vol_emp - media_vol_teorica)**2 + \
           (var_vol_emp - var_vol_teorica)**2
    
    return erro

@medir_tempo
def calibrar_heston_evol_dif(
    retornos: np.ndarray,
    dt: float = 1/252
) -> ParametrosHeston:
    """
    Calibra Heston por evolução diferencial.
    """
    # Limites dos parâmetros [v0, kappa, theta, xi, rho]
    limites = [
        (0.0001, 1.0),    # v0
        (0.01, 10.0),     # kappa
        (0.0001, 1.0),    # theta
        (0.01, 2.0),      # xi
        (-0.99, 0.99)     # rho
    ]
    
    resultado = differential_evolution(
        funcao_objetivo_heston,
        bounds=limites,
        args=(retornos, dt),
        maxiter=100,
        seed=42,
        workers=1
    )
    
    v0, kappa, theta, xi, rho = resultado.x
    
    # Estimar mu separadamente
    mu = np.mean(retornos) / dt
    
    return ParametrosHeston(
        mu=mu,
        v0=v0,
        kappa=kappa,
        theta=theta,
        xi=xi,
        rho=rho
    )

# =============================================================================
# CALIBRAÇÃO UNIFICADA
# =============================================================================

class CalibradorModelos:
    """
    Classe unificada para calibração de todos os modelos.
    """
    
    def __init__(self, retornos: np.ndarray, dt: float = 1/252):
        """
        Inicializa o calibrador.
        
        Parâmetros:
        -----------
        retornos : np.ndarray
            Retornos log
        dt : float
            Intervalo de tempo
        """
        self.retornos = retornos
        self.dt = dt
        self.resultados = {}
    
    def calibrar_gbm(self) -> ParametrosGBM:
        """Calibra GBM."""
        params = calibrar_gbm_mle(self.retornos, self.dt)
        self.resultados['GBM'] = asdict(params)
        return params
    
    def calibrar_heston(self, metodo: str = "momentos") -> ParametrosHeston:
        """
        Calibra Heston.
        
        metodo: 'momentos' ou 'evol_dif'
        """
        if metodo == "momentos":
            params = calibrar_heston_momentos(self.retornos, self.dt)
        else:
            params = calibrar_heston_evol_dif(self.retornos, self.dt)
        
        self.resultados['Heston'] = asdict(params)
        return params
    
    def calibrar_merton(self, threshold: float = 3.0) -> ParametrosMerton:
        """Calibra Merton."""
        from .modulo_09_modelo_merton import calibrar_merton
        params = calibrar_merton(self.retornos, threshold, self.dt)
        self.resultados['Merton'] = asdict(params)
        return params
    
    def calibrar_bates(self, threshold: float = 3.0) -> ParametrosBates:
        """Calibra Bates."""
        from .modulo_10_modelo_bates import calibrar_bates
        params = calibrar_bates(self.retornos, threshold, self.dt)
        self.resultados['Bates'] = asdict(params)
        return params
    
    def calibrar_bergomi(self) -> ParametrosBergomi:
        """Calibra Rough Bergomi."""
        from .modulo_11_modelo_bergomi import calibrar_bergomi
        params = calibrar_bergomi(self.retornos, self.dt)
        self.resultados['Bergomi'] = asdict(params)
        return params
    
    def calibrar_hibrido(self, threshold: float = 3.0) -> ParametrosHibrido:
        """Calibra Modelo Híbrido (MHEB)."""
        from .modulo_12_modelo_hibrido import calibrar_modelo_hibrido
        params = calibrar_modelo_hibrido(self.retornos, threshold, self.dt)
        self.resultados['MHEB'] = asdict(params)
        return params
    
    def calibrar_todos(self) -> Dict[str, Any]:
        """
        Calibra todos os modelos.
        
        Retorna:
        --------
        Dict com parâmetros de todos os modelos
        """
        self.calibrar_gbm()
        self.calibrar_heston()
        self.calibrar_merton()
        self.calibrar_bates()
        self.calibrar_bergomi()
        self.calibrar_hibrido()
        
        return self.resultados
    
    def resumo(self) -> str:
        """Retorna resumo das calibrações."""
        linhas = ["=" * 60, "RESUMO DA CALIBRAÇÃO", "=" * 60]
        
        for modelo, params in self.resultados.items():
            linhas.append(f"\n{modelo}:")
            for param, valor in params.items():
                linhas.append(f"  {param}: {valor:.6f}")
        
        return "\n".join(linhas)

print("✓ Módulo 13 - Calibração carregado com sucesso")
