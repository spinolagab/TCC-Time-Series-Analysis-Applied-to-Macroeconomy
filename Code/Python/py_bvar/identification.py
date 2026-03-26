"""
Structural Identification module for BVAR.
Translation of identification methods: Cholesky, Penalty Function, and Sign Restrictions.

Classes and functions:
    CholeskyID: Triangular (Cholesky) identification
    PenaltyFunctionID: Uhlig (2005) penalty function approach
    SignRestrictionID: Sign restrictions with narrative constraints
"""

import numpy as np
from typing import Tuple, Dict, Optional, Callable
from scipy.optimize import minimize, least_squares
import warnings


class CholeskyID:
    """
    Cholesky (triangular) identification for structural shocks.
    
    The structural impact matrix A0 is obtained via lower triangular
    Cholesky decomposition of the residual covariance matrix Sigma.
    
    A0 @ A0' = Sigma
    A0 = chol(Sigma, 'lower')
    
    This imposes a causal ordering: variable 1 is affected by all shocks
    contemporaneously, variable 2 only by shock 1 and 2, etc.
    """
    
    def __init__(self, Sigma: np.ndarray):
        """
        Parameters
        ----------
        Sigma : np.ndarray
            Residual covariance matrix (N, N)
        """
        self.Sigma = Sigma
        self.N = Sigma.shape[0]
    
    def identify(self) -> np.ndarray:
        """
        Compute A0 via Cholesky decomposition.
        
        Returns
        -------
        A0 : np.ndarray
            Lower triangular structural impact matrix (N, N)
        """
        A0 = np.linalg.cholesky(self.Sigma)
        return A0
    
    def get_irf(self, Companion: np.ndarray, horizon: int = 40):
        """Compute IRF for Cholesky identification."""
        from . import irf as irf_module
        
        A0 = self.identify()
        p = Companion.shape[0] // self.N
        IRF = irf_module.calculate_irf(Companion, self.N, p, A0, horizon)
        return IRF


class PenaltyFunctionID:
    """
    Penalty function identification following Uhlig (2005).
    
    Rotates Cholesky decomposition to satisfy sign restrictions
    on IRFs via optimization of penalty function.
    
    Implements: minimize_Q || penalty(Q) ||^2
    subject to sign restrictions on IRF at horizons 1:nper
    """
    
    def __init__(self, Sigma: np.ndarray, 
                 sign_restrictions: np.ndarray,
                 nper: int = 8):
        """
        Parameters
        ----------
        Sigma : np.ndarray
            Residual covariance matrix (N, N)
        sign_restrictions : np.ndarray
            Sign restrictions matrix (N, N_shocks), with entries:
            0 = unrestricted, 1 = positive IRF, -1 = negative IRF
        nper : int, optional
            Number of periods for which sign restrictions hold, default 8
        """
        self.Sigma = Sigma
        self.sign_restrictions = sign_restrictions
        self.nper = nper
        self.N = Sigma.shape[0]
        self.A0_base = np.linalg.cholesky(Sigma)
    
    def _compute_vma(self, Companion: np.ndarray) -> np.ndarray:
        """Compute VMA representation for nper periods."""
        N = self.N
        VMA = np.zeros((N, N, self.nper + 1))
        VMA[:, :, 0] = np.eye(N)
        
        C = np.eye(N * (Companion.shape[0] // N))
        J = np.hstack([np.eye(N), np.zeros((N, N * (Companion.shape[0] // N - 1)))])
        
        for h in range(1, self.nper + 1):
            C = C @ Companion
            VMA[:, :, h] = J @ C @ J.T
        
        return VMA
    
    def _check_sign_restrictions(self, Q: np.ndarray, 
                                Companion: np.ndarray) -> bool:
        """Check if rotation Q satisfies all sign restrictions."""
        A0_rotated = self.A0_base @ Q
        VMA = self._compute_vma(Companion)
        
        for shock_idx in range(self.N):
            for var_idx in range(self.N):
                if self.sign_restrictions[var_idx, shock_idx] != 0:
                    # Check sign restriction at all horizons
                    for h in range(self.nper + 1):
                        irf_val = (VMA[var_idx, :, h] @ A0_rotated[:, shock_idx])
                        restricted_sign = self.sign_restrictions[var_idx, shock_idx]
                        
                        if restricted_sign == 1 and irf_val < 0:
                            return False
                        if restricted_sign == -1 and irf_val > 0:
                            return False
        
        return True
    
    def _penalty_function(self, q_vec: np.ndarray, 
                         Companion: np.ndarray) -> float:
        """Uhlig penalty function."""
        N = self.N
        Q = np.eye(N)
        
        # Convert vector to rotation matrix via Givens rotations or similar
        # Simplified: use QR decomposition approach
        Q_full = np.zeros((N, N))
        idx = 0
        for i in range(N):
            for j in range(N):
                if i >= j:
                    Q_full[i, j] = q_vec[idx]
                    idx += 1
        
        Q, _ = np.linalg.qr(Q_full)
        
        # Compute penalty for each sign restriction violation
        A0_rotated = self.A0_base @ Q
        VMA = self._compute_vma(Companion)
        
        penalty = 0.0
        for shock_idx in range(self.N):
            for var_idx in range(self.N):
                if self.sign_restrictions[var_idx, shock_idx] != 0:
                    for h in range(self.nper + 1):
                        irf_val = (VMA[var_idx, :, h] @ A0_rotated[:, shock_idx])
                        restricted_sign = self.sign_restrictions[var_idx, shock_idx]
                        
                        # Penalty: max(0, -sign*irf)^2
                        if restricted_sign == 1:
                            penalty += max(0, -irf_val) ** 2
                        else:
                            penalty += max(0, irf_val) ** 2
        
        return penalty
    
    def identify(self, Companion: np.ndarray, 
                max_iter: int = 1000) -> np.ndarray:
        """
        Find A0 satisfying sign restrictions via penalty minimization.
        
        Parameters
        ----------
        Companion : np.ndarray
            Companion matrix
        max_iter : int, optional
            Maximum iterations, default 1000
        
        Returns
        -------
        A0 : np.ndarray
            Identified structural impact matrix
        """
        # Initialize Q as identity (random perturbation for robustness)
        q_init = np.random.randn(self.N * (self.N + 1) // 2) * 0.1
        
        # Optimize penalty function
        result = minimize(
            lambda q: self._penalty_function(q, Companion),
            q_init,
            method='BFGS',
            options={'maxiter': max_iter}
        )
        
        if not result.success:
            warnings.warn(f"Penalty function optimization did not converge: {result.message}")
        
        # Reconstruct Q from optimized parameters
        N = self.N
        Q_full = np.zeros((N, N))
        idx = 0
        for i in range(N):
            for j in range(N):
                if i >= j:
                    Q_full[i, j] = result.x[idx]
                    idx += 1
        
        Q, _ = np.linalg.qr(Q_full)
        A0 = self.A0_base @ Q
        
        return A0


class SignRestrictionID:
    """
    Sign restrictions identification with narrative constraints.
    
    Samples from the set of rotation matrices Q such that A0_candidate = A0_base @ Q
    satisfies specified sign restrictions on IRFs. Optionally incorporates
    narrative sign restrictions (e.g., "financial shock explains ≥50% of
    2008 stock market decline").
    
    Equivalent to MATLAB: FSR_financial_shock_sign_restriction_narrative_change.m
    """
    
    def __init__(self, Sigma: np.ndarray,
                 sign_restrictions: np.ndarray,
                 nper: int = 8,
                 n_draws: int = 1000):
        """
        Parameters
        ----------
        Sigma : np.ndarray
            Residual covariance matrix (N, N)
        sign_restrictions : np.ndarray
            Sign restrictions (N, N_shocks)
        nper : int, optional
            Periods for which restrictions hold, default 8
        n_draws : int, optional
            Number of random draws to search, default 1000
        """
        self.Sigma = Sigma
        self.sign_restrictions = sign_restrictions
        self.nper = nper
        self.n_draws = n_draws
        self.N = Sigma.shape[0]
        self.A0_base = np.linalg.cholesky(Sigma)
    
    def _generate_random_rotation(self) -> np.ndarray:
        """Generate random orthogonal matrix via QR decomposition."""
        Z = np.random.randn(self.N, self.N)
        Q, _ = np.linalg.qr(Z)
        # Ensure determinant = 1 (proper rotation)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        return Q
    
    def _check_sign_restrictions(self, A0: np.ndarray,
                                Companion: np.ndarray) -> bool:
        """Verify sign restrictions on IRFs."""
        from . import irf as irf_module
        
        p = Companion.shape[0] // self.N
        IRF = irf_module.calculate_irf(Companion, self.N, p, A0, horizon=self.nper)
        
        for shock_idx in range(self.N):
            for var_idx in range(self.N):
                if self.sign_restrictions[var_idx, shock_idx] != 0:
                    # Check IRF at horizons 0:nper
                    for h in range(self.nper + 1):
                        irf_val = IRF[var_idx + shock_idx * self.N, h]
                        restricted_sign = self.sign_restrictions[var_idx, shock_idx]
                        
                        if restricted_sign == 1 and irf_val <= 1e-8:
                            return False
                        if restricted_sign == -1 and irf_val >= -1e-8:
                            return False
        
        return True
    
    def _narrative_check(self, A0: np.ndarray,
                        Companion: np.ndarray,
                        residuals: np.ndarray,
                        narrative_spec: Dict) -> bool:
        """
        Check narrative sign restrictions.
        
        Example: "financial shock explains ≥50% of stock market decline in 2008Q3"
        """
        from . import irf as irf_module
        
        # Recover structural shocks
        A0_inv = np.linalg.inv(A0)
        eps = (residuals @ A0_inv.T).T
        
        # Historical decomposition
        p = Companion.shape[0] // self.N
        HD, _ = irf_module.historical_decomposition(A0, Companion, residuals, self.N, p)
        
        # Check narrative constraints
        for constraint in narrative_spec.get('constraints', []):
            shock_idx = constraint['shock_idx']
            var_idx = constraint['var_idx']
            time_period = constraint['time_period']
            min_share = constraint['min_share']
            
            # Contribution of shock to variable at time period
            contribution = HD[var_idx, time_period, shock_idx]
            
            # Total change in variable
            if time_period > 0:
                total_change = np.abs(residuals[time_period, var_idx] - residuals[time_period - 1, var_idx])
            else:
                total_change = np.abs(residuals[time_period, var_idx])
            
            if total_change > 1e-10:
                share = np.abs(contribution) / total_change
                if share < min_share:
                    return False
        
        return True
    
    def identify(self, Companion: np.ndarray,
                residuals: np.ndarray,
                narrative_spec: Optional[Dict] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample draw from distribution of structural shocks satisfying
        sign restrictions (and narrative constraints).
        
        Parameters
        ----------
        Companion : np.ndarray
            Companion matrix
        residuals : np.ndarray
            Reduced-form residuals
        narrative_spec : Dict, optional
            Narrative constraints specification
        
        Returns
        -------
        A0_draws : np.ndarray
            Array of accepted rotations (N, N, n_accepted)
        acceptance_rate : float
            Fraction of draws satisfying restrictions
        """
        A0_draws = []
        
        for draw in range(self.n_draws):
            # Generate random rotation
            Q = self._generate_random_rotation()
            A0_candidate = self.A0_base @ Q
            
            # Check sign restrictions
            if not self._check_sign_restrictions(A0_candidate, Companion):
                continue
            
            # Check narrative restrictions (if provided)
            if narrative_spec is not None:
                if not self._narrative_check(A0_candidate, Companion, residuals, narrative_spec):
                    continue
            
            A0_draws.append(A0_candidate)
        
        A0_draws = np.dstack(A0_draws) if A0_draws else np.empty((self.N, self.N, 0))
        acceptance_rate = A0_draws.shape[2] / self.n_draws if self.n_draws > 0 else 0
        
        return A0_draws, acceptance_rate


# Factory function for identification
def identify_structural_shocks(Sigma: np.ndarray,
                              Companion: np.ndarray,
                              residuals: np.ndarray,
                              method: str = 'cholesky',
                              **kwargs) -> Dict:
    """
    Unified interface for structural identification.
    
    Parameters
    ----------
    Sigma : np.ndarray
        Residual covariance matrix
    Companion : np.ndarray
        Companion matrix
    residuals : np.ndarray
        Residuals (for sign restrictions)
    method : str, optional
        'cholesky', 'penalty', or 'sign_restriction', default 'cholesky'
    **kwargs : dict
        Method-specific arguments
    
    Returns
    -------
    result : Dict
        Dictionary with 'A0' and method-specific results
    """
    if method.lower() == 'cholesky':
        id_obj = CholeskyID(Sigma)
        A0 = id_obj.identify()
        return {'A0': A0, 'method': 'cholesky'}
    
    elif method.lower() == 'penalty':
        sign_restr = kwargs.get('sign_restrictions')
        nper = kwargs.get('nper', 8)
        id_obj = PenaltyFunctionID(Sigma, sign_restr, nper)
        A0 = id_obj.identify(Companion)
        return {'A0': A0, 'method': 'penalty_function'}
    
    elif method.lower() == 'sign_restriction':
        sign_restr = kwargs.get('sign_restrictions')
        nper = kwargs.get('nper', 8)
        n_draws = kwargs.get('n_draws', 1000)
        narrative_spec = kwargs.get('narrative_spec', None)
        
        id_obj = SignRestrictionID(Sigma, sign_restr, nper, n_draws)
        A0_draws, acceptance_rate = id_obj.identify(Companion, residuals, narrative_spec)
        
        # Return median target or best draw if multiple accepted
        if A0_draws.shape[2] > 0:
            # Fry-Pagan Median Target (closest to median in each element)
            medians = np.median(A0_draws, axis=2)
            deviations = np.sum((A0_draws - medians[:, :, np.newaxis]) ** 2, axis=(0, 1))
            best_idx = np.argmin(deviations)
            A0 = A0_draws[:, :, best_idx]
        else:
            warnings.warn("No draws satisfied sign restrictions. Using Cholesky fallback.")
            A0 = np.linalg.cholesky(Sigma)
        
        return {
            'A0': A0,
            'A0_draws': A0_draws,
            'acceptance_rate': acceptance_rate,
            'method': 'sign_restriction'
        }
    
    else:
        raise ValueError(f"Unknown identification method: {method}")
