
#from tensor_toolbox import t_prod
from tensor_toolbox.t_prod import t_prod
from tensor_toolbox.conjugate_transpose import conjugate_transpose
from tensor_toolbox.t_svd import t_svd_truncation 
from .project_Tl import project_Tl
from .ROmega import ROmega
from .update import update

import numpy as np
import math
import random

def tensor_rcgd(X, # tensor to be completed
                trank, #tubal rank 
                monitor_seed=2024, # seed for random selection of monitoring set
                monitor_size=0.1, # proportion of monitoring set (in observed set)
                tol = 1e-6, # tolerance for stopping criterion
                max_iter=200): 
    """Tensor Riemannian Conjugate Gradient Descent."""

    # validation set used to monitor the Alg.
    o_inds = np.where(~np.isnan(X))
    m_inds = np.where(np.isnan(X))
    monitor_size = int(len(o_inds[0]) * monitor_size)
    random.seed(monitor_seed)
    monitor_inds = random.sample(range(len(o_inds[0])), monitor_size)
    monitor_rows, monitor_cols, monitor_tubes = o_inds[0][monitor_inds], o_inds[1][monitor_inds], o_inds[2][monitor_inds]
    
    blind_inds=(np.concatenate((m_inds[0],monitor_rows)),np.concatenate((m_inds[1], monitor_cols)),np.concatenate((m_inds[2], monitor_tubes)))
    #blind_inds=(m_inds[0], m_inds[1], m_inds[2])

    # Initialization
    Xl = X.copy()
    Xl[blind_inds[0], blind_inds[1], blind_inds[2]] =0
    missing_ratio = len(blind_inds[0]) / Xl.size
    Ul ,Sl, Vl = t_svd_truncation(Xl/(1-missing_ratio), trank)
    Xl = t_prod(Ul, t_prod(Sl, conjugate_transpose(Vl)))    

    for l in range(max_iter):
        G = ROmega(X-Xl,blind_inds)
        ptlG = project_Tl(G, Ul, Vl)

        if l == 0:
            Q = ptlG
            alpha = np.sum(Q * Q) / np.sum(Q* ROmega(Q,blind_inds)) 
            Xl_new, Ul_new, Sl_new, Vl_new= update(Ul, Sl, Vl, alpha*G)

            Xlnew_monitor = Xl_new[monitor_rows, monitor_cols, monitor_tubes]
            X_true =X[monitor_rows, monitor_cols, monitor_tubes] 
            monitor= np.linalg.norm(Xlnew_monitor-X_true)/ np.linalg.norm(X_true)
            
            Xl = Xl_new; Ul = Ul_new; Sl = Sl_new; Vl = Vl_new
            Q_prev = Q
            continue
        
        ptlQ_prev = project_Tl(Q_prev, Ul, Vl) 
        beta = - np.sum(ptlG *  ROmega(ptlQ_prev,blind_inds)) / np.sum(ptlQ_prev * ROmega(ptlQ_prev,blind_inds))
        Q = ptlG + beta * ptlQ_prev 
        # Step Size
        alpha = np.sum(ptlG * Q) / np.sum(Q* ROmega(Q,blind_inds)) 
        Xl_new, Ul_new, Sl_new, Vl_new= update(Ul, Sl, Vl, alpha*(G+beta*Q_prev))

        #Check for stopping condition
        Xlnew_monitor = Xl_new[monitor_rows, monitor_cols, monitor_tubes] 
        X_true = X[monitor_rows, monitor_cols, monitor_tubes]
        monitor_new= np.linalg.norm(Xlnew_monitor-X_true)/ np.linalg.norm(X_true)
        if monitor - monitor_new < tol:
            print('reached the optimal res')
            break
        monitor = monitor_new
        #if np.linalg.norm(Xl_new-Xl)/math.sqrt(Xl.size) < tol:
        #    print('reached the optimal res', l)
        #    break
        #print(l, np.linalg.norm(Xl_new-Xl)/math.sqrt(Xl.size))
        Xl = Xl_new; Ul = Ul_new; Sl = Sl_new; Vl = Vl_new
        Q_prev = Q
        
    return Xl, l



from time import perf_counter

def run(tensor_obs: np.ndarray,
        mask: np.ndarray,
        rank: int,
        **kwargs) -> dict:
    """
    Parameters
    ----------
    tensor_obs : np.ndarray
        Tensor with np.nan on missing entries.
    mask : np.ndarray(bool)
        mask==True where values are observed.
    rank : int
        Desired tubal/CPrank/… depending on method.
    kwargs : dict
        Any extra hyper‑parameters for the underlying routine.

    Returns
    -------
    dict with keys ['X_hat', 'train_rmse', 'time', …]
    """
    t0 = perf_counter()

    X_hat,l= tensor_rcgd(tensor_obs, rank, **kwargs)

    runtime = perf_counter() - t0
    train_rmse = np.sqrt(np.mean((X_hat[mask] - tensor_obs[mask]) ** 2))

    return dict(X_hat=X_hat,
                train_rmse=train_rmse,
                time=runtime)
