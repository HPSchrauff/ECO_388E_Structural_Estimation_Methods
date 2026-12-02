######################################
#### MODULES AND PATHS ####
######################################

import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize 
from scipy import stats
import statsmodels.api as sm 
from pathlib import Path
from math import pi
from math import log
import random
from statsmodels.discrete.discrete_model import Probit
from statsmodels.discrete.discrete_model import Logit
from statsmodels.base.model import GenericLikelihoodModel
from scipy.optimize import root
from scipy.special import logsumexp
import time
from joblib import Parallel, delayed

MAIN = Path(__file__).resolve().parents[1]

DATA = MAIN / "data"
CODE = MAIN / "src"
OUTPUT = MAIN / "output"

for directory in (DATA, CODE, OUTPUT):
    directory.mkdir(parents=True, exist_ok=True)

random.seed(20)

######################################
#### Question 1 ####
######################################

###################
#### 1.a ####
###################

ps2_dat = pd.read_csv(
    DATA / "ps2.dat", 
    sep = "\s\s", 
    header = None, 
    names = ['labor_force_dummy', 'age', 'educ', 'mean_parental_educ'],
    engine="python"
)

Y = ps2_dat['labor_force_dummy']
X = ps2_dat[['age', 'educ']]
X = sm.add_constant(X).astype(float)

# Let's use the built-in probit command for reference
probit = Probit(Y, X)
model_probit = probit.fit()
print(model_probit.summary())

def probit_likelihood(params, *args):
    theta_0, theta_1, theta_2 = params
    y, x1, x2 = args

    z = theta_0 + theta_1 * x1 + theta_2 * x2

    ll = -np.sum(
        y * norm.logcdf(z)
        + (1 - y) * norm.logcdf(-z)
    )

    return ll

def probit_likelihood_i(params, *args):
    theta_0, theta_1, theta_2 = params
    y, x1, x2 = args

    z = theta_0 + theta_1 * x1 + theta_2 * x2

    ll_i = (
        y * norm.logcdf(z)
        + (1 - y) * norm.logcdf(-z)
    )

    return ll_i

init_params = np.array([0.0, 0.0, 0.0])

probit_ml = minimize(
    probit_likelihood, 
    init_params, 
    args=(Y, X['age'], X['educ']),
    tol=1e-12)

i_ll = probit_likelihood_i(probit_ml.x, Y, X['age'], X['educ'])

# Now we want to calculate the standard errors, which in turn requires us to calculate the variance-covariance matrix.
def gradient(f, params, *args, h=1.e-6):

    gradient = np.zeros((len(ps2_dat), len(params)))

    for i in range(len(params)): 
        param_plus = params.copy()
        params_minus = params.copy()

        param_plus[i] += h 
        params_minus[i] -= h

        gradient[:, i] = (f(param_plus, *args) - f(params_minus, *args)) / (2 * h)

    return gradient

var_mle = np.linalg.inv(
    gradient(probit_likelihood_i, probit_ml.x, Y, X['age'], X['educ']).T
    @ 
    gradient(probit_likelihood_i, probit_ml.x, Y, X['age'], X['educ'])
)

se_mle = np.sqrt(np.diag(var_mle))

rows = []
for est, se in zip(probit_ml.x, se_mle):
    rows += [f"{est:.3f}", f"({se:.3f})"]

table_1a = pd.DataFrame(
    {"Probit": rows},
    index=["Constant", "", "Age", "", "Education", ""],
)

table_1a.to_latex(OUTPUT / "table_1a_probit.tex", column_format="lc")

###################
#### 1.b ####
###################

# We want to know the effect of an additional year of education on the probability of an average woman working. So, we need to get the average age and education
avg_age = ps2_dat['age'].mean()
avg_educ = ps2_dat['educ'].mean()

increase_prob = norm.cdf(probit_ml.x[0] + avg_age * probit_ml.x[1] + (1 + avg_educ) * probit_ml.x[2]) - norm.cdf(probit_ml.x[0] + avg_age * probit_ml.x[1] + (avg_educ) * probit_ml.x[2])

print(increase_prob)

###################
#### 1.c ####
###################

# We'll first use the built-in

logit = Logit(Y, X)
model_logit = logit.fit()
print(model_logit.summary())

def logit_likelihood(params, *args): 
    theta_0, theta_1, theta_2 = params
    y, x1, x2 = args 

    z = theta_0 + theta_1 * x1 + theta_2 * x2

    neg_ll = - np.sum(
        y * -np.logaddexp(0, -z) + 
        (1 - y) * -np.logaddexp(0, z)
    )

    return neg_ll

init_params = np.array([0.1, 0.1, 0.1])

#logit_ml = minimize(
#    logit_likelihood,
#    init_params,
#    args=(Y, X['age'], X['educ']),
#    tol=1e-12
#) # this method isn't converging. So, let's try gradient descent with a numeric gradient

def gradient_ll(f, params, *args, h=1.e-6):

    gradient = np.zeros(len(params))

    for i in range(len(params)): 
        param_plus = params.copy()
        params_minus = params.copy()

        param_plus[i] += h 
        params_minus[i] -= h

        gradient[i] = (f(param_plus, *args) - f(params_minus, *args)) / (2 * h)

    return gradient

def grad_descent(grad, f, init_params, *args, epsilon=1.e-6, eta=1.e-6, max_iter=10000):

    param_old = init_params.copy()
    iteration = 0
    grad_old = grad(f, param_old, *args)

    while np.linalg.norm(grad_old) > epsilon and iteration < max_iter: 
        param_guess = param_old - eta * grad_old 

        grad_new = grad(f, param_guess, *args)

        param_old[:] = param_guess
        grad_old[:] = grad_new 

        iteration += 1

        print(f"Iteration{iteration}")

    return param_old

#logit_grad_ml = grad_descent(
#    gradient_ll, 
#    logit_likelihood, 
#    init_params, 
#    Y, X['age'], X['educ']
#) # this also doesn't work. analytical gradient it is. 

def logit_score(params, y, x1, x2):
    z = params[0] + params[1] * x1 + params[2] * x2
    foc = y - (np.exp(z) / (1 + np.exp(z)))
    return np.array([foc.sum(), (foc * x1).sum(), (foc * x2).sum()])

logit_root = root(logit_score, init_params, args=(Y, X['age'], X['educ']))

# Next, we need standard errors. 

logit_theta_hats = logit_root.x

z_hat = X @ logit_theta_hats

W = pd.DataFrame(
    np.diag((1 / (1 + np.exp(z_hat))) * (1 - (1 / (1 + (np.exp(z_hat))))))
)

cov_logit = np.linalg.inv(X.T @ W @ X)

se_mle_logit = np.sqrt(np.diag(cov_logit))

rows = []
for est, se in zip(logit_theta_hats, se_mle_logit):
    rows += [f"{est:.3f}", f"({se:.3f})"]

table_1c = pd.DataFrame(
    {"Logit": rows},
    index=["Constant", "", "Age", "", "Education", ""],
)

table_1c.to_latex(OUTPUT / "table_1c_logit.tex", column_format="lc")

logit_ratio = logit_theta_hats[1] / logit_theta_hats[2]
probit_ratio = probit_ml.x[1] / probit_ml.x[2]

###################
#### 2.d ####
###################

sim3_dat = pd.read_csv(
    DATA / "sim3.dat",
    sep=r"\s+",
    header=None,
    names=['i', 't', 'y', 'p'],
)

sim3_dat = sim3_dat.sort_values(['i', 't'])

# lagged purchase decision, using y_i0 = 0 for the first week
sim3_dat['y_lag'] = sim3_dat.groupby('i')['y'].shift(1).fillna(0)

# reshape into N x T arrays (assumes every consumer is observed in every week)
Y3 = sim3_dat.pivot(index='i', columns='t', values='y').to_numpy()
P3 = sim3_dat.pivot(index='i', columns='t', values='p').to_numpy()
Ylag3 = sim3_dat.pivot(index='i', columns='t', values='y_lag').to_numpy()

N3, T3 = Y3.shape
S = 1000

# different N(0,1) draws for each consumer, drawn once and held fixed during estimation
rng = np.random.default_rng(20)
alpha_draws = rng.standard_normal((N3, S))

def sim_loglik_i(params, y, p, y_lag, alpha):
    theta_0, theta_1, theta_2, sigma_alpha = params

    # utility index for each consumer, draw, and week: N x S x T
    v = (theta_0 + theta_1 * p + theta_2 * y_lag)[:, None, :] + sigma_alpha * alpha[:, :, None]

    # log of the logit probability of each observed choice, summed over weeks: N x S
    log_prob_seq = np.sum(
        y[:, None, :] * -np.logaddexp(0, -v)
        + (1 - y[:, None, :]) * -np.logaddexp(0, v),
        axis=2
    )

    # log of the average over draws (the simulated L_i), one per consumer: N
    return logsumexp(log_prob_seq, axis=1) - np.log(alpha.shape[1])

def sim_neg_loglik(params, *args):
    return -np.sum(sim_loglik_i(params, *args))

init_params_3 = np.array([0.0, 0.0, 0.0, 1.0])

sml = minimize(
    sim_neg_loglik,
    init_params_3,
    args=(Y3, P3, Ylag3, alpha_draws),
    method='BFGS'
)

# standard errors: outer product of per-consumer scores, as in 1a
def gradient_i(f, params, *args, h=1.e-6):
    G = np.zeros((len(f(params, *args)), len(params)))
    for k in range(len(params)):
        param_plus, params_minus = params.copy(), params.copy()
        param_plus[k] += h
        params_minus[k] -= h
        G[:, k] = (f(param_plus, *args) - f(params_minus, *args)) / (2 * h)
    return G

G3 = gradient_i(sim_loglik_i, sml.x, Y3, P3, Ylag3, alpha_draws)
var_sml = np.linalg.inv(G3.T @ G3)
se_sml = np.sqrt(np.diag(var_sml))

print(sml.message)
print("Estimates:", sml.x)
print("SEs:      ", se_sml)

rows = []
for est, se in zip(sml.x, se_sml):
    rows += [f"{est:.3f}", f"({se:.3f})"]

table_3d = pd.DataFrame(
    {"SML": rows},
    index=["Constant", "", "Price", "", "Lagged purchase", "", r"$\sigma_\alpha$", ""],
)

table_3d.to_latex(OUTPUT / "table_3d_sml.tex", column_format="lc", escape=False)

###################
#### 3.g ####
###################

def logit_loglik_i(params, y, p, y_lag):
    theta_0, theta_1, theta_2 = params

    # utility index for each consumer and week: N x T
    v = theta_0 + theta_1 * p + theta_2 * y_lag

    # log logit probability of each observed choice, summed over weeks: N
    return np.sum(
        y * -np.logaddexp(0, -v)
        + (1 - y) * -np.logaddexp(0, v),
        axis=1
    )

def logit_neg_loglik(params, *args):
    return -np.sum(logit_loglik_i(params, *args))

ml_nosig = minimize(
    logit_neg_loglik,
    np.array([0.0, 0.0, 0.0]),
    args=(Y3, P3, Ylag3),
    method='BFGS'
)

# standard errors: outer product of per-consumer scores, as in 3d
G3g = gradient_i(logit_loglik_i, ml_nosig.x, Y3, P3, Ylag3)
var_nosig = np.linalg.inv(G3g.T @ G3g)
se_nosig = np.sqrt(np.diag(var_nosig))

print(ml_nosig.message)
print("Estimates:", ml_nosig.x)
print("SEs:      ", se_nosig)

rows = []
for est, se in zip(ml_nosig.x, se_nosig):
    rows += [f"{est:.3f}", f"({se:.3f})"]

table_3g = pd.DataFrame(
    {"ML, $\\sigma_\\alpha = 0$": rows},
    index=["Constant", "", "Price", "", "Lagged purchase", ""],
)

table_3g.to_latex(OUTPUT / "table_3g_nosigma.tex", column_format="lc", escape=False)

###################
#### 3.h ####
###################

X_lpm = sm.add_constant(sim3_dat[['p', 'y_lag']])

lpm = sm.OLS(sim3_dat['y'], X_lpm).fit(
    cov_type='cluster',
    cov_kwds={'groups': sim3_dat['i']}
)

print(lpm.summary())

###################
#### 3.i ####
###################

S_big = 1_000_000

def sim_loglik_one(params, y_i, p_i, ylag_i, i, S, block=100_000, seed=20):
    theta_0, theta_1, theta_2, sigma_alpha = params

    # deterministic part of utility for consumer i: length T
    base = theta_0 + theta_1 * p_i + theta_2 * ylag_i

    # consumer-specific seed: same draws on every call, different draws across consumers
    rng = np.random.default_rng([seed, i])

    log_prob_seq = np.empty(S)
    for start in range(0, S, block):
        a = rng.standard_normal(min(block, S - start))
        v = base[None, :] + sigma_alpha * a[:, None]  # block x T
        log_prob_seq[start:start + len(a)] = np.sum(
            y_i * -np.logaddexp(0, -v) + (1 - y_i) * -np.logaddexp(0, v),
            axis=1
        )

    return logsumexp(log_prob_seq) - np.log(S)

# serial
t0 = time.perf_counter()
ll_serial = sum(
    sim_loglik_one(sml.x, Y3[n], P3[n], Ylag3[n], n, S_big) for n in range(N3)
)
time_serial = time.perf_counter() - t0

# parallel: consumers split across all available cores
t0 = time.perf_counter()
ll_parallel = sum(Parallel(n_jobs=-1)(
    delayed(sim_loglik_one)(sml.x, Y3[n], P3[n], Ylag3[n], n, S_big) for n in range(N3)
))
time_parallel = time.perf_counter() - t0

print(f"Serial:   {time_serial:.2f} seconds")
print(f"Parallel: {time_parallel:.2f} seconds")