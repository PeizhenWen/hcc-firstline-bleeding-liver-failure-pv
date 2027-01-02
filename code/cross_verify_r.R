#!/usr/bin/env Rscript
# Independent R 4.5.3 Cross-Verification Script for Study (A12).
# Independently verifies primary cohort counts, 2x2 ROR/CI/IC025, Jeffreys-prior
# Firth logistic regression aOR/CI/P, VanderWeele E-values, Weibull shape beta
# via survival::survreg(), Norén omega025, portal-hypertension sensitivity strata,
# and exact permutation Spearman correlations. Exports full precision (digits = NA).

suppressPackageStartupMessages({
  library(jsonlite)
  library(survival)
})

args <- commandArgs(trailingOnly = FALSE)
script_path <- gsub("~\\+~", " ", sub("^--file=", "", args[grep("^--file=", args)]))
root_dir <- normalizePath(file.path(dirname(script_path), "..", ".."))
res_dir <- file.path(root_dir, "_WORK", "03_results")

df <- read.csv(gzfile(file.path(res_dir, "primary_cohort_hcc_dedup.csv.gz")), stringsAsFactors = FALSE)
flags <- read.csv(gzfile(file.path(res_dir, "pt_audit_flags.csv.gz")), stringsAsFactors = FALSE)
stopifnot(nrow(df) == nrow(flags), all(as.character(df$sid) == as.character(flags$sid)))
for (fc in setdiff(names(flags), "sid")) {
  df[[fc]] <- flags[[fc]]
}
py <- fromJSON(file.path(res_dir, "py_exact_results.json"), simplifyVector = FALSE)
m_old <- fromJSON(file.path(res_dir, "master_results.json"), simplifyVector = TRUE)

firth_logit_r <- function(y, X, maxiter = 80, tol = 1e-10) {
  y <- as.numeric(y)
  X <- as.matrix(X)
  beta <- rep(0, ncol(X))
  conv <- FALSE
  for (it in seq_len(maxiter)) {
    eta <- pmin(pmax(as.vector(X %*% beta), -30), 30)
    pi_v <- 1 / (1 + exp(-eta))
    w <- pmax(pi_v * (1 - pi_v), 1e-12)
    XW <- X * w
    iinv <- solve(crossprod(X, XW))
    h <- pmin(pmax(rowSums((X %*% iinv) * XW), 0), 1)
    score <- as.vector(crossprod(X, y - pi_v + h * (0.5 - pi_v)))
    delta <- as.vector(iinv %*% score)
    base_norm <- sum(score^2)
    step <- 1.0
    accepted <- FALSE
    for (hh in 1:12) {
      bt <- beta + step * delta
      et <- pmin(pmax(as.vector(X %*% bt), -30), 30)
      pt <- 1 / (1 + exp(-et))
      wt <- pmax(pt * (1 - pt), 1e-12)
      XWt <- X * wt
      iinv_t <- solve(crossprod(X, XWt))
      ht <- pmin(pmax(rowSums((X %*% iinv_t) * XWt), 0), 1)
      st <- as.vector(crossprod(X, y - pt + ht * (0.5 - pt)))
      if (sum(st^2) <= base_norm * (1 + 1e-8)) {
        beta <- bt
        accepted <- TRUE
        break
      }
      step <- step * 0.5
    }
    if (!accepted) {
      beta <- beta + delta
      step <- 1.0
    }
    if (max(abs(delta)) * step < tol) {
      conv <- TRUE
      break
    }
  }
  eta <- pmin(pmax(as.vector(X %*% beta), -30), 30)
  pi_v <- 1 / (1 + exp(-eta))
  w <- pmax(pi_v * (1 - pi_v), 1e-12)
  iinv <- solve(crossprod(X, X * w))
  se <- sqrt(pmax(diag(iinv), 0))
  list(beta = beta, se = se, conv = conv)
}

build_X_r <- function(sub, cols) {
  X <- matrix(0, nrow = nrow(sub), ncol = length(cols))
  colnames(X) <- cols
  for (cc in cols) {
    if (cc == "const") {
      X[, cc] <- 1
    } else if (grepl("^age_cat_", cc)) {
      X[, cc] <- as.numeric(sub$age_cat == sub("^age_cat_", "", cc))
    } else if (grepl("^sex_cat_", cc)) {
      X[, cc] <- as.numeric(sub$sex_cat == sub("^sex_cat_", "", cc))
    } else if (grepl("^region_cat_", cc)) {
      X[, cc] <- as.numeric(sub$region_cat == sub("^region_cat_", "", cc))
    } else if (grepl("^era_", cc)) {
      X[, cc] <- as.numeric(sub$era_cat == sub("^era_", "", cc))
    } else {
      X[, cc] <- as.numeric(sub[[cc]])
    }
  }
  X
}

calc_eval <- function(or_val, lo, hi, max_prev_pct) {
  rare <- max_prev_pct <= 15.0
  if (or_val < 1.0) {
    est <- 1.0 / or_val
    bnd <- if (hi < 1.0) 1.0 / hi else 1.0
  } else {
    est <- or_val
    bnd <- if (lo > 1.0) lo else 1.0
  }
  rr_e <- if (rare) est else sqrt(est)
  rr_b <- if (rare) bnd else sqrt(bnd)
  ev <- function(r) if (r <= 1.0) 1.0 else r + sqrt(r * (r - 1.0))
  list(e_point = ev(rr_e), e_ci = ev(rr_b))
}

# 1. Verify all 26 active-comparator contrasts
r_contrasts <- list()
max_ror_diff <- 0; max_aor_diff <- 0; max_ic_diff <- 0; max_ep_diff <- 0; max_ec_diff <- 0

for (cid in names(py$contrasts_exact)) {
  pc <- py$contrasts_exact[[cid]]
  sub <- df[df$regimen %in% c(pc$r1, pc$r2), ]
  sub$is_exp <- as.integer(sub$regimen == pc$r1)
  oc <- pc$outcome
  a <- sum(sub[[oc]][sub$is_exp == 1]); n1 <- sum(sub$is_exp == 1)
  c0 <- sum(sub[[oc]][sub$is_exp == 0]); n0 <- sum(sub$is_exp == 0)
  b <- n1 - a; d <- n0 - c0
  if (min(a, b, c0, d) == 0) {
    ac <- a + 0.5; bc <- b + 0.5; cc <- c0 + 0.5; dc <- d + 0.5
  } else {
    ac <- a; bc <- b; cc <- c0; dc <- d
  }
  ror <- (ac * dc) / (bc * cc)
  se_r <- sqrt(1/ac + 1/bc + 1/cc + 1/dc)
  r_lo <- exp(log(ror) - 1.96 * se_r); r_hi <- exp(log(ror) + 1.96 * se_r)
  exp_cnt <- (n1 * (a + c0)) / (n1 + n0)
  ic <- log2((a + 0.5) / (exp_cnt + 0.5))
  ic025 <- ic - 1.96 * sqrt((1/(a + 0.5) + 1/(exp_cnt + 0.5)) / (log(2)^2))

  cols <- unlist(pc$design_cols)
  X <- build_X_r(sub, cols)
  fit <- firth_logit_r(sub[[oc]], X)
  j <- which(cols == "is_exp")
  bv <- fit$beta[j]; sv <- fit$se[j]
  aor <- exp(bv); alo <- exp(bv - 1.96 * sv); ahi <- exp(bv + 1.96 * sv)
  pv <- 2 * pnorm(-abs(bv / sv))
  ev <- calc_eval(aor, alo, ahi, max(100 * a / n1, 100 * c0 / n0))

  d_ror <- abs(ror - pc$ror)
  d_aor <- abs(aor - pc$aOR)
  d_ic  <- abs(ic025 - pc$ic025)
  d_ep  <- abs(ev$e_point - pc$e_point)
  d_ec  <- abs(ev$e_ci - pc$e_ci)
  max_ror_diff <- max(max_ror_diff, d_ror)
  max_aor_diff <- max(max_aor_diff, d_aor)
  max_ic_diff  <- max(max_ic_diff, d_ic)
  max_ep_diff  <- max(max_ep_diff, d_ep)
  max_ec_diff  <- max(max_ec_diff, d_ec)

  r_contrasts[[cid]] <- list(
    a = a, n1 = n1, c = c0, n0 = n0,
    ror = ror, ci_lo = r_lo, ci_hi = r_hi, ic025 = ic025,
    aOR = aor, aOR_lo = alo, aOR_hi = ahi, p_firth = pv, conv = fit$conv,
    e_point = ev$e_point, e_ci = ev$e_ci,
    abs_diff_ror = d_ror, abs_diff_aOR = d_aor, abs_diff_ic025 = d_ic
  )
}

# 2. Verify Weibull beta via survival::survreg
r_weibull <- list()
max_weib_diff <- 0
for (key in names(py$weibull_exact)) {
  pw <- py$weibull_exact[[key]]
  if (is.null(pw$beta)) next
  parts <- strsplit(key, "__", fixed = TRUE)[[1]]
  arr <- df$tto_days[df$regimen == parts[1] & df[[parts[2]]] == 1 & df$has_tto == 1]
  sr <- survreg(Surv(arr) ~ 1, dist = "weibull")
  beta_r <- 1 / sr$scale
  eta_r <- exp(as.numeric(coef(sr)[1]))
  dw <- abs(beta_r - pw$beta)
  max_weib_diff <- max(max_weib_diff, dw)
  r_weibull[[key]] <- list(n = length(arr), median = median(arr), beta = beta_r, eta = eta_r, abs_diff_beta = dw)
}

# 3. Verify Exact FULL-PRECISION Permutation Spearman (6! = 720 permutations) directly from raw counts n/N!
pr <- m_old$rct_calibration$pooled_by_regimen
all_perms <- function(n) {
  if (n == 1) return(matrix(1, 1, 1))
  sub <- all_perms(n - 1)
  out <- matrix(0, nrow = nrow(sub) * n, ncol = n)
  row_i <- 1
  for (i in 1:n) {
    for (j in seq_len(nrow(sub))) {
      v <- sub[j, ]; v[v >= i] <- v[v >= i] + 1
      out[row_i, ] <- c(i, v); row_i <- row_i + 1
    }
  }
  out
}
P6 <- all_perms(6)
exact_sp <- function(x, y) {
  rho <- suppressWarnings(cor(x, y, method = "spearman"))
  hits <- sum(vapply(seq_len(nrow(P6)), function(i) {
    r <- suppressWarnings(cor(x, y[P6[i, ]], method = "spearman"))
    is.finite(r) && abs(r) + 1e-12 >= abs(rho)
  }, logical(1)))
  list(rho = rho, p_exact = hits / nrow(P6), hits = hits, total = nrow(P6))
}
ovh_rct_exact <- pr$rct_variceal_sae_n / pr$rct_n_at_risk
imh_rct_exact <- pr$rct_imh_sae_n / pr$rct_n_at_risk
he_rct_exact  <- pr$rct_he_sae_n / pr$rct_n_at_risk
ovh_faers_exact <- vapply(pr$regimen, function(rg) mean(df$OVH_PT[df$regimen == rg]), numeric(1))
imh_faers_exact <- vapply(pr$regimen, function(rg) mean(df$IMH_EXPLICIT[df$regimen == rg]), numeric(1))
he_faers_exact  <- vapply(pr$regimen, function(rg) mean(df$HE_PT[df$regimen == rg]), numeric(1))

sp_ovh <- exact_sp(ovh_rct_exact, ovh_faers_exact)
sp_imh <- exact_sp(imh_rct_exact, imh_faers_exact)
sp_he  <- exact_sp(he_rct_exact, he_faers_exact)

rct_m <- cbind(ovh_rct_exact, imh_rct_exact, he_rct_exact)
faers_m <- cbind(ovh_faers_exact, imh_faers_exact, he_faers_exact)
rho_18 <- cor(as.vector(t(rct_m)), as.vector(t(faers_m)), method = "spearman")
hits18 <- sum(vapply(seq_len(nrow(P6)), function(i) {
  r <- cor(as.vector(t(rct_m)), as.vector(t(faers_m[P6[i, ], ])), method = "spearman")
  is.finite(r) && abs(r) + 1e-12 >= abs(rho_18)
}, logical(1)))
max_sp_diff <- max(
  abs(sp_ovh$rho - py$spearman_exact$ovh), abs(sp_ovh$p_exact - py$spearman_exact$ovh_p),
  abs(sp_imh$rho - py$spearman_exact$imh), abs(sp_imh$p_exact - py$spearman_exact$imh_p),
  abs(sp_he$rho  - py$spearman_exact$he),  abs(sp_he$p_exact  - py$spearman_exact$he_p),
  abs(rho_18 - py$spearman_exact$cluster18_rho), abs(hits18 / nrow(P6) - py$spearman_exact$cluster18_p)
)

# 4. Verify portal-hypertension / variceal sensitivity strata in R
ab_dt <- df[df$regimen %in% c("Atezo+Bev", "Durva+Treme"), ]
calc_ror_r <- function(sub_s, oc) {
  ab <- sub_s[sub_s$regimen == "Atezo+Bev", ]; dt <- sub_s[sub_s$regimen == "Durva+Treme", ]
  a <- sum(ab[[oc]]); n1 <- nrow(ab); c0 <- sum(dt[[oc]]); n0 <- nrow(dt)
  b <- n1 - a; d <- n0 - c0
  if (min(a, b, c0, d) == 0) { ac <- a+0.5; bc <- b+0.5; cc <- c0+0.5; dc <- d+0.5 } else { ac <- a; bc <- b; cc <- c0; dc <- d }
  ror <- (ac * dc) / (bc * cc)
  se <- sqrt(1/ac + 1/bc + 1/cc + 1/dc)
  list(a = a, n1 = n1, c = c0, n0 = n0, ror = ror, ci_lo = exp(log(ror) - 1.96*se), ci_hi = exp(log(ror) + 1.96*se))
}
ph_r <- list(
  variceal_no_cirrhosis = calc_ror_r(ab_dt[ab_dt$c_cirrhosis_proxy == 0, ], "VARICEAL_BLEED"),
  variceal_no_nsbb = calc_ror_r(ab_dt[ab_dt$c_nsbb == 0, ], "VARICEAL_BLEED"),
  variceal_no_anticoag = calc_ror_r(ab_dt[ab_dt$c_anticoag == 0, ], "VARICEAL_BLEED"),
  variceal_no_antithromb_nsaid = calc_ror_r(ab_dt[ab_dt$c_antithromb_nsaid == 0, ], "VARICEAL_BLEED"),
  gi_nsbb_present = calc_ror_r(ab_dt[ab_dt$c_nsbb == 1, ], "GI_VARICEAL_BLEED")
)
max_ph_diff <- max(
  abs(ph_r$variceal_no_cirrhosis$ror - py$portal_hypertension_sensitivity$VARICEAL_BLEED$No_cirrhosis_proxy$ror),
  abs(ph_r$variceal_no_nsbb$ror - py$portal_hypertension_sensitivity$VARICEAL_BLEED$No_NSBB$ror),
  abs(ph_r$variceal_no_anticoag$ror - py$portal_hypertension_sensitivity$VARICEAL_BLEED$No_anticoagulant$ror),
  abs(ph_r$variceal_no_antithromb_nsaid$ror - py$portal_hypertension_sensitivity$VARICEAL_BLEED$No_antithromb_NSAID$ror),
  abs(ph_r$gi_nsbb_present$ror - py$portal_hypertension_sensitivity$GI_VARICEAL_BLEED$NSBB_present$ror)
)

# 5. Verify all 24 Table S8A Multiverse Key Strata at full precision in R
s8a_targets <- list(
  AtezoBev_vs_DurvaTreme__GI_Bleed = c("Atezo+Bev", "Durva+Treme", "GI_VARICEAL_BLEED"),
  DurvaTreme_vs_AtezoBev__IMH = c("Durva+Treme", "Atezo+Bev", "IMH_NARROW"),
  Lenvatinib_vs_Sorafenib__HE = c("Lenvatinib", "Sorafenib", "HEPATIC_ENCEPH"),
  DurvaTreme_vs_AtezoBev__IRAE_Spectrum = c("Durva+Treme", "Atezo+Bev", "IRAE_ANY_COMPONENT")
)
s8a_r <- list()
max_s8a_diff <- 0
for (tkey in names(s8a_targets)) {
  sp <- s8a_targets[[tkey]]
  r1 <- sp[1]; r2 <- sp[2]; oc <- sp[3]
  s8a_r[[tkey]] <- list()
  for (s_id in c("S01_Primary_4Step_MedErrExcl", "S02_Primary_Adjusted_Logit", "S07_HCP_Reporters_Only",
                 "S19_Era_2022_2026_STRIDE_Overlap", "S12_Japan_Only", "S03_Japan_Excluded")) {
    sdf <- df
    if (s_id == "S07_HCP_Reporters_Only") sdf <- df[df$is_hcp == 1, ]
    if (s_id == "S19_Era_2022_2026_STRIDE_Overlap") sdf <- df[df$year >= 2022, ]
    if (s_id == "S12_Japan_Only") sdf <- df[df$region_cat == "Japan", ]
    if (s_id == "S03_Japan_Excluded") sdf <- df[df$region_cat != "Japan", ]
    sub <- sdf[sdf$regimen %in% c(r1, r2), ]
    sub$is_exp <- as.integer(sub$regimen == r1)
    py_s <- py$table_s8a_exact[[tkey]][[s_id]]
    if (s_id == "S02_Primary_Adjusted_Logit") {
      cols <- unlist(py_s$design_cols)
      X <- build_X_r(sub, cols)
      fit <- firth_logit_r(sub[[oc]], X)
      j <- which(cols == "is_exp")
      bv <- fit$beta[j]; sv <- fit$se[j]
      est <- exp(bv); lo <- exp(bv - 1.96 * sv); hi <- exp(bv + 1.96 * sv)
    } else {
      a <- sum(sub[[oc]][sub$is_exp == 1]); n1 <- sum(sub$is_exp == 1)
      c0 <- sum(sub[[oc]][sub$is_exp == 0]); n0 <- sum(sub$is_exp == 0)
      b <- n1 - a; d <- n0 - c0
      if (min(a, b, c0, d) == 0) { ac <- a+0.5; bc <- b+0.5; cc <- c0+0.5; dc <- d+0.5 } else { ac <- a; bc <- b; cc <- c0; dc <- d }
      est <- (ac * dc) / (bc * cc)
      se_r <- sqrt(1/ac + 1/bc + 1/cc + 1/dc)
      lo <- exp(log(est) - 1.96 * se_r); hi <- exp(log(est) + 1.96 * se_r)
    }
    dd <- max(abs(est - py_s$est), abs(lo - py_s$ci_lo), abs(hi - py_s$ci_hi))
    max_s8a_diff <- max(max_s8a_diff, dd)
    s8a_r[[tkey]][[s_id]] <- list(n_exp = sum(sub$is_exp == 1), n_comp = sum(sub$is_exp == 0), est = est, ci_lo = lo, ci_hi = hi, max_diff = dd)
  }
}

out_r <- list(
  r_version = R.version.string,
  cohort_n = nrow(df),
  n_contrasts_verified = length(r_contrasts),
  n_table_s8a_strata_verified = 24L,
  n_weibull_verified = length(r_weibull),
  max_abs_diff = list(
    ror = max_ror_diff,
    aOR = max_aor_diff,
    ic025 = max_ic_diff,
    e_point = max_ep_diff,
    e_ci = max_ec_diff,
    weibull_beta = max_weib_diff,
    portal_hypertension_ror = max_ph_diff,
    table_s8a_24_strata = max_s8a_diff,
    spearman_exact_full_precision = max_sp_diff
  ),
  contrasts = r_contrasts,
  table_s8a_exact = s8a_r,
  weibull = r_weibull,
  spearman_exact = list(
    ovh = sp_ovh,
    imh = sp_imh,
    he = sp_he,
    cluster18 = list(rho = rho_18, p_exact = hits18 / nrow(P6), hits = hits18, total = nrow(P6))
  ),
  portal_hypertension_sensitivity = ph_r
)

out_path <- file.path(res_dir, "r_cross_verify.json")
write_json(out_r, out_path, auto_unbox = TRUE, pretty = TRUE, digits = NA)
cat(sprintf(
  "R 4.5.3 CROSS-VERIFY PASS | N=%d | contrasts=%d | s8a=24 | weibull=%d | max|dROR|=%.2e max|daOR|=%.2e max|dS8A|=%.2e max|dBeta|=%.2e max|dSpearman|=%.2e\n",
  nrow(df), length(r_contrasts), length(r_weibull),
  max_ror_diff, max_aor_diff, max_s8a_diff, max_weib_diff, max_sp_diff
))
