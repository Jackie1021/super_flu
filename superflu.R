# ============================================================================
# SIMPLIFIED SEIR ANALYSIS - FORECAST ONLY (NO TYPHOON EFFECTS)
# ============================================================================
Sys.setenv('R_MAX_VSIZE' = 32 * 1024^3)

library(rstan)
library(ggplot2)
library(dplyr)
library(lubridate)
library(bayesplot)
library(tidyr)
library(reshape2)
library(patchwork)

options(mc.cores = parallel::detectCores())
rstan_options(auto_write = TRUE)

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================
cat("=== Loading and preprocessing data ===\n")

data_path <- "/Users/chenjiaqi/Desktop/COVID-19_HK/typhoon/HK_ILI_COVID_Sep.csv"
raw_data <- read.csv(data_path)
raw_data$date <- as.Date(raw_data$date, format = "%Y/%m/%d")

start_date <- as.Date("2022-12-31")
end_date <- as.Date("2025-12-13")

fitting_data <- raw_data[raw_data$date >= start_date & raw_data$date <= end_date, ]
fitting_data <- fitting_data[complete.cases(fitting_data), ]

strain_names <- c("B", "H3", "H1", "COVID", "RSV", "HFMD")
fitting_data <- fitting_data[, c("date", strain_names)]

cat("Fitting period:", as.character(range(fitting_data$date)), "\n")
cat("Total fitting weeks:", nrow(fitting_data), "\n")
cat("Strains:", paste(strain_names, collapse=", "), "\n\n")

# ============================================================================
# STAN DATA PREPARATION
# ============================================================================
T_weeks <- nrow(fitting_data)
T_weeks_forecast <- 8
N_strains <- 6

cases_matrix <- as.matrix(fitting_data[, strain_names])
cases_matrix[cases_matrix < 0] <- 0
cases_matrix <- round(cases_matrix)

stan_data <- list(
  T_weeks = T_weeks,
  T_weeks_forecast = T_weeks_forecast,
  N_strains = N_strains,
  cases = cases_matrix,
  num_knots = 20,
  spline_degree = 3,
  population = 7524000
)

# ============================================================================
# MODEL COMPILATION AND FITTING
# ============================================================================
cat("=== Compiling Stan model ===\n")
model_file <- "/Users/chenjiaqi/Desktop/COVID-19_HK/super_flu/superflu.stan"
model <- stan_model(model_file)

cat("\n=== Starting MCMC sampling ===\n")
fit <- sampling(
  model,
  data = stan_data,
  iter = 2000,
  warmup = 1000,
  chains = 4,
  thin = 1,
  cores = 4,
  control = list(adapt_delta = 0.8, max_treedepth = 15)
)

#saveRDS(fit, file = "/Users/chenjiaqi/Desktop/COVID-19_HK/forecast/forecast_fit.rds")
# Load if already fitted:
# fit <- readRDS("/Users/chenjiaqi/Desktop/COVID-19_HK/forecast/forecast_fit.rds")

# ============================================================================
# EXTRACT RESULTS
# ============================================================================
cat("\n=== Extracting results ===\n")

pred_cases <- rstan::extract(fit, pars = "pred_cases")$pred_cases
forecast_cases <- rstan::extract(fit, pars = "forecast_cases")$forecast_cases
R_eff <- rstan::extract(fit, pars = "R_eff")$R_eff
R_eff_daily <- rstan::extract(fit, pars = "R_eff_daily")$R_eff_daily
attack_rate_forecast <- rstan::extract(fit, pars = "attack_rate_forecast")$attack_rate_forecast
susceptibility_weekly_all <- rstan::extract(fit, pars = "susceptibility_weekly_all")$susceptibility_weekly_all

cat("pred_cases dimensions:", dim(pred_cases), "\n")
cat("forecast_cases dimensions:", dim(forecast_cases), "\n")
cat("R_eff dimensions:", dim(R_eff), "\n")
cat("R_eff_daily dimensions:", dim(R_eff_daily), "\n")
cat("attack_rate_forecast dimensions:", dim(attack_rate_forecast), "\n")
cat("susceptibility_weekly_all dimensions:", dim(susceptibility_weekly_all), "\n\n")

# ============================================================================
# CALCULATE STATISTICS
# ============================================================================
cat("=== Calculating statistics ===\n")

# Historical fit
pred_mean <- apply(pred_cases, c(2,3), mean)
pred_median <- apply(pred_cases, c(2,3), median)
pred_lower <- apply(pred_cases, c(2,3), quantile, probs = 0.025)
pred_upper <- apply(pred_cases, c(2,3), quantile, probs = 0.975)

# Forecast
forecast_mean <- apply(forecast_cases, c(2,3), mean)
forecast_median <- apply(forecast_cases, c(2,3), median)
forecast_lower <- apply(forecast_cases, c(2,3), quantile, probs = 0.025)
forecast_upper <- apply(forecast_cases, c(2,3), quantile, probs = 0.975)

# R_eff
R_eff_mean <- apply(R_eff, c(2,3), mean)
R_eff_median <- apply(R_eff, c(2,3), median)
R_eff_lower <- apply(R_eff, c(2,3), quantile, probs = 0.025)
R_eff_upper <- apply(R_eff, c(2,3), quantile, probs = 0.975)

# Attack rate
attack_rate_mean <- apply(attack_rate_forecast, 2, mean)
attack_rate_lower <- apply(attack_rate_forecast, 2, quantile, probs = 0.025)
attack_rate_upper <- apply(attack_rate_forecast, 2, quantile, probs = 0.975)

# Susceptibility (complete time series)
suscept_mean_all <- apply(susceptibility_weekly_all, c(2,3), mean)
suscept_lower_all <- apply(susceptibility_weekly_all, c(2,3), quantile, probs = 0.025)
suscept_upper_all <- apply(susceptibility_weekly_all, c(2,3), quantile, probs = 0.975)

# ============================================================================
# PREPARE VISUALIZATION DATA
# ============================================================================
cat("=== Preparing visualization data ===\n")

forecast_dates <- seq(as.Date("2025-11-29"), by = "week", length.out = T_weeks_forecast)

# Historical fit
results_df <- data.frame(
  week = rep(1:T_weeks, N_strains),
  date = rep(fitting_data$date, N_strains),
  strain = factor(rep(strain_names, each = T_weeks), levels = strain_names),
  observed = as.vector(cases_matrix),
  predicted = as.vector(pred_median),
  pred_mean = as.vector(pred_mean),
  pred_lower = as.vector(pred_lower),
  pred_upper = as.vector(pred_upper)
)

# Get last fitted point for continuity
last_fit_point <- results_df %>%
  group_by(strain) %>%
  slice_tail(n = 1) %>%
  ungroup()

# Forecast with continuity
forecast_baseline_raw <- data.frame(
  week = rep((T_weeks + 1):(T_weeks + T_weeks_forecast), N_strains),
  date = rep(forecast_dates, N_strains),
  strain = factor(rep(strain_names, each = T_weeks_forecast), levels = strain_names),
  observed = NA,
  predicted = as.vector(forecast_median),
  pred_mean = as.vector(forecast_mean),
  pred_lower = as.vector(forecast_lower),
  pred_upper = as.vector(forecast_upper)
)

forecast_baseline <- rbind(
  last_fit_point %>% select(week, date, strain, observed, predicted, pred_mean, pred_lower, pred_upper),
  forecast_baseline_raw
)

cat("Last fitted date:", as.character(max(fitting_data$date)), "\n")
cat("First forecast date:", as.character(min(forecast_dates)), "\n")
cat("Number of forecast points per strain:", nrow(forecast_baseline) / N_strains, "(includes overlap)\n\n")

# ============================================================================
# FIGURE 1: Historical Fit + Forecast
# ============================================================================
cat("=== Creating Figure 1: Historical Fit + Forecast ===\n")

fit_and_forecast_df <- rbind(
  cbind(results_df, period = "Fitted"),
  cbind(forecast_baseline, period = "Forecast")
)

p1_fit_forecast <- ggplot(fit_and_forecast_df, aes(x = date)) +
  geom_ribbon(data = filter(fit_and_forecast_df, period == "Fitted"),
              aes(ymin = pred_lower, ymax = pred_upper),
              alpha = 0.25, fill = "#377EB8") +
  geom_line(data = filter(fit_and_forecast_df, period == "Fitted"),
            aes(y = predicted), color = "#377EB8", size = 1.3) +
  geom_ribbon(data = filter(fit_and_forecast_df, period == "Forecast"),
              aes(ymin = pred_lower, ymax = pred_upper),
              alpha = 0.25, fill = "#E41A1C") +
  geom_line(data = filter(fit_and_forecast_df, period == "Forecast"),
            aes(y = predicted), color = "#E41A1C", size = 1.3) +
  geom_point(data = filter(fit_and_forecast_df, !is.na(observed)),
             aes(y = observed), color = "black", size = 1.2, alpha = 0.6) +
  geom_vline(xintercept = max(fitting_data$date),
             linetype = "dashed", color = "gray40", size = 0.8) +
  facet_wrap(~strain, scales = "free_y", ncol = 2, nrow = 3) +
  scale_y_continuous(trans = "sqrt") +
  scale_x_date(date_labels = "%Y-%m", date_breaks = "4 months") +
  labs(
    title = "Case Forecasting: Historical Fit and 8-Week Forecast",
    subtitle = "Blue: Fitted period | Red: Forecast period | Gray dashed: Fit-Forecast boundary",
    x = NULL,
    y = "Weekly Cases (√ scale)"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    panel.border = element_rect(color = "gray30", fill = NA, size = 0.5),
    panel.background = element_rect(fill = "white", color = NA),
    strip.text = element_text(size = 11, face = "bold"),
    strip.background = element_rect(fill = "gray95", color = "gray30", size = 0.5),
    axis.text.x = element_text(angle = 45, hjust = 1, size = 8),
    plot.title = element_text(size = 13, face = "bold"),
    plot.subtitle = element_text(size = 9, color = "gray30")
  )

print(p1_fit_forecast)

# ============================================================================
# FIGURE 2: R_eff Curves
# ============================================================================
cat("=== Creating Figure 2: R_eff Over Time ===\n")

R_eff_df <- data.frame(
  week = rep(1:(T_weeks + T_weeks_forecast), N_strains),
  date = rep(c(fitting_data$date, forecast_dates), N_strains),
  strain = factor(rep(strain_names, each = T_weeks + T_weeks_forecast), levels = strain_names),
  R_eff_mean = as.vector(R_eff_mean),
  R_eff_lower = as.vector(R_eff_lower),
  R_eff_upper = as.vector(R_eff_upper),
  period = rep(c(rep("Fitted", T_weeks), rep("Forecast", T_weeks_forecast)), N_strains)
)

p2_R_eff <- ggplot(R_eff_df, aes(x = date, color = strain, fill = strain)) +
  geom_ribbon(aes(ymin = R_eff_lower, ymax = R_eff_upper),
              alpha = 0.2, color = NA) +
  geom_line(aes(y = R_eff_mean), size = 1.2) +
  geom_hline(yintercept = 1, linetype = "dashed", color = "red", size = 0.8) +
  geom_vline(xintercept = max(fitting_data$date),
             linetype = "dashed", color = "gray40", size = 0.8) +
  facet_wrap(~strain, ncol = 2, nrow = 3) +
  scale_color_manual(values = c("B" = "#E41A1C", "H3" = "#377EB8", "H1" = "#4DAF4A",
                                "COVID" = "#984EA3", "RSV" = "#FF7F00", "HFMD" = "#A65628")) +
  scale_fill_manual(values = c("B" = "#E41A1C", "H3" = "#377EB8", "H1" = "#4DAF4A",
                               "COVID" = "#984EA3", "RSV" = "#FF7F00", "HFMD" = "#A65628")) +
  scale_x_date(date_labels = "%Y-%m", date_breaks = "4 months") +
  labs(
    title = "Effective Reproduction Number (R_eff) Trajectories",
    subtitle = "Red dashed line: R_eff = 1 threshold | Gray dashed: Fit-Forecast boundary",
    x = NULL,
    y = "R_eff",
    color = "Strain",
    fill = "Strain"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid.major = element_line(color = "gray90", size = 0.3),
    panel.grid.minor = element_blank(),
    panel.border = element_rect(color = "gray30", fill = NA, size = 0.5),
    panel.background = element_rect(fill = "white", color = NA),
    strip.text = element_text(size = 11, face = "bold"),
    strip.background = element_rect(fill = "gray95", color = "gray30", size = 0.5),
    axis.text.x = element_text(angle = 45, hjust = 1, size = 8),
    plot.title = element_text(size = 13, face = "bold"),
    plot.subtitle = element_text(size = 9, color = "gray30"),
    legend.position = "none"
  )

print(p2_R_eff)

# ============================================================================
# FIGURE 3: Susceptibility Over ENTIRE Period (Fitted + Forecast)
# ============================================================================
cat("=== Creating Figure 3: Susceptibility (S) Over Entire Period ===\n")

# Create complete time series dates
all_dates <- c(fitting_data$date, forecast_dates)

susceptibility_df_all <- data.frame(
  week = rep(1:(T_weeks + T_weeks_forecast), N_strains),
  date = rep(all_dates, N_strains),
  strain = factor(rep(strain_names, each = T_weeks + T_weeks_forecast), levels = strain_names),
  susceptibility_mean = as.vector(suscept_mean_all),
  susceptibility_lower = as.vector(suscept_lower_all),
  susceptibility_upper = as.vector(suscept_upper_all),
  period = rep(c(rep("Fitted", T_weeks), rep("Forecast", T_weeks_forecast)), N_strains)
)

p3_susceptibility <- ggplot(susceptibility_df_all, aes(x = date, color = strain, fill = strain)) +
  geom_ribbon(aes(ymin = susceptibility_lower, ymax = susceptibility_upper),
              alpha = 0.2, color = NA) +
  geom_line(aes(y = susceptibility_mean), size = 1.2) +
  geom_vline(xintercept = max(fitting_data$date),
             linetype = "dashed", color = "gray40", size = 0.8) +
  facet_wrap(~strain, ncol = 2, nrow = 3) +
  scale_color_manual(values = c("B" = "#E41A1C", "H3" = "#377EB8", "H1" = "#4DAF4A",
                                "COVID" = "#984EA3", "RSV" = "#FF7F00", "HFMD" = "#A65628")) +
  scale_fill_manual(values = c("B" = "#E41A1C", "H3" = "#377EB8", "H1" = "#4DAF4A",
                               "COVID" = "#984EA3", "RSV" = "#FF7F00", "HFMD" = "#A65628")) +
  scale_x_date(date_labels = "%Y-%m", date_breaks = "4 months") +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
  labs(
    title = "Population Susceptibility (S) Over Entire Period",
    subtitle = "Gray dashed line: Fit-Forecast boundary | Shaded regions: 95% credible intervals",
    x = NULL,
    y = "Susceptibility (S)",
    color = "Strain",
    fill = "Strain"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid.major = element_line(color = "gray90", size = 0.3),
    panel.grid.minor = element_blank(),
    panel.border = element_rect(color = "gray30", fill = NA, size = 0.5),
    panel.background = element_rect(fill = "white", color = NA),
    strip.text = element_text(size = 11, face = "bold"),
    strip.background = element_rect(fill = "gray95", color = "gray30", size = 0.5),
    axis.text.x = element_text(angle = 45, hjust = 1, size = 8),
    plot.title = element_text(size = 13, face = "bold"),
    plot.subtitle = element_text(size = 9, color = "gray30"),
    legend.position = "none"
  )

print(p3_susceptibility)

# ============================================================================
# FIGURE 4: Attack Rate Summary
# ============================================================================
cat("=== Creating Figure 4: Attack Rate Summary ===\n")

attack_rate_df <- data.frame(
  strain = factor(strain_names, levels = strain_names),
  attack_rate_mean = attack_rate_mean,
  attack_rate_lower = attack_rate_lower,
  attack_rate_upper = attack_rate_upper
)

p4_attack_rate <- ggplot(attack_rate_df, aes(x = strain, y = attack_rate_mean, fill = strain)) +
  geom_bar(stat = "identity", alpha = 0.7, color = "black", size = 0.8) +
  geom_errorbar(aes(ymin = attack_rate_lower, ymax = attack_rate_upper),
                width = 0.2, color = "black", size = 0.8) +
  scale_fill_manual(values = c("B" = "#E41A1C", "H3" = "#377EB8", "H1" = "#4DAF4A",
                               "COVID" = "#984EA3", "RSV" = "#FF7F00", "HFMD" = "#A65628")) +
  labs(
    title = "Attack Rate During 8-Week Forecast Period",
    subtitle = "Cumulative infection incidence (%) with 95% credible intervals",
    x = "Strain",
    y = "Attack Rate (%)",
    fill = "Strain"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    panel.grid.major.x = element_blank(),
    panel.grid.major.y = element_line(color = "gray90", size = 0.3),
    panel.grid.minor = element_blank(),
    panel.border = element_rect(color = "gray30", fill = NA, size = 0.5),
    panel.background = element_rect(fill = "white", color = NA),
    plot.title = element_text(size = 13, face = "bold"),
    plot.subtitle = element_text(size = 9, color = "gray30"),
    legend.position = "none",
    axis.text = element_text(size = 11)
  )

print(p4_attack_rate)

# ============================================================================
# SUMMARY STATISTICS TABLE
# ============================================================================
cat("\n=== Summary Statistics ===\n\n")

summary_table <- data.frame(
  Strain = strain_names,
  Attack_Rate_Mean = round(attack_rate_mean, 2),
  Attack_Rate_95CI_Lower = round(attack_rate_lower, 2),
  Attack_Rate_95CI_Upper = round(attack_rate_upper, 2)
)

print("Attack Rate Summary (Forecast Period):")
print(summary_table)

# Forecast cases summary
cat("\n=== Weekly Forecast Cases (First Week) ===\n")
forecast_week1 <- data.frame(
  Strain = strain_names,
  Mean = round(forecast_mean[1, ], 0),
  Median = round(forecast_median[1, ], 0),
  Lower_95CI = round(forecast_lower[1, ], 0),
  Upper_95CI = round(forecast_upper[1, ], 0)
)
print(forecast_week1)

cat("\n=== Weekly Forecast Cases (Last Week) ===\n")
forecast_week_last <- data.frame(
  Strain = strain_names,
  Mean = round(forecast_mean[T_weeks_forecast, ], 0),
  Median = round(forecast_median[T_weeks_forecast, ], 0),
  Lower_95CI = round(forecast_lower[T_weeks_forecast, ], 0),
  Upper_95CI = round(forecast_upper[T_weeks_forecast, ], 0)
)
print(forecast_week_last)

# R_eff summary for last week of fitted period
cat("\n=== R_eff at End of Fitted Period ===\n")
R_eff_last <- data.frame(
  Strain = strain_names,
  R_eff_Mean = round(R_eff_mean[T_weeks, ], 3),
  R_eff_Lower = round(R_eff_lower[T_weeks, ], 3),
  R_eff_Upper = round(R_eff_upper[T_weeks, ], 3)
)
print(R_eff_last)

cat("\n=== R_eff at End of Forecast Period ===\n")
R_eff_forecast_last <- data.frame(
  Strain = strain_names,
  R_eff_Mean = round(R_eff_mean[T_weeks + T_weeks_forecast, ], 3),
  R_eff_Lower = round(R_eff_lower[T_weeks + T_weeks_forecast, ], 3),
  R_eff_Upper = round(R_eff_upper[T_weeks + T_weeks_forecast, ], 3)
)
print(R_eff_forecast_last)

# Susceptibility summary
cat("\n=== Susceptibility at End of Fitted Period ===\n")
suscept_end_fitted <- data.frame(
  Strain = strain_names,
  Susceptibility_Mean = round(suscept_mean_all[T_weeks, ], 3),
  Susceptibility_Lower = round(suscept_lower_all[T_weeks, ], 3),
  Susceptibility_Upper = round(suscept_upper_all[T_weeks, ], 3)
)
print(suscept_end_fitted)

cat("\n=== Susceptibility at End of Forecast Period ===\n")
suscept_end_forecast <- data.frame(
  Strain = strain_names,
  Susceptibility_Mean = round(suscept_mean_all[T_weeks + T_weeks_forecast, ], 3),
  Susceptibility_Lower = round(suscept_lower_all[T_weeks + T_weeks_forecast, ], 3),
  Susceptibility_Upper = round(suscept_upper_all[T_weeks + T_weeks_forecast, ], 3)
)
print(suscept_end_forecast)

cat("\n=== Analysis Complete ===\n")






# ============================================================================
# FIGURE 5: INDIVIDUAL Population Immunity Plots (1 - Susceptibility)
# ============================================================================
cat("=== Creating Individual Population Immunity Plots ===\n")

# 1. 计算 Immunity (利用补集关系: 1 - Susceptibility)
# susceptibility_weekly_all 的维度: [iterations, T_weeks_total, N_strains]
immunity_weekly_all <- 1 - susceptibility_weekly_all

# 2. 计算统计量 (Mean, 95% CI)
imm_mean_all <- apply(immunity_weekly_all, c(2,3), mean)
imm_lower_all <- apply(immunity_weekly_all, c(2,3), quantile, probs = 0.025)
imm_upper_all <- apply(immunity_weekly_all, c(2,3), quantile, probs = 0.975)

# 3. 准备总的大数据框 (包含所有菌株)
# 使用之前定义的 all_dates (fitting + forecast dates)
immunity_df_all <- data.frame(
  week = rep(1:(T_weeks + T_weeks_forecast), N_strains),
  date = rep(all_dates, N_strains),
  strain = factor(rep(strain_names, each = T_weeks + T_weeks_forecast), levels = strain_names),
  immunity_mean = as.vector(imm_mean_all),
  immunity_lower = as.vector(imm_lower_all),
  immunity_upper = as.vector(imm_upper_all),
  period = rep(c(rep("Fitted", T_weeks), rep("Forecast", T_weeks_forecast)), N_strains)
)

# 定义颜色映射，确保每个菌株颜色固定
strain_colors <- c("B" = "#E41A1C", "H3" = "#377EB8", "H1" = "#4DAF4A",
                   "COVID" = "#984EA3", "RSV" = "#FF7F00", "HFMD" = "#A65628")

# 4. 循环遍历每个菌株并单独绘图
plot_list <- list() # 用于存储图片对象的列表

for (st in strain_names) {
  
  cat("Generating immunity plot for:", st, "\n")
  
  # 筛选当前菌株的数据
  plot_data <- subset(immunity_df_all, strain == st)
  
  # 获取当前菌株的颜色
  current_color <- strain_colors[st]
  
  # 绘图
  p <- ggplot(plot_data, aes(x = date)) +
    # 95% 置信区间带
    geom_ribbon(aes(ymin = immunity_lower, ymax = immunity_upper),
                fill = current_color, alpha = 0.2) +
    # 均值线
    geom_line(aes(y = immunity_mean), color = current_color, size = 1.5) +
    # 拟合与预测的分界线
    geom_vline(xintercept = max(fitting_data$date),
               linetype = "dashed", color = "gray40", size = 1) +
    # 设置 X 轴
    scale_x_date(date_labels = "%Y-%m", date_breaks = "4 months") +
    # 设置 Y 轴 (0% - 100%)
    scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.1), labels = scales::percent) +
    # 标题和标签
    labs(
      title = paste("Population Immunity Level:", st),
      subtitle = "Solid line: Mean | Shaded: 95% CI | Dashed line: Forecast start",
      x = NULL,
      y = "Population Immunity (%)"
    ) +
    theme_minimal(base_size = 14) + # 稍微调大字体，适合单张图
    theme(
      panel.grid.major = element_line(color = "gray90", size = 0.3),
      panel.grid.minor = element_blank(),
      panel.border = element_rect(color = "gray30", fill = NA, size = 0.8),
      plot.title = element_text(face = "bold", size = 16),
      plot.subtitle = element_text(color = "gray40", size = 12)
    )
  
  # 将图片存入列表
  plot_list[[st]] <- p
  
  # 直接打印显示图片
  print(p)
  
  # =======================================================
  # 如果你想自动保存图片到本地文件夹，请取消下面代码的注释：
  # =======================================================
  # file_name <- paste0("/Users/chenjiaqi/Desktop/COVID-19_HK/plots/Immunity_", st, ".png")
  # ggsave(filename = file_name, plot = p, width = 8, height = 5, dpi = 300)
  # cat("Saved:", file_name, "\n")
}

cat("=== All individual immunity plots generated ===\n")