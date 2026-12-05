library(glmnet)
library(lmtest)
library(nnet)
set.seed(42)

d <- read.csv("gbd_regresja.csv")
cechy <- c("p1990", "p1995", "p2000", "p2005", "male")
tr <- d[d$zbior == "train", ]
te <- d[d$zbior == "test", ]
X_tr <- as.matrix(tr[, cechy]); X_te <- as.matrix(te[, cechy])
y_tr <- tr$p2019;               y_te <- te$p2019
metryki <- function(y, p) c(R2 = 1 - sum((y - p)^2) / sum((y - mean(y))^2),
                            MSE = mean((y - p)^2), MAE = mean(abs(y - p)))

fit_lm <- function(X, y, Xn) {
  m <- lm(y ~ ., data = data.frame(X, y = y))
  as.numeric(predict(m, data.frame(Xn)))
}

fit_nn <- function(X, y, Xn, skaluj = TRUE) {
  mx <- if (skaluj) colMeans(X) else rep(0, ncol(X))
  sx <- if (skaluj) apply(X, 2, sd) else rep(1, ncol(X))
  my <- if (skaluj) mean(y) else 0
  sy <- if (skaluj) sd(y) else 1
  m <- nnet(scale(X, mx, sx), (y - my) / sy, size = 10, linout = TRUE,
            decay = 1e-3, maxit = 2000, trace = FALSE)
  as.numeric(predict(m, scale(Xn, mx, sx))) * sy + my
}

cat("\n== Porównanie modeli (zbiór testowy) ==\n")
sd_pop <- function(v) sqrt(mean((v - mean(v))^2))
ridge1 <- glmnet(X_tr, y_tr, alpha = 0, lambda = sd_pop(y_tr) / length(y_tr), thresh = 1e-14)
lasso <- glmnet(X_tr, y_tr, alpha = 1, lambda = 0.1, thresh = 1e-14)
pred <- list(Liniowa = fit_lm(X_tr, y_tr, X_te), "Ridge (alpha=1)" = as.numeric(predict(ridge1, X_te)),
             "Lasso (alpha=0.1)" = as.numeric(predict(lasso, X_te)),
             Siec = fit_nn(X_tr, y_tr, X_te))
print(round(t(sapply(pred, metryki, y = y_te)), 4))

cat("\n== Ważność cech w Ridge (|współczynnik| * sd cechy) ==\n")
wsp <- as.matrix(coef(ridge1))[-1, 1]
waznosc <- abs(wsp * apply(X_tr, 2, sd_pop))
print(round(sort(waznosc, decreasing = TRUE), 3))
cat("Współczynniki Lasso (na cechach standaryzowanych):\n")
print(round(as.matrix(coef(lasso))[-1, 1] * apply(X_tr, 2, sd_pop), 3))

cat("\n== Analiza reszt regresji liniowej ==\n")
model_lm <- lm(p2019 ~ p1990 + p1995 + p2000 + p2005 + male, data = tr)
print(summary(model_lm))
e <- residuals(model_lm)
print(shapiro.test(e))
print(dwtest(model_lm, alternative = "two.sided"))

cat("\n== Wpływ skali danych ==\n")
skale <- c(ulamek = 0.01, procenty = 1, standaryzacja = NA)
for (nazwa in names(skale)) {
  k <- skale[[nazwa]]
  A <- X_tr; B <- X_te; y <- y_tr
  if (is.na(k)) {
    m <- colMeans(X_tr); s <- apply(X_tr, 2, sd)
    A <- scale(X_tr, m, s); B <- scale(X_te, m, s)
    y <- (y_tr - mean(y_tr)) / sd(y_tr)
    wroc <- function(p) p * sd(y_tr) + mean(y_tr)
  } else {
    A[, 1:4] <- A[, 1:4] * k; B[, 1:4] <- B[, 1:4] * k; y <- y * k
    wroc <- function(p) p / k
  }
  r <- as.numeric(predict(glmnet(A, y, alpha = 0, lambda = 0.01, standardize = FALSE), B))
  p <- list(Liniowa = fit_lm(A, y, B), Ridge = r, Siec = fit_nn(A, y, B, skaluj = FALSE))
  cat("\n", nazwa, "\n")
  print(round(t(sapply(p, function(v) metryki(y_te, wroc(v)))), 4))
}

dir.create("wykresy", showWarnings = FALSE)
png("wykresy/09_R_wyniki.png", width = 1800, height = 480, res = 110)
par(mfrow = c(1, 4))
for (n in names(pred)) {
  plot(y_te, pred[[n]], main = n, xlab = "rzeczywiste p2019", ylab = "predykcja")
  abline(0, 1, col = "red")
}
invisible(dev.off())
png("wykresy/10_R_reszty.png", width = 1000, height = 450, res = 110)
par(mfrow = c(1, 2))
hist(e, breaks = 20, main = "Histogram reszt", xlab = "reszta")
qqnorm(e); qqline(e, col = "red")
invisible(dev.off())
png("wykresy/11_R_waznosc.png", width = 800, height = 500, res = 110)
barplot(sort(waznosc, decreasing = TRUE), las = 2, main = "Ważność cech (Ridge)")
invisible(dev.off())
