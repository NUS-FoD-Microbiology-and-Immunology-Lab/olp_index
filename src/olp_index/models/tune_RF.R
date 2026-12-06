library(randomForest)
library(parallel)

# Arguments
args <- commandArgs(trailingOnly = TRUE)
counts <- as.matrix(read.csv(args[1], row.names = 1, check.names = FALSE, fileEncoding = "UTF-8-BOM"))
samples <- read.csv(args[2], colClasses = "character", check.names = FALSE)
params <- read.csv(args[3], colClasses = c(job = "character"), check.names = FALSE)
prefix <- args[4]
min_count <- as.numeric(args[5])
seed <- as.numeric(args[6])
cores <- as.integer(args[7])
save_models <- length(args) >= 8 && args[8] == "1"  # <prefix>_model_<row>.rds

levels <- sort(unique(samples$label))

# Functions used to train the RF
variance_filter <- function (nums, q) {
    vars <- apply(nums, 1, var, na.rm = TRUE)
    nums <- nums[!(is.na(vars) | vars == 0), , drop = FALSE]
    if (q == 0) {
        return(nums)
    }
    ranks <- rank(-apply(nums, 1, IQR, na.rm = TRUE), ties.method = "first")
    nums[ranks < nrow(nums) * (1 - q), , drop = FALSE]
}

clr_transform <- function(x) { 
    # We try to align MicrobiomeAnalyst's method here 
    geo_mean <- exp(sum(log(x[x > 0 & !is.na(x)])) / length(x))
    x <- log(x / geo_mean, 2)
    x[!is.finite(x) | is.na(x)] <- 0
    return(x) 
}

run_rf_train_and_fit <- function(i) {
    
    p <- params[i, ]
    s <- samples[samples$job == p$job, ]
    training_samples <- s[s$role == "train", ]
    predicted_samples <- s[s$role == "predict", ]

    d <- counts[, training_samples$sample, drop = FALSE]
    d <- variance_filter(d[rowSums(d >= min_count) >= p$prevalence * ncol(d), , drop = FALSE], p$iqr)
    x <- t(apply(d, 2, clr_transform))
    mtry <- ifelse(p$mtry == 0, floor(sqrt(ncol(x))), min(p$mtry, ncol(x)))
    cls <- factor(training_samples$label, levels = levels)

    set.seed(seed)
    rf <- randomForest(x, cls, ntree = p$ntree, mtry = mtry, importance = TRUE)
    mda <- rf$importance[, "MeanDecreaseAccuracy"]
    imp <- data.frame(job = p$job, feature = names(mda), mda = mda, oob_error = tail(rf$err.rate[, "OOB"], 1),
                        n_features = ncol(x), mtry_used = mtry, check.names = FALSE)
    if (save_models) saveRDS(rf, sprintf("%s_model_%d.rds", prefix, i))
    pred <- NULL
    if (nrow(predicted_samples) > 0) {
        xp <- t(apply(counts[rownames(d), predicted_samples$sample, drop = FALSE], 2, clr_transform))
        pred <- data.frame(job = p$job, sample = predicted_samples$sample, prob = predict(rf, xp, type = "prob")[, 2])
    }
    list(imp = imp, pred = pred)
}


# The parallelized main job
t0 <- Sys.time()
res <- mclapply(seq_len(nrow(params)), run_rf_train_and_fit, mc.cores = cores, mc.preschedule = FALSE)
is_bad <- vapply(res, inherits, logical(1), "try-error")
if (any(is_bad)) {
    stop("failed jobs: ", paste(params$job[is_bad], collapse = ", "), "\n", as.character(res[[which(is_bad)[1]]]))
}

write.csv(do.call(rbind, lapply(res, `[[`, "imp")), paste0(prefix, "_importance.csv"), row.names = FALSE)
write.csv(do.call(rbind, lapply(res, `[[`, "pred")), paste0(prefix, "_pred.csv"), row.names = FALSE)
cat(sprintf("%d forests in %.1f min\n", nrow(params), as.numeric(difftime(Sys.time(), t0, units = "mins"))))