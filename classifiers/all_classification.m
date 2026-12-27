clc
clear
close all

%% Setup and data loading (All 6 features vs Height & Weight)

rng(42);

% Large slide-ready typography & styling
fontBase  = 17;
fontLabel = 19;
fontSub   = 20;
fontTitle = 22;
fontLeg   = 15;
lwCurve   = 2.8;

data = readtable("slt_student_classification.xlsx");
y = strcmp(string(data.Sex), "M");
K = 5;
cvp = cvpartition(y, "KFold", K, "Stratify", true);
save("cv_partition.mat", "cvp", "K", "y");

physFeatures = ["Height_cm", "Weight_kg"];
examFeatures = ["Analysis_1A", "Analysis_2B", "Geometry_Algebra", "Physics_1A"];
allFeatures  = [physFeatures, examFeatures];

X_phys = data{:, physFeatures};
X_all  = data{:, allFeatures};
nSamples = numel(y);

stdFit = @(M) deal(mean(M, 1), max(std(M, 0, 1), eps));

[muAll, sigAll] = stdFit(X_all);
X_allStd = (X_all - muAll) ./ sigAll;

modelColors = [0.00 0.45 0.74;   % Blue - Logistic Regression / Ridge
               0.85 0.33 0.10;   % Orange - Linear SVC
               0.00 0.62 0.45];  % Green - Random Forest

getPosCol = @(mdl) localGetPosCol(mdl);

%% Logistic Regression: Standard vs Ridge

lambda_list = logspace(-4, 1, 10);
errLR_list  = zeros(numel(lambda_list), 1);

for l = 1:numel(lambda_list)
    scTmp = zeros(nSamples, 1);
    for k = 1:K
        trIdx = training(cvp, k); teIdx = test(cvp, k);
        [muF, sigF] = stdFit(X_all(trIdx, :));
        mdl = fitclinear((X_all(trIdx, :) - muF) ./ sigF, y(trIdx), ...
            "Learner", "logistic", "Regularization", "ridge", ...
            "Lambda", lambda_list(l), "ClassNames", [false; true]);
        [~, s] = predict(mdl, (X_all(teIdx, :) - muF) ./ sigF);
        scTmp(teIdx) = s(:, 2);
    end
    [~, ~, ~, aucTmp] = perfcurve(y, scTmp, true);
    errLR_list(l) = 1 - aucTmp;
end

[errLR6, bestLamIdx] = min(errLR_list);
% Performance estimate: hyperparameter chosen inside each training fold
scCv_LR6 = nestedScores(X_all, y, cvp, lambda_list, @scoreRidge);
[~, ~, ~, aucLR6] = perfcurve(y, scCv_LR6, true);
bestLambda = lambda_list(bestLamIdx);

mdlLR_tunedFull = fitclinear(X_allStd, y, "Learner", "logistic", "Regularization", "ridge", ...
    "Lambda", bestLambda, "ClassNames", [false; true]);
[~, sLR_trTuned] = predict(mdlLR_tunedFull, X_allStd);
scTr_LR6 = sLR_trTuned(:, 2);

mdlLR_baseFull = fitglm(X_all, y, "Distribution", "binomial", "Link", "logit");
scTr_LR_base = predict(mdlLR_baseFull, X_all);

scCv_LR_base = zeros(nSamples, 1);
for k = 1:K
    trIdx = training(cvp, k); teIdx = test(cvp, k);
    mdlFold = fitglm(X_all(trIdx, :), y(trIdx), "Distribution", "binomial", "Link", "logit");
    scCv_LR_base(teIdx) = predict(mdlFold, X_all(teIdx, :));
end

[fprLR_trB, tprLR_trB, ~, aucLR_trB] = perfcurve(y, scTr_LR_base, true);
[fprLR_cvB, tprLR_cvB, ~, aucLR_cvB] = perfcurve(y, scCv_LR_base, true);
[fprLR_trT, tprLR_trT, ~, aucLR_trT] = perfcurve(y, scTr_LR6, true);
[fprLR6,    tprLR6,    ~, ~]         = perfcurve(y, scCv_LR6, true);
accLR6 = mean((scCv_LR6 >= 0.5) == y) * 100;

% Tuning curve LR 
figure("Position", [80, 90, 920, 620], "Color", "w");
ax = axes; hold(ax, "on"); grid(ax, "on"); box(ax, "on");
hErr = plot(ax, lambda_list, errLR_list, "-o", "Color", modelColors(1,:), ...
    "LineWidth", lwCurve, "MarkerSize", 8, "MarkerFaceColor", modelColors(1,:), ...
    "DisplayName", "1 - AUC (CV)");
hBest = plot(ax, bestLambda, errLR6, "o", "Color", "k", ...
    "MarkerSize", 20, "LineWidth", 2.8, "MarkerFaceColor", "none", ...
    "DisplayName", sprintf("Best \\lambda = %.2g", bestLambda));
set(ax, "XScale", "log", "XTick", [1e-4, 1e-3, 1e-2, 1e-1, 1, 10], ...
    "XTickLabel", {"10^{-4}", "10^{-3}", "10^{-2}", "10^{-1}", "1", "10"});
xlim(ax, [min(lambda_list)*0.7, max(lambda_list)*1.4]);
ylim(ax, [max(0, min(errLR_list) - 0.01), max(errLR_list) + 0.015]);
xlabel(ax, "\lambda (Ridge penalty)", "FontSize", fontLabel, "FontWeight", "bold");
ylabel(ax, "1 - AUC (CV)", "FontSize", fontLabel, "FontWeight", "bold");
title(ax, "Logistic Regression - \lambda Tuning (5-Fold CV)", "FontSize", fontTitle, "FontWeight", "bold");
set(ax, "FontSize", fontBase, "LineWidth", 1.2);
lgd = legend(ax, [hErr, hBest], "Location", "northwest"); lgd.FontSize = fontLeg;
hBest.MarkerFaceColor = "none";
hold(ax, "off");

% 2x2 ROC subplot for Logistic Regression
figure("Position", [100, 80, 1280, 1040], "Color", "w");
tROC_LR = tiledlayout(2, 2, "TileSpacing", "loose", "Padding", "compact");
rocLR_data = {
    fprLR_trB, tprLR_trB, aucLR_trB, "Training - Standard (no tuning)";
    fprLR_cvB, tprLR_cvB, aucLR_cvB, "CV - Standard (no tuning)";
    fprLR_trT, tprLR_trT, aucLR_trT, sprintf("Training - Ridge (\\lambda=%.2g)", bestLambda);
    fprLR6,    tprLR6,    aucLR6,    "Nested CV - Ridge (tuned)"
};
for i = 1:4
    ax = nexttile; hold(ax, "on"); grid(ax, "on"); box(ax, "on");
    plot(ax, rocLR_data{i,1}, rocLR_data{i,2}, "-", "Color", modelColors(1,:), "LineWidth", lwCurve);
    plot(ax, [0 1], [0 1], "k:", "LineWidth", 1.4);
    text(ax, 0.52, 0.12, sprintf("AUC = %.3f", rocLR_data{i,3}), ...
        "FontSize", fontBase, "FontWeight", "bold", ...
        "BackgroundColor", "w", "EdgeColor", "k", "LineWidth", 1.2, "Margin", 5);
    xlabel(ax, "FPR", "FontSize", fontLabel, "FontWeight", "bold");
    ylabel(ax, "TPR", "FontSize", fontLabel, "FontWeight", "bold");
    title(ax, rocLR_data{i,4}, "FontSize", fontSub, "FontWeight", "bold");
    xlim(ax, [0 1]); ylim(ax, [0 1]); axis(ax, "square");
    set(ax, "FontSize", fontBase, "LineWidth", 1.2);
    hold(ax, "off");
end
title(tROC_LR, "ROC comparison: standard LR vs ridge LR", "FontSize", fontTitle, "FontWeight", "bold");

%% Linear SVC: C = 1 (no tuning) vs Best C (tuned)

C_list = logspace(-2, 2, 17); 
C_default    = 1;
errLinSVC    = zeros(numel(C_list), 1);

for c = 1:numel(C_list)
    scTmp = zeros(nSamples, 1);
    for k = 1:K
        trIdx = training(cvp, k); teIdx = test(cvp, k);
        [muF, sigF] = stdFit(X_all(trIdx, :));
        mdl = fitcsvm((X_all(trIdx, :) - muF) ./ sigF, y(trIdx), ...
            "KernelFunction", "linear", "BoxConstraint", C_list(c), "ClassNames", [false; true]);
        [~, s] = predict(mdl, (X_all(teIdx, :) - muF) ./ sigF);
        scTmp(teIdx) = s(:, 2);
    end
    [~, ~, ~, aucTmp] = perfcurve(y, scTmp, true);
    errLinSVC(c)    = 1 - aucTmp;
end

[errSV6, bestCIdx] = min(errLinSVC);
% Performance estimate: hyperparameter chosen inside each training fold
scCv_SV6 = nestedScores(X_all, y, cvp, C_list, @scoreSVC);
[~, ~, ~, aucSV6] = perfcurve(y, scCv_SV6, true);
bestC    = C_list(bestCIdx);

mdlSV_tunedFull = fitcsvm(X_allStd, y, "KernelFunction", "linear", ...
    "BoxConstraint", bestC, "ClassNames", [false; true]);
[~, sSV_trTuned] = predict(mdlSV_tunedFull, X_allStd);
scTr_SV6 = sSV_trTuned(:, 2);

scCv_SV_base = zeros(nSamples, 1);
for k = 1:K
    trIdx = training(cvp, k); teIdx = test(cvp, k);
    [muF, sigF] = stdFit(X_all(trIdx, :));
    mdl = fitcsvm((X_all(trIdx, :) - muF) ./ sigF, y(trIdx), ...
        "KernelFunction", "linear", "BoxConstraint", C_default, "ClassNames", [false; true]);
    [~, s] = predict(mdl, (X_all(teIdx, :) - muF) ./ sigF);
    scCv_SV_base(teIdx) = s(:, 2);
end
mdlSV_baseFull = fitcsvm(X_allStd, y, "KernelFunction", "linear", ...
    "BoxConstraint", C_default, "ClassNames", [false; true]);
[~, sSV_trBase] = predict(mdlSV_baseFull, X_allStd);
scTr_SV_base = sSV_trBase(:, 2);

[fprSV_trB, tprSV_trB, ~, aucSV_trB] = perfcurve(y, scTr_SV_base, true);
[fprSV_cvB, tprSV_cvB, ~, aucSV_cvB] = perfcurve(y, scCv_SV_base, true);
[fprSV_trT, tprSV_trT, ~, aucSV_trT] = perfcurve(y, scTr_SV6, true);
[fprSV6,    tprSV6,    ~, ~]         = perfcurve(y, scCv_SV6, true);
accSV6 = mean((scCv_SV6 >= 0) == y) * 100;

% Tuning curve Linear SVC 
figure("Position", [100, 120, 920, 620], "Color", "w");
ax = axes; hold(ax, "on"); grid(ax, "on"); box(ax, "on");
hErr = plot(ax, C_list, errLinSVC, "-o", "Color", modelColors(2,:), ...
    "LineWidth", lwCurve, "MarkerSize", 8, "MarkerFaceColor", modelColors(2,:), ...
    "DisplayName", "1 - AUC (CV)");
hBest = plot(ax, bestC, errSV6, "o", "Color", "k", ...
    "MarkerSize", 20, "LineWidth", 2.8, "MarkerFaceColor", "none", ...
    "DisplayName", sprintf("Best C = %.2g", bestC));
set(ax, "XScale", "log", "XTick", [0.01, 0.1, 1, 10, 100], ...
    "XTickLabel", {"0.01", "0.1", "1", "10", "100"});
xlim(ax, [min(C_list)*0.6, max(C_list)*1.6]);
ylim(ax, [max(0, min(errLinSVC) - 0.01), max(errLinSVC) + 0.015]);
xlabel(ax, "C", "FontSize", fontLabel, "FontWeight", "bold");
ylabel(ax, "1 - AUC (CV)", "FontSize", fontLabel, "FontWeight", "bold");
title(ax, "Linear SVC - Tuning (5-Fold CV)", "FontSize", fontTitle, "FontWeight", "bold");
set(ax, "FontSize", fontBase, "LineWidth", 1.2);
lgd = legend(ax, [hErr, hBest], "Location", "northwest"); lgd.FontSize = fontLeg;
hBest.MarkerFaceColor = "none";
hold(ax, "off");

% 2x2 ROC subplot for Linear SVC 
figure("Position", [140, 80, 1280, 1040], "Color", "w");
tROC_SV = tiledlayout(2, 2, "TileSpacing", "loose", "Padding", "compact");
rocSV_data = {
    fprSV_trB, tprSV_trB, aucSV_trB, sprintf("Training - C=%.2g (no tuning)", C_default);
    fprSV_cvB, tprSV_cvB, aucSV_cvB, sprintf("CV - C=%.2g (no tuning)", C_default);
    fprSV_trT, tprSV_trT, aucSV_trT, sprintf("Training - C=%.2g (tuned)", bestC);
    fprSV6,    tprSV6,    aucSV6,    "Nested CV - SVC (tuned)"
};
for i = 1:4
    ax = nexttile; hold(ax, "on"); grid(ax, "on"); box(ax, "on");
    plot(ax, rocSV_data{i,1}, rocSV_data{i,2}, "-", "Color", modelColors(2,:), "LineWidth", lwCurve);
    plot(ax, [0 1], [0 1], "k:", "LineWidth", 1.4);
    text(ax, 0.52, 0.12, sprintf("AUC = %.3f", rocSV_data{i,3}), ...
        "FontSize", fontBase, "FontWeight", "bold", ...
        "BackgroundColor", "w", "EdgeColor", "k", "LineWidth", 1.2, "Margin", 5);
    xlabel(ax, "FPR", "FontSize", fontLabel, "FontWeight", "bold");
    ylabel(ax, "TPR", "FontSize", fontLabel, "FontWeight", "bold");
    title(ax, rocSV_data{i,4}, "FontSize", fontSub, "FontWeight", "bold");
    xlim(ax, [0 1]); ylim(ax, [0 1]); axis(ax, "square");
    set(ax, "FontSize", fontBase, "LineWidth", 1.2);
    hold(ax, "off");
end
title(tROC_SV, "ROC comparison: standard SVC vs regularized SVC ", "FontSize", fontTitle, "FontWeight", "bold");

%% Random Forest: MinLeafSize = 5 (no tuning) vs Best MinLeafSize (tuned)

leaf_list   = [1, 5, 10, 15, 20, 25, 30 ,35, 40];
leafDefault = 5;
nTreesRF    = 100;
mSqrt6      = max(1, round(sqrt(size(X_all, 2))));

errRF_list  = zeros(numel(leaf_list), 1);

for l = 1:numel(leaf_list)
    scTmp = zeros(nSamples, 1);
    for k = 1:K
        trIdx = training(cvp, k); teIdx = test(cvp, k);
        rng(42);
        mdl = TreeBagger(nTreesRF, X_all(trIdx, :), y(trIdx), ...
            "Method", "classification", "NumPredictorsToSample", mSqrt6, "MinLeafSize", leaf_list(l));
        [~, p] = predict(mdl, X_all(teIdx, :));
        scTmp(teIdx) = p(:, getPosCol(mdl));
    end
    [~, ~, ~, aucTmp] = perfcurve(y, scTmp, true);
    errRF_list(l) = 1 - aucTmp;
end

[errRF6, bestLeafIdx] = min(errRF_list);
% Performance estimate: hyperparameter chosen inside each training fold
scCv_RF6 = nestedScores(X_all, y, cvp, leaf_list, @scoreRF);
[~, ~, ~, aucRF6] = perfcurve(y, scCv_RF6, true);
bestLeafRF = leaf_list(bestLeafIdx);

rng(42);
mdlRF_tunedFull = TreeBagger(nTreesRF, X_all, y, ...
    "Method", "classification", "NumPredictorsToSample", mSqrt6, "MinLeafSize", bestLeafRF);
[~, pRF_trTuned] = predict(mdlRF_tunedFull, X_all);
scTr_RF6 = pRF_trTuned(:, getPosCol(mdlRF_tunedFull));

scCv_RF_base = zeros(nSamples, 1);
for k = 1:K
    trIdx = training(cvp, k); teIdx = test(cvp, k);
    rng(42);
    mdl = TreeBagger(nTreesRF, X_all(trIdx, :), y(trIdx), ...
        "Method", "classification", "NumPredictorsToSample", mSqrt6, "MinLeafSize", leafDefault);
    [~, p] = predict(mdl, X_all(teIdx, :));
    scCv_RF_base(teIdx) = p(:, getPosCol(mdl));
end
rng(42);
mdlRF_baseFull = TreeBagger(nTreesRF, X_all, y, ...
    "Method", "classification", "NumPredictorsToSample", mSqrt6, "MinLeafSize", leafDefault);
[~, pRF_trBase] = predict(mdlRF_baseFull, X_all);
scTr_RF_base = pRF_trBase(:, getPosCol(mdlRF_baseFull));

[fprRF_trB, tprRF_trB, ~, aucRF_trB] = perfcurve(y, scTr_RF_base, true);
[fprRF_cvB, tprRF_cvB, ~, aucRF_cvB] = perfcurve(y, scCv_RF_base, true);
[fprRF_trT, tprRF_trT, ~, aucRF_trT] = perfcurve(y, scTr_RF6, true);
[fprRF6,    tprRF6,    ~, ~]         = perfcurve(y, scCv_RF6, true);
accRF6 = mean((scCv_RF6 >= 0.5) == y) * 100;

% Tuning curve Random Forest 
figure("Position", [120, 150, 920, 620], "Color", "w");
ax = axes; hold(ax, "on"); grid(ax, "on"); box(ax, "on");
hErr = plot(ax, leaf_list, errRF_list, "-o", "Color", modelColors(3,:), ...
    "LineWidth", lwCurve, "MarkerSize", 8, "MarkerFaceColor", modelColors(3,:), ...
    "DisplayName", "1 - AUC (CV)");
hBest = plot(ax, bestLeafRF, errRF6, "o", "Color", "k", ...
    "MarkerSize", 20, "LineWidth", 2.8, "MarkerFaceColor", "none", ...
    "DisplayName", sprintf("Best leaf = %d", bestLeafRF));
xticks(ax, leaf_list);
xlim(ax, [0, max(leaf_list) + 2]);
ylim(ax, [max(0, min(errRF_list) - 0.01), max(errRF_list) + 0.015]);
xlabel(ax, "MinLeafSize", "FontSize", fontLabel, "FontWeight", "bold");
ylabel(ax, "1 - AUC (CV)", "FontSize", fontLabel, "FontWeight", "bold");
title(ax, sprintf("Random Forest - Tuning (m = %d, 5-Fold CV)", mSqrt6), "FontSize", fontTitle, "FontWeight", "bold");
set(ax, "FontSize", fontBase, "LineWidth", 1.2);
lgd = legend(ax, [hErr, hBest], "Location", "northwest"); lgd.FontSize = fontLeg;
hBest.MarkerFaceColor = "none";
hold(ax, "off");

% 2x2 ROC subplot for Random Forest 
figure("Position", [180, 80, 1280, 1040], "Color", "w");
tROC_RF = tiledlayout(2, 2, "TileSpacing", "loose", "Padding", "compact");
rocRF_data = {
    fprRF_trB, tprRF_trB, aucRF_trB, sprintf("Train - leaf=%d (no tuning)", leafDefault);
    fprRF_cvB, tprRF_cvB, aucRF_cvB, sprintf("CV - leaf=%d (no tuning)", leafDefault);
    fprRF_trT, tprRF_trT, aucRF_trT, sprintf("Train - leaf=%d (tuned)", bestLeafRF);
    fprRF6,    tprRF6,    aucRF6,    "Nested CV - RF (tuned)"
};
for i = 1:4
    ax = nexttile; hold(ax, "on"); grid(ax, "on"); box(ax, "on");
    plot(ax, rocRF_data{i,1}, rocRF_data{i,2}, "-", "Color", modelColors(3,:), "LineWidth", lwCurve);
    plot(ax, [0 1], [0 1], "k:", "LineWidth", 1.4);
    text(ax, 0.52, 0.12, sprintf("AUC = %.3f", rocRF_data{i,3}), ...
        "FontSize", fontBase, "FontWeight", "bold", ...
        "BackgroundColor", "w", "EdgeColor", "k", "LineWidth", 1.2, "Margin", 5);
    xlabel(ax, "FPR", "FontSize", fontLabel, "FontWeight", "bold");
    ylabel(ax, "TPR", "FontSize", fontLabel, "FontWeight", "bold");
    title(ax, rocRF_data{i,4}, "FontSize", fontSub, "FontWeight", "bold");
    xlim(ax, [0 1]); ylim(ax, [0 1]); axis(ax, "square");
    set(ax, "FontSize", fontBase, "LineWidth", 1.2);
    hold(ax, "off");
end
title(tROC_RF, "ROC comparison: standard RF vs tuned RF", "FontSize", fontTitle, "FontWeight", "bold");

%% Baseline on Height + Weight (2D) for direct comparison

sc2_LR = zeros(nSamples, 1); sc2_SV = zeros(nSamples, 1); sc2_RF = zeros(nSamples, 1);
mSqrt2 = max(1, round(sqrt(size(X_phys, 2))));

for k = 1:K
    trIdx = training(cvp, k); teIdx = test(cvp, k);

    mLR2 = fitglm(X_phys(trIdx, :), y(trIdx), "Distribution", "binomial", "Link", "logit");
    sc2_LR(teIdx) = predict(mLR2, X_phys(teIdx, :));

    [muF, sigF] = stdFit(X_phys(trIdx, :));
    mSV2 = fitcsvm((X_phys(trIdx, :) - muF) ./ sigF, y(trIdx), ...
        "KernelFunction", "linear", "BoxConstraint", 1, "ClassNames", [false; true]);
    [~, s2] = predict(mSV2, (X_phys(teIdx, :) - muF) ./ sigF);
    sc2_SV(teIdx) = s2(:, 2);

    rng(42);
    mRF2 = TreeBagger(nTreesRF, X_phys(trIdx, :), y(trIdx), ...
        "Method", "classification", "NumPredictorsToSample", mSqrt2, "MinLeafSize", 5);
    [~, p2] = predict(mRF2, X_phys(teIdx, :));
    sc2_RF(teIdx) = p2(:, getPosCol(mRF2));
end

[fprLR2, tprLR2, ~, aucLR2] = perfcurve(y, sc2_LR, true);
[fprSV2, tprSV2, ~, aucSV2] = perfcurve(y, sc2_SV, true);
[fprRF2, tprRF2, ~, aucRF2] = perfcurve(y, sc2_RF, true);

%% Summary table

resultsNames = [
    "Logistic Regression (6D, glm base)";
    sprintf("Ridge LogReg (6D, Lambda=%.2g)", bestLambda);
    sprintf("Linear SVC (6D, C=%.2g)", bestC);
    sprintf("Random Forest (6D, MinLeaf=%d)", bestLeafRF);
    "--- Baseline ---";
    "Logistic Regression (Height+Weight)";
    "Linear SVC (Height+Weight, C=1)";
    "Random Forest (Height+Weight)"
];

aucVals = [aucLR_cvB; aucLR6; aucSV6; aucRF6; NaN; aucLR2; aucSV2; aucRF2];
accVals = [mean((scCv_LR_base >= 0.5) == y)*100; accLR6; accSV6; accRF6; NaN; ...
    mean((sc2_LR >= 0.5) == y)*100; mean((sc2_SV >= 0) == y)*100; mean((sc2_RF >= 0.5) == y)*100];

disp(table(resultsNames, aucVals, accVals, ...
    'VariableNames', {'Model', 'AUC_CV', 'Accuracy_CV_Pct'}));

%% Plot: ROC curves (All 6 features tuned) + comparison bar chart

figure("Position", [100, 100, 1620, 640], "Color", "w");
tiledlayout(1, 2, "TileSpacing", "loose", "Padding", "compact");

ax1 = nexttile; hold(ax1, "on"); grid(ax1, "on"); box(ax1, "on");
plot(ax1, fprLR6, tprLR6, "-", "Color", modelColors(1,:), "LineWidth", lwCurve, ...
    "DisplayName", sprintf("Ridge LR (AUC=%.3f)", aucLR6));
plot(ax1, fprSV6, tprSV6, "-", "Color", modelColors(2,:), "LineWidth", lwCurve, ...
    "DisplayName", sprintf("Regularized SVC (AUC=%.3f)", aucSV6));
plot(ax1, fprRF6, tprRF6, "-", "Color", modelColors(3,:), "LineWidth", lwCurve, ...
    "DisplayName", sprintf("Regularized RF (AUC=%.3f)", aucRF6));
plot(ax1, [0 1], [0 1], "k:", "LineWidth", 1.5, "HandleVisibility", "off");
xlabel(ax1, "FPR", "FontSize", fontLabel, "FontWeight", "bold");
ylabel(ax1, "TPR", "FontSize", fontLabel, "FontWeight", "bold");
title(ax1, "ROC Curves - All 6 Features (5-Fold CV)", "FontSize", fontTitle, "FontWeight", "bold");
xlim(ax1, [0 1]); ylim(ax1, [0 1]); axis(ax1, "square");
set(ax1, "FontSize", fontBase, "LineWidth", 1.2);
lgd1 = legend(ax1, "Location", "southeast"); lgd1.FontSize = fontLeg;
hold(ax1, "off");

ax2 = nexttile; hold(ax2, "on"); grid(ax2, "on"); box(ax2, "on");
cmpMat = [aucLR2, aucLR6; aucSV2, aucSV6; aucRF2, aucRF6];
b = bar(ax2, cmpMat, "grouped");
b(1).FaceColor = [0.00 0.45 0.74]; b(1).EdgeColor = "k"; b(1).LineWidth = 0.8;
b(2).FaceColor = [0.85 0.33 0.10]; b(2).EdgeColor = "k"; b(2).LineWidth = 0.8;
xticks(ax2, 1:3);
xticklabels(ax2, ["LR", "SVC", "Random Forest"]);
ylabel(ax2, "AUC (5-Fold CV)", "FontSize", fontLabel, "FontWeight", "bold");
title(ax2, "Height+Weight vs All 6 Features", "FontSize", fontTitle, "FontWeight", "bold");
ylim(ax2, [0.78, 1.01]);
set(ax2, "FontSize", fontBase, "LineWidth", 1.2);
lgd2 = legend(ax2, {"Height + Weight", "All 6 Features (tuned)"});
lgd2.FontSize = fontLeg;
hold(ax2, "off");

function idx = localGetPosCol(mdl)
    idx = find(strcmp(mdl.ClassNames, "1"));
    if isempty(idx), idx = 2; end
end

function scores = nestedScores(X, y, cvp, grid, fitScore)
    scores = zeros(numel(y), 1);
    for k = 1:cvp.NumTestSets
        tr = find(training(cvp, k));
        te = find(test(cvp, k));
        rng(k);
        inner = cvpartition(y(tr), "KFold", 5, "Stratify", true);
        aucIn = zeros(numel(grid), 1);
        for h = 1:numel(grid)
            s = zeros(numel(tr), 1);
            for j = 1:inner.NumTestSets
                a = tr(training(inner, j));
                b = tr(test(inner, j));
                s(test(inner, j)) = fitScore(X(a, :), y(a), X(b, :), grid(h));
            end
            [~, ~, ~, aucIn(h)] = perfcurve(y(tr), s, true);
        end
        [~, best] = max(aucIn);
        scores(te) = fitScore(X(tr, :), y(tr), X(te, :), grid(best));
    end
end

function s = scoreRidge(Xtr, ytr, Xte, lambda)
    mu = mean(Xtr, 1);
    sg = max(std(Xtr, 0, 1), eps);
    mdl = fitclinear((Xtr - mu) ./ sg, ytr, "Learner", "logistic", ...
        "Regularization", "ridge", "Lambda", lambda, "ClassNames", [false; true]);
    [~, p] = predict(mdl, (Xte - mu) ./ sg);
    s = p(:, 2);
end

function s = scoreSVC(Xtr, ytr, Xte, C)
    mu = mean(Xtr, 1);
    sg = max(std(Xtr, 0, 1), eps);
    mdl = fitcsvm((Xtr - mu) ./ sg, ytr, "KernelFunction", "linear", ...
        "BoxConstraint", C, "ClassNames", [false; true]);
    [~, p] = predict(mdl, (Xte - mu) ./ sg);
    s = p(:, 2);
end

function s = scoreRF(Xtr, ytr, Xte, leaf)
    rng(42);
    mdl = TreeBagger(100, Xtr, ytr, "Method", "classification", ...
        "NumPredictorsToSample", max(1, round(sqrt(size(Xtr, 2)))), "MinLeafSize", leaf);
    [~, p] = predict(mdl, Xte);
    s = p(:, localGetPosCol(mdl));
end
