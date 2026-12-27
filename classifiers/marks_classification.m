clc
close all
clear

%% Setup and data loading (4 exam marks)

rng(42);
baseFontSize = 14;
titleFontSize = 17;

data = readtable("slt_student_classification.xlsx");
y = strcmp(string(data.Sex), "M");
K = 5;
cvp = cvpartition(y, "KFold", K, "Stratify", true);

examFeatures = ["Analysis_1A", "Analysis_2B", "Geometry_Algebra", "Physics_1A"];
X_exams = data{:, examFeatures};
nSamples = numel(y);

stdFit = @(M) deal(mean(M, 1), max(std(M, 0, 1), eps));

modelNames = ["Logistic Regression", "Linear SVC", "Random Forest"];
nModels = numel(modelNames);
modelColors = [0.00 0.45 0.74;
               0.85 0.33 0.10;
               0.00 0.62 0.45];

%% Logistic Regression

mdlLR_ex = fitglm(X_exams, y, "Distribution", "binomial", "Link", "logit");
scTr_LR = predict(mdlLR_ex, X_exams);
[fprTrLR, tprTrLR, ~, aucTrLR] = perfcurve(y, scTr_LR, true);

scCv_LR = zeros(nSamples, 1);
for k = 1:K
    trIdx = training(cvp, k);
    teIdx = test(cvp, k);

    mLR_f = fitglm(X_exams(trIdx, :), y(trIdx), "Distribution", "binomial", "Link", "logit");
    scCv_LR(teIdx) = predict(mLR_f, X_exams(teIdx, :));
end
[fprCvLR, tprCvLR, ~, aucCvLR] = perfcurve(y, scCv_LR, true);

fprintf("Logistic Regression (4 Exam Marks) -> AUC Train: %.3f | AUC CV: %.3f\n", aucTrLR, aucCvLR);

%% Linear SVC

[muExFull, sigExFull] = stdFit(X_exams);
X_examsStd = (X_exams - muExFull) ./ sigExFull;

mdlSV_ex = fitcsvm(X_examsStd, y, ...
    "KernelFunction", "linear", "BoxConstraint", 1, "ClassNames", [false; true]);
[~, scSV_full] = predict(mdlSV_ex, X_examsStd);
scTr_SV = scSV_full(:, 2);
[fprTrSV, tprTrSV, ~, aucTrSV] = perfcurve(y, scTr_SV, true);

scCv_SV = zeros(nSamples, 1);
for k = 1:K
    trIdx = training(cvp, k);
    teIdx = test(cvp, k);

    [muF, sigF] = stdFit(X_exams(trIdx, :));
    xTrStd = (X_exams(trIdx, :) - muF) ./ sigF;
    xTeStd = (X_exams(teIdx, :) - muF) ./ sigF;

    mSV_f = fitcsvm(xTrStd, y(trIdx), ...
        "KernelFunction", "linear", "BoxConstraint", 1, "ClassNames", [false; true]);
    [~, sSV] = predict(mSV_f, xTeStd);
    scCv_SV(teIdx) = sSV(:, 2);
end
[fprCvSV, tprCvSV, ~, aucCvSV] = perfcurve(y, scCv_SV, true);

fprintf("Linear SVC (4 Exam Marks) -> AUC Train: %.3f | AUC CV: %.3f\n", aucTrSV, aucCvSV);

%% Random Forest

nTreesRF = 100;
mSqrt = max(1, round(sqrt(size(X_exams, 2))));

rng(42);
mdlRF_ex = TreeBagger(nTreesRF, X_exams, y, ...
    "Method", "classification", "NumPredictorsToSample", mSqrt, "MinLeafSize", 5);
[~, postRF_full] = predict(mdlRF_ex, X_exams);
posIdxEx = find(strcmp(mdlRF_ex.ClassNames, "1"));
if isempty(posIdxEx), posIdxEx = 2; end
scTr_RF = postRF_full(:, posIdxEx);
[fprTrRF, tprTrRF, ~, aucTrRF] = perfcurve(y, scTr_RF, true);

scCv_RF = zeros(nSamples, 1);
for k = 1:K
    trIdx = training(cvp, k);
    teIdx = test(cvp, k);

    mSqrt_f = max(1, round(sqrt(size(X_exams(trIdx, :), 2))));
    rng(42);
    mRF_f = TreeBagger(nTreesRF, X_exams(trIdx, :), y(trIdx), ...
        "Method", "classification", "NumPredictorsToSample", mSqrt_f, "MinLeafSize", 5);
    [~, pRF] = predict(mRF_f, X_exams(teIdx, :));
    idxF = find(strcmp(mRF_f.ClassNames, "1"));
    if isempty(idxF), idxF = 2; end
    scCv_RF(teIdx) = pRF(:, idxF);
end
[fprCvRF, tprCvRF, ~, aucCvRF] = perfcurve(y, scCv_RF, true);

fprintf("Random Forest (4 Exam Marks) -> AUC Train: %.3f | AUC CV: %.3f\n", aucTrRF, aucCvRF);

%% Summary table

rocTr_exams = {
    fprTrLR, tprTrLR, aucTrLR;
    fprTrSV, tprTrSV, aucTrSV;
    fprTrRF, tprTrRF, aucTrRF
};

rocCv_exams = {
    fprCvLR, tprCvLR, aucCvLR;
    fprCvSV, tprCvSV, aucCvSV;
    fprCvRF, tprCvRF, aucCvRF
};

aucTrEx = cell2mat(rocTr_exams(:, 3));
aucCvEx = cell2mat(rocCv_exams(:, 3));
aucGapEx = aucTrEx - aucCvEx;

disp(table(modelNames(:), aucTrEx, aucCvEx, aucGapEx, ...
    'VariableNames', {'Model', 'AUC_Train_Exams', 'AUC_CV_Exams', 'Overfitting_Gap'}));

%% Training ROC curves (1x3 tiledlayout)

figure("Position", [100, 100, 1550, 520], "Color", "w");
tTr = tiledlayout(1, 3, "TileSpacing", "compact", "Padding", "compact");

for m = 1:nModels
    ax = nexttile;
    hold(ax, "on"); grid(ax, "on");

    plot(ax, rocTr_exams{m,1}, rocTr_exams{m,2}, "-", "Color", modelColors(m,:), "LineWidth", 2.4, ...
        "DisplayName", sprintf("AUC = %.3f", rocTr_exams{m,3}));
    plot(ax, [0 1], [0 1], "k:", "LineWidth", 1.1, "HandleVisibility", "off");

    xlabel(ax, "FPR", "FontSize", baseFontSize, "FontWeight", "bold");
    if m == 1
        ylabel(ax, "TPR", "FontSize", baseFontSize, "FontWeight", "bold");
    end
    title(ax, modelNames(m), "FontSize", baseFontSize + 2, "FontWeight", "bold", "Interpreter", "none");

    xlim(ax, [0 1]); ylim(ax, [0 1]);
    axis(ax, "square");
    set(ax, "FontSize", baseFontSize - 1);

    lgd = legend(ax, "Location", "southeast");
    lgd.FontSize = baseFontSize - 1;
    hold(ax, "off");
end
title(tTr, "4 Exam Marks - ROC curves (Training)", ...
    "FontSize", titleFontSize, "FontWeight", "bold");

%% 5-Fold CV ROC curves (1x3 tiledlayout)

figure("Position", [140, 140, 1550, 520], "Color", "w");
tCv = tiledlayout(1, 3, "TileSpacing", "compact", "Padding", "compact");

for m = 1:nModels
    ax = nexttile;
    hold(ax, "on"); grid(ax, "on");

    plot(ax, rocCv_exams{m,1}, rocCv_exams{m,2}, "-", "Color", modelColors(m,:), "LineWidth", 2.4, ...
        "DisplayName", sprintf("AUC = %.3f", rocCv_exams{m,3}));
    plot(ax, [0 1], [0 1], "k:", "LineWidth", 1.1, "HandleVisibility", "off");

    xlabel(ax, "FPR", "FontSize", baseFontSize, "FontWeight", "bold");
    if m == 1
        ylabel(ax, "TPR", "FontSize", baseFontSize, "FontWeight", "bold");
    end
    title(ax, modelNames(m), "FontSize", baseFontSize + 2, "FontWeight", "bold", "Interpreter", "none");

    xlim(ax, [0 1]); ylim(ax, [0 1]);
    axis(ax, "square");
    set(ax, "FontSize", baseFontSize - 1);

    lgd = legend(ax, "Location", "southeast");
    lgd.FontSize = baseFontSize - 1;
    hold(ax, "off");
end
title(tCv, sprintf("4 Exam Marks - ROC curves (%d-Fold stratified CV)", K), ...
    "FontSize", titleFontSize, "FontWeight", "bold");

%% Overfitting Gap (AUC Train - AUC CV)

figure("Position", [180, 180, 880, 540], "Color", "w");
axGap = axes;
hold(axGap, "on"); grid(axGap, "on"); box(axGap, "on");

b = bar(axGap, aucGapEx, 0.55, "FaceColor", "flat", "EdgeColor", "k", "LineWidth", 0.8);
b.CData = modelColors;

yline(axGap, 0, "k-", "LineWidth", 1.2, "HandleVisibility", "off");

for m = 1:nModels
    if aucGapEx(m) >= 0
        yPos = aucGapEx(m) + 0.015;
        va = "bottom";
    else
        yPos = aucGapEx(m) - 0.015;
        va = "top";
    end
    text(axGap, m, yPos, sprintf("%+.3f", aucGapEx(m)), ...
        "HorizontalAlignment", "center", "VerticalAlignment", va, ...
        "FontSize", baseFontSize, "FontWeight", "bold");
end

xticks(axGap, 1:nModels);
xticklabels(axGap, modelNames);
ylabel(axGap, "AUC Train - AUC CV", "FontSize", baseFontSize, "FontWeight", "bold");
title(axGap, sprintf("Overfitting gap on 4 Exam Marks (%d-Fold stratified CV)", K), ...
    "FontSize", titleFontSize, "FontWeight", "bold");

yMin = min([0; aucGapEx]) - 0.06;
yMax = max([0.1; aucGapEx]) + 0.08;
ylim(axGap, [yMin, yMax]);
set(axGap, "FontSize", baseFontSize - 1);

hold(axGap, "off");

%% Comparison: 2x3 ROC curves (Top: Height + Weight | Bottom: 4 Exam Marks)

rng(42);
baseFontSize = 14;
titleFontSize = 17;

data = readtable("slt_student_classification.xlsx");
y = strcmp(string(data.Sex), "M");
K = 5;
cvp = cvpartition(y, "KFold", K, "Stratify", true);

X_phys  = data{:, ["Height_cm", "Weight_kg"]};
X_exams = data{:, ["Analysis_1A", "Analysis_2B", "Geometry_Algebra", "Physics_1A"]};
nSamples = numel(y);

stdFit = @(M) deal(mean(M, 1), max(std(M, 0, 1), eps));

modelNames = ["Logistic Regression", "Linear SVC", "Random Forest"];
nModels = numel(modelNames);
modelColors = [0.00 0.45 0.74;
               0.85 0.33 0.10;
               0.00 0.62 0.45];

nTreesRF = 100;

featureSets = {X_phys, X_exams};
rowLabels   = ["Height + Weight", "4 Exam Marks"];
rocCvAll    = cell(2, 1);

for s = 1:2
    Xcur = featureSets{s};
    scCv_LR = zeros(nSamples, 1);
    scCv_SV = zeros(nSamples, 1);
    scCv_RF = zeros(nSamples, 1);

    for k = 1:K
        trIdx = training(cvp, k);
        teIdx = test(cvp, k);

        XTr = Xcur(trIdx, :); yTr = y(trIdx);
        XTe = Xcur(teIdx, :);

        % 1. Logistic Regression
        mLR_f = fitglm(XTr, yTr, "Distribution", "binomial", "Link", "logit");
        scCv_LR(teIdx) = predict(mLR_f, XTe);

        % 2. Linear SVC (fold-wise standardization)
        [muF, sigF] = stdFit(XTr);
        mSV_f = fitcsvm((XTr - muF) ./ sigF, yTr, ...
            "KernelFunction", "linear", "BoxConstraint", 1, "ClassNames", [false; true]);
        [~, sSV] = predict(mSV_f, (XTe - muF) ./ sigF);
        scCv_SV(teIdx) = sSV(:, 2);

        % 3. Random Forest (m = round(sqrt(p)))
        mSqrt_f = max(1, round(sqrt(size(XTr, 2))));
        rng(42);
        mRF_f = TreeBagger(nTreesRF, XTr, yTr, ...
            "Method", "classification", "NumPredictorsToSample", mSqrt_f, "MinLeafSize", 5);
        [~, pRF] = predict(mRF_f, XTe);
        idxF = find(strcmp(mRF_f.ClassNames, "1"));
        if isempty(idxF), idxF = 2; end
        scCv_RF(teIdx) = pRF(:, idxF);
    end

    cvScores = {scCv_LR, scCv_SV, scCv_RF};
    rocTmp = cell(nModels, 3);
    for m = 1:nModels
        [rocTmp{m,1}, rocTmp{m,2}, ~, rocTmp{m,3}] = perfcurve(y, cvScores{m}, true);
    end
    rocCvAll{s} = rocTmp;
end

% --- 2x3 Subplot: Top row = Height + Weight, Bottom row = 4 Exam Marks ---
figure("Position", [80, 60, 1550, 920], "Color", "w");
t6 = tiledlayout(2, 3, "TileSpacing", "compact", "Padding", "compact");

for s = 1:2
    rocSet = rocCvAll{s};
    for m = 1:nModels
        ax = nexttile;
        hold(ax, "on"); grid(ax, "on");

        plot(ax, rocSet{m,1}, rocSet{m,2}, "-", "Color", modelColors(m,:), "LineWidth", 2.4, ...
            "DisplayName", sprintf("CV AUC = %.3f", rocSet{m,3}));
        plot(ax, [0 1], [0 1], "k:", "LineWidth", 1.1, "HandleVisibility", "off");

        if s == 1
            title(ax, modelNames(m), "FontSize", baseFontSize + 2, "FontWeight", "bold", "Interpreter", "none");
        else
            xlabel(ax, "FPR", "FontSize", baseFontSize, "FontWeight", "bold");
        end

        if m == 1
            ylabel(ax, {rowLabels(s), "TPR"}, "FontSize", baseFontSize, "FontWeight", "bold");
        end

        xlim(ax, [0 1]); ylim(ax, [0 1]);
        axis(ax, "square");
        set(ax, "FontSize", baseFontSize - 1);

        lgd = legend(ax, "Location", "southeast");
        lgd.FontSize = baseFontSize - 1;
        hold(ax, "off");
    end
end

title(t6, sprintf("ROC Comparison (%d-Fold Stratified CV): Height & Weight vs 4 Exam Marks", K), ...
    "FontSize", titleFontSize, "FontWeight", "bold");